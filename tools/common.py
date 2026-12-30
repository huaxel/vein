"""Shared configuration and GPU-quiet helpers for the measurement tools.

Defaults keep the original local setup; override with environment variables so
the scripts do not depend on a particular Nix store path or model mount.
"""
import contextlib, glob, importlib.util, io, os, re, shutil, struct, subprocess, tempfile, time

T = os.environ.get('VEIN_GH_DIR', os.path.join(tempfile.gettempdir(), 'gh'))
P = os.path.join(T, 'spec', 'prompts')
_CLR_LIB_CACHE = None


def clr_lib():
    """Return the ROCm CLR library directory (env override or current Nix output)."""
    global _CLR_LIB_CACHE
    env = os.environ.get('VEIN_CLR')
    if env:
        return env
    if _CLR_LIB_CACHE is not None:
        return _CLR_LIB_CACHE
    try:
        r = subprocess.run(['nix', 'build', '--no-link', '--print-out-paths',
                            'nixpkgs#rocmPackages.clr^out'],
                           capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            _CLR_LIB_CACHE = os.path.join(r.stdout.strip().splitlines()[-1], 'lib')
            return _CLR_LIB_CACHE
    except (OSError, subprocess.TimeoutExpired):
        pass
    candidates = [p for p in glob.glob('/nix/store/*-clr-*/lib')
                  if os.path.exists(os.path.join(p, 'libamdhip64.so'))]
    if candidates:
        _CLR_LIB_CACHE = sorted(candidates)[-1]
        return _CLR_LIB_CACHE
    return ''


MODELS = os.environ.get('VEIN_MODELS', '/mnt/ai_models/models')
REL = 'gufo-qwen4-q4kxl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf'
S1, S2 = (os.path.join(MODELS, REL % i) for i in (1, 2))
IMG = os.environ.get('VEIN_GUFO_IMAGE',
                     'ghcr.io/gufo-org/toolboxes/gufo-runtime@sha256:1a01863b63d4342e5c0f2ca0fc2be33e152421cee1f3f1ffc2b1a37603d25946')
MINE = ('blood-host', 'gufo serve', '/bin/gufo')


def gpuclients_path():
    for p in (os.path.join(T, 'gpuclients.py'), os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpuclients.py')):
        if os.path.isfile(p):
            return p
    raise RuntimeError('missing gpuclients.py (checked $VEIN_GH_DIR and tools/); refusing to report a quiet GPU')


_GPUCLIENTS_MODS = {}


def _gpuclients_lines():
    path = gpuclients_path()
    mod = _GPUCLIENTS_MODS.get(path)
    if mod is not None:
        return mod.sample()
    # A copied $VEIN_GH_DIR/gpuclients.py may still be the old print-only
    # script: importing it would run its top-level sleep/print, then the
    # fallback would run it again. Only import files that define sample().
    try:
        with open(path) as f:
            source = f.read()
    except OSError as e:
        raise RuntimeError(f'cannot read {path}: {e}') from e
    if 'def sample(' in source:
        spec = importlib.util.spec_from_file_location('_vein_gpuclients', path)
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
        _GPUCLIENTS_MODS[path] = mod
        return mod.sample()
    r = subprocess.run(['python3', path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'gpuclients.py failed (exit {r.returncode}): {r.stderr.strip()}')
    return r.stdout.splitlines()


def foreign():
    lines = [l for l in _gpuclients_lines() if l.strip() and not any(m in l for m in MINE)]
    # Idle processes that only hold GTT memory should not block the quiet
    # window; MemAvailable still guards memory pressure and Watch keeps any
    # process that becomes active during a run.
    out = []
    for l in lines:
        m = re.search(r' busy (\d+)%', l)
        if m is not None and int(m[1]) == 0:
            continue
        out.append(l)
    return out


def _read_int_file(path):
    try:
        with open(path) as f:
            return int(f.read())
    except (OSError, ValueError) as e:
        raise RuntimeError(f'cannot read {path}: {e}') from e


def _mem_available_mib():
    try:
        with open('/proc/meminfo') as f:
            m = re.search(r'MemAvailable:\s+(\d+)', f.read())
    except OSError as e:
        raise RuntimeError(f'cannot read /proc/meminfo: {e}') from e
    if m is None:
        raise RuntimeError('/proc/meminfo has no MemAvailable field')
    return int(m[1]) >> 20


def _load_average():
    try:
        with open('/proc/loadavg') as f:
            return float(f.read().split()[0])
    except (OSError, ValueError, IndexError) as e:
        raise RuntimeError(f'cannot read /proc/loadavg: {e}') from e


def quiet(limit=6 * 3600):
    if limit < 0:
        raise ValueError('limit must be non-negative')
    end, ok = time.time() + limit, 0
    while time.time() < end:
        avail = _mem_available_mib()
        busy = _read_int_file('/sys/class/drm/card1/device/gpu_busy_percent')
        load = _load_average()
        ok = ok + 1 if avail >= 34 and busy <= 5 and load < 10 and not foreign() else 0
        if ok >= 4:
            return
        time.sleep(4)
    raise RuntimeError('no quiet window')


def vein_bin():
    for p in (os.environ.get('VEIN_BIN'),
              os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vein'),
              shutil.which('vein')):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    raise RuntimeError('missing vein CLI (set VEIN_BIN or build ./vein)')


def vocab():
    def decode(ids):
        with tempfile.NamedTemporaryFile(suffix='.i32', mode='wb') as f:
            f.write(struct.pack(f'<{len(ids)}I', *ids))
            f.flush()
            r = subprocess.run([vein_bin(), 'detokenize', S1, f.name],
                               capture_output=True, check=True)
        return r.stdout.decode('utf-8', errors='ignore')
    return decode


def ids(name):
    path = os.path.join(P, f'{name}.i32')
    with open(path, 'rb') as f:
        b = f.read()
    if len(b) % 4 != 0:
        raise ValueError(f'{path}: size {len(b)} is not a multiple of 4')
    return struct.unpack(f'<{len(b) // 4}i', b)
