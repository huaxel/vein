"""Shared configuration and GPU-quiet helpers for the measurement tools.

Defaults keep the original local setup; override with environment variables so
the scripts do not depend on a particular Nix store path or model mount.
"""
import importlib.util, os, re, struct, subprocess, tempfile, time

T = os.environ.get('VEIN_GH_DIR', os.path.join(tempfile.gettempdir(), 'gh'))
P = os.path.join(T, 'spec', 'prompts')
CLR = os.environ.get('VEIN_CLR', '/nix/store/5hxg4scxq7143gxyir24g8r2hp53c3dx-clr-7.2.4/lib')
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


def _gpuclients_lines():
    path = gpuclients_path()
    spec = importlib.util.spec_from_file_location('_vein_gpuclients', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, 'sample'):
        return mod.sample()
    # A copied $VEIN_GH_DIR/gpuclients.py may still be the old print-only script.
    r = subprocess.run(['python3', path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'gpuclients.py failed (exit {r.returncode}): {r.stderr.strip()}')
    return r.stdout.splitlines()


def foreign():
    return [l for l in _gpuclients_lines() if l.strip() and not any(m in l for m in MINE)]


def quiet(limit=6 * 3600):
    end, ok = time.time() + limit, 0
    while time.time() < end:
        with open('/proc/meminfo') as f:
            avail = int(re.search(r'MemAvailable:\s+(\d+)', f.read())[1]) >> 20
        with open('/sys/class/drm/card1/device/gpu_busy_percent') as f:
            busy = int(f.read())
        with open('/proc/loadavg') as f:
            load = float(f.read().split()[0])
        ok = ok + 1 if avail >= 34 and busy <= 5 and load < 10 and not foreign() else 0
        if ok >= 4:
            return
        time.sleep(4)
    raise RuntimeError('no quiet window')


def vocab():
    with open(S1, 'rb') as f:
        u32 = lambda: struct.unpack('<I', f.read(4))[0]
        u64 = lambda: struct.unpack('<Q', f.read(8))[0]
        f.read(8); u64()
        nkv = u64()
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        def val(t):
            if t == 8:
                return f.read(u64())
            if t == 9:
                e, n = u32(), u64()
                return [val(e) for _ in range(n)]
            return f.read(size[t])
        tokens = None
        for _ in range(nkv):
            k = f.read(u64()).decode()
            v = val(u32())
            if k == 'tokenizer.ggml.tokens':
                tokens = v
                break
    if tokens is None:
        raise RuntimeError(f'{S1}: tokenizer.ggml.tokens metadata not found')
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    cs = bs[:]
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + len(cs) - 188)
    back = {chr(c): b for b, c in zip(bs, cs)}
    return lambda ids: b''.join(bytes(back[c] for c in tokens[i].decode()) for i in ids).decode(errors='ignore')


def ids(name):
    with open(os.path.join(P, f'{name}.i32'), 'rb') as f:
        b = f.read()
    return struct.unpack(f'<{len(b) // 4}i', b)
