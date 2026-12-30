#!/usr/bin/env python3
"""Compare Blood compiler backends on vein in isolated temporary copies.

  backend_bench.py [--runs all|check,build-dev:x64,...] [--backends llvm,x64]
                   [--source ROOT] [--edit FILE] [--no-incremental]
                   [--out RESULTS.json] [--keep]

Each run copies the workspace (without .git or store caches), seeds a fresh
object cache from the Blood package cache, and measures wall time, CPU time,
and sampled peak process-tree RSS for check, dev builds, release builds, and
native tests. Build runs also rebuild after appending a harmless comment to
--edit (default serve_common.blood) to measure the incremental path. The
2026-12-29 baseline and interpretation live in docs/backend-benchmark.md.
"""
import argparse, json, os, resource, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKENDS = ('llvm', 'x64', 'arm64')
DEFAULT_EDIT = 'serve_common.blood'
IGNORE_NAMES = {'.git', '__pycache__'}


def parse_backends(spec):
    out = [b.strip() for b in spec.split(',') if b.strip()]
    if not out:
        raise ValueError('at least one backend is required')
    bad = [b for b in out if b not in BACKENDS]
    if bad:
        raise ValueError(f"unknown backend(s): {', '.join(bad)} (expected {', '.join(BACKENDS)})")
    return out


def select_runs(spec, backends):
    if spec in (None, '', 'all'):
        labels = ['check', 'build-release']
        labels += [f'build-dev:{b}' for b in backends]
        labels += [f'test-native:{b}' for b in backends]
        return labels
    labels = []
    for item in (x.strip() for x in spec.split(',') if x.strip()):
        if item in ('build-dev', 'test-native'):
            labels += [f'{item}:{b}' for b in backends]
        else:
            labels.append(item)
    known = {'check', 'build-release'} | {f'{kind}:{b}' for kind in ('build-dev', 'test-native') for b in BACKENDS}
    bad = [x for x in labels if x not in known]
    if bad:
        raise ValueError(f"unknown run(s): {', '.join(bad)}")
    return labels


def run_spec(label, out_dir, db_dir):
    """Return {'cmd': [...], 'env': {...}, 'profile': ...} for a run label."""
    key, _, backend = label.partition(':')
    env = {}
    if backend:
        env['BLOOD_DEV_BACKEND'] = backend
    if key == 'check':
        return {'cmd': ['blood', 'check', '--offline', '--db', db_dir], 'env': env, 'kind': 'check'}
    if key == 'build-dev':
        return {'cmd': ['blood', 'build', '--dev', '--offline', '--db', db_dir, '-o', out_dir],
                'env': env, 'kind': 'build', 'profile': 'dev'}
    if key == 'build-release':
        return {'cmd': ['blood', 'build', '--release', '--offline', '--db', db_dir, '-o', out_dir],
                'env': env, 'kind': 'build', 'profile': 'release'}
    if key == 'test-native':
        return {'cmd': ['blood', 'test', '--engine', 'native', '--tag', 'native', '--offline', '--db', db_dir],
                'env': env, 'kind': 'test'}
    raise ValueError(f'unsupported run {label}')


def copy_workspace(source, dest):
    def ignore(directory, names):
        ignored = set()
        for name in names:
            if name in IGNORE_NAMES:
                ignored.add(name)
            if name == 'store-main' and os.path.basename(directory) == '.blood':
                ignored.add(name)
        return ignored

    shutil.copytree(source, dest, ignore=ignore, symlinks=True)


def base_cache_dir():
    if os.environ.get('BLOOD_CACHE_DIR'):
        return os.environ['BLOOD_CACHE_DIR']
    xdg = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(xdg, 'blood')


def seed_cache(cache_dir, base_cache):
    pkgs = os.path.join(base_cache, 'v1', 'pkgs')
    if not os.path.isdir(pkgs):
        raise SystemExit(f'Blood package cache missing at {pkgs}; run blood pkg fetch once')
    os.makedirs(os.path.join(cache_dir, 'v1'), exist_ok=True)
    shutil.copytree(pkgs, os.path.join(cache_dir, 'v1', 'pkgs'))


def cc_path():
    return os.environ.get('BLOOD_CC') or shutil.which('clang') or shutil.which('cc')


def make_stub_lib(lib_dir):
    os.makedirs(lib_dir, exist_ok=True)
    cc = cc_path()
    if not cc:
        raise SystemExit('no C compiler found (set BLOOD_CC or put clang/cc on PATH)')
    subprocess.run([cc, '-shared', '-x', 'c', '/dev/null', '-o', os.path.join(lib_dir, 'libgufokernels.so')],
                   check=True)


def clr_lib_dir():
    if os.environ.get('VEIN_CLR'):
        return os.environ['VEIN_CLR']
    for key in ('LIBRARY_PATH', 'LD_LIBRARY_PATH'):
        for path in os.environ.get(key, '').split(':'):
            if path and os.path.exists(os.path.join(path, 'libamdhip64.so')):
                return path
    import glob
    for path in reversed(sorted(glob.glob('/nix/store/*-clr-*/lib'))):
        if os.path.exists(os.path.join(path, 'libamdhip64.so')):
            return path
    return ''


def run_env(base, lib_dir, cache_dir, extra):
    env = dict(base)
    env['BLOOD_CACHE_DIR'] = cache_dir
    env.update(extra)
    libs = [lib_dir]
    clr = clr_lib_dir()
    if clr:
        libs.append(clr)
    for key in ('LIBRARY_PATH', 'LD_LIBRARY_PATH'):
        parts = [p for p in libs if p] + ([env[key]] if env.get(key) else [])
        env[key] = ':'.join(parts)
    return env


def _tree_rss_kb(root_pid):
    if not os.path.isdir('/proc'):
        return 0, 0
    procs = {}
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        try:
            with open(f'/proc/{entry}/status') as fh:
                lines = fh.read().splitlines()
            ppid = next(int(l.split()[1]) for l in lines if l.startswith('PPid:'))
            rss = next(int(l.split()[1]) for l in lines if l.startswith('VmRSS:'))
            procs[int(entry)] = (ppid, rss)
        except (OSError, StopIteration, ValueError):
            pass
    roots = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, (ppid, _) in procs.items():
            if ppid in roots and pid not in roots:
                roots.add(pid)
                changed = True
    total = sum(procs[pid][1] for pid in roots if pid in procs)
    single = max((procs[pid][1] for pid in roots if pid in procs), default=0)
    return total, single


def measure_child(result_path, cmd, cwd):
    t0 = time.time()
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        peak_total = peak_single = 0
        while p.poll() is None:
            total, single = _tree_rss_kb(p.pid)
            peak_total = max(peak_total, total)
            peak_single = max(peak_single, single)
            time.sleep(0.03)
        rc = p.wait()
        log.seek(0)
        output = log.read().decode(errors='replace')
    dt = time.time() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    tail = [l for l in output.strip().splitlines() if l][-6:]
    result = {
        'exit': rc,
        'wall_s': round(dt, 2),
        'cpu_s': round(ru.ru_utime + ru.ru_stime, 2),
        'peak_total_rss_kb': peak_total or ru.ru_maxrss,
        'peak_single_rss_kb': peak_single or ru.ru_maxrss,
        'tail': tail,
    }
    with open(result_path, 'w') as fh:
        json.dump(result, fh)


def measure(cmd, cwd, env):
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        result_path = tf.name
    try:
        wrapper = [sys.executable, os.path.abspath(__file__), '--measure-child', result_path, '--'] + cmd
        subprocess.run(wrapper, cwd=cwd, env=env, check=True)
        with open(result_path) as fh:
            return json.load(fh)
    finally:
        if os.path.exists(result_path):
            os.unlink(result_path)


def print_table(rows, out=sys.stdout):
    print(f"{'run':34} {'exit':>4} {'wall_s':>8} {'cpu_s':>8} {'peak_rss_mb':>12}  tail", file=out)
    for row in rows:
        tail = row['tail'][-1] if row['tail'] else ''
        print(f"{row['label']:34} {row['exit']:4} {row['wall_s']:8.2f} {row['cpu_s']:8.2f} "
              f"{row['peak_total_rss_kb'] / 1024:12.1f}  {tail[:70]}", file=out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default=ROOT, help='vein checkout to copy (default: repo root)')
    ap.add_argument('--runs', default='all', help='all or comma list of check, build-release, build-dev[:BACKEND], test-native[:BACKEND]')
    ap.add_argument('--backends', default='llvm,x64', help='direct/dev backends to expand (default: llvm,x64)')
    ap.add_argument('--edit', default=DEFAULT_EDIT, help='source file edited for incremental rebuilds')
    ap.add_argument('--no-incremental', action='store_true', help='skip post-edit rebuilds for build runs')
    ap.add_argument('--out', help='write JSON results here')
    ap.add_argument('--keep', action='store_true', help='keep the temporary workspace')
    args = ap.parse_args(argv)

    backends = parse_backends(args.backends)
    labels = select_runs(args.runs, backends)
    if not os.path.isfile(os.path.join(args.source, args.edit)) and not args.no_incremental:
        raise SystemExit(f'edit target not found: {args.source}/{args.edit}')

    tmp = tempfile.mkdtemp(prefix='vein-backend-bench.')
    workspace = os.path.join(tmp, 'vein')
    lib_dir = os.path.join(tmp, 'lib')
    base_cache = base_cache_dir()
    results = []
    version = ''
    try:
        copy_workspace(args.source, workspace)
        make_stub_lib(lib_dir)
        version_env = run_env(os.environ.copy(), lib_dir, os.path.join(tmp, 'cache-version'), {})
        r = subprocess.run(['blood', '--version'], cwd=workspace, env=version_env,
                           capture_output=True, text=True)
        version = (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr) else ''

        for label in labels:
            safe = label.replace(':', '-')
            cache_dir = os.path.join(tmp, f'cache-{safe}')
            seed_cache(cache_dir, base_cache)
            db_dir = os.path.join(tmp, f'store-{safe}')
            out_dir = os.path.join(tmp, f'out-{safe}')
            spec = run_spec(label, out_dir, db_dir)
            env = run_env(os.environ.copy(), lib_dir, cache_dir, spec['env'])
            res = measure(spec['cmd'], workspace, env)
            backend_label = label.partition(':')[2] or ('n/a' if spec['kind'] == 'check' else 'llvm')
            results.append({'label': label, 'kind': spec['kind'], 'backend': backend_label, **res})
            if spec['kind'] == 'check':
                warm = measure(spec['cmd'], workspace, env)
                results.append({'label': label + '+warm', 'kind': spec['kind'], 'backend': backend_label, **warm})
            if spec['kind'] == 'build' and not args.no_incremental:
                edit_path = os.path.join(workspace, args.edit)
                with open(edit_path, 'rb') as fh:
                    original = fh.read()
                try:
                    with open(edit_path, 'ab') as fh:
                        fh.write(b'\n// backend_bench incremental edit\n')
                    inc = measure(spec['cmd'], workspace, env)
                    results.append({'label': label + '+inc', 'kind': spec['kind'],
                                    'backend': backend_label, **inc})
                finally:
                    with open(edit_path, 'wb') as fh:
                        fh.write(original)
            print(f"done {label}", file=sys.stderr, flush=True)
    finally:
        if args.keep:
            print(f'kept {tmp}', file=sys.stderr)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    payload = {'toolchain': version, 'source': args.source, 'results': results}
    if args.out:
        with open(args.out, 'w') as fh:
            json.dump(payload, fh, indent=2)
            fh.write('\n')
    print(f"toolchain: {version}")
    print_table(results)
    if any(row['exit'] != 0 for row in results):
        return 1
    return 0


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == '--measure-child':
        result_path = sys.argv[2]
        sep = sys.argv.index('--')
        measure_child(result_path, sys.argv[sep + 1:], os.getcwd())
    else:
        sys.exit(main())
