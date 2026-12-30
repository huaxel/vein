"""Validate blood_gpu/kernels.manifest and generated launcher names without a GPU."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_manifest(text):
    entries = []
    errors = []
    seen = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        parts = stripped.split()
        if len(parts) != 2:
            errors.append(f'line {lineno}: expected "kind name"')
            continue
        kind, name = parts
        if kind not in ('coop', 'wmma'):
            errors.append(f'line {lineno}: unknown kind {kind!r}')
        if not name.startswith('k_') or len(name) <= 2:
            errors.append(f'line {lineno}: invalid kernel name {name!r}')
        if name in seen:
            errors.append(f'line {lineno}: duplicate kernel {name!r}')
        seen.add(name)
        entries.append((kind, name))
    return entries, errors


def check(root=ROOT):
    errors = []
    manifest_path = os.path.join(root, 'blood_gpu', 'kernels.manifest')
    with open(manifest_path) as f:
        entries, parse_errors = parse_manifest(f.read())
    errors.extend(parse_errors)
    if not any(k == 'coop' for k, _ in entries):
        errors.append('manifest has no coop entries')
    if not any(k == 'wmma' for k, _ in entries):
        errors.append('manifest has no wmma entries')

    expected_dirs = {name[2:] for _, name in entries}
    pure_dir = os.path.join(root, 'blood_gpu', 'pure')
    actual_dirs = {d for d in os.listdir(pure_dir)
                   if os.path.isdir(os.path.join(pure_dir, d))}
    for missing in sorted(expected_dirs - actual_dirs):
        errors.append(f'manifest entry has no pure source directory: {missing}')
    for extra in sorted(actual_dirs - expected_dirs):
        errors.append(f'pure source directory is not in manifest: {extra}')

    gen_path = os.path.join(root, 'blood_kernels_gen.blood')
    with open(gen_path) as f:
        gen = f.read()
    launches = re.findall(r'pub fn (launch_k_[A-Za-z0-9_]+)\(', gen)
    coop_launches = ['launch_' + name for kind, name in entries if kind == 'coop']
    if launches != coop_launches:
        errors.append('blood_kernels_gen.blood launchers do not match manifest coop order')

    build_path = os.path.join(root, 'blood_gpu', 'build.sh')
    with open(build_path) as f:
        build = f.read()
    for needle in ('kernels.manifest', 'blood_kernels_gen.blood', 'UPDATE_LAUNCHERS'):
        if needle not in build:
            errors.append(f'blood_gpu/build.sh no longer references {needle}')
    return errors


def main():
    errors = check()
    if errors:
        for err in errors:
            print(f'manifest: {err}', file=sys.stderr)
        return 1
    print('manifest: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
