"""Check Python/shell coverage and tracked docs/scripts hygiene without a GPU."""
import os
import py_compile
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel, root=ROOT):
    with open(os.path.join(root, rel)) as f:
        return f.read()


def py_compile_command(justfile):
    lines = justfile.splitlines()
    for i, line in enumerate(lines):
        if 'python3 -m py_compile' not in line:
            continue
        parts = [line.strip()]
        j = i
        while parts[-1].endswith('\\') and j + 1 < len(lines):
            parts[-1] = parts[-1][:-1].rstrip()
            j += 1
            parts.append(lines[j].strip())
        return ' '.join(parts)
    return ''


def python_coverage_errors(root=ROOT):
    errors = []
    cmd = py_compile_command(read('justfile', root))
    if 'tools/*.py' not in cmd:
        errors.append('just check py_compile does not cover tools/*.py')
    hub = os.path.join(root, 'hub')
    if os.path.isdir(hub):
        for owner in sorted(os.listdir(hub)):
            tests = os.path.join(hub, owner, 'tests')
            if not os.path.isdir(tests):
                continue
            pattern = f'hub/{owner}/tests/*.py'
            if pattern not in cmd and 'hub/*/tests/*.py' not in cmd:
                errors.append(f'just check py_compile does not cover {pattern}')
    paths = []
    tools = os.path.join(root, 'tools')
    if os.path.isdir(tools):
        paths.extend(os.path.join(tools, n) for n in sorted(os.listdir(tools))
                     if n.endswith('.py') and os.path.isfile(os.path.join(tools, n)))
    if os.path.isdir(hub):
        for owner in sorted(os.listdir(hub)):
            tests = os.path.join(hub, owner, 'tests')
            if os.path.isdir(tests):
                paths.extend(os.path.join(tests, n) for n in sorted(os.listdir(tests))
                             if n.endswith('.py') and os.path.isfile(os.path.join(tests, n)))
    with tempfile.TemporaryDirectory() as d:
        for i, path in enumerate(paths):
            try:
                py_compile.compile(path, cfile=os.path.join(d, f'{i}.pyc'), doraise=True)
            except py_compile.PyCompileError as e:
                errors.append(str(e))
    return errors


def shell_scripts(root=ROOT):
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ('.git', '.blood', '__pycache__', '.venv')]
        for name in files:
            if name.endswith('.sh'):
                found.append(os.path.join(base, name))
    outside = os.path.join(os.path.dirname(root), 'blood-ecosystem', 'pull-all.sh')
    if os.path.isfile(outside):
        found.append(outside)
    return sorted(set(found))


def shell_syntax_errors(root=ROOT):
    errors = []
    for path in shell_scripts(root):
        result = subprocess.run(['bash', '-n', path], capture_output=True, text=True)
        if result.returncode != 0:
            errors.append(f'{path}: {result.stderr.strip()}')
    return errors


def hygiene_errors(root=ROOT):
    errors = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ('.git', '.blood', '__pycache__', '.venv')]
        for name in files:
            if not (name.endswith(('.md', '.sh', '.py')) or name == 'justfile'):
                continue
            path = os.path.join(base, name)
            rel = os.path.relpath(path, root)
            with open(path, errors='replace') as f:
                for lineno, line in enumerate(f, 1):
                    if line.startswith(('<<<<<<<', '=======', '>>>>>>>')):
                        errors.append(f'{rel}:{lineno}: conflict marker')
                    if re.search(r'[ \t]+$', line.rstrip('\n')):
                        errors.append(f'{rel}:{lineno}: trailing whitespace')
    return errors


def main():
    errors = (python_coverage_errors() + shell_syntax_errors() + hygiene_errors())
    if errors:
        for err in errors:
            print(f'hygiene: {err}', file=sys.stderr)
        return 1
    print('hygiene: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
