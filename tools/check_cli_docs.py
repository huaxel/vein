"""Check CLI docs, version constants, and numeric argument routing stay in sync."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


def commands(pattern, text):
    return sorted(set(re.findall(pattern, text)))


def check():
    errors = []
    main = read('main.blood')
    host = read('gufo_host/host/host.blood')
    docs = read('docs/cli.md')

    root_cmds = commands(r'args\[0\] == "([^"]+)"', main)
    host_cmds = commands(r'args\[0\] == "([^"]+)"', host)
    nested = commands(r'what == "([^"]+)"', main)
    for cmd in sorted(set(root_cmds + host_cmds + nested)):
        if f'`{cmd}`' not in docs:
            errors.append(f'docs/cli.md does not document `{cmd}`')

    for needle in ('--help', '-h', '--version', '-V', 'usage: vein', 'usage: blood-host'):
        if needle not in docs:
            errors.append(f'docs/cli.md does not mention {needle}')

    root_pkg = re.search(r'version:\s*"([^"]+)"', read('package.blood'))
    host_pkg = re.search(r'version:\s*"([^"]+)"', read('gufo_host/host/package.blood'))
    root_ver = re.search(r'pub const CLI_VERSION: str = "([^"]+)"', main)
    host_ver = re.search(r'pub const HOST_CLI_VERSION: str = "([^"]+)"', host)
    if not (root_pkg and root_ver and root_pkg.group(1) == root_ver.group(1)):
        errors.append('vein CLI_VERSION does not match package.blood version')
    if not (host_pkg and host_ver and host_pkg.group(1) == host_ver.group(1)):
        errors.append('blood-host HOST_CLI_VERSION does not match host package version')

    for name, text in (('main.blood', main), ('gufo_host/host/host.blood', host)):
        if re.search(r'std\.num\.parse_u(?:16|64)', text):
            errors.append(f'{name} has direct std.num.parse_u* CLI parsing')
    return errors


def main():
    errors = check()
    if errors:
        for err in errors:
            print(f'cli-docs: {err}', file=sys.stderr)
        return 1
    print('cli-docs: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
