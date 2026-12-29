"""Check that documented server endpoints match source routes and policy links."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


def documented_endpoints():
    text = read('docs/server-api.md')
    endpoints = set()
    for line in text.splitlines():
        if not line.lstrip().startswith('|'):
            continue
        first = line.split('|')[1] if line.count('|') >= 2 else ''
        for path in re.findall(r'`(/[^`]*)`', first):
            endpoints.add(path)
    return endpoints


def source_endpoints():
    linux = read('gufo_host/host/serve_multi.blood')
    endpoints = set(re.findall(r'req\.path (?:==|!=) "([^"]+)"', linux))
    shared = read('serve_common.blood')
    endpoints |= set(re.findall(r'path == "([^"]+)"', shared))
    for rel in ('qwen.blood', 'gemma4.blood'):
        text = read(rel)
        endpoints |= set(re.findall(r'p_str == "([^"]+)"', text))
        endpoints |= set(re.findall(r'req\.path == "([^"]+)"', text))
    return endpoints


def check():
    errors = []
    docs = documented_endpoints()
    src = source_endpoints()
    for path in sorted(src - docs):
        errors.append(f'docs/server-api.md does not document source route {path}')
    for path in sorted(docs - src):
        errors.append(f'docs/server-api.md documents endpoint {path} absent from source')
    policy = read('docs/server-api.md')
    for needle in ('Host check', 'Origin check', 'JSON media type',
                   'CORS response headers', 'Preflight'):
        if needle not in policy:
            errors.append(f'docs/server-api.md missing policy section {needle!r}')
    for rel, link in (
        ('gufo_host/README.md', 'docs/server-api.md#loopback-and-cors-policy'),
        ('docs/mac.md', 'server-api.md#loopback-and-cors-policy'),
        ('README.md', 'docs/server-api.md#loopback-and-cors-policy'),
    ):
        if link not in read(rel):
            errors.append(f'{rel} does not link to the canonical policy')
    for rel in ('gufo_host/README.md', 'docs/mac.md', 'docs/server-api.md'):
        text = read(rel)
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', text):
            if target.startswith(('http://', 'https://', '#', 'mailto:')) or '{{' in target:
                continue
            local = target.split('#', 1)[0]
            if not local:
                continue
            dest = os.path.normpath(os.path.join(os.path.dirname(os.path.join(ROOT, rel)), local))
            if not os.path.exists(dest):
                errors.append(f'{rel}: broken link {target}')
    return errors


def main():
    errors = check()
    if errors:
        for err in errors:
            print(f'server-docs: {err}', file=sys.stderr)
        return 1
    print('server-docs: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
