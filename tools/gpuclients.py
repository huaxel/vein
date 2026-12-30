# per-process amdgpu use from fdinfo: engine-time delta over 1 s, plus GTT held
import glob, re, time


def snap():
    """Return {client_id: (pid, engine_ns, gtt_mib)} from amdgpu fdinfo."""
    seen = {}
    for f in glob.glob('/proc/[0-9]*/fdinfo/*'):
        try:
            with open(f) as fh:
                t = fh.read()
        except OSError:
            continue
        m = re.search(r'drm-client-id:\s*(\d+)', t)
        if m is None:
            continue
        cid = m[1]
        pid = f.split('/')[2]
        ns = sum(int(x) for x in re.findall(r'drm-engine-(?:gfx|compute):\s*(\d+)', t))
        g = re.search(r'drm-(?:memory|resident)-gtt:\s*(\d+)', t)
        seen[cid] = (pid, ns, int(g[1]) // 1024 if g else 0)
    return seen


def sample(interval=1.0):
    """Return one line per process currently using the GPU."""
    if interval < 0:
        raise ValueError('interval must be non-negative')
    a = snap()
    time.sleep(interval)
    b = snap()
    r = {}
    for c, (p, ns, g) in b.items():
        d = (ns - a.get(c, (p, ns, g))[1]) / 1e7
        x = r.get(p, (0, 0))
        r[p] = (x[0] + d, x[1] + g)
    out = []
    for p, (d, g) in sorted(r.items(), key=lambda x: -x[1][0] - x[1][1]):
        if d > 0.5 or g > 50:
            try:
                with open(f'/proc/{p}/cmdline') as fh:
                    c = fh.read().replace('\0', ' ')[:110]
            except OSError:
                c = '?'
            out.append(f'{p} busy {d:.0f}% gtt {g} MiB {c}')
    return out


def main():
    for line in sample():
        print(line)


if __name__ == '__main__':
    main()
