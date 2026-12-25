#!/usr/bin/env python3
"""Burst prefill comparison: Gufo server vs Vein separate vs Vein packed.

  burst_prefill.py HOSTDIR [TOKENS.i32]

Sends B simultaneous short prompts of N tokens (default: 8x128, 8x256, 8x512,
4x1024) with prompt caching off, measuring wall time to all B first tokens.
"""
import json, os, re, struct, subprocess, sys, threading, time, urllib.error, urllib.request, statistics as st

T = os.environ['TMPDIR'] + '/gh'
P = T + '/spec/prompts'
CLR = '/nix/store/5hxg4scxq7143gxyir24g8r2hp53c3dx-clr-7.2.4/lib'
MODELS = '/mnt/ai_models/models'
REL = 'gufo-qwen4-q4kxl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf'
S1, S2 = (f'{MODELS}/{REL % i}' for i in (1, 2))
IMG = 'ghcr.io/gufo-org/toolboxes/gufo-runtime@sha256:1a01863b63d4342e5c0f2ca0fc2be33e152421cee1f3f1ffc2b1a37603d25946'
PORT, NAME = 18472, 'vein-burst'
CASES = ((128, 8), (256, 8), (512, 8), (1024, 4))
MINE = ('blood-host', 'gufo serve', '/bin/gufo')


def foreign():
    out = subprocess.run(['python3', T + '/gpuclients.py'], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.strip() and not any(m in l for m in MINE)]


def quiet(limit=6 * 3600):
    end, ok = time.time() + limit, 0
    while time.time() < end:
        avail = int(re.search(r'MemAvailable:\s+(\d+)', open('/proc/meminfo').read())[1]) >> 20
        busy = int(open('/sys/class/drm/card1/device/gpu_busy_percent').read())
        load = float(open('/proc/loadavg').read().split()[0])
        ok = ok + 1 if avail >= 34 and busy <= 5 and load < 10 and not foreign() else 0
        if ok >= 4:
            return
        time.sleep(4)
    sys.exit('no quiet window')


def vocab():
    f = open(S1, 'rb'); u32 = lambda: struct.unpack('<I', f.read(4))[0]; u64 = lambda: struct.unpack('<Q', f.read(8))[0]
    f.read(8); u64(); nkv = u64(); size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def val(t):
        if t == 8: return f.read(u64())
        if t == 9:
            e, n = u32(), u64(); return [val(e) for _ in range(n)]
        return f.read(size[t])
    for _ in range(nkv):
        k = f.read(u64()).decode(); v = val(u32())
        if k == 'tokenizer.ggml.tokens': break
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; cs = bs[:]
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + len(cs) - 188)
    back = {chr(c): b for b, c in zip(bs, cs)}
    return lambda ids: b''.join(bytes(back[c] for c in v[i].decode()) for i in ids).decode(errors='ignore')


def slices(toks, n, b):
    total = n * b; slack = len(toks) - n
    out = []
    for si in range(b):
        st0 = si * n if len(toks) >= total else (si * slack // (b - 1) if b > 1 else 0)
        out.append(toks[st0:st0 + n])
    return out


def ask1(model, prompt):
    body = dict(model=model, prompt=prompt, temperature=0, presence_penalty=0, ignore_eos=True, cache_prompt=False,
                max_tokens=1, stream=False)
    t0 = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/completions', json.dumps(body).encode(),
                                                          {'Content-Type': 'application/json'}), timeout=300)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: {e.read().decode(errors="replace")}') from e
    d = json.load(r)
    return time.time() - t0, d['timings']


def gufo_burst(text, toks, reps=3):
    subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
    subprocess.run(['docker', 'run', '-d', '--rm', '--name', NAME, '--device=/dev/kfd', '--device=/dev/dri', '-v', f'{MODELS}:/models:ro',
                    '-p', f'127.0.0.1:{PORT}:{PORT}', IMG, 'gufo', 'serve', 'llm', '-m', '/models/' + REL % 1, '-c', '4096', '-j', '8',
                    '-i', '0.0.0.0', '-p', str(PORT), '--no-download', '--cache-ram-bytes', 'off', '--speculative', 'off'],
                   check=True, capture_output=True)
    out = {}
    try:
        for _ in range(180):
            try: urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2); break
            except OSError: time.sleep(1)
        else: raise SystemExit('gufo did not start')
        model = json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models', timeout=10))['data'][0]['id']
        ask1(model, text(toks[:128]))  # warm
        for n, b in CASES:
            prompts = [text(s) for s in slices(toks, n, b)]
            walls, pms = [], []
            for _ in range(reps):
                res, err, t0 = [None] * b, [], time.time()
                def one(i):
                    try: res[i] = ask1(model, prompts[i])
                    except Exception as e: err.append(e)
                ts = [threading.Thread(target=one, args=(i,)) for i in range(b)]
                [t.start() for t in ts]; [t.join() for t in ts]
                if err: raise err[0]
                walls.append((time.time() - t0) * 1000.0)
                pms.append(sum(r[1]['prompt_ms'] for r in res))
            out[(n, b)] = dict(wall_ms=st.median(walls), prompt_ms_sum=st.median(pms),
                               prompt_n=[r[1]['prompt_n'] for r in res])
    finally:
        subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
    return out


def vein_burst(host, tok_path, reps=3):
    env = dict(os.environ, LD_LIBRARY_PATH=f'{host}:{CLR}')
    out = {}
    for n, b in CASES:
        quiet()
        r = subprocess.run([host + '/blood-host', 'packed-prefill', S1, S2, tok_path, str(n), str(b), str(reps)],
                           env=env, capture_output=True, text=True, timeout=400)
        o = r.stdout + r.stderr
        if r.returncode: sys.exit(f'vein {b}x{n} rc={r.returncode}\n{o[-600:]}')
        vm = re.search(r'max_rel_diff=(\S+) argmax_agree=(\d+/\d+)', o)
        sm = re.search(r'separate: median ([\d.]+) ms', o)
        pm = re.search(r'packed:\s+median ([\d.]+) ms', o)
        out[(n, b)] = dict(sep_ms=float(sm[1]), pack_ms=float(pm[1]), diff=vm[1], agree=vm[2])
    return out


def main():
    host = sys.argv[1]
    tok_path = sys.argv[2] if len(sys.argv) > 2 else f'{P}/readme.i32'
    raw = open(tok_path, 'rb').read()
    toks = struct.unpack(f'<{len(raw) // 4}i', raw)
    text = vocab()
    quiet()
    g = gufo_burst(text, toks)
    v = vein_burst(host, tok_path)
    print(f'{"case":<8} {"gufo wall":>14} {"vein sep":>14} {"vein pack":>14} {"vs gufo":>9} {"vs sep":>8}  verify')
    for n, b in CASES:
        tot = n * b; gm, vm = g[(n, b)]['wall_ms'], v[(n, b)]
        print(f'{b}x{n:<5} {gm:6.0f}ms ({tot*1e3/gm:5.0f}) {vm["sep_ms"]:6.0f}ms ({tot*1e3/vm["sep_ms"]:5.0f}) '
              f'{vm["pack_ms"]:6.0f}ms ({tot*1e3/vm["pack_ms"]:5.0f}) {gm/vm["pack_ms"]:8.2f}x {vm["sep_ms"]/vm["pack_ms"]:7.2f}x  '
              f'agree={vm["agree"]} rel={vm["diff"]}')


main()
