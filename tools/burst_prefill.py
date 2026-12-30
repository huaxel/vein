#!/usr/bin/env python3
"""Burst prefill comparison: Gufo server vs Vein separate vs Vein packed.

  burst_prefill.py HOSTDIR [TOKENS.i32]

Sends B simultaneous short prompts of N tokens (default: 8x128, 8x256, 8x512,
4x1024) with prompt caching off, measuring wall time to all B first tokens.
"""
import argparse, json, os, re, struct, subprocess, sys, threading, time, urllib.error, urllib.request, statistics as st
from common import IMG, MODELS, P, REL, S1, S2, clr_lib, quiet, vocab

PORT, NAME = 18472, 'vein-burst'
CASES = ((128, 8), (256, 8), (512, 8), (1024, 4))


def slices(toks, n, b):
    if n <= 0 or b <= 0:
        raise ValueError(f'slices needs n>0 and b>0, got n={n} b={b}')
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
    if 'timings' not in d:
        raise RuntimeError(f'completion response has no timings: {str(d)[:200]}')
    return time.time() - t0, d['timings']


def gufo_burst(text, toks, reps=3):
    if reps < 1:
        raise ValueError('reps must be >= 1')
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


def packed_prefill_argv(binary, tok_path, n, b, reps):
    if n <= 0 or b <= 0 or reps <= 0:
        raise ValueError(f'packed-prefill needs n>0, b>0 and reps>0, got n={n} b={b} reps={reps}')
    return [binary, 'packed-prefill', S1, S2, tok_path, str(n), str(b), str(reps)]


def vein_burst(host, tok_path, reps=3):
    if reps < 1:
        raise ValueError('reps must be >= 1')
    binary = os.path.join(host, 'blood-host')
    if not os.path.isfile(binary):
        sys.exit(f'blood-host not found at {binary}')
    env = dict(os.environ, LD_LIBRARY_PATH=f'{host}:{clr_lib()}')
    out = {}
    for n, b in CASES:
        quiet()
        r = subprocess.run(packed_prefill_argv(binary, tok_path, n, b, reps),
                           env=env, capture_output=True, text=True, timeout=400)
        o = r.stdout + r.stderr
        if r.returncode: sys.exit(f'vein {b}x{n} rc={r.returncode}\n{o[-600:]}')
        vm = re.search(r'max_rel_diff=(\S+) argmax_agree=(\d+/\d+)', o)
        sm = re.search(r'separate: median ([\d.]+) ms', o)
        pm = re.search(r'packed:\s+median ([\d.]+) ms', o)
        if not (vm and sm and pm):
            sys.exit(f'vein {b}x{n}: could not parse packed-prefill output\n{o[-600:]}')
        out[(n, b)] = dict(sep_ms=float(sm[1]), pack_ms=float(pm[1]), diff=vm[1], agree=vm[2])
    return out


def main():
    ap = argparse.ArgumentParser(description='Compare Gufo and Vein burst prefill.')
    ap.add_argument('hostdir', help='directory with the built blood-host')
    ap.add_argument('tokens', nargs='?', default=f'{P}/readme.i32', help='token file (default: $VEIN_GH_DIR/spec/prompts/readme.i32)')
    args = ap.parse_args()
    host, tok_path = args.hostdir, args.tokens
    with open(tok_path, 'rb') as f:
        raw = f.read()
    if len(raw) % 4 != 0 or len(raw) == 0:
        raise SystemExit(f'{tok_path}: expected a non-empty multiple of 4 bytes, got {len(raw)}')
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


if __name__ == '__main__':
    main()
