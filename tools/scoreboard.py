#!/usr/bin/env python3
"""Vein against Gufo on the same prompts: alternating rounds, exclusive GPU.

  scoreboard.py OUTDIR HOSTDIR [rounds] [engines]   runs, appending to OUTDIR/runs.jsonl
                                            (engines: comma list, e.g. 'gufo dflash2,vein dflash')
  scoreboard.py --report OUTDIR              prints the table

One user: 256 greedy tokens after each prompt. Several users: B prompts of
1024 - 16 s tokens (prefixes of one file) sent together, 128 tokens each,
prompt cache off. A Gufo aggregate counts only the window in which every
request is generating. Runs that shared the GPU are kept but marked foreign.
"""
import json, os, re, struct, subprocess, sys, threading, time, urllib.request, statistics as st

T = os.environ['TMPDIR'] + '/gh'
P = T + '/spec/prompts'
CLR = '/nix/store/5hxg4scxq7143gxyir24g8r2hp53c3dx-clr-7.2.4/lib'
MODELS = '/mnt/ai_models/models'
REL = 'gufo-qwen4-q4kxl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf'
S1, S2 = (f'{MODELS}/{REL % i}' for i in (1, 2))
IMG = 'ghcr.io/gufo-org/toolboxes/gufo-runtime@sha256:1a01863b63d4342e5c0f2ca0fc2be33e152421cee1f3f1ffc2b1a37603d25946'
D2GGUF = MODELS + '/gufo-qwen4-dflash2/Qwen4-35B-A3B-DFlash2-%s.gguf' % os.environ.get('DFLASH', 'Q4_K_M')
DRAFT = '/models/gufo-qwen4-dflash2/Qwen4-35B-A3B-DFlash2-%s.gguf' % os.environ.get('DFLASH', 'Q4_K_M')
MODES = {'off': ['--speculative', 'off'], 'mtp': ['--speculative', 'mtp'],
         'dflash2': ['--speculative', 'dflash2', '--dflash-model', DRAFT]}
SOLO = ('code', 'readme', 'docs', 'edit', 's300')
PORT, NAME, BATCH_N, BATCH_K, SOLO_K = 18471, 'vein-scoreboard', 1024, 128, 256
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


class Watch:
    """Samples other GPU clients while a run is going."""
    def __enter__(self):
        self.seen, self.stop = set(), threading.Event()
        def loop():
            while not self.stop.wait(1.5):
                self.seen |= {re.sub(r'^\d+ busy \d+% gtt \d+ MiB ', '', l)[:90] for l in foreign()}
        self.t = threading.Thread(target=loop); self.t.start(); return self
    def __exit__(self, *_):
        self.stop.set(); self.t.join()


def resets(since):
    o = subprocess.run(['journalctl', '-k', '--since', '@%d' % since], capture_output=True, text=True).stdout
    return len(re.findall(r'amdgpu.*(?:reset|timeout)', o))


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


def ids(name):
    b = open(f'{P}/{name}.i32', 'rb').read(); return struct.unpack(f'<{len(b) // 4}i', b)


def ask(model, prompt, n, stream=False):
    body = dict(model=model, prompt=prompt, temperature=0, presence_penalty=0, ignore_eos=True, cache_prompt=False,
                max_tokens=n, stream=stream)
    try:
        r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/completions', json.dumps(body).encode(),
                                                          {'Content-Type': 'application/json'}), timeout=300)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code} on /v1/completions: {e.read().decode(errors="replace")}') from e
    if not stream:
        d = json.load(r); return d['choices'][0]['text'], d['timings']
    out, tim = [], None
    for line in r:
        if not line.startswith(b'data: {'): continue
        d = json.loads(line[6:]); tim = d.get('timings') or tim
        if d.get('choices') and d['choices'][0].get('text'):
            out.append((time.time(), len(d['choices'][0]['text'])))
    return out, tim


def together(model, prompts, n):
    res, err, t0 = [None] * len(prompts), [], time.time()
    def one(i):
        try: res[i] = ask(model, prompts[i], n, True)
        except Exception as e: err.append(e)
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in ts]; [t.join() for t in ts]
    if err: raise err[0]
    lo, hi = max(r[0][0][0] for r in res), min(r[0][-1][0] for r in res)
    tok = sum(n * sum(c for t, c in r[0] if lo < t <= hi) / sum(c for _, c in r[0]) for r in res)
    return dict(tps=tok / (hi - lo) if hi > lo else None, window_s=hi - lo, last_first_token_s=lo - t0,
                first_token_s=sorted(r[0][0][0] - t0 for r in res), wall_s=max(r[0][-1][0] for r in res) - t0,
                prompt_n=[r[1] and r[1].get('prompt_n') for r in res])


def gufo(mode, text, emit):
    subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
    subprocess.run(['docker', 'run', '-d', '--rm', '--name', NAME, '--device=/dev/kfd', '--device=/dev/dri', '-v', f'{MODELS}:/models:ro',
                    '-p', f'127.0.0.1:{PORT}:{PORT}', IMG, 'gufo', 'serve', 'llm', '-m', '/models/' + REL % 1, '-c', '4096', '-j', '8',
                    '-i', '0.0.0.0', '-p', str(PORT), '--no-download', '--cache-ram-bytes', 'off', *MODES[mode]], check=True, capture_output=True)
    try:
        for _ in range(180):
            try: urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2); break
            except OSError: time.sleep(1)
        else: raise SystemExit('gufo did not start: ' + subprocess.run(['docker', 'logs', NAME], capture_output=True, text=True).stderr[-800:])
        model = json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models', timeout=10))['data'][0]['id']
        ask(model, open(f'{P}/s300.txt').read(), 32)  # warm
        together(model, [open(f'{P}/s300.txt').read()] * 8, 16)
        for f in SOLO:
            with Watch() as w: txt, t = ask(model, open(f'{P}/{f}.txt').read(), SOLO_K)
            emit(case=f, tps=t['predicted_per_second'], prompt_ms=t['prompt_ms'], prompt_n=t['prompt_n'],
                 draft_rounds=t.get('draft_rounds'), draft_n=t.get('draft_n'), draft_accepted=t.get('draft_n_accepted'),
                 lookup_n=t.get('lookup_n'), lookup_accepted=t.get('lookup_n_accepted'), foreign=sorted(w.seen), text=txt)
        src = ids('code')
        for b in (4, 8):
            with Watch() as w: r = together(model, [text(src[:BATCH_N - 16 * s]) for s in range(b)], BATCH_K)
            emit(case=f'users{b}', foreign=sorted(w.seen), **r)
    finally:
        subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)


def vein(host, mode, emit):
    env = dict(os.environ, LD_LIBRARY_PATH=f'{host}:{CLR}')
    def run(case, *a):
        quiet(); t0 = int(time.time())
        with Watch() as w: r = subprocess.run([host + '/blood-host', *map(str, a)], env=env, capture_output=True, text=True, timeout=400)
        o = r.stdout + r.stderr
        if r.returncode or resets(t0): sys.exit(f'vein {case} rc={r.returncode} resets={resets(t0)}\n{o[-600:]}')
        emit(case=case, foreign=sorted(w.seen), raw=o, agree=re.findall(r'agrees (?:on )?(\d+/\d+)', o),
             tps=float((re.search(r'= ([\d.]+) aggregate', o) or re.search(r'aggregate = ([\d.]+)', o) or re.search(r'= ([\d.]+) tokens/s', o))[1]))
    for f in SOLO:
        n = len(ids(f))
        if mode == 'spec': run(f, 'spec-gen', S1, S2, f'{P}/{f}.i32', n, SOLO_K, 5, 75, 1)
        elif mode == 'dflash': run(f, 'dflash-gen', S1, S2, D2GGUF, f'{P}/{f}.i32', n, SOLO_K, 7, 1)
        else: run(f, 'decode-gen', S1, S2, f'{P}/{f}.i32', n, SOLO_K, 1)
    if mode == 'off':
        for b in (4, 8): run(f'users{b}', 'batch-gen', S1, S2, f'{P}/code.i32', BATCH_N, b, BATCH_K, 1)
    elif mode == 'spec':
        for b in (4, 8): run(f'users{b}', 'batch-spec-gen', S1, S2, f'{P}/code.i32', BATCH_N, b, BATCH_K, 2)
    elif mode == 'dflash':
        for b in (4, 8): run(f'users{b}', 'batch-dflash-gen', S1, S2, D2GGUF, f'{P}/code.i32', BATCH_N, b, BATCH_K, 7, 98304, 0)


def report(out):
    rows = [json.loads(l) for l in open(out + '/runs.jsonl')]; cols = [c for c in ('gufo off', 'vein off', 'gufo mtp', 'vein spec', 'gufo dflash2', 'vein dflash') if any(r['engine'] == c for r in rows)]
    print('median tok/s [range] over clean runs'); print('%-8s' % 'case', *['%-22s' % c for c in cols])
    for case in (*SOLO, 'users4', 'users8'):
        print('%-8s' % case, end=' ')
        for c in cols:
            v = [r['tps'] for r in rows if r['engine'] == c and r['case'] == case and not r['foreign'] and r['tps']]
            print('%-22s' % ('%.1f [%.1f-%.1f] n%d' % (st.median(v), min(v), max(v), len(v)) if v else '-'), end=' ')
        print()
    print('shared-GPU runs:', sum(bool(r['foreign']) for r in rows), 'of', len(rows))


def main():
    if sys.argv[1] == '--report': return report(sys.argv[2])
    out, host = sys.argv[1], sys.argv[2]; rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    log = open(out + '/runs.jsonl', 'a'); text = vocab()
    order = [('gufo', 'off'), ('vein', 'off'), ('gufo', 'mtp'), ('vein', 'spec'), ('gufo', 'dflash2'), ('vein', 'dflash')]
    if len(sys.argv) > 4: order = [e for e in order if f'{e[0]} {e[1]}' in sys.argv[4].split(',')]
    for r in range(rounds):
        for eng, mode in order if r % 2 == 0 else order[::-1]:
            def emit(**k):
                log.write(json.dumps(dict(round=r, engine=f'{eng} {mode}', time=time.time(), **k)) + '\n'); log.flush()
            quiet(); t0 = int(time.time())
            gufo(mode, text, emit) if eng == 'gufo' else vein(host, mode, emit)
            if resets(t0): sys.exit('GPU reset in the kernel log; stopping')
    print('DONE', flush=True)


main()
