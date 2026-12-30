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
import argparse, json, os, re, subprocess, sys, threading, time, urllib.error, urllib.request, statistics as st
from common import IMG, MODELS, P, REL, S1, S2, clr_lib, foreign, ids, quiet, vocab

D2GGUF = os.path.join(MODELS, 'gufo-qwen4-dflash2', 'Qwen4-35B-A3B-DFlash2-%s.gguf' % os.environ.get('DFLASH', 'Q4_K_M'))
DRAFT = '/models/gufo-qwen4-dflash2/Qwen4-35B-A3B-DFlash2-%s.gguf' % os.environ.get('DFLASH', 'Q4_K_M')
MODES = {'off': ['--speculative', 'off'], 'mtp': ['--speculative', 'mtp'],
         'dflash2': ['--speculative', 'dflash2', '--dflash-model', DRAFT]}
SOLO = ('code', 'readme', 'docs', 'edit', 's300')
PORT, NAME, BATCH_N, BATCH_K, SOLO_K = 18471, 'vein-scoreboard', 1024, 128, 256


class Watch:
    """Samples other GPU clients while a run is going."""
    def __enter__(self):
        self.seen, self.stop, self.error = set(), threading.Event(), None
        def loop():
            try:
                while not self.stop.wait(1.5):
                    self.seen |= {re.sub(r'^\d+ busy \d+% gtt \d+ MiB ', '', l)[:90] for l in foreign()}
            except BaseException as e:
                self.error = e
        self.t = threading.Thread(target=loop); self.t.start(); return self
    def __exit__(self, *_):
        self.stop.set(); self.t.join()
        if self.error is not None:
            raise RuntimeError(f'GPU guard failed during run: {self.error}')


def resets(since):
    try:
        r = subprocess.run(['journalctl', '-k', '--since', '@%d' % since], capture_output=True, text=True)
    except OSError as e:
        raise RuntimeError(f'cannot read kernel journal: {e}') from e
    return len(re.findall(r'amdgpu.*(?:reset|timeout)', r.stdout))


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
    if any(not r[0] for r in res):
        raise RuntimeError('empty streaming response while timing concurrent requests')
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
        with open(f'{P}/s300.txt') as f:
            s300 = f.read()
        ask(model, s300, 32)  # warm
        together(model, [s300] * 8, 16)
        for f in SOLO:
            with open(f'{P}/{f}.txt') as fh:
                prompt = fh.read()
            with Watch() as w: txt, t = ask(model, prompt, SOLO_K)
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
    env = dict(os.environ, LD_LIBRARY_PATH=f'{host}:{clr_lib()}')
    def run(case, *a):
        quiet(); t0 = int(time.time())
        with Watch() as w: r = subprocess.run([host + '/blood-host', *map(str, a)], env=env, capture_output=True, text=True, timeout=400)
        o = r.stdout + r.stderr
        if r.returncode or resets(t0): sys.exit(f'vein {case} rc={r.returncode} resets={resets(t0)}\n{o[-600:]}')
        m = re.search(r'= ([\d.]+) aggregate', o) or re.search(r'aggregate = ([\d.]+)', o) or re.search(r'= ([\d.]+) tokens/s', o)
        if not m:
            sys.exit(f'vein {case}: could not parse throughput\n{o[-600:]}')
        emit(case=case, foreign=sorted(w.seen), raw=o, agree=re.findall(r'agrees (?:on )?(\d+/\d+)', o),
             tps=float(m[1]))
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


def load_rows(path):
    if not os.path.isfile(path):
        raise SystemExit(f'no runs file at {path}')
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f'{path}:{lineno}: invalid JSON: {e}') from e
            if not isinstance(row, dict):
                raise SystemExit(f'{path}:{lineno}: expected a JSON object')
            rows.append(row)
    return rows


def fmt_tps(values):
    v = [x for x in values if x]
    if not v:
        return '-'
    return '%.1f [%.1f-%.1f] n%d' % (st.median(v), min(v), max(v), len(v))


def report(out):
    path = out + '/runs.jsonl'
    rows = load_rows(path)
    cols = [c for c in ('gufo off', 'vein off', 'gufo mtp', 'vein spec', 'gufo dflash2', 'vein dflash') if any(r.get('engine') == c for r in rows)]
    print('median tok/s [range] over clean runs'); print('%-8s' % 'case', *['%-22s' % c for c in cols])
    for case in (*SOLO, 'users4', 'users8'):
        print('%-8s' % case, end=' ')
        for c in cols:
            v = [r.get('tps') for r in rows if r.get('engine') == c and r.get('case') == case and not r.get('foreign') and r.get('tps')]
            print('%-22s' % fmt_tps(v), end=' ')
        print()
    print('shared-GPU runs:', sum(bool(r.get('foreign')) for r in rows), 'of', len(rows))


def main():
    ap = argparse.ArgumentParser(description='Alternate Vein and Gufo runs on the same prompts.')
    ap.add_argument('outdir', help='directory holding runs.jsonl')
    ap.add_argument('hostdir', nargs='?', help='directory with the built blood-host')
    ap.add_argument('rounds', nargs='?', type=int, default=3, help='alternating rounds (default: 3)')
    ap.add_argument('engines', nargs='?', help="comma list of engines, e.g. 'gufo dflash2,vein dflash'")
    ap.add_argument('--report', action='store_true', help='print the table for OUTDIR and exit')
    args = ap.parse_args()
    if args.report:
        if args.hostdir is not None:
            ap.error('--report takes only OUTDIR')
        return report(args.outdir)
    if args.hostdir is None:
        ap.error('HOSTDIR is required unless --report is used')
    if args.rounds < 1:
        ap.error('rounds must be >= 1')
    if not os.path.isdir(args.hostdir):
        ap.error(f'HOSTDIR is not a directory: {args.hostdir}')
    if not os.path.isdir(args.outdir):
        ap.error(f'OUTDIR is not a directory: {args.outdir}')
    text = vocab()
    order = [('gufo', 'off'), ('vein', 'off'), ('gufo', 'mtp'), ('vein', 'spec'), ('gufo', 'dflash2'), ('vein', 'dflash')]
    if args.engines is not None:
        wanted = [w.strip() for w in args.engines.split(',') if w.strip()]
        known = {f'{e[0]} {e[1]}' for e in order}
        unknown = [w for w in wanted if w not in known]
        if unknown:
            ap.error(f'unknown engine(s): {", ".join(unknown)}')
        order = [e for e in order if f'{e[0]} {e[1]}' in wanted]
        if not order:
            ap.error('no engines selected')
    with open(args.outdir + '/runs.jsonl', 'a') as log:
        for r in range(args.rounds):
            for eng, mode in order if r % 2 == 0 else order[::-1]:
                def emit(**k):
                    log.write(json.dumps(dict(round=r, engine=f'{eng} {mode}', time=time.time(), **k)) + '\n'); log.flush()
                quiet(); t0 = int(time.time())
                gufo(mode, text, emit) if eng == 'gufo' else vein(args.hostdir, mode, emit)
                if resets(t0): sys.exit('GPU reset in the kernel log; stopping')
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
