#!/usr/bin/env python3
"""Interleaved ABBA HTTP scoreboard for OpenAI-compatible inference servers.

Runs two server commands in A B B A order (per pair), one model resident at a
time, under the shared GPU lock, and records the server-reported llama.cpp-style
`timings` plus wall time, host load, and output hash in runs.jsonl.

The commands are shell strings; `{port}` is substituted with --port. Each
server must expose /health (or /v1/models) and /v1/completions.

Example (vein Qwen vs Splash Qwen, same GGUF and prompt):

  python3 tools/scoreboard_http.py \
    --a-name vein --a-cmd '/tmp/vein_sb qwen serve "$Q" {port} 4096 shaders/mac/qwen.metal' \
    --b-name splash --b-cmd './splash serve --model local/qwen36 --model-dir "$Q" --language-only --offline --no-webui --max-context 4096 --max-cache-disk 0 --port {port}' \
    --prompt tests/prompts/scoreboard_docs.txt --max-tokens 64 \
    --pairs 1 --out /tmp/vein-scoreboard

Use --report DIR to print the table from DIR/runs.jsonl.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

DEFAULT_LOCK = '/tmp/vein-gpu.lock'
DEFAULT_PORT = 18471
TIMING_KEYS = (
    'prompt_n', 'prompt_ms', 'prompt_per_second',
    'predicted_n', 'predicted_ms', 'predicted_per_second',
    'cache_n', 'draft_n', 'draft_n_accepted',
)


def abba_schedule(pairs):
    """A B B A per pair, with pair parity alternating which engine goes first."""
    if pairs < 1:
        raise ValueError('pairs must be >= 1')
    schedule = []
    for pair in range(pairs):
        sides = ('a', 'b', 'b', 'a') if pair % 2 == 0 else ('b', 'a', 'a', 'b')
        for slot, side in enumerate(sides):
            schedule.append({'pair': pair, 'slot': slot, 'side': side})
    return schedule


def port_in_use(port, host='127.0.0.1'):
    """Whether something already listens on the port a run is about to use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def host_load():
    try:
        return list(os.getloadavg())
    except OSError:
        return [None, None, None]


def http_json(url, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready(port, proc, timeout):
    deadline = time.time() + timeout
    url = f'http://127.0.0.1:{port}/v1/models'
    last = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited with rc={proc.returncode}')
        try:
            return http_json(url, timeout=5)
        except (OSError, urllib.error.HTTPError) as e:
            last = e
            time.sleep(0.5)
    raise RuntimeError(f'server not ready after {timeout}s: {last}')


def extract_timings(resp):
    t = resp.get('timings') or {}
    return {k: t[k] for k in TIMING_KEYS if isinstance(t.get(k), (int, float))}


def summarize(values):
    v = [x for x in values if isinstance(x, (int, float))]
    if not v:
        return None
    return {
        'n': len(v), 'median': statistics.median(v), 'min': min(v),
        'max': max(v), 'mean': statistics.fmean(v),
    }


def run_server(side, name, cmd_template, args, prompt, out_dir, run_id):
    port = args.port
    # A listener that was already there answers /v1/models before this run's
    # server is up, and its timings would be recorded under the wrong engine.
    if port_in_use(port):
        raise RuntimeError(
            'port %d already has a listener, so the results would come from a '
            'server this run did not start' % port)
    cmd = cmd_template.replace('{port}', str(port))
    log_path = os.path.join(out_dir, f'{run_id}-{name}.log')
    log = open(log_path, 'w')
    proc = subprocess.Popen(
        cmd, shell=True, executable='/bin/bash', stdout=log,
        stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    record = {'engine': name, 'command': cmd, 'run_id': run_id}
    try:
        models = wait_ready(port, proc, args.start_timeout)
        ids = [m.get('id') for m in models.get('data', []) if m.get('id')]
        model = args.a_model if side == 'a' else args.b_model
        if not model:
            if not ids:
                raise RuntimeError('server /v1/models returned no model id')
            model = ids[0]
        record['model'] = model

        # Warm the engine before timing: shader/ANE/clock state and, for both
        # engines, the pipelines a prompt of this size needs. A 4-token request
        # leaves the long-prompt path cold, which shows up as extra TTFT.
        filler = ('The quick brown fox jumps over the lazy dog. '
                  * (len(prompt) // 45 + 1))[:len(prompt)]
        warm_body = {
            'model': model, 'prompt': filler, 'max_tokens': 2,
            'temperature': 0, 'stream': False,
        }
        http_json(f'http://127.0.0.1:{port}/v1/completions', warm_body,
                  timeout=args.request_timeout)

        body = {
            'model': model, 'prompt': prompt,
            'max_tokens': args.max_tokens, 'temperature': 0,
            'stream': bool(args.stream), 'cache_prompt': False,
        }
        before = host_load()
        t0 = time.time()
        if args.stream:
            timings = {}
            usage = {}
            chunks = []
            first = last = None
            text_parts = []
            req = urllib.request.Request(
                f'http://127.0.0.1:{port}/v1/completions',
                json.dumps(body).encode(), {'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=args.request_timeout) as r:
                for raw in r:
                    line = raw.decode('utf-8', errors='replace').strip()
                    if not line.startswith('data:'):
                        continue
                    payload = line[5:].strip()
                    if payload == '[DONE]':
                        break
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if obj.get('timings'):
                        timings = obj['timings']
                    if obj.get('usage'):
                        usage = obj['usage']
                    choices = obj.get('choices') or []
                    piece = choices[0].get('text', '') if choices else ''
                    if piece:
                        now = time.time()
                        if first is None:
                            first = now
                        last = now
                        chunks.append(now)
                        text_parts.append(piece)
            wall = time.time() - t0
            text = ''.join(text_parts)
            record.update({
                'stream': True,
                'client_ttft_s': (first - t0) if first is not None else None,
                'client_decode_s': (last - first) if first is not None and last is not None else None,
                'client_chunks': len(chunks),
                **extract_timings({'timings': timings}),
            })
            if usage:
                if 'prompt_tokens' in usage:
                    record['prompt_tokens'] = usage['prompt_tokens']
                if 'completion_tokens' in usage:
                    record['completion_tokens'] = usage['completion_tokens']
            tokens = record.get('completion_tokens') or record.get('predicted_n') or len(chunks)
            if first is not None and last is not None and last > first and tokens > 1:
                record['client_decode_tps'] = (tokens - 1) / (last - first)
            if tokens and wall > 0:
                record['client_e2e_tps'] = tokens / wall
        else:
            resp = http_json(f'http://127.0.0.1:{port}/v1/completions', body,
                             timeout=args.request_timeout)
            wall = time.time() - t0
            choices = resp.get('choices') or []
            text = choices[0].get('text', '') if choices else ''
            record.update(extract_timings(resp))
            usage = resp.get('usage') or {}
            if 'prompt_tokens' in usage:
                record['prompt_tokens'] = usage['prompt_tokens']
            if 'completion_tokens' in usage:
                record['completion_tokens'] = usage['completion_tokens']
        after = host_load()
        record.update({
            'wall_s': wall,
            'load1_before': before[0],
            'load1_after': after[0],
            'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'text_chars': len(text),
            'text': text,
        })
        return record
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        log.close()


def report(out_dir):
    path = os.path.join(out_dir, 'runs.jsonl')
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    engines = []
    for r in rows:
        if r.get('engine') and r['engine'] not in engines:
            engines.append(r['engine'])
    fields = ('prompt_per_second', 'predicted_per_second', 'prompt_ms',
              'predicted_ms', 'client_ttft_s', 'client_decode_tps',
              'client_e2e_tps', 'wall_s')
    print(f'runs: {len(rows)}  engines: {", ".join(engines)}')
    for field in fields:
        print(f'\n{field}')
        for e in engines:
            s = summarize([r.get(field) for r in rows if r.get('engine') == e])
            if s:
                print(f'  {e:12s} median={s["median"]:.3f} '
                      f'range=[{s["min"]:.3f}, {s["max"]:.3f}] n={s["n"]}')
    print('\ntext hashes')
    for e in engines:
        hashes = [r.get('text_sha256') for r in rows
                  if r.get('engine') == e and r.get('text_sha256')]
        if hashes:
            print(f'  {e:12s} unique={len(set(hashes))} '
                  f'first={hashes[0][:16]}')


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Run two OpenAI-compatible servers in ABBA order.')
    ap.add_argument('--a-name', default='a')
    ap.add_argument('--b-name', default='b')
    ap.add_argument('--a-cmd', help='shell command for engine A ({port})')
    ap.add_argument('--b-cmd', help='shell command for engine B ({port})')
    ap.add_argument('--a-model', help='model id for A (default: first in /v1/models)')
    ap.add_argument('--b-model', help='model id for B (default: first in /v1/models)')
    ap.add_argument('--prompt',
                    help='path to prompt text, or literal text with @file '
                         '(required unless --report is used)')
    ap.add_argument('--max-tokens', type=int, default=64)
    ap.add_argument('--stream', action='store_true',
                    help='measure client-side TTFT/decode from SSE (recommended; '
                         'vein non-streaming responses omit decode timings)')
    ap.add_argument('--pairs', type=int, default=1,
                    help='ABBA pairs (default 1; each pair = 4 server runs)')
    ap.add_argument('--port', type=int, default=DEFAULT_PORT)
    ap.add_argument('--lock', default=DEFAULT_LOCK,
                    help='GPU lock path (default %s; empty disables)' % DEFAULT_LOCK)
    ap.add_argument('--start-timeout', type=float, default=240)
    ap.add_argument('--request-timeout', type=float, default=300)
    ap.add_argument('--settle', type=float, default=2.0,
                    help='seconds to wait after stopping a server')
    ap.add_argument('--out', help='output directory for runs.jsonl and logs')
    ap.add_argument('--report', help='print the report for an existing output dir')
    args = ap.parse_args(argv)

    if args.report:
        report(args.report)
        return 0
    if not args.a_cmd or not args.b_cmd:
        ap.error('--a-cmd and --b-cmd are required unless --report is used')
    if not args.out:
        ap.error('--out is required')
    if not args.prompt:
        ap.error('--prompt is required unless --report is used')
    os.makedirs(args.out, exist_ok=True)
    prompt_path = args.prompt
    if prompt_path.startswith('@'):
        prompt_path = prompt_path[1:]
    if os.path.isfile(prompt_path):
        with open(prompt_path) as f:
            prompt = f.read()
    else:
        prompt = args.prompt
    if not prompt:
        ap.error('empty prompt')

    lock_file = None
    if args.lock:
        lock_file = open(args.lock, 'w')
        fcntl.flock(lock_file, fcntl.LOCK_EX)

    rows_path = os.path.join(args.out, 'runs.jsonl')
    try:
        with open(rows_path, 'a') as log:
            for step in abba_schedule(args.pairs):
                side = step['side']
                name = args.a_name if side == 'a' else args.b_name
                cmd = args.a_cmd if side == 'a' else args.b_cmd
                run_id = f'p{step["pair"]}-s{step["slot"]}'
                print(f'[{run_id}] {name}: starting', flush=True)
                try:
                    rec = run_server(side, name, cmd, args, prompt, args.out,
                                     run_id)
                except RuntimeError as e:
                    print(f'[{run_id}] {name}: {e}', file=sys.stderr,
                          flush=True)
                    return 2
                rec.update(pair=step['pair'], slot=step['slot'], time=time.time())
                log.write(json.dumps(rec) + '\n')
                log.flush()
                pps = rec.get('prompt_per_second')
                dps = rec.get('predicted_per_second')
                print(f'[{run_id}] {name}: prompt={pps} tok/s '
                      f'decode={dps} tok/s wall={rec["wall_s"]:.3f}s',
                      flush=True)
                time.sleep(args.settle)
    finally:
        if lock_file is not None:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            lock_file.close()
    report(args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
