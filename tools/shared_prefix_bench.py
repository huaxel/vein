#!/usr/bin/env python3
"""Measure shared-prefix reuse and concurrent decode on the Linux server.

Start a running multi-slot Linux server (with `pin_prefix` support), then run
one mode against a fresh server per run:

  shared_prefix_bench.py --port 8000 --mode cold --agents 3 --max-tokens 64
  shared_prefix_bench.py --port 8000 --mode seq --agents 3 --max-tokens 64
  shared_prefix_bench.py --port 8000 --mode conc --agents 3 --max-tokens 64

`cold` measures full-prefix prefill with `cache_prompt: false` and no warmup,
using the same prompts as the warm modes. `seq` and `conc` warm a system-only
chat prefix with `pin_prefix: true`, then verify every measured request reports
`cache_n` equal to the warmed prefix and a strictly shorter `prompt_n`. The
script rejects runs that violate the expected cache behavior and prints one
JSON summary line.
"""
import argparse
import http.client
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

TOPICS = (
    'why the sky is blue',
    'why leaves are green',
    'why water boils',
    'why ice floats',
    'why the moon has phases',
    'why rain falls',
    'why wind blows',
    'why snow is white',
)
MODES = ('seq', 'conc', 'cold')


def make_system_prompt(marker, reps):
    if reps <= 0:
        raise ValueError(f'prefix reps must be > 0, got {reps}')
    return marker + ' ' + ('Follow this shared system instruction carefully. ' * reps)


def build_request(system, user, max_tokens, temperature=0.0, cache_prompt=True):
    if max_tokens <= 0:
        raise ValueError(f'max_tokens must be > 0, got {max_tokens}')
    return {
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user},
        ],
        'enable_thinking': False,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'cache_prompt': cache_prompt,
    }


def check_reuse(mode, prefix_n, results):
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}')
    bad = []
    for i, r in enumerate(results):
        t = r['timings']
        cache_n = t.get('cache_n')
        prompt_n = t.get('prompt_n')
        prompt_tokens = r['usage']['prompt_tokens']
        if mode == 'cold':
            wrong = cache_n != 0 or prompt_n is None or prompt_n != prompt_tokens
        else:
            wrong = (cache_n != prefix_n or prompt_n is None
                     or prompt_n >= prompt_tokens)
        if wrong:
            bad.append({
                'index': i, 'cache_n': cache_n, 'prefix_n': prefix_n,
                'prompt_n': prompt_n, 'prompt_tokens': prompt_tokens,
            })
    if bad:
        if mode == 'cold':
            raise RuntimeError(f'cold baseline reused cache or skipped prefill: {bad}')
        raise RuntimeError(f'shared-prefix reuse check failed: {bad}')


def summarize(mode, prefix_n, agents, max_tokens, wall_s, results):
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}')
    if wall_s <= 0:
        raise ValueError(f'wall_s must be > 0, got {wall_s}')
    if mode == 'cold' and prefix_n != 0:
        raise ValueError(f'cold mode requires prefix_n=0, got {prefix_n}')
    if mode != 'cold' and prefix_n <= 0:
        raise ValueError(f'warm mode requires prefix_n > 0, got {prefix_n}')
    completion_tokens = sum(r['completion_tokens'] for r in results)
    return {
        'mode': mode,
        'prefix_n': prefix_n,
        'agents': agents,
        'max_tokens': max_tokens,
        'wall_s': round(wall_s, 3),
        'completion_tokens': completion_tokens,
        'agg_tok_s': round(completion_tokens / wall_s, 2),
        'cache_n': [r['timings'].get('cache_n') for r in results],
        'prompt_n': [r['timings'].get('prompt_n') for r in results],
        'prompt_tokens': [r['usage']['prompt_tokens'] for r in results],
        'per_req_wall_s': [round(r['wall_s'], 3) for r in results],
        'predicted_per_second': [
            round(r['timings'].get('predicted_per_second', 0.0), 2) for r in results
        ],
        'prompt_ms': [round(r['timings'].get('prompt_ms', 0.0), 2) for r in results],
    }


def request(port, method, path, obj=None, timeout=300.0):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        body = None
        headers = {'Host': f'127.0.0.1:{port}'}
        if obj is not None:
            body = json.dumps(obj)
            headers.update({
                'Content-Type': 'application/json',
                'Content-Length': str(len(body)),
            })
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(
                f'{method} {path} returned HTTP {response.status}: '
                f'{data[:500].decode(errors="replace")}')
        return json.loads(data)
    finally:
        conn.close()


def pinned_slot_ids(port, timeout=300.0):
    slots = request(port, 'GET', '/slots', timeout=timeout)
    return {s.get('id') for s in slots
            if s.get('pinned') or s.get('state') == 'pinned'}


def find_pinned_to_release(slots, before_ids, prefix_n):
    for s in slots:
        if s.get('id') in before_ids:
            continue
        if (s.get('pinned') or s.get('state') == 'pinned') and \
                s.get('n_prompt_tokens') == prefix_n:
            return s.get('id')
    return None


def release_pinned(port, before_ids, prefix_n, timeout=300.0):
    if prefix_n <= 0:
        return
    slots = request(port, 'GET', '/slots', timeout=timeout)
    slot_id = find_pinned_to_release(slots, before_ids, prefix_n)
    if slot_id is not None:
        request(port, 'POST', '/slots/unpin', {'id': slot_id}, timeout=timeout)


def run(port, mode, agents, max_tokens, prefix_reps, temperature=0.0,
        timeout=300.0, marker=None):
    if agents <= 0:
        raise ValueError(f'agents must be > 0, got {agents}')
    if agents > len(TOPICS):
        raise ValueError(f'agents must be <= {len(TOPICS)}, got {agents}')
    marker = marker or ('shared-prefix-bench-' + str(time.time_ns()))
    system = make_system_prompt(marker, prefix_reps)
    prefix_n = 0
    before_ids = set()
    if mode != 'cold':
        before_ids = pinned_slot_ids(port, timeout)
        warm = request(port, 'POST', '/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system}],
            'add_generation_prompt': False,
            'enable_thinking': False,
            'max_tokens': 1,
            'temperature': 0,
            'pin_prefix': True,
        }, timeout=timeout)
        prefix_n = warm['usage']['prompt_tokens']

    def ask(topic, cache_prompt):
        t0 = time.perf_counter()
        body = request(port, 'POST', '/v1/chat/completions',
                       build_request(system, f'Explain {topic} in one short sentence.',
                                     max_tokens, temperature, cache_prompt),
                       timeout=timeout)
        elapsed = time.perf_counter() - t0
        return {
            'wall_s': elapsed,
            'completion_tokens': body['usage']['completion_tokens'],
            'timings': body.get('timings', {}),
            'usage': body['usage'],
        }

    try:
        # Compile/warm decode kernels before timing measured requests. In cold
        # mode disable prompt-cache reads and writes so the measured prompts are
        # identical to warm modes but must prefill in full.
        use_cache = mode != 'cold'
        ask('the warm-up path', use_cache)
        topics = TOPICS[:agents]
        t0 = time.perf_counter()
        if mode == 'conc':
            with ThreadPoolExecutor(max_workers=agents) as pool:
                results = list(pool.map(lambda topic: ask(topic, use_cache), topics))
        else:
            results = [ask(topic, use_cache) for topic in topics]
        wall_s = time.perf_counter() - t0
        check_reuse(mode, prefix_n, results)
        return summarize(mode, prefix_n, agents, max_tokens, wall_s, results)
    finally:
        if mode != 'cold':
            try:
                release_pinned(port, before_ids, prefix_n, timeout)
            except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Measure shared-prefix sequential vs concurrent decode.')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--mode', choices=MODES, default='seq')
    parser.add_argument('--agents', type=int, default=3)
    parser.add_argument('--max-tokens', type=int, default=64)
    parser.add_argument('--prefix-reps', type=int, default=80)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--timeout', type=float, default=300.0)
    parser.add_argument('--marker', default=None)
    args = parser.parse_args(argv)
    try:
        out = run(args.port, args.mode, args.agents, args.max_tokens,
                  args.prefix_reps, args.temperature, args.timeout, args.marker)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
        raise SystemExit(f'shared_prefix_bench: {exc}')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
