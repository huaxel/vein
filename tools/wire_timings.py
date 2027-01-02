#!/usr/bin/env python3
"""Check the llama.cpp timing object of a running OpenAI-compatible server.

A client splits its own wall time with the server's `timings` object, so a
missing field or a count that does not agree with `usage` makes every number a
client derives wrong. This tool sends real requests to a server that is already
running and asserts the contract:

* all seven fields are present (`cache_n`, `prompt_n`, `prompt_ms`,
  `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`),
* every count is a non-negative integer,
* a phase that did work reports a positive time and rate, and a path that
  evaluated nothing reports a rate of 0 rather than dividing by no work,
* when the response also reports `usage`, `prompt_n` equals
  `prompt_tokens - cache_n` and `predicted_n` equals the completion count.

The count cross-check is conditional because llama.cpp 1.2.0 leaves `usage` out
of a streamed chat final chunk (it includes it on text completions). vein sends
both on every final chunk. Run this against either engine and the rules hold.

`--cold` sends one prompt twice with `cache_prompt: false` and then twice
with the default, so a server that ignores the flag is caught: both cold runs
must report `cache_n` 0 and the same `prompt_n`, and the second default run
must reuse a prefix. That behaviour is what makes a cold-versus-warm
measurement mean anything.

Point it at vein or at any other engine on the same machine:

    python3 tools/wire_timings.py --port 18471
    python3 tools/wire_timings.py --port 8080 --concurrent 3 --max-tokens 16
    python3 tools/wire_timings.py --port 8080 --cold

`--concurrent N` fires N requests at once, which is how a batched server is
made to put them in different slots. Exit codes: 0 when every case passes, 1 on
a failed assertion, 2 when the server never becomes healthy or a request fails.

The pure helpers are covered by `tools/test_wire_timings.py`; the assertions
themselves only mean something against a live server, which is why this is a
tool and not a unit test.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time

FIELDS = (
    'cache_n',
    'prompt_n',
    'prompt_ms',
    'prompt_per_second',
    'predicted_n',
    'predicted_ms',
    'predicted_per_second',
)

CHAT = [{'role': 'user', 'content': 'Name one colour, one word.'}]
PROMPT = 'The capital of France is'


class CheckFailed(Exception):
    """A rule about the timing object was broken."""


class Unreachable(Exception):
    """The check could not run: no health answer, or a request failed."""


def post(port, path, obj, timeout=600):
    body = json.dumps(obj)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('POST', path, body=body,
                     headers={'Content-Type': 'application/json',
                              'Content-Length': str(len(body))})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def wait_healthy(port, limit=180.0):
    """Return the seconds it took /health to answer, or raise Unreachable."""
    start = time.time()
    while time.time() - start < limit:
        try:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            try:
                conn.request('GET', '/health')
                resp = conn.getresponse()
                resp.read()
                if resp.status == 200:
                    return time.time() - start
            finally:
                conn.close()
        except OSError:
            pass
        time.sleep(1.0)
    raise Unreachable('no healthy /health on port %d within %.0f s'
                     % (port, limit))


def final_frame(body, stream):
    """The chunk carrying `finish_reason`, from SSE bytes or a plain JSON body."""
    if not stream:
        try:
            return json.loads(body)
        except ValueError as exc:
            raise CheckFailed('response is not JSON: %s' % exc) from exc
    final = None
    for frame in body.decode('utf-8', 'replace').split('\n\n'):
        if not frame.startswith('data: '):
            continue
        payload = frame[len('data: '):]
        if payload.strip() == '[DONE]':
            continue
        try:
            obj = json.loads(payload)
        except ValueError:
            continue
        choice = (obj.get('choices') or [{}])[0]
        if choice.get('finish_reason') is not None:
            final = obj
    if final is None:
        raise CheckFailed('no final frame in the stream')
    return final


def check_timings(obj):
    """Return the timings object, or raise CheckFailed saying what is wrong.

    Kept separate from the socket work so the rules can be tested without a
    server.
    """
    timings = obj.get('timings')
    if not isinstance(timings, dict):
        raise CheckFailed('no timings object: %s' % json.dumps(obj)[:300])
    missing = [key for key in FIELDS if key not in timings]
    if missing:
        raise CheckFailed('timings is missing %s: %s' % (missing, timings))
    for field in ('cache_n', 'prompt_n', 'predicted_n'):
        if not isinstance(timings[field], int) or timings[field] < 0:
            raise CheckFailed('%s is not a token count: %r'
                              % (field, timings[field]))
    # llama.cpp leaves `usage` out of a streamed chat final chunk and puts it in a
    # text-completion chunk, so the cross-check runs only when it is there. The
    # counts are still derivable from the timing object itself.
    usage = obj.get('usage') or {}
    prompt_tokens = usage.get('prompt_tokens')
    completion_tokens = usage.get('completion_tokens')
    if prompt_tokens is not None and completion_tokens is not None:
        # prompt_n is the work the server actually did, so a cached prefix is
        # subtracted rather than counted twice.
        if timings['prompt_n'] != prompt_tokens - timings['cache_n']:
            raise CheckFailed('prompt_n %r does not equal prompt_tokens %r '
                              'minus cache_n %r'
                              % (timings['prompt_n'], prompt_tokens,
                                 timings['cache_n']))
        if timings['predicted_n'] != completion_tokens:
            raise CheckFailed('predicted_n %r does not equal completion_tokens '
                              '%r' % (timings['predicted_n'], completion_tokens))
    if timings['predicted_n'] > 0:
        if timings['predicted_ms'] <= 0 or timings['predicted_per_second'] <= 0:
            raise CheckFailed('decode reported no time for %r tokens: %s'
                              % (timings['predicted_n'], timings))
    if timings['prompt_n'] > 0:
        if timings['prompt_ms'] <= 0 or timings['prompt_per_second'] <= 0:
            raise CheckFailed('prompt reported no time for %r tokens: %s'
                              % (timings['prompt_n'], timings))
    elif timings['prompt_per_second'] != 0:
        raise CheckFailed('a prompt that evaluated nothing reported a rate: %s'
                          % timings)
    return timings


def check_cold_sequence(cold, warm):
    """Check what `cache_prompt: false` did, given two cold and two default runs.

    `cold` and `warm` are lists of `(timings, text)`. Kept separate from the
    sockets so the rules can be tested without a server.
    """
    if len(cold) != 2 or len(warm) != 2:
        raise CheckFailed('need two cold and two default runs')
    for i, (timings, _) in enumerate(cold):
        if timings['cache_n'] != 0:
            raise CheckFailed('cold run %d reused %r cached prompt tokens'
                              % (i + 1, timings['cache_n']))
        if timings['prompt_n'] <= 0:
            raise CheckFailed('cold run %d evaluated %r prompt tokens'
                              % (i + 1, timings['prompt_n']))
    if cold[0][0]['prompt_n'] != cold[1][0]['prompt_n']:
        raise CheckFailed('the two cold runs evaluated different counts: %r vs %r'
                          % (cold[0][0]['prompt_n'], cold[1][0]['prompt_n']))
    if warm[1][0]['cache_n'] <= 0:
        raise CheckFailed('a repeated default request reused no prefix, so the '
                          'server has no prompt cache to ask for a cold run')
    texts = {cold[0][1], cold[1][1], warm[1][1]}
    if len(texts) != 1:
        raise CheckFailed('the same prompt produced different text: %r' % texts)
    return warm[1][0]['cache_n']


def completion(port, cache_prompt, max_tokens):
    """One completion request, returning `(timings, text)`."""
    body = {'prompt': PROMPT, 'max_tokens': max_tokens, 'temperature': 0}
    if cache_prompt is not None:
        body['cache_prompt'] = cache_prompt
    status, raw = post(port, '/v1/completions', body)
    if status != 200:
        raise Unreachable('completion: HTTP %d: %r' % (status, raw[:200]))
    obj = final_frame(raw, False)
    return check_timings(obj), obj['choices'][0].get('text', '')


def run_cold(port, max_tokens):
    cold = [completion(port, False, max_tokens) for _ in range(2)]
    warm = [completion(port, None, max_tokens) for _ in range(2)]
    reused = check_cold_sequence(cold, warm)
    print('ok  cold x2   cache_n 0 0  prompt_n %d %d'
          % (cold[0][0]['prompt_n'], cold[1][0]['prompt_n']))
    print('ok  default x2 cache_n %d %d  prompt_n %d %d'
          % (warm[0][0]['cache_n'], warm[1][0]['cache_n'],
             warm[0][0]['prompt_n'], warm[1][0]['prompt_n']))
    print('cache_prompt: false is honoured, and a warm repeat reuses %d tokens'
          % reused)


def run_case(port, tag, kind, max_tokens):
    """Send one request and return the timings it reported."""
    if kind == 'chat-stream':
        path, body = '/v1/chat/completions', {
            'messages': CHAT, 'max_tokens': max_tokens,
            'temperature': 0, 'stream': True}
        stream = True
    elif kind == 'chat-json':
        path, body = '/v1/chat/completions', {
            'messages': CHAT, 'max_tokens': max_tokens, 'temperature': 0}
        stream = False
    elif kind == 'chat-sampled':
        path, body = '/v1/chat/completions', {
            'messages': CHAT, 'max_tokens': max_tokens, 'temperature': 0.7,
            'top_k': 40, 'stream': True}
        stream = True
    elif kind == 'completion-stream':
        path, body = '/v1/completions', {
            'prompt': PROMPT, 'max_tokens': max_tokens,
            'temperature': 0, 'stream': True}
        stream = True
    else:
        raise CheckFailed('unknown case %r' % kind)

    status, raw = post(port, path, body)
    if status != 200:
        raise Unreachable('%s: HTTP %d: %r' % (tag, status, raw[:200]))
    try:
        return check_timings(final_frame(raw, stream))
    except CheckFailed as exc:
        raise CheckFailed('%s: %s' % (tag, exc)) from exc


def format_row(tag, timings):
    return ('ok  %-34s prompt_n=%-5d prompt_ms=%-9s pps=%-10s '
            'pred_n=%-3d pred_ms=%-8s tps=%s'
            % (tag, timings['prompt_n'], timings['prompt_ms'],
               timings['prompt_per_second'], timings['predicted_n'],
               timings['predicted_ms'], timings['predicted_per_second']))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--max-tokens', type=int, default=8)
    ap.add_argument('--concurrent', type=int, default=0,
                    help='fire N requests at once instead of the case list')
    ap.add_argument('--cold', action='store_true',
                    help='check that cache_prompt: false forces a cold run')
    ap.add_argument('--wait', type=float, default=180.0,
                    help='seconds to wait for /health')
    args = ap.parse_args(argv)

    try:
        took = wait_healthy(args.port, args.wait)
        print('healthy after %.1f s' % took)

        if args.cold:
            run_cold(args.port, args.max_tokens)
            return 0

        if args.concurrent > 0:
            kinds = ['chat-stream', 'chat-json', 'completion-stream']
            jobs = [('slot %d %s' % (i, kinds[i % len(kinds)]),
                     kinds[i % len(kinds)]) for i in range(args.concurrent)]
            results = {}

            def one(tag, kind):
                try:
                    results[tag] = run_case(args.port, tag, kind,
                                            args.max_tokens)
                except (CheckFailed, Unreachable) as exc:
                    results[tag] = exc

            threads = [threading.Thread(target=one, args=job) for job in jobs]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            failures = [v for v in results.values()
                        if isinstance(v, (CheckFailed, Unreachable))]
            for tag, value in results.items():
                if not isinstance(value, (CheckFailed, Unreachable)):
                    print(format_row(tag, value))
            if failures:
                for exc in failures:
                    print('FAIL %s' % exc, file=sys.stderr)
                return 1
            print('%d concurrent requests each reported the seven fields'
                  % len(jobs))
            return 0

        cases = [
            ('chat stream greedy', 'chat-stream'),
            ('chat json greedy', 'chat-json'),
            ('completion stream greedy', 'completion-stream'),
            ('chat stream sampled', 'chat-sampled'),
        ]
        for tag, kind in cases:
            print(format_row(tag, run_case(args.port, tag, kind,
                                           args.max_tokens)))
    except Unreachable as exc:
        print('FAIL %s' % exc, file=sys.stderr)
        return 2
    except CheckFailed as exc:
        print('FAIL %s' % exc, file=sys.stderr)
        return 1
    print('every case reported the seven timing fields')
    return 0


if __name__ == '__main__':
    sys.exit(main())
