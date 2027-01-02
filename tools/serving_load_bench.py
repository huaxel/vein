#!/usr/bin/env python3
"""Closed-loop (continuous-arrival) serving benchmark for the multi-slot server.

Keeps C requests in flight and issues a new one whenever one finishes, drawing
from a seeded mix of short and long prompts and output lengths. Prints a
readable summary and JSON with steady-state throughput (full-occupancy window
only, initial burst of C concurrent prefills excluded), aggregate throughput,
the drain tail, TTFT percentiles and inter-token latency percentiles, and it
splits decode gaps that overlap another request's prefill from every other
gap. Any request that does not finish cleanly makes the figures
non-comparable: the tool says so on stderr and exits 1.

  serving_load_bench.py --port 8000 --concurrency 2 --duration 60 --json out.json

Token counts come from the final streaming frame's usage.completion_tokens when
the stream reports it, because deltas and tokens do not map one to one. A
speculative pass sends one delta per accepted token at once, so step_ms (gaps
between decode passes) is the stall metric, not itl_ms. Without usage the tool counts non-empty deltas and says so
per request in tokens_source and in aggregate in requests_chunk_fallback.

Only the client side is timed. Nothing here changes the server scheduler, and
the tool never asserts what the server was doing between two deltas; see the
limits field of the summary and docs/serving-bench.md.

Requires a server already listening on host:port; the tool starts no process.
"""
import argparse
import bisect
import http.client
import json
import math
import random
import sys
import threading
import time

ENDPOINT = '/v1/completions'
DEFAULT_STEP_MERGE_MS = 5.0
# A dead or refusing server answers in well under a millisecond, so a closed loop
# would issue thousands of doomed requests and bury the totals. Stop after this
# many consecutive failures; 0 disables the guard.
DEFAULT_MAX_CONSECUTIVE_FAILURES = 10
WORDS = (
    'harbor', 'ledger', 'lantern', 'meadow', 'quartz', 'ripple', 'tundra',
    'velvet', 'willow', 'cobalt', 'dapple', 'ember', 'fathom', 'glacier',
    'hollow', 'island', 'jasper', 'kettle', 'lagoon', 'marble', 'nectar',
    'opal', 'pebble', 'quiver', 'raven', 'saffron', 'thistle', 'umber',
    'vortex', 'walnut', 'yarrow', 'zephyr', 'anchor', 'bramble', 'cinder',
    'drifter', 'eaves', 'furnace', 'gable', 'harrow',
)
DEFAULT_PLAN = {
    'short_words': (48, 96),
    'long_words': (700, 1400),
    'short_out': (48, 96),
    'long_out': (192, 384),
    'long_share': 0.25,
}
STATUSES = ('ok', 'incomplete', 'stream_error', 'http_error', 'timeout', 'disconnect',
            'client_error')
LIMITS = (
    'A gap is attributed to another request prefill only when the client-side '
    'window [send, first delta] of another request overlaps it; that window '
    'also contains admission queueing, prompt tokenization and network time, '
    'so overlap is an upper bound on real prefill overlap, not a measurement.',
    'The client cannot tell an overlapping prefill from a scheduler stall, a '
    'composition or kernel recompile, a page-cache miss or a slow client read; '
    'only a server-side trace can separate those.',
    'The steady window opens only once every one of the first C requests has '
    'produced a first delta (or settled without one), so the initial burst of '
    'C concurrent prefills is excluded; on a short run the window can cover '
    'only a few requests, and windows.steady_s says how many seconds it had.',
    'Steady-window tokens are prorated per request as usage tokens divided by '
    'that request streamed deltas, because deltas are not tokens; the window '
    'and its inputs are reported so the number can be recomputed.',
    'itl_ms is raw delta spacing: a speculative pass sends its accepted tokens '
    'together, so most of its gaps are near zero. step_ms merges deltas that '
    'arrive within step_merge_ms and is the figure to read for stalls. Requests '
    'whose usage tokens differ from their delta count are counted in '
    'token_count_mismatch_requests.',
    'A run stops issuing new requests after max_consecutive_failures in a row ',
    'and reports stopped_early, because a refused connection returns at once ',
    'and would otherwise fill the run with thousands of failed requests.',
    'Prefill interference is only measured if the server really prefills: '
    'prefill_cache_hits and prefill_short_requests count requests whose '
    'timings claimed a reused prefix or skipped prompt tokens.',
)


# --- plan -------------------------------------------------------------------

def plan_config(overrides=None):
    """Return a plan config with the overrides applied over the defaults."""
    cfg = dict(DEFAULT_PLAN)
    for key, value in (overrides or {}).items():
        if key in cfg and value is not None:
            cfg[key] = value
    if not 0.0 <= cfg['long_share'] <= 1.0:
        raise ValueError('long_share must be in [0, 1], got '
                         f"{cfg['long_share']}")
    for key in ('short_words', 'long_words', 'short_out', 'long_out'):
        lo, hi = cfg[key]
        if lo <= 0 or hi < lo:
            raise ValueError(f'{key} must have lo > 0 and hi >= lo, got {cfg[key]}')
    return cfg


def plan_item(seed, index, cfg):
    """Build item index of the plan; identical for an identical (seed, index)."""
    rng = random.Random(seed * 1000003 + index)
    is_long = rng.random() < cfg['long_share']
    words_lo, words_hi = cfg['long_words'] if is_long else cfg['short_words']
    out_lo, out_hi = cfg['long_out'] if is_long else cfg['short_out']
    n_words = rng.randint(words_lo, words_hi)
    return {
        'index': index,
        'kind': 'long' if is_long else 'short',
        'words': n_words,
        'max_tokens': rng.randint(out_lo, out_hi),
        'prompt': ' '.join(rng.choice(WORDS) for _ in range(n_words)),
    }


# --- transport --------------------------------------------------------------

def iter_sse(response, chunk_size=65536):
    """Yield (arrival time, raw SSE block); blocks of one read share a time."""
    buf = b''
    while True:
        chunk = response.read1(chunk_size)
        at_read = time.perf_counter()
        if not chunk:
            break
        buf += chunk.replace(b'\r\n', b'\n')
        while True:
            at = buf.find(b'\n\n')
            if at < 0:
                break
            block, buf = buf[:at], buf[at + 2:]
            yield at_read, block
    if buf.strip():
        yield at_read, buf


def block_payload(block):
    """Return the data payload of one SSE block, or '' when it has none."""
    parts = []
    for line in block.split(b'\n'):
        if line.startswith(b'data:'):
            parts.append(line[5:].strip())
    return b'\n'.join(parts).decode('utf-8', 'replace')


def frame_text(obj):
    """Return the visible text of one streamed frame ('' when it carries none)."""
    choices = obj.get('choices')
    if not isinstance(choices, list) or not choices:
        return ''
    choice = choices[0]
    if not isinstance(choice, dict):
        return ''
    text = choice.get('text')
    if isinstance(text, str) and text:
        return text
    delta = choice.get('delta')
    if isinstance(delta, dict):
        out = ''
        for key in ('reasoning_content', 'content'):
            value = delta.get(key)
            if isinstance(value, str):
                out += value
        return out
    return ''


CHAT_ENDPOINT = '/v1/chat/completions'


def request_body(item, salt, temperature, cache_prompt, chat, system):
    """Body and path for one request.

    `chat` sends the prompt as the user message of a chat completion, with an
    optional system message. That shape is what arms the server's capture
    boundary, so it is the only way to exercise the prefix-snapshot path from a
    load test; the plain completion shape leaves `sys_capture_n` at zero.
    """
    if chat:
        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': salt + ' ' + item['prompt']})
        body = {
            'messages': messages,
            'max_tokens': item['max_tokens'],
            'temperature': temperature,
            'stream': True,
            'cache_prompt': cache_prompt,
        }
        return CHAT_ENDPOINT, json.dumps(body)
    body = {
        'prompt': salt + ' ' + item['prompt'],
        'max_tokens': item['max_tokens'],
        'temperature': temperature,
        'stream': True,
        'cache_prompt': cache_prompt,
        'ignore_eos': True,
    }
    return ENDPOINT, json.dumps(body)


def stream_request(host, port, item, salt, timeout, cache_prompt, temperature,
                   chat=False, system=''):
    """Run one streamed request and return its timing record."""
    rec = {
        'index': item['index'], 'kind': item['kind'], 'words': item['words'],
        'max_tokens': item['max_tokens'], 'status': 'client_error',
        'error': None, 'status_code': None, 'deltas': [], 'usage': None,
        'timings': None,
        'saw_done': False, 'malformed_frames': 0, 't_send': time.perf_counter(),
        't_first': None, 't_end': None,
    }
    path, body = request_body(item, salt, temperature, cache_prompt, chat, system)
    conn = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request('POST', path, body, {
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream',
        })
        response = conn.getresponse()
        rec['status_code'] = response.status
        if response.status != 200:
            detail = response.read()[:400]
            rec['status'] = 'http_error'
            rec['error'] = (f"HTTP {response.status}: "
                            + detail.decode('utf-8', 'replace').strip())
            return rec
        for at, block in iter_sse(response):
            payload = block_payload(block)
            if payload == '[DONE]':
                rec['saw_done'] = True
                break
            if not payload:
                continue
            try:
                obj = json.loads(payload)
            except ValueError:
                rec['malformed_frames'] += 1
                continue
            if not isinstance(obj, dict):
                rec['malformed_frames'] += 1
                continue
            if obj.get('error') is not None:
                # After the headers are sent, failures arrive as an error frame
                # followed by a normal [DONE].
                rec['error'] = 'stream error: ' + json.dumps(obj['error'])[:400]
                continue
            usage = obj.get('usage')
            if isinstance(usage, dict):
                rec['usage'] = usage
            timings = obj.get('timings')
            if isinstance(timings, dict):
                rec['timings'] = timings
            text = frame_text(obj)
            if text:
                rec['deltas'].append(at)
                if rec['t_first'] is None:
                    rec['t_first'] = at
        if rec['error'] is not None:
            rec['status'] = 'stream_error'
        elif rec['saw_done']:
            rec['status'] = 'ok'
        else:
            rec['status'] = 'incomplete'
            rec['error'] = 'stream ended without [DONE]'
    except TimeoutError as exc:
        rec['status'] = 'timeout'
        rec['error'] = type(exc).__name__ + ': ' + str(exc)
    except (http.client.HTTPException, OSError) as exc:
        rec['status'] = 'disconnect'
        rec['error'] = type(exc).__name__ + ': ' + str(exc)
    except Exception as exc:  # a client bug must not drop the request
        rec['status'] = 'client_error'
        rec['error'] = type(exc).__name__ + ': ' + str(exc)
    finally:
        rec['t_end'] = time.perf_counter()
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
    return rec


def finalize_record(rec):
    """Fill token accounting from usage where the server reported it."""
    rec['chunk_count'] = len(rec['deltas'])
    usage = rec['usage'] if isinstance(rec.get('usage'), dict) else None
    completion = usage.get('completion_tokens') if usage else None
    if isinstance(completion, int) and completion >= 0:
        rec['tokens'] = completion
        rec['tokens_source'] = 'usage'
    else:
        rec['tokens'] = rec['chunk_count']
        rec['tokens_source'] = 'chunks'
    rec['token_mismatch'] = bool(
        isinstance(completion, int) and completion != rec['chunk_count'])
    prompt = usage.get('prompt_tokens') if usage else None
    rec['prompt_tokens'] = prompt if isinstance(prompt, int) else None
    timings = rec['timings'] if isinstance(rec.get('timings'), dict) else None
    cache_n = timings.get('cache_n') if timings else None
    prompt_n = timings.get('prompt_n') if timings else None
    rec['cache_n'] = cache_n if isinstance(cache_n, int) else None
    rec['prompt_n'] = prompt_n if isinstance(prompt_n, int) else None
    # The bench sends cache_prompt: false, so the server must report no
    # reused prefix and no skipped prompt tokens; either would mean the run
    # is not measuring prefill interference at all.
    rec['cache_hit'] = bool(isinstance(cache_n, int) and cache_n > 0)
    rec['short_prefill'] = bool(
        isinstance(prompt_n, int) and rec['prompt_tokens'] is not None
        and prompt_n < rec['prompt_tokens'])
    return rec


# --- statistics -------------------------------------------------------------

def percentile(sorted_values, p):
    """Nearest-rank percentile of an already sorted non-empty list."""
    if not sorted_values:
        raise ValueError('percentile of an empty list')
    k = math.ceil(p / 100.0 * len(sorted_values)) - 1
    return sorted_values[max(0, min(k, len(sorted_values) - 1))]


def stats(values, digits=2):
    """Summarize values as n, p50, p95, max, mean and sum."""
    if not values:
        return {'n': 0, 'p50': None, 'p95': None, 'max': None, 'mean': None,
                'sum': 0.0}
    ordered = sorted(values)
    return {
        'n': len(ordered),
        'p50': round(percentile(ordered, 50), digits),
        'p95': round(percentile(ordered, 95), digits),
        'max': round(ordered[-1], digits),
        'mean': round(sum(ordered) / len(ordered), digits),
        'sum': round(sum(ordered), digits),
    }


def step_starts(deltas, merge_ms):
    """First delta time of each decode pass.

    A delta joins the current pass when it arrives within merge_ms of the
    pass's first delta, so close passes cannot chain into one.
    """
    starts = []
    for at in deltas:
        if not starts or (at - starts[-1]) * 1000.0 > merge_ms:
            starts.append(at)
    return starts


def covered_s(windows):
    """Total time covered by the union of (start, end) windows."""
    total, reach = 0.0, float('-inf')
    for start, end in sorted(windows):
        total += max(end - max(start, reach), 0.0)
        reach = max(reach, end)
    return total


def bracket_gaps(records, stall_ms, merge_ms=DEFAULT_STEP_MERGE_MS):
    """Split gaps between decode passes by whether another request was prefill-waiting.

    A request's client-side prefill window is [send, first delta]; when the
    stream produced no delta the window ends at the request end and is counted
    as imputed. Gaps are [pass i, pass i+1] inside one request, so a request
    never overlaps its own window, which ends at or before its first delta.
    """
    windows = []
    imputed = 0
    for rec in records:
        if rec.get('t_send') is None or rec.get('t_end') is None:
            continue
        if rec.get('t_first') is not None:
            windows.append((rec['t_send'], rec['t_first']))
        else:
            windows.append((rec['t_send'], rec['t_end']))
            imputed += 1
    starts = sorted(start for start, _ in windows)
    ends = sorted(end for _, end in windows)
    gaps = {'overlap_prefill': [], 'other': []}
    stalls = {'overlap_prefill': [], 'other': []}
    max_overlap = 0
    for rec in records:
        steps = step_starts(rec['deltas'], merge_ms)
        for a, b in zip(steps, steps[1:]):
            covering = (bisect.bisect_left(starts, b)
                        - bisect.bisect_right(ends, a))
            key = 'overlap_prefill' if covering > 0 else 'other'
            gap_ms = (b - a) * 1000.0
            gaps[key].append(gap_ms)
            if gap_ms >= stall_ms:
                stalls[key].append(gap_ms)
            if covering > max_overlap:
                max_overlap = covering
    return {
        'stall_ms': stall_ms,
        'prefill_windows': len(windows),
        'prefill_windows_imputed': imputed,
        'prefill_windows_covered_s': round(covered_s(windows), 3),
        'max_overlapping_prefill_windows': max_overlap,
        'gaps_ms': {key: stats(value) for key, value in gaps.items()},
        'stalls_ms': {key: stats(value) for key, value in stalls.items()},
    }


def window_tokens(records, start, end):
    """Prorated completion tokens whose delta arrived in (start, end]."""
    total = 0.0
    for rec in records:
        deltas = rec['deltas']
        if not deltas or rec['tokens'] <= 0:
            continue
        inside = sum(1 for at in deltas if start < at <= end)
        if inside:
            total += rec['tokens'] * inside / len(deltas)
    return total


def steady_window_start(records, concurrency):
    """Moment the initial burst ended: every one of the first C requests
    had produced a first delta, or had settled without one.

    The C requests claimed first are the initial burst. Until the last of them
    has a first delta, fewer than C requests are decoding for a reason the
    steady loop does not repeat, which biases the rate low on short runs. A
    request that ends without a delta (error, timeout, truncation) settles the
    burst at its end time. Returns None when the run never had C requests in
    flight, in which case there is no full-occupancy window.
    """
    initial = [rec for rec in records if rec['index'] < concurrency]
    if len(initial) < concurrency:
        return None
    stamps = []
    for rec in initial:
        stamp = rec['t_first'] if rec.get('t_first') is not None else rec['t_end']
        if stamp is None:
            return None
        stamps.append(stamp)
    return max(stamps)


def summarize(records, config):
    """Build the summary dict from finalized records."""
    if not records:
        raise ValueError('no completed requests to summarize')
    sends = [rec['t_send'] for rec in records if rec.get('t_send') is not None]
    if not sends:
        raise ValueError('no request recorded a send time')
    run_start = min(sends)
    last_send = max(sends)
    run_end = max(rec['t_end'] for rec in records if rec.get('t_end') is not None)
    wall_s = run_end - run_start
    if wall_s <= 0:
        raise ValueError(f'run wall time must be > 0, got {wall_s}')
    total_tokens = sum(rec['tokens'] for rec in records)
    steady_start = steady_window_start(records, config['concurrency'])
    steady_s = 0.0 if steady_start is None else max(last_send - steady_start, 0.0)
    if steady_s > 0:
        steady_tokens = window_tokens(records, steady_start, last_send)
    else:
        steady_tokens = 0.0
    statuses = {name: 0 for name in STATUSES}
    for rec in records:
        statuses[rec['status']] = statuses.get(rec['status'], 0) + 1
    ttft = [(rec['t_first'] - rec['t_send']) * 1000.0
            for rec in records if rec.get('t_first') is not None]
    itl = []
    for rec in records:
        deltas = rec['deltas']
        itl.extend((b - a) * 1000.0 for a, b in zip(deltas, deltas[1:]))
    steps, steady_steps, tpot = [], [], []
    for rec in records:
        starts = step_starts(rec['deltas'], config['step_merge_ms'])
        for a, b in zip(starts, starts[1:]):
            steps.append((b - a) * 1000.0)
            if steady_start is not None and steady_start <= a and b <= last_send:
                steady_steps.append((b - a) * 1000.0)
        if rec['tokens_source'] == 'usage' and rec['tokens'] > 1 and starts:
            tpot.append((rec['deltas'][-1] - rec['deltas'][0]) * 1000.0
                        / (rec['tokens'] - 1))
    with_usage = [rec for rec in records if rec['tokens_source'] == 'usage']
    fallback = [rec for rec in records if rec['tokens_source'] == 'chunks']
    prompts = [rec['prompt_tokens'] for rec in records
               if rec.get('prompt_tokens') is not None]
    by_kind = {}
    for kind in ('short', 'long'):
        subset = [rec for rec in records if rec['kind'] == kind]
        if not subset:
            continue
        by_kind[kind] = {
            'requests': len(subset),
            'tokens': sum(rec['tokens'] for rec in subset),
            'prompt_tokens': sum(rec['prompt_tokens'] for rec in subset
                                 if rec.get('prompt_tokens') is not None),
            'max_tokens_mean': round(
                sum(rec['max_tokens'] for rec in subset) / len(subset), 1),
        }
    return {
        'endpoint': CHAT_ENDPOINT if config.get('chat') else ENDPOINT,
        'chat': bool(config.get('chat')),
        'system': config.get('system') or '',
        'concurrency': config['concurrency'],
        'seed': config['seed'],
        'salt': config['salt'],
        'cache_prompt': bool(config['cache_prompt']),
        'timeout_s': config['timeout'],
        'plan': dict(config['plan']),
        'requests_total': len(records),
        'statuses': statuses,
        'requests_by_kind': by_kind,
        'tokens': {
            'total': total_tokens,
            'from_usage': sum(rec['tokens'] for rec in with_usage),
            'from_chunks': sum(rec['tokens'] for rec in fallback),
            'from_incomplete_requests': sum(
                rec['tokens'] for rec in records if rec['status'] != 'ok'),
            'prompt_total': sum(prompts),
        },
        'requests_with_usage': len(with_usage),
        'requests_chunk_fallback': len(fallback),
        'prefill_cache_hits': sum(1 for rec in records if rec['cache_hit']),
        'prefill_short_requests': sum(
            1 for rec in records if rec['short_prefill']),
        'token_count_mismatch_requests': sum(
            1 for rec in records if rec['token_mismatch']),
        'windows': {
            'wall_s': round(wall_s, 3),
            'steady_s': round(steady_s, 3),
            'tail_s': round(run_end - last_send, 3),
            'burst_s': (
                None if steady_start is None
                else round(max(steady_start - run_start, 0.0), 3)),
            'last_send_offset_s': round(last_send - run_start, 3),
            'steady_definition': (
                'from the last initial request first delta to the last send'),
        },
        'throughput': {
            'steady_tps': (round(steady_tokens / steady_s, 2)
                           if steady_s > 0 else None),
            'agg_tps': round(total_tokens / wall_s, 2),
            'steady_tokens': round(steady_tokens, 1),
            'steady_requests': sum(
                1 for rec in records
                if rec['status'] == 'ok' and steady_start is not None
                and rec['t_send'] >= steady_start
                and rec['t_end'] <= last_send),
        },
        'ttft_ms': stats(ttft),
        'itl_ms': stats(itl),
        'step_merge_ms': config['step_merge_ms'],
        'step_ms': stats(steps),
        'steady_step_ms': stats(steady_steps),
        'tpot_ms': stats(tpot),
        'gaps': bracket_gaps(records, config['stall_ms'],
                             config['step_merge_ms']),
        'limits': list(LIMITS),
    }


# --- driver -----------------------------------------------------------------

class Shared:
    """Admission state shared by the worker threads."""

    def __init__(self, max_consecutive_failures=0):
        self.lock = threading.Lock()
        self.next_index = 0
        self.issued = 0
        self.records = []
        self.max_consecutive_failures = max_consecutive_failures
        self.failure_streak = 0
        self.stopped_early = None

    def claim(self, deadline, max_requests):
        with self.lock:
            if self.stopped_early is not None:
                return None
            if time.perf_counter() >= deadline or self.issued >= max_requests:
                return None
            index = self.next_index
            self.next_index += 1
            self.issued += 1
            return index

    def finish(self, record):
        with self.lock:
            self.records.append(record)
            if record['status'] == 'ok':
                self.failure_streak = 0
            else:
                self.failure_streak += 1
                limit = self.max_consecutive_failures
                if limit > 0 and self.failure_streak >= limit:
                    self.stopped_early = ('failures', limit)


def failed_record(index, item, exc):
    """A record for a request the driver could not even start."""
    now = time.perf_counter()
    return {
        'index': index, 'kind': item['kind'], 'words': item['words'],
        'max_tokens': item['max_tokens'], 'status': 'client_error',
        'error': type(exc).__name__ + ': ' + str(exc), 'status_code': None,
        'deltas': [], 'usage': None, 'saw_done': False, 'malformed_frames': 0,
        't_send': now, 't_first': None, 't_end': now,
    }


def run(host, port, config):
    """Drive the closed loop and return (summary, records)."""
    if config['concurrency'] <= 0:
        raise ValueError('concurrency must be > 0, got '
                         f"{config['concurrency']}")
    if not config.get('requests') and not config.get('duration'):
        raise ValueError('give a positive requests or duration limit')
    cfg = dict(config)
    cfg['plan'] = plan_config(config.get('plan'))
    plan = cfg['plan']
    shared = Shared(cfg.get('max_consecutive_failures') or 0)
    for i in range(cfg.get('warmup') or 0):
        finalize_record(stream_request(
            host, port, plan_item(cfg['seed'], -1 - i, plan), cfg['salt'],
            cfg['timeout'], cfg['cache_prompt'], cfg['temperature'],
            cfg.get('chat') or False, cfg.get('system') or ''))
    duration = cfg.get('duration') or 0
    deadline = (time.perf_counter() + duration) if duration > 0 else float('inf')
    max_requests = cfg.get('requests') or 0
    max_requests = max_requests if max_requests > 0 else float('inf')

    def worker():
        while True:
            index = shared.claim(deadline, max_requests)
            if index is None:
                return
            item = plan_item(cfg['seed'], index, plan)
            try:
                record = stream_request(host, port, item, cfg['salt'],
                                        cfg['timeout'], cfg['cache_prompt'],
                                        cfg['temperature'],
                                        cfg.get('chat') or False,
                                        cfg.get('system') or '')
            except Exception as exc:  # keep the totals honest
                record = failed_record(index, item, exc)
            shared.finish(finalize_record(record))

    threads = [threading.Thread(target=worker, name='load-' + str(i))
               for i in range(cfg['concurrency'])]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    records = sorted(shared.records, key=lambda rec: rec['index'])
    summary = summarize(records, cfg)
    summary['stopped_early'] = (
        None if shared.stopped_early is None
        else {'reason': shared.stopped_early[0],
              'consecutive_failures': shared.stopped_early[1]})
    summary['host'] = host
    summary['port'] = port
    summary['requests_limit'] = cfg.get('requests')
    summary['duration_limit_s'] = cfg.get('duration')
    summary['warmup_requests'] = cfg.get('warmup') or 0
    return summary, records


# --- reporting --------------------------------------------------------------

def fmt(value, spec='.2f'):
    """Format a number or 'n/a'."""
    return 'n/a' if value is None else format(value, spec)


def plural(count, word):
    """Return "N word" or "N words" for the count."""
    return str(count) + ' ' + word + ('' if count == 1 else 's')


def format_text(summary):
    """Render the summary as readable text."""
    windows = summary['windows']
    throughput = summary['throughput']
    tokens = summary['tokens']
    statuses = ', '.join(name + ' ' + str(count)
                         for name, count in summary['statuses'].items() if count)
    gaps = summary['gaps']
    lines = [
        'serving_load_bench '
        + summary['host'] + ':' + str(summary['port']) + summary['endpoint']
        + ' concurrency=' + str(summary['concurrency'])
        + ' seed=' + str(summary['seed']),
        f"  requests {summary['requests_total']} ({statuses})"
        + ("" if not summary['stopped_early'] else
           ' stopped early after '
           + str(summary['stopped_early']['consecutive_failures'])
           + ' consecutive failures'),
        f"  wall {windows['wall_s']:.2f} s, initial burst"
        f" {fmt(windows['burst_s'])} s excluded, steady window"
        f" {windows['steady_s']:.2f} s, tail {windows['tail_s']:.2f} s",
        f"  tokens {tokens['total']} (usage {tokens['from_usage']} from"
        f" {summary['requests_with_usage']} requests; chunk fallback"
        f" {tokens['from_chunks']} from {summary['requests_chunk_fallback']};"
        f" {tokens['from_incomplete_requests']} from non-ok requests;"
        f" {summary['token_count_mismatch_requests']} requests where usage !="
        f" deltas; {summary['prefill_cache_hits']} cache hits,"
        f" {summary['prefill_short_requests']} short prefills)",
        f"  steady_tps {fmt(throughput['steady_tps'])}"
        f"  agg_tps {fmt(throughput['agg_tps'])}",
        f"  TTFT ms   n={summary['ttft_ms']['n']}"
        f" p50 {fmt(summary['ttft_ms']['p50'], '.1f')}"
        f" p95 {fmt(summary['ttft_ms']['p95'], '.1f')}"
        f" max {fmt(summary['ttft_ms']['max'], '.1f')}",
        f"  ITL ms    n={summary['itl_ms']['n']}"
        f" p50 {fmt(summary['itl_ms']['p50'], '.1f')}"
        f" p95 {fmt(summary['itl_ms']['p95'], '.1f')}"
        f" max {fmt(summary['itl_ms']['max'], '.1f')}",
    ]
    for key, label in (('step_ms', 'step ms  '), ('steady_step_ms', 'steady step ms'),
                       ('tpot_ms', 'TPOT ms  ')):
        value = summary[key]
        lines.append(f"  {label} n={value['n']} p50 {fmt(value['p50'], '.1f')}"
                     f" p95 {fmt(value['p95'], '.1f')}"
                     f" max {fmt(value['max'], '.1f')}")
    for key, label in (('overlap_prefill', 'gaps overlapping another prefill'),
                       ('other', 'gaps with no prefill overlap')):
        value = gaps['gaps_ms'][key]
        lines.append(
            f"  {label:<38} n={value['n']} total {value['sum'] / 1000.0:.2f} s"
            f" p50 {fmt(value['p50'], '.1f')} p95 {fmt(value['p95'], '.1f')}"
            f" max {fmt(value['max'], '.1f')}")
    stalls = gaps['stalls_ms']
    lines.append(
        f"  stalls >= {gaps['stall_ms']:.0f} ms: overlap"
        f" {stalls['overlap_prefill']['n']}"
        f" ({stalls['overlap_prefill']['sum'] / 1000.0:.2f} s), other"
        f" {stalls['other']['n']} ({stalls['other']['sum'] / 1000.0:.2f} s)")
    lines.append(f"  prefill windows {gaps['prefill_windows']}"
                 f" ({gaps['prefill_windows_imputed']} imputed) covering"
                 f" {gaps['prefill_windows_covered_s']:.2f} s of"
                 f" {windows['wall_s']:.2f} s, max overlapping"
                 f" {gaps['max_overlapping_prefill_windows']}")
    return '\n'.join(lines)


def record_rows(records, run_start):
    """Flatten records for the --records output, times relative to the run."""
    rows = []
    for rec in records:
        rows.append({
            'index': rec['index'],
            'kind': rec['kind'],
            'words': rec['words'],
            'max_tokens': rec['max_tokens'],
            'status': rec['status'],
            'status_code': rec['status_code'],
            'error': rec['error'],
            'tokens': rec['tokens'],
            'tokens_source': rec['tokens_source'],
            'chunk_count': rec['chunk_count'],
            'token_mismatch': rec['token_mismatch'],
            'prompt_tokens': rec.get('prompt_tokens'),
            'cache_n': rec.get('cache_n'),
            'prompt_n': rec.get('prompt_n'),
            'start_offset_ms': round((rec['t_send'] - run_start) * 1000.0, 3),
            'ttft_ms': (None if rec.get('t_first') is None
                        else round((rec['t_first'] - rec['t_send']) * 1000.0, 3)),
            'span_ms': round((rec['t_end'] - rec['t_send']) * 1000.0, 3),
            'deltas_ms': [round((at - run_start) * 1000.0, 3)
                          for at in rec['deltas']],
        })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Closed-loop continuous-arrival serving benchmark.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--concurrency', type=int, default=2,
                        help='requests kept in flight (default: 2)')
    parser.add_argument('--requests', type=int, default=0,
                        help='stop after N requests (0 = no request limit)')
    parser.add_argument('--duration', type=float, default=60.0,
                        help='stop issuing new requests after S seconds'
                             ' (0 = no time limit); in-flight ones still finish')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--salt', default=None,
                        help='prompt prefix that defeats server-side prefix'
                             ' caching (default: unique per run, printed)')
    parser.add_argument('--cache-prompt', action='store_true',
                        help='let the server reuse prompt prefixes'
                             ' (default: off, so every request prefills)')
    parser.add_argument('--chat', action='store_true',
                        help='send /v1/chat/completions with the prompt as the'
                             ' user message, so the server can arm a prefix'
                             ' snapshot (needs --cache-prompt to matter)')
    parser.add_argument('--system', default='',
                        help='system message for --chat (default: none, which'
                             ' leaves the capture boundary at zero)')
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--timeout', type=float, default=300.0,
                        help='per-request socket timeout in seconds')
    parser.add_argument('--warmup', type=int, default=0,
                        help='sequential untimed requests before measuring')
    parser.add_argument('--max-consecutive-failures', type=int,
                        default=DEFAULT_MAX_CONSECUTIVE_FAILURES,
                        help='stop issuing requests after N consecutive'
                             ' failures (0 = never stop)')
    parser.add_argument('--stall-ms', type=float, default=50.0,
                        help='gap length that counts as a stall (default: 50)')
    parser.add_argument('--step-merge-ms', type=float,
                        default=DEFAULT_STEP_MERGE_MS,
                        help='deltas this close belong to one decode pass;'
                             ' keep it below the fastest pass (default: 5)')
    parser.add_argument('--long-share', type=float, default=None)
    parser.add_argument('--short-words', type=int, nargs=2, default=None,
                        metavar=('LO', 'HI'))
    parser.add_argument('--long-words', type=int, nargs=2, default=None,
                        metavar=('LO', 'HI'))
    parser.add_argument('--short-out', type=int, nargs=2, default=None,
                        metavar=('LO', 'HI'))
    parser.add_argument('--long-out', type=int, nargs=2, default=None,
                        metavar=('LO', 'HI'))
    parser.add_argument('--json', default=None,
                        help="write the summary JSON here ('-' = stdout)")
    parser.add_argument('--records', default=None,
                        help='write per-request rows JSON here')
    args = parser.parse_args(argv)
    salt = args.salt if args.salt else 'run-' + str(time.time_ns())
    plan = plan_config({
        'long_share': args.long_share,
        'short_words': tuple(args.short_words) if args.short_words else None,
        'long_words': tuple(args.long_words) if args.long_words else None,
        'short_out': tuple(args.short_out) if args.short_out else None,
        'long_out': tuple(args.long_out) if args.long_out else None,
    })
    config = {
        'concurrency': args.concurrency,
        'requests': args.requests,
        'duration': args.duration,
        'seed': args.seed,
        'salt': salt,
        'cache_prompt': args.cache_prompt,
        'chat': args.chat,
        'system': args.system,
        'temperature': args.temperature,
        'timeout': args.timeout,
        'warmup': args.warmup,
        'stall_ms': args.stall_ms,
        'max_consecutive_failures': args.max_consecutive_failures,
        'step_merge_ms': args.step_merge_ms,
        'plan': plan,
    }
    try:
        summary, records = run(args.host, args.port, config)
    except (OSError, ValueError) as exc:
        raise SystemExit('serving_load_bench: ' + str(exc))
    text = format_text(summary)
    if args.json == '-':
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(text, file=sys.stderr)
    else:
        print(text)
        if args.json:
            with open(args.json, 'w') as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
                handle.write('\n')
    if args.records:
        run_start = min(rec['t_send'] for rec in records)
        with open(args.records, 'w') as handle:
            json.dump(record_rows(records, run_start), handle, indent=2)
            handle.write('\n')
    bad = summary['requests_total'] - summary['statuses']['ok']
    problems = []
    if summary['requests_total'] == 0 or bad > 0:
        seen = ', '.join(name + ' ' + str(count)
                         for name, count in summary['statuses'].items() if count)
        problems.append(str(bad) + ' of '
                        + plural(summary['requests_total'], 'request')
                        + ' did not complete cleanly (' + seen + ')')
    if summary['stopped_early']:
        problems.append('the run stopped early after '
                        + plural(summary['stopped_early']['consecutive_failures'],
                                 'consecutive failure'))
    if not summary['cache_prompt'] and summary['prefill_cache_hits'] > 0:
        problems.append(plural(summary['prefill_cache_hits'], 'request')
                        + ' reused a server-side prompt prefix instead of'
                        ' prefilling')
    if not summary['cache_prompt'] and summary['prefill_short_requests'] > 0:
        problems.append(plural(summary['prefill_short_requests'], 'request')
                        + ' evaluated fewer prompt tokens than it sent'
                        if summary['prefill_short_requests'] == 1 else
                        plural(summary['prefill_short_requests'], 'request')
                        + ' evaluated fewer prompt tokens than they sent')
    if problems:
        print(
            'serving_load_bench: ' + '; '.join(problems)
            + '; throughput and latency figures are not comparable, fix the'
            ' run (concurrency above the slot count, timeouts, prompt cache,'
            ' server log) before reading them',
            file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
