"""Tests for the closed-loop serving benchmark against a fake SSE server."""
import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from http import server as http_server

import serving_load_bench as bench


def frame(text, finish=None, usage=None, timings=None):
    payload = {
        'id': 'cmpl-1', 'object': 'text_completion', 'created': 0,
        'model': 'fake',
        'choices': [{'text': text, 'index': 0, 'finish_reason': finish,
                     'logprobs': None}],
    }
    if usage is not None:
        payload['usage'] = usage
    if timings is not None:
        payload['timings'] = timings
    return ('data: ' + json.dumps(payload) + '\n\n').encode()


class _Server(http_server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        pass


class _Handler(http_server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            self._respond()
        except OSError:
            pass

    def _respond(self):
        length = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(length) if length else b'{}'
        try:
            parsed = json.loads(raw)
        except ValueError:
            self.send_error(400)
            return
        fake = self.server.fake
        with fake.lock:
            fake.requests.append({'path': self.path, 'body': parsed})
        behaviour = fake.next_behaviour()
        kind = behaviour.get('kind', 'ok')
        if kind == 'http_error':
            body = b'{"error":"injected failure"}'
            self.send_response(behaviour.get('status', 500))
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.flush()
        frame_tokens = behaviour.get('frame_tokens') or [1] * behaviour.get(
            'frames', 1)
        frame_ms = behaviour.get('frame_ms', 1.0)
        prefill_ms = behaviour.get('prefill_ms') or 0.0
        if behaviour.get('await_first_frame'):
            # Deterministic ordering: this prefill cannot start before the
            # other request has a delta, or the delay would surface as TTFT
            # instead of as a decode gap.
            if not fake.first_frame.wait(timeout=10.0):
                return
        if prefill_ms:
            with fake.device:
                time.sleep(prefill_ms / 1000.0)
        if kind == 'stream_error':
            self.wfile.write(b'data: {"error":{"message":"out of memory",'
                             b'"type":"invalid_request_error"}}\n\n'
                             b'data: [DONE]\n\n')
            return
        per_pass = behaviour.get('frames_per_pass', 1)
        for at, count in enumerate(frame_tokens):
            if at % per_pass == 0:
                with fake.device:
                    time.sleep(frame_ms / 1000.0)
            self.wfile.write(frame('x' * count))
            self.wfile.flush()
            fake.first_frame.set()
        if kind == 'truncate':
            self.close_connection = True
            return
        total = sum(frame_tokens)
        usage_completion = behaviour.get('usage_completion', total)
        timings = None
        if 'cache_n' in behaviour or 'prompt_n' in behaviour:
            timings = {
                'cache_n': behaviour.get('cache_n', 0),
                'prompt_n': behaviour.get('prompt_n',
                                           behaviour.get('prompt_tokens', 11)),
                'predicted_n': total,
            }
        if usage_completion is not None:
            self.wfile.write(frame('', 'length', {
                'prompt_tokens': behaviour.get('prompt_tokens', 11),
                'completion_tokens': usage_completion,
                'total_tokens': behaviour.get('prompt_tokens', 11)
                + usage_completion,
            }, timings))
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()
        self.close_connection = True


class _Handler11(_Handler):
    """Same handler over HTTP/1.1, as the real server speaks it."""

    protocol_version = 'HTTP/1.1'


class FakeServer:
    """A loopback SSE server whose per-request behaviour is scripted.

    The `device` lock models one GPU: a scripted prefill holds it, so other
    requests' frames stall while it runs.
    """

    def __init__(self, behaviours, handler=_Handler):
        self.behaviours = list(behaviours)
        self.device = threading.Lock()
        self.first_frame = threading.Event()
        self.lock = threading.Lock()
        self.order = 0
        self.requests = []
        self.httpd = _Server(('127.0.0.1', 0), handler)
        self.httpd.fake = self
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)

    @property
    def port(self):
        return self.httpd.server_address[1]

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()

    def next_behaviour(self):
        with self.lock:
            index = self.order
            self.order += 1
        if index < len(self.behaviours):
            return self.behaviours[index]
        return self.behaviours[-1]

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


def config(**overrides):
    cfg = {
        'concurrency': 1, 'requests': 1, 'duration': 0, 'seed': 7,
        'salt': 'test-salt', 'cache_prompt': False, 'temperature': 0.0,
        'timeout': 30.0, 'warmup': 0, 'stall_ms': 50.0, 'step_merge_ms': 5.0,
        'max_consecutive_failures': 10,
        'plan': {'short_words': (8, 9), 'long_words': (20, 21),
                 'short_out': (4, 5), 'long_out': (8, 9), 'long_share': 0.5},
    }
    cfg.update(overrides)
    return cfg


class RequestShapeTests(unittest.TestCase):
    """The chat shape is the only one that arms the server's capture boundary.

    A load test that never sends it cannot reach the prefix-snapshot path, which
    is where a sub-96-row pass split once killed the server.
    """

    def test_default_shape_is_a_plain_completion(self):
        with FakeServer([{'frames': 2, 'frame_ms': 1.0,
                          'usage_completion': 2}]) as fake:
            bench.run('127.0.0.1', fake.port, config(cache_prompt=True))
            sent = fake.requests[0]
        self.assertEqual(sent['path'], '/v1/completions')
        self.assertIn('prompt', sent['body'])
        self.assertNotIn('messages', sent['body'])
        self.assertTrue(sent['body']['ignore_eos'])

    def test_chat_shape_sends_the_prompt_as_a_user_message(self):
        with FakeServer([{'frames': 2, 'frame_ms': 1.0,
                          'usage_completion': 2}]) as fake:
            summary, _ = bench.run('127.0.0.1', fake.port,
                                   config(cache_prompt=True, chat=True,
                                          system='Be terse.'))
            sent = fake.requests[0]
        self.assertEqual(sent['path'], '/v1/chat/completions')
        self.assertNotIn('prompt', sent['body'])
        messages = sent['body']['messages']
        self.assertEqual([m['role'] for m in messages], ['system', 'user'])
        self.assertEqual(messages[0]['content'], 'Be terse.')
        self.assertTrue(messages[1]['content'].startswith('test-salt'))
        self.assertTrue(sent['body']['cache_prompt'])
        self.assertEqual(summary['endpoint'], '/v1/chat/completions')
        self.assertTrue(summary['chat'])
        self.assertEqual(summary['system'], 'Be terse.')

    def test_chat_without_a_system_message_sends_one_message(self):
        with FakeServer([{'frames': 2, 'frame_ms': 1.0,
                          'usage_completion': 2}]) as fake:
            bench.run('127.0.0.1', fake.port, config(chat=True))
            messages = fake.requests[0]['body']['messages']
        self.assertEqual([m['role'] for m in messages], ['user'])


class MultiTokenChunkTests(unittest.TestCase):
    def test_usage_tokens_win_over_delta_count(self):
        with FakeServer([{'frame_tokens': [1, 1, 3], 'frame_ms': 1.0,
                          'usage_completion': 5}]) as fake:
            summary, records = bench.run('127.0.0.1', fake.port, config())
        self.assertEqual(summary['statuses']['ok'], 1)
        self.assertEqual(records[0]['chunk_count'], 3)
        self.assertEqual(records[0]['tokens'], 5)
        self.assertEqual(records[0]['tokens_source'], 'usage')
        self.assertTrue(records[0]['token_mismatch'])
        self.assertEqual(summary['tokens']['total'], 5)
        self.assertEqual(summary['requests_with_usage'], 1)
        self.assertEqual(summary['token_count_mismatch_requests'], 1)
        self.assertEqual(summary['tokens']['prompt_total'], 11)

    def test_missing_usage_falls_back_to_delta_count(self):
        with FakeServer([{'frame_tokens': [1, 1, 1, 1], 'frame_ms': 1.0,
                          'usage_completion': None}]) as fake:
            summary, records = bench.run('127.0.0.1', fake.port, config())
        self.assertEqual(records[0]['tokens'], 4)
        self.assertEqual(records[0]['tokens_source'], 'chunks')
        self.assertFalse(records[0]['token_mismatch'])
        self.assertEqual(summary['requests_chunk_fallback'], 1)
        self.assertEqual(summary['tokens']['from_chunks'], 4)


class PrefillStallTests(unittest.TestCase):
    def test_injected_prefill_stall_is_attributed_to_overlap(self):
        behaviours = [
            {'frames': 40, 'frame_ms': 8.0, 'usage_completion': 40},
            {'frames': 40, 'frame_ms': 8.0, 'prefill_ms': 260.0,
             'await_first_frame': True, 'usage_completion': 40},
        ]
        with FakeServer(behaviours) as fake:
            summary, records = bench.run(
                '127.0.0.1', fake.port,
                config(concurrency=2, requests=2, stall_ms=50.0))
        overlap = summary['gaps']['stalls_ms']['overlap_prefill']
        other = summary['gaps']['stalls_ms']['other']
        self.assertEqual(summary['requests_total'], 2)
        self.assertGreaterEqual(overlap['n'], 1)
        self.assertGreaterEqual(overlap['max'], 200.0)
        self.assertEqual(other['n'], 0)
        self.assertGreaterEqual(summary['ttft_ms']['max'], 200.0)
        self.assertGreaterEqual(summary['gaps']['max_overlapping_prefill_windows'], 1)
        self.assertEqual(summary['gaps']['prefill_windows'], 2)
        self.assertEqual(summary['gaps']['prefill_windows_imputed'], 0)

    def test_stream_slowdown_without_another_prefill_is_not_overlap(self):
        behaviours = [{'frame_tokens': [1, 1, 1, 1], 'frame_ms': 8.0,
                       'usage_completion': 4, 'prefill_ms': 0.0},
                      {'frames': 4, 'frame_ms': 200.0, 'usage_completion': 4}]
        with FakeServer(behaviours) as fake:
            summary, _ = bench.run(
                '127.0.0.1', fake.port,
                config(concurrency=1, requests=2, stall_ms=50.0))
        stalls = summary['gaps']['stalls_ms']
        self.assertEqual(stalls['overlap_prefill']['n'], 0)
        self.assertGreaterEqual(stalls['other']['n'], 1)
        self.assertGreaterEqual(stalls['other']['max'], 150.0)


class SpeculativePassTests(unittest.TestCase):
    def test_step_gaps_are_not_diluted_by_frames_of_one_pass(self):
        """A speculative pass sends one frame per accepted token at once."""
        with FakeServer([{'frames': 40, 'frames_per_pass': 8,
                          'frame_ms': 40.0}]) as fake:
            summary, _ = bench.run('127.0.0.1', fake.port, config())
        self.assertLess(summary['itl_ms']['p50'], 5.0)
        self.assertEqual(summary['step_ms']['n'], 4)
        self.assertGreaterEqual(summary['step_ms']['p50'], 35.0)
        gaps = summary['gaps']['gaps_ms']
        self.assertEqual(gaps['overlap_prefill']['n'] + gaps['other']['n'], 4)
        self.assertGreaterEqual(summary['tpot_ms']['p50'], 3.5)

    def test_step_gaps_measure_pass_start_to_pass_start(self):
        self.assertEqual(bench.step_starts([0.0, 0.001, 0.002, 0.050, 0.051],
                                           2.0), [0.0, 0.050])
        # A chain of close frames must not merge separate passes.
        self.assertEqual(bench.step_starts([0.0, 0.0015, 0.003], 2.0),
                         [0.0, 0.003])


class FailureStreakTests(unittest.TestCase):
    def test_run_stops_after_a_streak_of_failures(self):
        """A refused or dead server answers instantly; the loop must not spin."""
        with FakeServer([{'kind': 'http_error', 'status': 503}]) as fake:
            summary, records = bench.run(
                '127.0.0.1', fake.port,
                config(concurrency=2, requests=500,
                       max_consecutive_failures=5))
        self.assertEqual(summary['stopped_early'],
                         {'reason': 'failures', 'consecutive_failures': 5})
        self.assertLessEqual(summary['requests_total'], 5 + 2 - 1)
        self.assertEqual(summary['statuses']['ok'], 0)
        self.assertEqual(len(records), summary['requests_total'])

    def test_a_clean_request_breaks_the_failure_streak(self):
        behaviours = [{'kind': 'http_error', 'status': 503},
                      {'kind': 'http_error', 'status': 503},
                      {'frames': 2, 'frame_ms': 1.0, 'usage_completion': 2}]
        with FakeServer(behaviours) as fake:
            summary, _ = bench.run(
                '127.0.0.1', fake.port,
                config(concurrency=1, requests=6, max_consecutive_failures=3))
        self.assertIsNone(summary['stopped_early'])
        self.assertEqual(summary['requests_total'], 6)
        self.assertEqual(summary['statuses']['ok'], 4)
        self.assertEqual(summary['statuses']['http_error'], 2)

    def test_streak_guard_reports_itself_in_the_warning(self):
        with FakeServer([{'kind': 'http_error', 'status': 503}]) as fake:
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(err):
                code = bench.main(['--port', str(fake.port),
                                   '--requests', '50', '--concurrency', '1',
                                   '--duration', '0',
                                   '--max-consecutive-failures', '3'])
        self.assertEqual(code, 1)
        self.assertIn('stopped early after 3 consecutive failures',
                      err.getvalue())


class FailureAccountingTests(unittest.TestCase):
    def test_error_frame_before_done_is_not_a_success(self):
        """Once headers are sent the server reports failures in the stream."""
        with FakeServer([{'kind': 'stream_error'}]) as fake:
            summary, records = bench.run('127.0.0.1', fake.port, config())
        self.assertEqual(summary['statuses']['ok'], 0)
        self.assertEqual(summary['statuses']['stream_error'], 1)
        self.assertIn('out of memory', records[0]['error'])

    def test_http_error_truncation_and_success_are_all_counted(self):
        behaviours = [
            {'kind': 'http_error', 'status': 503},
            {'kind': 'truncate', 'frame_tokens': [1, 1, 1], 'frame_ms': 1.0},
            {'frame_tokens': [1, 1, 1], 'frame_ms': 1.0,
             'usage_completion': 3},
        ]
        with FakeServer(behaviours) as fake:
            summary, records = bench.run(
                '127.0.0.1', fake.port,
                config(concurrency=1, requests=3))
        self.assertEqual(summary['requests_total'], 3)
        self.assertEqual(summary['statuses']['http_error'], 1)
        self.assertEqual(summary['statuses']['incomplete'], 1)
        self.assertEqual(summary['statuses']['ok'], 1)
        self.assertEqual(summary['tokens']['total'], 6)
        self.assertEqual(summary['tokens']['from_incomplete_requests'], 3)
        self.assertIn('503', records[0]['error'])
        self.assertIn('without [DONE]', records[1]['error'])

    def test_timeout_is_recorded_not_dropped(self):
        with FakeServer([{'frames': 2, 'frame_ms': 1.0, 'prefill_ms': 400.0,
                          'usage_completion': 2}]) as fake:
            summary, records = bench.run(
                '127.0.0.1', fake.port,
                config(concurrency=1, requests=1, timeout=0.05))
        self.assertEqual(summary['requests_total'], 1)
        self.assertEqual(summary['statuses']['timeout'], 1)
        self.assertEqual(records[0]['status'], 'timeout')
        self.assertIsNotNone(records[0]['error'])
        self.assertEqual(records[0]['tokens'], 0)


class WindowTests(unittest.TestCase):
    def test_steady_window_and_tail_are_consistent(self):
        behaviours = [{'frame_tokens': [1, 1, 1, 1, 1], 'frame_ms': 5.0,
                       'usage_completion': 5}]
        with FakeServer(behaviours) as fake:
            summary, records = bench.run(
                '127.0.0.1', fake.port,
                config(concurrency=2, requests=6))
        windows = summary['windows']
        throughput = summary['throughput']
        self.assertEqual(summary['requests_total'], 6)
        self.assertGreater(throughput['steady_tps'], 0.0)
        self.assertGreater(throughput['agg_tps'], 0.0)
        self.assertGreaterEqual(windows['burst_s'], 0.0)
        self.assertLess(windows['burst_s'], windows['last_send_offset_s'])
        self.assertGreaterEqual(windows['tail_s'], 0.0)
        self.assertLessEqual(windows['steady_s'], windows['wall_s'])
        # steady_tps must be recomputable from the reported (rounded) inputs.
        expected = throughput['steady_tokens'] / windows['steady_s']
        self.assertLess(abs(throughput['steady_tps'] / expected - 1.0), 0.02)
        self.assertGreater(throughput['steady_requests'], 0)
        self.assertEqual(summary['tokens']['total'],
                         sum(rec['tokens'] for rec in records))
        self.assertGreater(summary['ttft_ms']['n'], 0)
        self.assertGreater(summary['itl_ms']['n'], 0)

    def test_zero_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            bench.run('127.0.0.1', 1, config(requests=0, duration=0))
        with self.assertRaises(ValueError):
            bench.run('127.0.0.1', 1, config(concurrency=0))


class GapBracketUnitTests(unittest.TestCase):
    def record(self, index, send, first, end, deltas, tokens=None):
        return bench.finalize_record({
            'index': index, 'kind': 'short', 'words': 1, 'max_tokens': 4,
            'status': 'ok', 'error': None, 'status_code': 200,
            'deltas': deltas, 'usage': (None if tokens is None else
                                        {'completion_tokens': tokens}),
            'saw_done': True, 'malformed_frames': 0, 't_send': send,
            't_first': first, 't_end': end,
        })

    def test_no_concurrent_prefill_means_no_overlap(self):
        records = [self.record(0, 0.0, 0.01,
                               0.5, [0.01, 0.02, 0.30, 0.31])]
        report = bench.bracket_gaps(records, 50.0)
        self.assertEqual(report['gaps_ms']['overlap_prefill']['n'], 0)
        self.assertEqual(report['gaps_ms']['other']['n'], 3)
        self.assertAlmostEqual(report['stalls_ms']['other']['max'], 280.0,
                               places=2)

    def test_another_requests_prefill_window_buckets_the_gap(self):
        records = [
            self.record(0, 0.0, 0.01, 1.0, [0.01, 0.02, 0.40, 0.41]),
            self.record(1, 0.02, 0.35, 0.6, [0.35, 0.36]),
        ]
        report = bench.bracket_gaps(records, 50.0)
        self.assertEqual(report['gaps_ms']['overlap_prefill']['n'], 1)
        self.assertAlmostEqual(report['stalls_ms']['overlap_prefill']['max'],
                               380.0, places=2)
        self.assertEqual(report['stalls_ms']['other']['n'], 0)
        self.assertEqual(report['max_overlapping_prefill_windows'], 1)

    def test_imputed_window_when_no_delta_arrived(self):
        records = [self.record(0, 0.0, None, 0.8, [])]
        report = bench.bracket_gaps(records, 50.0)
        self.assertEqual(report['prefill_windows'], 1)
        self.assertEqual(report['prefill_windows_imputed'], 1)


class StatsTests(unittest.TestCase):
    def test_nearest_rank_percentiles(self):
        values = list(range(1, 101))
        self.assertEqual(bench.percentile(values, 50), 50)
        self.assertEqual(bench.percentile(values, 95), 95)
        self.assertEqual(bench.percentile([7.0], 95), 7.0)
        with self.assertRaises(ValueError):
            bench.percentile([], 50)

    def test_stats_shape(self):
        out = bench.stats([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(out['n'], 4)
        self.assertEqual(out['p50'], 2.0)
        self.assertEqual(out['max'], 4.0)
        self.assertEqual(out['sum'], 10.0)
        self.assertEqual(bench.stats([])['n'], 0)


class PlanTests(unittest.TestCase):
    def test_plan_item_is_seeded_and_mixed(self):
        cfg = bench.plan_config({'long_share': 0.5})
        first = bench.plan_item(3, 5, cfg)
        self.assertEqual(first, bench.plan_item(3, 5, cfg))
        self.assertNotEqual(first, bench.plan_item(4, 5, cfg))
        kinds = {bench.plan_item(11, i, cfg)['kind'] for i in range(200)}
        self.assertEqual(kinds, {'short', 'long'})

    def test_plan_config_rejects_bad_ranges(self):
        with self.assertRaises(ValueError):
            bench.plan_config({'short_words': (10, 4)})
        with self.assertRaises(ValueError):
            bench.plan_config({'long_share': 1.5})


class InitialBurstTests(unittest.TestCase):
    def test_initial_long_prefill_burst_is_excluded_from_steady(self):
        behaviours = [
            {'frames': 10, 'frame_ms': 3.0, 'prefill_ms': 300.0,
             'usage_completion': 10},
            {'frames': 10, 'frame_ms': 3.0, 'prefill_ms': 300.0,
             'usage_completion': 10},
            {'frames': 10, 'frame_ms': 3.0, 'usage_completion': 10},
        ]
        with FakeServer(behaviours) as fake:
            summary, records = bench.run(
                '127.0.0.1', fake.port,
                config(concurrency=2, requests=10))
        windows = summary['windows']
        throughput = summary['throughput']
        self.assertEqual(summary['requests_total'], 10)
        self.assertGreaterEqual(windows['burst_s'], 0.5)
        self.assertGreaterEqual(throughput['steady_tps'],
                                2.0 * throughput['agg_tps'])
        self.assertLess(throughput['steady_tokens'],
                        summary['tokens']['total'])


class SteadyWindowStartTests(unittest.TestCase):
    def record(self, index, send, first, end):
        return bench.finalize_record({
            'index': index, 'kind': 'short', 'words': 1, 'max_tokens': 4,
            'status': 'ok', 'error': None, 'status_code': 200, 'deltas': [],
            'usage': {'completion_tokens': 1}, 'saw_done': True,
            'malformed_frames': 0, 't_send': send, 't_first': first,
            't_end': end,
        })

    def test_window_opens_at_last_initial_first_delta(self):
        records = [self.record(0, 0.0, 0.10, 0.60),
                   self.record(1, 0.01, 0.40, 0.80),
                   self.record(2, 0.60, 0.62, 0.90)]
        self.assertAlmostEqual(bench.steady_window_start(records, 2), 0.40)

    def test_no_window_without_full_occupancy(self):
        records = [self.record(0, 0.0, 0.10, 0.60)]
        self.assertIsNone(bench.steady_window_start(records, 2))

    def test_failed_initial_request_settles_with_its_end(self):
        records = [self.record(0, 0.0, 0.10, 0.20),
                   self.record(1, 0.01, None, 0.30)]
        self.assertAlmostEqual(bench.steady_window_start(records, 2), 0.30)

class TransportTests(unittest.TestCase):
    def test_http11_close_delimited_stream_is_read_incrementally(self):
        """A buffered body would collapse the inter-token spacing to zero."""
        behaviour = {'frame_tokens': [1, 1, 1, 1, 1], 'frame_ms': 40.0,
                     'usage_completion': 5}
        with FakeServer([behaviour], handler=_Handler11) as fake:
            summary, records = bench.run(
                '127.0.0.1', fake.port, config(requests=1))
        self.assertEqual(summary['statuses']['ok'], 1)
        self.assertEqual(records[0]['chunk_count'], 5)
        self.assertEqual(summary['itl_ms']['n'], 4)
        self.assertGreaterEqual(summary['itl_ms']['p50'], 20.0)
class PrefillInvariantTests(unittest.TestCase):
    def test_cache_hit_is_reported_and_fails_the_run(self):
        behaviours = [
            {'frames': 2, 'frame_ms': 1.0, 'usage_completion': 2,
             'prompt_tokens': 500, 'cache_n': 480, 'prompt_n': 20},
        ]
        with FakeServer(behaviours) as fake:
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(err):
                code = bench.main(['--port', str(fake.port),
                                   '--requests', '1', '--concurrency', '1',
                                   '--duration', '0'])
        self.assertEqual(code, 1)
        self.assertIn('1 request reused a server-side prompt prefix',
                      err.getvalue())
        self.assertIn('1 request evaluated fewer prompt tokens than it sent',
                      err.getvalue())

    def test_clean_prefill_run_reports_no_hits(self):
        behaviours = [
            {'frames': 2, 'frame_ms': 1.0, 'usage_completion': 2,
             'prompt_tokens': 500, 'cache_n': 0, 'prompt_n': 500},
        ]
        with FakeServer(behaviours) as fake:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = bench.main(['--port', str(fake.port),
                                   '--requests', '1', '--concurrency', '1',
                                   '--duration', '0'])
        self.assertEqual(code, 0)
        self.assertIn('0 cache hits, 0 short prefills', out.getvalue())
    def test_cache_hit_is_not_flagged_when_prefix_reuse_is_requested(self):
        behaviours = [
            {'frames': 2, 'frame_ms': 1.0, 'usage_completion': 2,
             'prompt_tokens': 500, 'cache_n': 480, 'prompt_n': 20},
        ]
        with FakeServer(behaviours) as fake:
            with contextlib.redirect_stdout(io.StringIO()):
                code = bench.main(['--port', str(fake.port),
                                   '--requests', '1', '--concurrency', '1',
                                   '--duration', '0', '--cache-prompt'])
        self.assertEqual(code, 0)

class CliTests(unittest.TestCase):
    def test_cli_writes_summary_json(self):
        with FakeServer([{'frames': 3, 'frame_ms': 1.0,
                          'usage_completion': 3}]) as fake:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, 'summary.json')
                records_path = os.path.join(tmp, 'records.json')
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = bench.main(['--port', str(fake.port),
                                       '--requests', '2', '--concurrency', '1',
                                       '--duration', '0', '--json', path,
                                       '--records', records_path,
                                       '--salt', 'cli-salt'])
                self.assertEqual(code, 0)
                with open(path) as handle:
                    summary = json.load(handle)
                with open(records_path) as handle:
                    rows = json.load(handle)
        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(rows[0]), sorted([
            'cache_n', 'chunk_count', 'deltas_ms', 'error', 'index',
            'kind', 'max_tokens', 'prompt_n', 'prompt_tokens',
            'span_ms', 'start_offset_ms', 'status', 'status_code',
            'token_mismatch', 'tokens', 'tokens_source', 'ttft_ms',
            'words']))
        self.assertIsNone(rows[0]['cache_n'])
        self.assertEqual(summary['requests_total'], 2)
        self.assertEqual(summary['salt'], 'cli-salt')
        self.assertIn('steady_tps', summary['throughput'])
        self.assertIn('limits', summary)
        text = out.getvalue()
        self.assertIn('steady_tps', text)
        self.assertIn('ITL ms', text)

    def test_cli_fails_loudly_when_no_request_completed(self):
        with FakeServer([{'kind': 'http_error', 'status': 503}]) as fake:
            err = io.StringIO()
            out = io.StringIO()
            with contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err):
                code = bench.main(['--port', str(fake.port),
                                   '--requests', '1', '--concurrency', '1',
                                   '--duration', '0'])
        self.assertEqual(code, 1)
        self.assertIn('1 of 1 request did not complete cleanly',
                      err.getvalue())
        self.assertIn('http_error 1', out.getvalue())
    def test_cli_warns_and_fails_when_any_request_is_not_ok(self):
        behaviours = [
            {'frames': 2, 'frame_ms': 1.0, 'usage_completion': 2},
            {'kind': 'http_error', 'status': 503},
        ]
        with FakeServer(behaviours) as fake:
            err = io.StringIO()
            out = io.StringIO()
            with contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err):
                code = bench.main(['--port', str(fake.port),
                                   '--requests', '2', '--concurrency', '1',
                                   '--duration', '0'])
        self.assertEqual(code, 1)
        self.assertIn('1 of 2 requests did not complete cleanly',
                      err.getvalue())
        self.assertIn('not comparable', err.getvalue())
        self.assertIn('http_error 1', err.getvalue())
        self.assertIn('ok 1', out.getvalue())

if __name__ == '__main__':
    unittest.main()
