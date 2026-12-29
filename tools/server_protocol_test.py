#!/usr/bin/env python3
"""Live socket-level checks for the multi-slot HTTP/SSE server.

Run with VEIN_TEST_HOST pointing at a built blood-host binary. Model paths
default to the local Qwen4 shard layout and can be overridden with
VEIN_TEST_SHARD1, VEIN_TEST_SHARD2, and VEIN_TEST_DFLASH.
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

HOST = os.environ.get('VEIN_TEST_HOST')
SHARD1 = os.environ.get(
    'VEIN_TEST_SHARD1',
    '/mnt/ai_models/models/gufo-qwen4-q4kxl/UD-Q4_K_XL/'
    'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf')
SHARD2 = os.environ.get(
    'VEIN_TEST_SHARD2',
    '/mnt/ai_models/models/gufo-qwen4-q4kxl/UD-Q4_K_XL/'
    'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf')
DFLASH = os.environ.get(
    'VEIN_TEST_DFLASH',
    '/mnt/ai_models/models/gufo-qwen4-dflash2/'
    'Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf')


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def wait_ready(proc, port, timeout=120.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            conn.request('GET', '/health')
            r = conn.getresponse()
            body = r.read()
            conn.close()
            if r.status == 200 and json.loads(body).get('status') == 'ok':
                return
        except (OSError, ValueError, http.client.HTTPException):
            pass
        time.sleep(0.2)
    proc.terminate()
    try:
        out, err = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
    raise RuntimeError(f'server did not become ready (rc={proc.returncode})\n'
                       f'stdout:\n{out}\nstderr:\n{err}')


class ServerProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HOST or not os.path.isfile(HOST):
            raise unittest.SkipTest('set VEIN_TEST_HOST to a built blood-host binary')
        missing = [p for p in (SHARD1, SHARD2, DFLASH) if not os.path.isfile(p)]
        if missing:
            raise unittest.SkipTest('missing model files: ' + ', '.join(missing))
        cls.port = free_port()
        env = dict(os.environ)
        if os.environ.get('VEIN_TEST_LD_LIBRARY_PATH'):
            env['LD_LIBRARY_PATH'] = os.environ['VEIN_TEST_LD_LIBRARY_PATH']
        cls.proc = subprocess.Popen(
            [HOST, 'serve', SHARD1, SHARD2, str(cls.port), 'qwen4', DFLASH, '-'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        try:
            wait_ready(cls.proc, cls.port)
        except Exception:
            cls.proc = None
            raise

    @classmethod
    def tearDownClass(cls):
        proc = getattr(cls, 'proc', None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()

    def request(self, method, path, body=None, headers=None, timeout=120):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            r = conn.getresponse()
            data = r.read()
            return r.status, r.getheader('Content-Type'), data
        finally:
            conn.close()

    def post_json(self, path, obj, timeout=120):
        body = json.dumps(obj)
        return self.request('POST', path, body,
                            {'Content-Type': 'application/json',
                             'Content-Length': str(len(body))},
                            timeout=timeout)

    def raw_request(self, data, timeout=5):
        with socket.create_connection(('127.0.0.1', self.port), timeout=timeout) as s:
            s.sendall(data)
            s.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                try:
                    b = s.recv(65536)
                except (socket.timeout, ConnectionResetError):
                    break
                if not b:
                    break
                chunks.append(b)
            return b''.join(chunks)

    def test_static_endpoints(self):
        st, _, body = self.request('GET', '/health')
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body), {'status': 'ok'})

        st, _, body = self.request('GET', '/v1/models')
        self.assertEqual(st, 200)
        models = json.loads(body)
        self.assertEqual(models['data'][0]['id'], 'qwen4')

        st, _, body = self.request('GET', '/props')
        self.assertEqual(st, 200)
        props = json.loads(body)
        self.assertEqual(props['total_slots'], 8)
        self.assertEqual(props['model_path'], 'qwen4')
        self.assertIn('chat_template', props)

        st, _, body = self.request('GET', '/slots')
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body), [])

        st, _, body = self.post_json('/tokenize', {'content': 'hello'})
        self.assertEqual(st, 200)
        toks = json.loads(body)['tokens']
        self.assertTrue(toks and all(isinstance(t, int) for t in toks))

    def test_http_errors(self):
        st, _, body = self.request('GET', '/v1/completions')
        self.assertEqual(st, 404)
        self.assertIn('not found', json.loads(body)['error']['message'])

        st, _, body = self.request('POST', '/nope', b'{}',
                                   {'Content-Type': 'application/json',
                                    'Content-Length': '2'})
        self.assertEqual(st, 404)

        st, _, body = self.request('POST', '/v1/completions', b'not json',
                                   {'Content-Type': 'application/json',
                                    'Content-Length': '8'})
        self.assertEqual(st, 400)
        self.assertIn('JSON object', json.loads(body)['error']['message'])

        st, _, body = self.post_json('/v1/completions', [])
        self.assertEqual(st, 400)

        st, _, body = self.post_json('/v1/completions', {})
        self.assertEqual(st, 400)
        self.assertIn('invalid request', json.loads(body)['error']['message'])

        st, _, body = self.post_json('/v1/completions', {'prompt': ''})
        self.assertEqual(st, 400)
        self.assertIn('prompt must not be empty', json.loads(body)['error']['message'])

        st, _, body = self.post_json('/v1/chat/completions', {})
        self.assertEqual(st, 400)
        self.assertIn('invalid request', json.loads(body)['error']['message'])

    def test_malformed_http_requests(self):
        raw = self.raw_request(b'BAD\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 400'), raw[:80])
        self.assertIn(b'malformed request', raw)

        raw = self.raw_request(b'GET /health HTTP/1.1\r\nHost: x\r\n'
                               b'Content-Length: nope\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 400'), raw[:80])

        headers = b''.join(b'X%d: a\r\n' % i for i in range(300))
        raw = self.raw_request(b'GET /health HTTP/1.1\r\nHost: x\r\n' +
                               headers + b'\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 400'), raw[:80])

    def test_partial_request_does_not_block_health(self):
        with socket.create_connection(('127.0.0.1', self.port), timeout=5) as slow:
            slow.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: x\r\n')
            time.sleep(0.05)
            t0 = time.time()
            st, _, body = self.request('GET', '/health', timeout=2)
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(body), {'status': 'ok'})
            self.assertLess(time.time() - t0, 1.0)

    def test_oversized_request_is_rejected_without_blocking_health(self):
        huge_len = 5 * 1024 * 1024
        with socket.create_connection(('127.0.0.1', self.port), timeout=5) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: x\r\n'
                      b'Content-Type: application/json\r\n'
                      b'Content-Length: ' + str(huge_len).encode() + b'\r\n\r\n')
            s.settimeout(5)
            try:
                resp = s.recv(4096)
            except (ConnectionResetError, socket.timeout):
                resp = b''
            self.assertTrue(resp.startswith(b'HTTP/1.1 400') or resp == b'',
                            resp[:80])
        t0 = time.time()
        st, _, body = self.request('GET', '/health', timeout=2)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body), {'status': 'ok'})
        self.assertLess(time.time() - t0, 1.0)

    def test_oversized_prompt_is_rejected(self):
        st, _, body = self.post_json('/v1/completions', {
            'prompt': 'x' * (2 * 1024 * 1024 + 1024),
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 400)
        self.assertIn('prompt too large', json.loads(body)['error']['message'])

    def test_streaming_and_non_streaming_parity(self):
        req = {'prompt': 'Say hello', 'max_tokens': 4, 'temperature': 0}
        st, _, body = self.post_json('/v1/completions', req)
        self.assertEqual(st, 200)
        plain = json.loads(body)
        self.assertEqual(plain['object'], 'text_completion')
        self.assertEqual(plain['usage']['completion_tokens'],
                         plain['timings']['predicted_n'])
        self.assertGreater(plain['usage']['completion_tokens'], 0)

        req['stream'] = True
        st, ctype, body = self.post_json('/v1/completions', req)
        self.assertEqual(st, 200)
        self.assertEqual(ctype, 'text/event-stream')
        text = body.decode()
        self.assertTrue(text.endswith('data: [DONE]\n\n'))
        deltas = []
        final = None
        for frame in text.split('\n\n'):
            if not frame.startswith('data: '):
                continue
            payload = frame[len('data: '):]
            if payload == '[DONE]':
                continue
            obj = json.loads(payload)
            choice = obj['choices'][0]
            if choice.get('finish_reason') is None:
                deltas.append(choice['text'])
            else:
                final = obj
        self.assertIsNotNone(final)
        self.assertEqual(''.join(deltas), plain['choices'][0]['text'])
        self.assertIn('usage', final)
        self.assertIn('timings', final)
        self.assertEqual(final['usage']['completion_tokens'],
                         plain['usage']['completion_tokens'])

    def test_chat_tool_call_and_stop_sequence(self):
        st, _, body = self.post_json('/v1/completions', {
            'prompt': 'What is the capital of France? Answer in one word.',
            'max_tokens': 8, 'temperature': 0, 'stop': ['.']})
        self.assertEqual(st, 200)
        obj = json.loads(body)
        text = obj['choices'][0]['text']
        self.assertIn('Paris', text)
        self.assertNotIn('.', text)

        req = {
            'messages': [{'role': 'user', 'content': 'What is the weather in Paris?'}],
            'tools': [{
                'type': 'function',
                'function': {
                    'name': 'weather',
                    'description': 'Get the weather',
                    'parameters': {
                        'type': 'object',
                        'properties': {'city': {'type': 'string'}},
                        'required': ['city'],
                    },
                },
            }],
            'max_tokens': 64, 'temperature': 0,
        }
        st, _, body = self.post_json('/v1/chat/completions', req)
        self.assertEqual(st, 200)
        obj = json.loads(body)
        choice = obj['choices'][0]
        self.assertEqual(choice['finish_reason'], 'tool_calls')
        call = choice['message']['tool_calls'][0]
        self.assertEqual(call['function']['name'], 'weather')
        self.assertEqual(json.loads(call['function']['arguments']),
                         {'city': 'Paris'})

    def test_aborted_prefill_invalidates_prompt_cache(self):
        prefix = ('cache-invalidate-' + str(time.time_ns()) + ' ' +
                  'The quick brown fox jumps over the lazy dog.\n' * 20)
        st, _, body = self.post_json('/v1/completions', {
            'prompt': prefix, 'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200)

        # Send a mismatched request that resets the slot state, then half-close
        # so the server aborts at its first prefilling tick without replying.
        req = json.dumps({'prompt': 'zebra ' * 200, 'max_tokens': 2,
                          'temperature': 0}).encode()
        with socket.create_connection(('127.0.0.1', self.port), timeout=10) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: x\r\n'
                      b'Content-Type: application/json\r\n'
                      b'Content-Length: ' + str(len(req)).encode() +
                      b'\r\n\r\n' + req)
            s.shutdown(socket.SHUT_WR)
            s.settimeout(10)
            chunks = []
            while True:
                try:
                    b = s.recv(4096)
                except (socket.timeout, ConnectionResetError):
                    break
                if not b:
                    break
                chunks.append(b)
        self.assertEqual(b''.join(chunks), b'',
                         'aborted prefill should close without a response')

        st, _, body = self.post_json('/v1/completions', {
            'prompt': prefix + 'Again', 'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200)
        second = json.loads(body)
        self.assertEqual(second['timings']['cache_n'], 0,
                         'aborted prefill must not leave a usable prompt cache')

    def test_cached_prompt_suffix(self):
        prefix = 'The quick brown fox jumps over the lazy dog.\n' * 20
        st, _, body = self.post_json('/v1/completions', {
            'prompt': prefix, 'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200)
        first = json.loads(body)
        self.assertGreater(first['timings']['prompt_n'], 96)

        st, _, body = self.post_json('/v1/completions', {
            'prompt': prefix + 'Again', 'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200)
        second = json.loads(body)
        self.assertGreater(second['timings']['cache_n'], 96)
        self.assertEqual(second['timings']['prompt_n'],
                         second['usage']['prompt_tokens'] - second['timings']['cache_n'])
        self.assertGreater(second['timings']['prompt_n'], 0)

    def test_long_generation_invalidates_prompt_cache(self):
        prefix = (f'ring-wrap-{time.time_ns()} ' +
                  'The quick brown fox jumps over the lazy dog.\n' * 800)
        st, _, body = self.post_json('/tokenize', {'content': prefix})
        self.assertEqual(st, 200)
        self.assertGreater(len(json.loads(body)['tokens']), 8192)

        st, _, body = self.post_json('/v1/completions', {
            'prompt': prefix, 'max_tokens': 4, 'temperature': 0})
        self.assertEqual(st, 200)

        st, _, body = self.post_json('/v1/completions', {
            'prompt': prefix + 'Again', 'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200)
        second = json.loads(body)
        self.assertEqual(second['timings']['cache_n'], 0,
                         'generation past RING must not leave a usable prompt cache')

    def test_concurrent_packed_prompts(self):
        prompts = [
            ('alpha ' * 80) + str(i)
            for i in range(4)
        ]
        def ask(prompt):
            return self.post_json('/v1/completions', {
                'prompt': prompt, 'max_tokens': 2, 'temperature': 0})
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(ask, prompts))
        for st, _, body in results:
            self.assertEqual(st, 200)
            obj = json.loads(body)
            self.assertGreater(obj['usage']['completion_tokens'], 0)

    def test_packed_prefill_keeps_health_responsive(self):
        prompt = ('alpha ' * 900) + 'x'
        req_obj = {'prompt': prompt, 'max_tokens': 2, 'temperature': 0}
        st, _, single_body = self.post_json('/v1/completions', req_obj)
        self.assertEqual(st, 200)
        single_text = json.loads(single_body)['choices'][0]['text']
        body = json.dumps(req_obj).encode()
        req = (b'POST /v1/completions HTTP/1.1\r\nHost: x\r\n'
               b'Content-Type: application/json\r\n'
               b'Content-Length: ' + str(len(body)).encode() +
               b'\r\nConnection: close\r\n\r\n' + body)
        socks = [socket.create_connection(('127.0.0.1', self.port), timeout=5)
                 for _ in range(2)]
        results = []

        def read_resp(sock):
            chunks = []
            sock.settimeout(30)
            while True:
                try:
                    b = sock.recv(65536)
                except socket.timeout:
                    break
                if not b:
                    break
                chunks.append(b)
            results.append(b''.join(chunks))

        try:
            # Both complete requests are already queued on the server before
            # it wakes, so they enter the same packed-prefill burst.
            for sock in socks:
                sock.sendall(req)
            threads = [threading.Thread(target=read_resp, args=(sock,))
                       for sock in socks]
            for th in threads:
                th.start()
            time.sleep(0.005)
            latencies = []
            while any(th.is_alive() for th in threads):
                t0 = time.time()
                st, _, health = self.request('GET', '/health', timeout=5)
                dt = time.time() - t0
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(health), {'status': 'ok'})
                latencies.append(dt)
                time.sleep(0.01)
            for th in threads:
                th.join()
        finally:
            for sock in socks:
                sock.close()
        self.assertEqual(len(results), 2)
        for raw in results:
            self.assertTrue(raw.startswith(b'HTTP/1.1 200'), raw[:80])
            packed = json.loads(raw.split(b'\r\n\r\n', 1)[1])
            self.assertEqual(packed['choices'][0]['text'], single_text)
        self.assertTrue(latencies)
        self.assertLess(max(latencies), 0.5)

    def test_busy_packed_prefill_overlaps_active_decode(self):
        prompt = ('omega ' * 1900) + 'x'
        st, _, _ = self.post_json('/v1/completions', {
            'prompt': prompt, 'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200)

        active_req = json.dumps({'prompt': 'Count slowly.', 'max_tokens': 1024,
                                 'temperature': 0, 'stream': True}).encode()
        s = socket.create_connection(('127.0.0.1', self.port), timeout=10)
        try:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: x\r\n'
                      b'Content-Type: application/json\r\n'
                      b'Content-Length: ' + str(len(active_req)).encode() +
                      b'\r\n\r\n' + active_req)
            s.settimeout(10)
            buf = b''
            deadline = time.time() + 10
            while b'data:' not in buf and time.time() < deadline:
                chunk = s.recv(4096)
                self.assertTrue(chunk, 'active stream closed before first token')
                buf += chunk
            self.assertIn(b'data:', buf)

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(self.post_json, '/v1/completions', {
                    'prompt': prompt, 'max_tokens': 1, 'temperature': 0})
                latencies = []
                while not fut.done():
                    t0 = time.time()
                    st, _, health = self.request('GET', '/health', timeout=5)
                    dt = time.time() - t0
                    self.assertEqual(st, 200)
                    self.assertEqual(json.loads(health), {'status': 'ok'})
                    latencies.append(dt)
                    time.sleep(0.01)
                st, _, body = fut.result(timeout=60)
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(body)['usage']['completion_tokens'], 1)
            self.assertTrue(latencies)
            self.assertLess(max(latencies), 0.35,
                            'busy packed prefill must not stall active decode/health')
        finally:
            s.close()

    def test_chat_tool_call_streaming(self):
        req = {
            'messages': [{'role': 'user', 'content': 'What is the weather in Paris?'}],
            'tools': [{
                'type': 'function',
                'function': {
                    'name': 'weather',
                    'description': 'Get the weather',
                    'parameters': {
                        'type': 'object',
                        'properties': {'city': {'type': 'string'}},
                        'required': ['city'],
                    },
                },
            }],
            'max_tokens': 64, 'temperature': 0, 'stream': True,
        }
        st, ctype, body = self.post_json('/v1/chat/completions', req)
        self.assertEqual(st, 200)
        self.assertEqual(ctype, 'text/event-stream')
        calls = []
        finish = None
        for frame in body.decode().split('\n\n'):
            if not frame.startswith('data: '):
                continue
            payload = frame[len('data: '):]
            if payload == '[DONE]':
                continue
            obj = json.loads(payload)
            choice = obj['choices'][0]
            if choice.get('finish_reason') is not None:
                finish = choice['finish_reason']
            elif choice.get('delta', {}).get('tool_calls'):
                calls.extend(choice['delta']['tool_calls'])
        self.assertEqual(finish, 'tool_calls')
        self.assertEqual(calls[0]['function']['name'], 'weather')
        self.assertEqual(json.loads(calls[0]['function']['arguments']),
                         {'city': 'Paris'})

    def test_penalties_with_long_repeat_window(self):
        st, _, body = self.post_json('/v1/completions', {
            'prompt': 'Say hello', 'max_tokens': 4, 'temperature': 0,
            'repeat_penalty': 1.2, 'repeat_last_n': 128,
            'frequency_penalty': 0.1, 'presence_penalty': 0.1})
        self.assertEqual(st, 200)
        obj = json.loads(body)
        self.assertGreater(obj['usage']['completion_tokens'], 0)

    def test_aborted_stream_cleans_up(self):
        req = json.dumps({'prompt': 'Write a long paragraph.',
                          'max_tokens': 256, 'temperature': 0, 'stream': True}).encode()
        with socket.create_connection(('127.0.0.1', self.port), timeout=10) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: x\r\n'
                      b'Content-Type: application/json\r\n'
                      b'Content-Length: ' + str(len(req)).encode() + b'\r\n\r\n' + req)
            s.settimeout(10)
            first = s.recv(4096)
            self.assertTrue(first.startswith(b'HTTP/1.1 200'), first[:80])
        t0 = time.time()
        st, _, body = self.request('GET', '/health', timeout=5)
        elapsed = time.time() - t0
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body), {'status': 'ok'})
        self.assertLess(elapsed, 2.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
