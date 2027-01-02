#!/usr/bin/env python3
"""Live socket-level checks for the multi-slot HTTP/SSE server.

Run with VEIN_TEST_HOST pointing at a built blood-host binary. Model paths
default to the local Qwen4 shard layout and can be overridden with
VEIN_TEST_SHARD1, VEIN_TEST_SHARD2, and VEIN_TEST_DFLASH.
"""
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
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


def json_request(obj):
    body = json.dumps(obj)
    return body, {'Content-Type': 'application/json',
                  'Content-Length': str(len(body))}


def sse_frames(body):
    frames = []
    for frame in body.decode().split('\n\n'):
        if not frame.strip():
            continue
        event = None
        data = None
        for line in frame.split('\n'):
            if line.startswith('event: '):
                event = line[len('event: '):]
            elif line.startswith('data: '):
                payload = line[len('data: '):]
                data = payload if payload == '[DONE]' else json.loads(payload)
        frames.append((event, data))
    return frames


def parse_anthropic_sse_body(body):
    events = []
    for event, data in sse_frames(body):
        assert event is not None, body
        assert data is not None, body
        events.append((event, data))
    return events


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
        cls.cache_dir = tempfile.mkdtemp(prefix='vein-server-cache-')
        env = dict(os.environ)
        env['VEIN_PROMPT_CACHE_DIR'] = cls.cache_dir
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
        cache_dir = getattr(cls, 'cache_dir', None)
        if cache_dir:
            shutil.rmtree(cache_dir, ignore_errors=True)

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
        body, headers = json_request(obj)
        return self.request('POST', path, body, headers, timeout=timeout)

    def assert_timings(self, obj):
        """Check the llama.cpp timing object a client needs to split its wall time.

        Every field must be present and the counts must agree with usage, so a
        server that reports its speed without saying what it measured fails here.
        """
        timings = obj['timings']
        for key in ('cache_n', 'prompt_n', 'prompt_ms', 'prompt_per_second',
                    'predicted_n', 'predicted_ms', 'predicted_per_second'):
            self.assertIn(key, timings)
        self.assertEqual(timings['prompt_n'],
                         obj['usage']['prompt_tokens'] - timings['cache_n'])
        self.assertGreaterEqual(timings['prompt_n'], 0)
        self.assertGreater(timings['predicted_n'], 0)
        self.assertGreater(timings['predicted_ms'], 0)
        self.assertGreater(timings['predicted_per_second'], 0)
        if timings['prompt_n'] == 0:
            # A fully cached prompt evaluated nothing, so its rate is reported as
            # 0 instead of dividing by a clock that measured no work.
            self.assertEqual(timings['prompt_per_second'], 0)
        else:
            self.assertGreater(timings['prompt_ms'], 0)
            self.assertGreater(timings['prompt_per_second'], 0)

    def host_header(self):
        return f'127.0.0.1:{self.port}'.encode()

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
        self.assertIn('created', models['data'][0])
        self.assertEqual(models['data'][0]['owned_by'], 'vein')

        st, _, body = self.request('GET', '/props')
        self.assertEqual(st, 200)
        props = json.loads(body)
        self.assertGreaterEqual(props['total_slots'], 1)
        self.assertEqual(props['model_path'], 'qwen4')
        self.assertIn('chat_template', props)

        st, _, body = self.request('GET', '/slots')
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body), [])

        st, _, body = self.post_json('/tokenize', {'content': 'hello'})
        self.assertEqual(st, 200)
        toks = json.loads(body)['tokens']
        self.assertTrue(toks and all(isinstance(t, int) for t in toks))

        st, _, body = self.post_json('/tokenize', {'content': '<|im_start|>hello'})
        self.assertEqual(st, 200)
        toks_special = json.loads(body)['tokens']
        st, _, body = self.post_json('/tokenize', {'content': '<|im_start|>hello',
                                                   'parse_special': False})
        self.assertEqual(st, 200)
        toks_plain = json.loads(body)['tokens']
        self.assertNotEqual(toks_special, toks_plain)

        for bad, message in (({}, 'missing content'),
                             ({'content': 123}, 'must be a string')):
            st, _, body = self.post_json('/tokenize', bad)
            self.assertEqual(st, 400)
            self.assertIn(message, json.loads(body)['error']['message'])
        st, _, body = self.request('POST', '/tokenize', b'not json',
                                   {'Content-Type': 'application/json',
                                    'Content-Length': '8'})
        self.assertEqual(st, 400)
        self.assertIn('malformed JSON', json.loads(body)['error']['message'])

    def test_access_controls(self):
        # DNS-rebinding Host values are refused, even on static endpoints.
        raw = self.raw_request(
            b'GET /health HTTP/1.1\r\nHost: evil.test\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 403'), raw[:80])
        self.assertIn(b'Host header', raw)

        st, _, body = self.request('GET', '/health',
                                   headers={'Host': f'localhost:{self.port}'})
        self.assertEqual(st, 200)

        # Cross-origin browser requests are refused unless loopback.
        raw = self.raw_request(
            b'GET /health HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nOrigin: https://evil.test\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 403'), raw[:80])
        self.assertIn(b'Origin', raw)

        raw = self.raw_request(
            b'GET /health HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nOrigin: http://' + self.host_header() + b'\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 200'), raw[:80])

        # POSTs must be JSON.
        body = b'{"prompt":"x","max_tokens":1}'
        raw = self.raw_request(
            b'POST /v1/completions HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nContent-Type: text/plain\r\nContent-Length: ' +
            str(len(body)).encode() + b'\r\n\r\n' + body)
        self.assertTrue(raw.startswith(b'HTTP/1.1 415'), raw[:80])
        self.assertIn(b'Content-Type', raw)

        st, _, _ = self.request(
            'POST', '/v1/completions',
            body=b'{"prompt":"x","max_tokens":1}',
            headers={'Host': f'127.0.0.1:{self.port}',
                     'Content-Type': 'application/json; charset=utf-8',
                     'Content-Length': str(len(body))})
        self.assertEqual(st, 200)

    def test_cors_loopback_origin_and_preflight(self):
        raw = self.raw_request(
            b'OPTIONS /v1/messages HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nOrigin: http://localhost:3000\r\n'
            b'Access-Control-Request-Method: POST\r\n'
            b'Access-Control-Request-Headers: content-type, x-api-key\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 204 No Content'), raw[:80])
        self.assertIn(b'Access-Control-Allow-Origin: http://localhost:3000', raw)
        self.assertIn(b'Vary: Origin', raw)
        self.assertIn(b'Access-Control-Allow-Methods: GET, POST, OPTIONS', raw)
        self.assertIn(b'Access-Control-Allow-Headers: content-type, x-api-key', raw)

        raw = self.raw_request(
            b'GET /health HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nOrigin: http://127.0.0.1:5173\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 200 OK'), raw[:80])
        self.assertIn(b'Access-Control-Allow-Origin: http://127.0.0.1:5173', raw)
        self.assertIn(b'Vary: Origin', raw)

        # Non-loopback origins are still refused and never reflected.
        raw = self.raw_request(
            b'OPTIONS /v1/messages HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nOrigin: https://evil.test\r\n'
            b'Access-Control-Request-Method: POST\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 403'), raw[:80])
        self.assertNotIn(b'Access-Control-Allow-Origin', raw)

        # Non-JSON media types with a JSON prefix are rejected.
        raw = self.raw_request(
            b'POST /v1/messages HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nContent-Type: application/json-patch+json\r\n'
            b'Content-Length: 2\r\n\r\n{}')
        self.assertTrue(raw.startswith(b'HTTP/1.1 415'), raw[:80])
        self.assertIn(b'"type":"error","error":{"type":"invalid_request_error"',
                      raw)

    def test_http_errors(self):
        st, _, body = self.request('GET', '/v1/completions')
        self.assertEqual(st, 405)
        self.assertIn('method not allowed', json.loads(body)['error']['message'])

        st, _, body = self.request('POST', '/health', b'{}',
                                   {'Content-Type': 'application/json',
                                    'Content-Length': '2'})
        self.assertEqual(st, 405)
        self.assertEqual(json.loads(body)['error']['message'], 'method not allowed')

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

        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'Hi'}],
            'tool_choice': 'bogus'})
        self.assertEqual(st, 400)
        self.assertIn('invalid request', json.loads(body)['error']['message'])

        raw = self.raw_request(
            b'GET /tokenize HTTP/1.1\r\nHost: ' + self.host_header() + b'\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 405 Method Not Allowed'), raw[:80])
        self.assertIn(b'Allow: POST, OPTIONS', raw)
        raw = self.raw_request(
            b'POST /health HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}')
        self.assertTrue(raw.startswith(b'HTTP/1.1 405 Method Not Allowed'), raw[:80])
        self.assertIn(b'Allow: GET, HEAD, OPTIONS', raw)

    def test_malformed_http_requests(self):
        raw = self.raw_request(b'BAD\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 400'), raw[:80])
        self.assertIn(b'malformed request', raw)

        raw = self.raw_request(b'GET /health HTTP/1.1\r\nHost: ' +
                               self.host_header() +
                               b'\r\nContent-Length: nope\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 400'), raw[:80])

        headers = b''.join(b'X%d: a\r\n' % i for i in range(300))
        raw = self.raw_request(b'GET /health HTTP/1.1\r\nHost: ' +
                               self.host_header() + b'\r\n' +
                               headers + b'\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 400'), raw[:80])

    def test_partial_request_does_not_block_health(self):
        with socket.create_connection(('127.0.0.1', self.port), timeout=5) as slow:
            slow.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                         self.host_header() + b'\r\n')
            time.sleep(0.05)
            t0 = time.time()
            st, _, body = self.request('GET', '/health', timeout=2)
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(body), {'status': 'ok'})
            self.assertLess(time.time() - t0, 1.0)

    def test_oversized_request_is_rejected_without_blocking_health(self):
        huge_len = 5 * 1024 * 1024
        with socket.create_connection(('127.0.0.1', self.port), timeout=5) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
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
        self.assert_timings(plain)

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
        self.assert_timings(final)

    def test_linux_route_aliases(self):
        req = {'prompt': 'Say hello', 'max_tokens': 2, 'temperature': 0}
        st, _, base_body = self.post_json('/v1/completions', req)
        self.assertEqual(st, 200)
        base = json.loads(base_body)
        for path in ('/completion', '/v1/completion'):
            st, _, body = self.post_json(path, req)
            self.assertEqual(st, 200, path)
            got = json.loads(body)
            self.assertEqual(got['choices'][0]['text'], base['choices'][0]['text'], path)
            self.assertEqual(got['object'], 'text_completion', path)

        chat = {'messages': [{'role': 'user', 'content': 'Say hello'}],
                'max_tokens': 2, 'temperature': 0}
        st, _, base_chat = self.post_json('/v1/chat/completions', chat)
        self.assertEqual(st, 200)
        st, _, alias_chat = self.post_json('/chat/completions', chat)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(alias_chat)['choices'][0]['message']['content'],
                         json.loads(base_chat)['choices'][0]['message']['content'])

        raw = self.raw_request(
            b'OPTIONS /completion HTTP/1.1\r\nHost: ' + self.host_header() +
            b'\r\nOrigin: http://localhost:3000\r\n'
            b'Access-Control-Request-Method: POST\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 204 No Content'), raw[:80])
        self.assertIn(b'Access-Control-Allow-Origin: http://localhost:3000', raw)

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
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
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
        req = (b'POST /v1/completions HTTP/1.1\r\nHost: ' +
               self.host_header() +
               b'\r\nContent-Type: application/json\r\n'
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
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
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

    @staticmethod
    def parse_anthropic_sse(body):
        return parse_anthropic_sse_body(body)

    def test_anthropic_count_tokens(self):
        st, _, body = self.post_json('/v1/messages/count_tokens', {
            'model': 'qwen4',
            'messages': [{'role': 'user', 'content': 'Hello world'}],
        })
        self.assertEqual(st, 200)
        obj = json.loads(body)
        self.assertGreater(obj['input_tokens'], 0)

        st, _, body = self.post_json('/v1/messages/count_tokens', {
            'model': 'qwen4',
            'messages': [{'role': 'user', 'content': [
                {'type': 'image', 'source': {'type': 'base64', 'data': ''}}]}],
        })
        self.assertEqual(st, 400)
        err = json.loads(body)
        self.assertEqual(err['type'], 'error')
        self.assertEqual(err['error']['type'], 'invalid_request_error')
        self.assertIn('invalid Anthropic request', err['error']['message'])

    def test_anthropic_messages_and_streaming_parity(self):
        req = {
            'model': 'qwen4', 'max_tokens': 8, 'temperature': 0,
            'messages': [{'role': 'user',
                          'content': 'What is 2+2? Answer with just the number.'}],
        }
        st, ctype, body = self.post_json('/v1/messages', req)
        self.assertEqual(st, 200)
        self.assertEqual(ctype, 'application/json')
        obj = json.loads(body)
        self.assertEqual(obj['type'], 'message')
        self.assertEqual(obj['role'], 'assistant')
        self.assertEqual(obj['model'], 'qwen4')
        self.assertIsInstance(obj['content'], list)
        text = ''.join(b['text'] for b in obj['content'] if b['type'] == 'text')
        self.assertIn('4', text)
        self.assertIn(obj['stop_reason'], ('end_turn', 'max_tokens'))
        self.assertGreater(obj['usage']['input_tokens'], 0)
        self.assertGreater(obj['usage']['output_tokens'], 0)

        req['stream'] = True
        st, ctype, body = self.post_json('/v1/messages', req)
        self.assertEqual(st, 200)
        self.assertEqual(ctype, 'text/event-stream')
        events = self.parse_anthropic_sse(body)
        self.assertEqual(events[0][0], 'message_start')
        self.assertEqual(events[-1][0], 'message_stop')
        deltas = ''.join(
            ev['delta'].get('text', '')
            for name, ev in events
            if name == 'content_block_delta'
            and ev['delta'].get('type') == 'text_delta')
        self.assertEqual(deltas, text)
        message_delta = [ev for name, ev in events if name == 'message_delta'][0]
        self.assertEqual(message_delta['delta']['stop_reason'], obj['stop_reason'])
        self.assertEqual(message_delta['usage']['output_tokens'],
                         obj['usage']['output_tokens'])
        self.assertTrue(any(name == 'content_block_start' and
                            ev['content_block']['type'] == 'text'
                            for name, ev in events))

    def test_anthropic_streaming_starts_before_finish(self):
        body = json.dumps({
            'model': 'qwen4', 'max_tokens': 512, 'temperature': 0,
            'stream': True,
            'messages': [{'role': 'user',
                          'content': 'List the integers from 1 to 300, separated by commas.'}],
        }).encode()
        with socket.create_connection(('127.0.0.1', self.port), timeout=10) as s:
            s.sendall(b'POST /v1/messages HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
                      b'Content-Length: ' + str(len(body)).encode() +
                      b'\r\n\r\n' + body)
            s.settimeout(5)
            first = b''
            deadline = time.time() + 5.0
            while b'message_start' not in first and time.time() < deadline:
                chunk = s.recv(4096)
                if not chunk:
                    break
                first += chunk
            self.assertIn(b'message_start', first)
            # A buffered response would have delivered the whole stream at
            # once; the real-time path must not have finished here yet.
            self.assertNotIn(b'message_stop', first)
            rest = b''
            while b'message_stop' not in rest:
                chunk = s.recv(4096)
                if not chunk:
                    break
                rest += chunk
            all_events = self.parse_anthropic_sse(first + rest)
        self.assertEqual(all_events[0][0], 'message_start')
        self.assertEqual(all_events[-1][0], 'message_stop')

    def test_anthropic_stop_sequences(self):
        st, _, body = self.post_json('/v1/messages', {
            'model': 'qwen4', 'max_tokens': 32, 'temperature': 0,
            'stop_sequences': ['.'],
            'messages': [{'role': 'user',
                          'content': 'What is the capital of France? Answer in a full sentence.'}],
        })
        self.assertEqual(st, 200)
        obj = json.loads(body)
        text = ''.join(b['text'] for b in obj['content'] if b['type'] == 'text')
        self.assertIn('Paris', text)
        self.assertNotIn('.', text)
        self.assertEqual(obj['stop_reason'], 'stop_sequence')
        self.assertEqual(obj['stop_sequence'], '.')

    def test_anthropic_tool_use_and_streaming(self):
        tools = [{
            'name': 'weather',
            'description': 'Get the weather',
            'input_schema': {
                'type': 'object',
                'properties': {'city': {'type': 'string'}},
                'required': ['city'],
            },
        }]
        req = {
            'model': 'qwen4', 'max_tokens': 64, 'temperature': 0,
            'messages': [{'role': 'user',
                          'content': 'What is the weather in Paris?'}],
            'tools': tools,
        }
        st, _, body = self.post_json('/v1/messages', req)
        self.assertEqual(st, 200)
        obj = json.loads(body)
        self.assertEqual(obj['stop_reason'], 'tool_use')
        blocks = [b for b in obj['content'] if b['type'] == 'tool_use']
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]['name'], 'weather')
        self.assertEqual(blocks[0]['input'], {'city': 'Paris'})

        req['stream'] = True
        st, ctype, body = self.post_json('/v1/messages', req)
        self.assertEqual(st, 200)
        self.assertEqual(ctype, 'text/event-stream')
        events = self.parse_anthropic_sse(body)
        self.assertEqual(events[0][0], 'message_start')
        self.assertEqual(events[-1][0], 'message_stop')
        message_delta = [ev for name, ev in events if name == 'message_delta'][0]
        self.assertEqual(message_delta['delta']['stop_reason'], 'tool_use')
        starts = [ev for name, ev in events
                  if name == 'content_block_start'
                  and ev['content_block']['type'] == 'tool_use']
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]['content_block']['name'], 'weather')
        idx = starts[0]['index']
        partial = ''.join(
            ev['delta'].get('partial_json', '')
            for name, ev in events
            if name == 'content_block_delta' and ev['index'] == idx
            and ev['delta'].get('type') == 'input_json_delta')
        self.assertEqual(json.loads(partial), {'city': 'Paris'})

    def test_penalties_with_long_repeat_window(self):
        st, _, body = self.post_json('/v1/completions', {
            'prompt': 'Say hello', 'max_tokens': 4, 'temperature': 0,
            'repeat_penalty': 1.2, 'repeat_last_n': 128,
            'frequency_penalty': 0.1, 'presence_penalty': 0.1})
        self.assertEqual(st, 200)
        obj = json.loads(body)
        self.assertGreater(obj['usage']['completion_tokens'], 0)

    def test_response_headers_and_request_id(self):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        try:
            conn.request('GET', '/health', headers={
                'Host': f'127.0.0.1:{self.port}',
                'Origin': 'http://localhost:3000',
                'X-Request-Id': 'req-123'})
            r = conn.getresponse()
            body = r.read()
            self.assertEqual(r.status, 200)
            self.assertEqual(r.getheader('Content-Type'), 'application/json')
            self.assertEqual(r.getheader('Cache-Control'), 'no-store')
            self.assertEqual(r.getheader('Content-Length'), str(len(body)))
            self.assertEqual(r.getheader('Connection'), 'close')
            self.assertEqual(r.getheader('X-Request-Id'), 'req-123')
            self.assertEqual(r.getheader('Access-Control-Allow-Origin'),
                             'http://localhost:3000')
            self.assertEqual(r.getheader('Vary'), 'Origin')
        finally:
            conn.close()

        long_id = 'a' * 129
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        try:
            conn.request('GET', '/health', headers={
                'Host': f'127.0.0.1:{self.port}', 'X-Request-Id': long_id})
            r = conn.getresponse()
            r.read()
            self.assertIsNone(r.getheader('X-Request-Id'))
        finally:
            conn.close()

        tok_body, tok_hdrs = json_request({'content': 'hello'})
        tok_hdrs.update({'Host': f'127.0.0.1:{self.port}',
                         'Origin': 'http://127.0.0.1:5173',
                         'X-Request-Id': 'tok-1'})
        st, _, body = self.request('POST', '/tokenize', body=tok_body,
                                   headers=tok_hdrs)
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(body)['tokens'])

        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        try:
            body, hdrs = json_request({
                'prompt': 'Say hello', 'max_tokens': 4,
                'temperature': 0, 'stream': True})
            hdrs.update({'Host': f'127.0.0.1:{self.port}',
                         'Origin': 'http://localhost:3000',
                         'X-Request-Id': 'sse-1'})
            conn.request('POST', '/v1/completions', body=body, headers=hdrs)
            r = conn.getresponse()
            data = r.read()
            self.assertEqual(r.status, 200)
            self.assertEqual(r.getheader('Content-Type'), 'text/event-stream')
            self.assertEqual(r.getheader('Cache-Control'), 'no-store')
            self.assertEqual(r.getheader('X-Request-Id'), 'sse-1')
            self.assertEqual(r.getheader('Access-Control-Allow-Origin'),
                             'http://localhost:3000')
            self.assertEqual(r.getheader('Vary'), 'Origin')
            self.assertEqual(r.getheader('Connection'), 'close')
            self.assertTrue(data.endswith(b'data: [DONE]\n\n'))
        finally:
            conn.close()

    def test_linux_head_and_options_routes(self):
        for path in ('/health', '/v1/models', '/props', '/slots'):
            st, ctype, get_body = self.request('GET', path)
            self.assertEqual(st, 200)
            self.assertEqual(ctype, 'application/json')
            conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
            try:
                conn.request('HEAD', path, headers={'Host': f'127.0.0.1:{self.port}'})
                r = conn.getresponse()
                head_body = r.read()
                self.assertEqual(r.status, 200)
                self.assertEqual(head_body, b'')
                self.assertEqual(r.getheader('Content-Length'), str(len(get_body)))
                self.assertEqual(r.getheader('Content-Type'), 'application/json')
                self.assertEqual(r.getheader('Cache-Control'), 'no-store')
                self.assertEqual(r.getheader('Connection'), 'close')
            finally:
                conn.close()
        st, _, _ = self.request('HEAD', '/tokenize',
                                headers={'Host': f'127.0.0.1:{self.port}'})
        self.assertEqual(st, 405)
        raw = self.raw_request(
            b'HEAD /tokenize HTTP/1.1\r\nHost: ' + self.host_header() + b'\r\n\r\n')
        self.assertTrue(raw.startswith(b'HTTP/1.1 405 Method Not Allowed'), raw[:80])
        self.assertIn(b'Allow: POST, OPTIONS', raw)
        for path in ('/health', '/v1/models', '/props', '/slots', '/tokenize'):
            raw = self.raw_request(
                b'OPTIONS ' + path.encode() + b' HTTP/1.1\r\nHost: ' +
                self.host_header() +
                b'\r\nOrigin: http://localhost:3000\r\n'
                b'Access-Control-Request-Method: POST\r\n'
                b'Access-Control-Request-Headers: x-custom, content-type\r\n\r\n')
            self.assertTrue(raw.startswith(b'HTTP/1.1 204 No Content'), raw[:80])
            self.assertIn(b'Access-Control-Allow-Origin: http://localhost:3000', raw)
            self.assertIn(b'Vary: Origin', raw)
            self.assertIn(b'Access-Control-Allow-Methods: GET, POST, OPTIONS', raw)
            self.assertIn(b'Access-Control-Allow-Headers: x-custom, content-type', raw)
            self.assertIn(b'Access-Control-Max-Age: 600', raw)
            self.assertIn(b'Content-Length: 0', raw)

    def test_linux_slots_reports_active_request(self):
        req = json.dumps({'prompt': 'Write a long paragraph.',
                          'max_tokens': 256, 'temperature': 0,
                          'stream': True}).encode()
        with socket.create_connection(('127.0.0.1', self.port), timeout=30) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
                      b'X-Request-Id: slots-1\r\n'
                      b'Content-Length: ' + str(len(req)).encode() +
                      b'\r\n\r\n' + req)
            s.settimeout(30)
            first = b''
            while b'data: ' not in first:
                chunk = s.recv(4096)
                if not chunk:
                    break
                first += chunk
            self.assertTrue(first.startswith(b'HTTP/1.1 200'), first[:80])
            st, ctype, body = self.request('GET', '/slots', timeout=10)
            self.assertEqual(st, 200)
            self.assertEqual(ctype, 'application/json')
            slots = json.loads(body)
            self.assertGreaterEqual(len(slots), 1)
            active = [x for x in slots if x.get('request_id') == 'slots-1']
            self.assertEqual(len(active), 1, slots)
            slot = active[0]
            self.assertEqual(slot['state'], 'processing')
            self.assertTrue(slot['is_processing'])
            self.assertTrue(slot['stream'])
            self.assertGreater(slot['n_prompt_tokens'], 0)
            self.assertGreaterEqual(slot['n_past'], slot['n_prompt_tokens'])
        deadline = time.time() + 10
        while time.time() < deadline:
            st, _, body = self.request('GET', '/slots', timeout=5)
            if st == 200 and json.loads(body) == []:
                break
            time.sleep(0.1)
        self.assertEqual(json.loads(body), [])

    def test_pinned_prefix_slots_reuse_shared_system_prompt(self):
        marker = 'pinned-system-' + str(time.time_ns())
        system = marker + ' ' + ('Keep this shared instruction. ' * 36)
        # Warm up the shared system prefix without the assistant generation prompt.
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system}],
            'add_generation_prompt': False,
            'enable_thinking': False,
            'max_tokens': 1,
            'temperature': 0,
            'pin_prefix': True,
        })
        self.assertEqual(st, 200, body[:300])
        warm = json.loads(body)
        prefix_n = warm['usage']['prompt_tokens']
        self.assertGreater(prefix_n, 100)
        st, _, body = self.request('GET', '/slots', timeout=5)
        self.assertEqual(st, 200)
        pinned = [s for s in json.loads(body) if s.get('pinned')]
        self.assertEqual(len(pinned), 1)
        self.assertEqual(pinned[0]['state'], 'pinned')
        self.assertEqual(pinned[0]['n_prompt_tokens'], prefix_n)
        # Pin requires a one-token warmup.
        st, _, body = self.post_json('/v1/completions', {
            'prompt': 'hello', 'max_tokens': 2, 'pin_prefix': True})
        self.assertEqual(st, 400)
        # Two concurrent agent prompts share the pinned system prefix.
        def ask(user):
            return self.post_json('/v1/chat/completions', {
                'messages': [
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': user},
                ],
                'enable_thinking': False,
                'max_tokens': 4,
                'temperature': 0,
            })
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(ask, ['First question', 'Second question']))
        for st, _, body in results:
            self.assertEqual(st, 200, body[:300])
            r = json.loads(body)
            self.assertEqual(r['timings']['cache_n'], prefix_n)
            self.assertEqual(r['timings']['prompt_n'],
                             r['usage']['prompt_tokens'] - prefix_n)
            self.assertLess(r['timings']['prompt_n'],
                            r['usage']['prompt_tokens'])
        st, _, body = self.post_json('/slots/unpin', {})
        self.assertEqual(st, 200)
        self.assertGreaterEqual(json.loads(body)['unpinned'], 1)
        st, _, body = self.request('GET', '/slots', timeout=5)
        self.assertEqual(json.loads(body), [])

    def test_cache_prompt_false_matches_warm_extension(self):
        marker = 'cold-warm-' + str(time.time_ns())
        prefix = marker + ' ' + ('The quick brown fox jumps over the lazy dog.\n' * 24)
        prompt = prefix + ' Again'
        st, _, body = self.post_json('/v1/completions', {
            'prompt': prompt, 'max_tokens': 1, 'temperature': 0,
            'cache_prompt': False})
        self.assertEqual(st, 200, body[:300])
        cold = json.loads(body)
        self.assertEqual(cold['timings']['cache_n'], 0)
        self.assertEqual(cold['timings']['prompt_n'],
                         cold['usage']['prompt_tokens'])
        cold_text = cold['choices'][0]['text']
        st, _, body = self.post_json('/v1/completions', {
            'prompt': prefix, 'max_tokens': 1, 'pin_prefix': True,
            'cache_prompt': False})
        self.assertEqual(st, 400)
        st, _, body = self.post_json('/v1/completions', {
            'prompt': prefix, 'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:300])
        prefix_n = json.loads(body)['usage']['prompt_tokens']
        st, _, body = self.post_json('/v1/completions', {
            'prompt': prompt, 'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:300])
        warm = json.loads(body)
        self.assertEqual(warm['timings']['cache_n'], prefix_n)
        self.assertEqual(warm['timings']['prompt_n'],
                         warm['usage']['prompt_tokens'] - prefix_n)
        self.assertLess(warm['timings']['prompt_n'],
                        warm['usage']['prompt_tokens'])
        self.assertEqual(warm['choices'][0]['text'], cold_text)

    def test_shared_prefix_donor_reuse(self):
        prefix = ('shared-donor-' + str(time.time_ns()) + ' ' +
                  'The quick brown fox jumps over the lazy dog.\n' * 24)
        req_a = json.dumps({'prompt': prefix, 'max_tokens': 256,
                            'temperature': 0, 'stream': True}).encode()
        with socket.create_connection(('127.0.0.1', self.port), timeout=30) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
                      b'Content-Length: ' + str(len(req_a)).encode() +
                      b'\r\n\r\n' + req_a)
            s.settimeout(30)
            first = b''
            while b'data: ' not in first:
                chunk = s.recv(4096)
                if not chunk:
                    break
                first += chunk
            self.assertTrue(first.startswith(b'HTTP/1.1 200'), first[:80])
            # While the donor slot is still decoding, ask for a prompt that
            # extends the donor's prompt. The second slot must reuse the
            # donor's prompt state instead of prefilling the shared prefix.
            st, _, body = self.post_json('/v1/completions', {
                'prompt': prefix + ' Again', 'max_tokens': 1,
                'temperature': 0})
            self.assertEqual(st, 200)
            ext = json.loads(body)
            self.assertGreater(ext['timings']['cache_n'], 100)
            self.assertEqual(ext['timings']['cache_n'],
                             ext['usage']['prompt_tokens'] -
                             ext['timings']['prompt_n'])
            self.assertLess(ext['timings']['prompt_n'],
                            ext['usage']['prompt_tokens'])
            # An exact prompt match copies the donor's saved logits too.
            st, _, body = self.post_json('/v1/completions', {
                'prompt': prefix, 'max_tokens': 1, 'temperature': 0})
            self.assertEqual(st, 200)
            exact = json.loads(body)
            self.assertEqual(exact['timings']['prompt_n'], 0)
            self.assertEqual(exact['timings']['cache_n'],
                             exact['usage']['prompt_tokens'])
            self.assertTrue(exact['choices'][0]['text'])
        # Let the donor finish and ensure the slots are reusable.
        st, _, body = self.post_json('/v1/completions', {
            'prompt': 'Say hello', 'max_tokens': 2, 'temperature': 0})
        self.assertEqual(st, 200)

    def test_shared_system_prefix_branch(self):
        system = ('shared-system-' + str(time.time_ns()) + ' ' +
                  'Keep answers short and factual. ' * 30)
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': 'Say one word.'}],
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        first = json.loads(body)
        self.assertGreater(first['usage']['prompt_tokens'], 96)
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': 'Name a color.'}],
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        branch = json.loads(body)
        self.assertGreater(branch['timings']['cache_n'], 0)
        self.assertLess(branch['timings']['cache_n'],
                        branch['usage']['prompt_tokens'])
        self.assertEqual(branch['timings']['cache_n'],
                         branch['usage']['prompt_tokens'] -
                         branch['timings']['prompt_n'])
        # The exact system-only prompt should use the captured boundary logits.
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system}],
            'add_generation_prompt': False,
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        exact = json.loads(body)
        self.assertLessEqual(exact['timings']['prompt_n'], 3)
        self.assertEqual(exact['timings']['cache_n'],
                         exact['usage']['prompt_tokens'] -
                         exact['timings']['prompt_n'])
        choice = exact['choices'][0]
        self.assertIn(choice.get('finish_reason'), ('stop', 'length'))
        self.assertIn('message', choice)

    def test_shared_first_user_prefix_branch(self):
        system = ('shared-user-system-' + str(time.time_ns()) + ' ' +
                  'Keep answers short and factual. ' * 30)
        shared_user = ('shared-first-user-' + str(time.time_ns()) + ' ' +
                       'Read the following shared context carefully. ' * 30)
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': shared_user}],
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        first = json.loads(body)
        self.assertGreater(first['usage']['prompt_tokens'], 200)
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': shared_user},
                         {'role': 'user', 'content': 'Name a color.'}],
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        branch = json.loads(body)
        self.assertGreater(branch['timings']['cache_n'], 100)
        self.assertLess(branch['timings']['prompt_n'],
                        branch['usage']['prompt_tokens'])
        self.assertEqual(branch['timings']['cache_n'],
                         branch['usage']['prompt_tokens'] -
                         branch['timings']['prompt_n'])
        # The exact system + first-user prefix should use captured logits.
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': shared_user}],
            'add_generation_prompt': False,
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        exact = json.loads(body)
        self.assertLessEqual(exact['timings']['prompt_n'], 3)
        self.assertEqual(exact['timings']['cache_n'],
                         exact['usage']['prompt_tokens'] -
                         exact['timings']['prompt_n'])
        # A different first user message still reuses the system snapshot.
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': 'Say one word.'}],
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        sysbranch = json.loads(body)
        self.assertGreater(sysbranch['timings']['cache_n'], 100)
        self.assertLess(sysbranch['timings']['prompt_n'],
                        sysbranch['usage']['prompt_tokens'])
        self.assertEqual(sysbranch['timings']['cache_n'],
                         sysbranch['usage']['prompt_tokens'] -
                         sysbranch['timings']['prompt_n'])

    def test_cache_prefix_messages_boundary(self):
        system = ('shared-msg-system-' + str(time.time_ns()) + ' ' +
                  'Keep answers short and factual. ' * 20)
        u1 = ('first-turn-' + str(time.time_ns()) + ' ' +
              'Read the shared instructions carefully. ' * 25)
        a1 = 'Acknowledged.'
        u2 = 'Now name a color.'
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': u1},
                         {'role': 'assistant', 'content': a1},
                         {'role': 'user', 'content': u2}],
            'cache_prefix_messages': 3,
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        first = json.loads(body)
        self.assertGreater(first['usage']['prompt_tokens'], 200)
        st, _, body = self.post_json('/v1/chat/completions', {
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': u1},
                         {'role': 'assistant', 'content': a1},
                         {'role': 'user', 'content': u2},
                         {'role': 'user', 'content': 'And a fruit.'}],
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        branch = json.loads(body)
        self.assertGreater(branch['timings']['cache_n'], 100)
        self.assertLess(branch['timings']['prompt_n'],
                        branch['usage']['prompt_tokens'])
        self.assertEqual(branch['timings']['cache_n'],
                         branch['usage']['prompt_tokens'] -
                         branch['timings']['prompt_n'])
        for bad in ({'cache_prefix_messages': 0},
                    {'cache_prefix_messages': 99},
                    {'cache_prefix_messages': 1, 'cache_prompt': False}):
            payload = {'messages': [{'role': 'user', 'content': 'Hi.'}],
                       'max_tokens': 1}
            payload.update(bad)
            st, _, body = self.post_json('/v1/chat/completions', payload)
            self.assertEqual(st, 400, (bad, body[:200]))

    def test_cache_prefix_tokens_boundary(self):
        shared = ('shared-token-prefix-' + str(time.time_ns()) + ' ' +
                  'The quick brown fox jumps over the lazy dog.\n' * 20)
        st, _, body = self.post_json('/tokenize', {'content': shared})
        self.assertEqual(st, 200)
        n = len(json.loads(body)['tokens'])
        self.assertGreater(n, 100)
        st, _, body = self.post_json('/v1/completions', {
            'prompt': shared + 'Question one.',
            'cache_prefix_tokens': n,
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        first = json.loads(body)
        self.assertGreater(first['usage']['prompt_tokens'], n)
        st, _, body = self.post_json('/v1/completions', {
            'prompt': shared + 'Question two.',
            'max_tokens': 1, 'temperature': 0})
        self.assertEqual(st, 200, body[:200])
        branch = json.loads(body)
        self.assertGreater(branch['timings']['cache_n'], 100)
        self.assertEqual(branch['timings']['cache_n'] % 4, 0)
        self.assertLessEqual(branch['timings']['cache_n'], n)
        self.assertLess(branch['timings']['prompt_n'],
                        branch['usage']['prompt_tokens'])
        self.assertEqual(branch['timings']['cache_n'],
                         branch['usage']['prompt_tokens'] -
                         branch['timings']['prompt_n'])
        for bad in ({'cache_prefix_tokens': 0},
                    {'cache_prefix_tokens': 999999},
                    {'cache_prefix_tokens': n, 'cache_prompt': False},
                    {'cache_prefix_tokens': n,
                     'cache_prefix_messages': 1}):
            payload = {'prompt': 'Hi.', 'max_tokens': 1}
            payload.update(bad)
            st, _, body = self.post_json('/v1/completions', payload)
            self.assertEqual(st, 400, (bad, body[:200]))

    def test_constrained_decoding(self):
        schema = {
            'type': 'object',
            'properties': {
                'name': {'type': 'string'},
                'age': {'type': 'integer'},
                'ok': {'type': 'boolean'},
            },
            'required': ['name', 'age', 'ok'],
            'additionalProperties': False,
        }
        prompt = 'Return a JSON object with name, age, and ok. Keep it short.'

        def check_text(text):
            obj = json.loads(text)
            self.assertIsInstance(obj, dict)
            self.assertIsInstance(obj['name'], str)
            self.assertIsInstance(obj['age'], int)
            self.assertIsInstance(obj['ok'], bool)
            return obj

        base = {
            'model': 'qwen4',
            'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': 128,
            'temperature': 0,
            'enable_thinking': False,
        }
        req = dict(base, response_format={'type': 'json_object'})
        st, _, body = self.post_json('/v1/chat/completions', req)
        self.assertEqual(st, 200, body[:300])
        obj = json.loads(body)
        self.assertIsInstance(json.loads(obj['choices'][0]['message']['content']), dict)

        schema_req = dict(base, response_format={
            'type': 'json_schema',
            'json_schema': {'name': 'person', 'strict': True, 'schema': schema},
        })
        st, _, body = self.post_json('/v1/chat/completions', schema_req)
        self.assertEqual(st, 200, body[:300])
        obj = json.loads(body)
        check_text(obj['choices'][0]['message']['content'])

        stream_req = dict(schema_req, stream=True)
        st, ctype, body = self.post_json('/v1/chat/completions', stream_req)
        self.assertEqual(st, 200)
        self.assertEqual(ctype, 'text/event-stream')
        text = ''
        for _, payload in sse_frames(body):
            if payload == '[DONE]':
                continue
            delta = payload['choices'][0].get('delta', {})
            text += delta.get('content', '') or ''
        check_text(text)

        think_req = dict(schema_req, enable_thinking=True,
                         reasoning_effort='low', max_tokens=512)
        st, _, body = self.post_json('/v1/chat/completions', think_req)
        self.assertEqual(st, 200, body[:300])
        obj = json.loads(body)
        check_text(obj['choices'][0]['message']['content'])

        anth = {
            'model': 'qwen4',
            'max_tokens': 128,
            'messages': [{'role': 'user', 'content': prompt}],
            'output_config': {'format': {'type': 'json_schema', 'schema': schema}},
        }
        st, _, body = self.post_json('/v1/messages', anth)
        self.assertEqual(st, 200, body[:300])
        obj = json.loads(body)
        text = ''.join(b.get('text', '') for b in obj['content']
                       if b.get('type') == 'text')
        check_text(text)

        bad = dict(base, response_format={
            'type': 'json_schema',
            'json_schema': {'name': 'bad', 'schema': {'type': 'nope'}},
        })
        st, _, body = self.post_json('/v1/chat/completions', bad)
        self.assertEqual(st, 400, body[:200])
        bad_any = dict(base, response_format={
            'type': 'json_schema',
            'json_schema': {'name': 'bad', 'schema': {
                'type': 'object',
                'properties': {'x': {'anyOf': [{'type': 'string'}, {'type': 'null'}]}},
            }},
        })
        st, _, body = self.post_json('/v1/chat/completions', bad_any)
        self.assertEqual(st, 400, body[:200])
        gram = dict(base, grammar='root ::= "yes" | "no"',
                    messages=[{'role': 'user', 'content': 'Answer yes or no.'}],
                    max_tokens=8)
        st, _, body = self.post_json('/v1/chat/completions', gram)
        self.assertEqual(st, 200, body[:300])
        obj = json.loads(body)
        self.assertIn(obj['choices'][0]['message']['content'].strip(), ('yes', 'no'))
        bad_gram = dict(base, grammar='root ::= (')
        st, _, body = self.post_json('/v1/chat/completions', bad_gram)
        self.assertEqual(st, 400, body[:200])

    def test_models_status_and_unload(self):
        st, _, body = self.request('GET', '/models/status')
        self.assertEqual(st, 200)
        status = json.loads(body)
        self.assertEqual(status['model'], 'qwen4')
        self.assertTrue(status['loaded'])
        self.assertFalse(status['busy'])
        self.assertEqual(status['slots'], 8)

        st, _, _ = self.request('HEAD', '/models/status')
        self.assertEqual(st, 200)

        # A busy server reports busy and refuses unload without disrupting work.
        req = json.dumps({'prompt': 'Write a long paragraph.',
                          'max_tokens': 256, 'temperature': 0,
                          'stream': True}).encode()
        with socket.create_connection(('127.0.0.1', self.port), timeout=30) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
                      b'Content-Length: ' + str(len(req)).encode() +
                      b'\r\n\r\n' + req)
            s.settimeout(30)
            first = b''
            while b'data: ' not in first:
                chunk = s.recv(4096)
                if not chunk:
                    break
                first += chunk
            self.assertTrue(first.startswith(b'HTTP/1.1 200'), first[:80])
            st, _, body = self.request('GET', '/models/status', timeout=10)
            self.assertEqual(st, 200)
            busy = json.loads(body)
            self.assertTrue(busy['busy'])
            self.assertGreaterEqual(busy['active'], 1)
            st, _, body = self.post_json('/models/unload', {}, timeout=10)
            self.assertEqual(st, 503)
            self.assertIn('busy', json.loads(body)['error']['message'])
        deadline = time.time() + 10
        while time.time() < deadline:
            st, _, body = self.request('GET', '/slots', timeout=5)
            if st == 200 and json.loads(body) == []:
                break
            time.sleep(0.1)
        self.assertEqual(json.loads(body), [])

        st, _, body = self.post_json('/models/unload', {})
        self.assertEqual(st, 200)
        obj = json.loads(body)
        self.assertEqual(obj['model'], 'qwen4')
        self.assertTrue(obj['unloaded'])
        self.assertFalse(obj['loaded'])

        st, _, body = self.request('GET', '/models/status')
        self.assertEqual(st, 200)
        status = json.loads(body)
        self.assertFalse(status['loaded'])
        self.assertFalse(status['busy'])
        self.assertEqual(json.loads(self.request('GET', '/health')[2]),
                         {'status': 'ok'})
        self.assertEqual(json.loads(self.request('GET', '/slots')[2]), [])
        self.assertEqual(self.request('GET', '/props')[0], 200)
        st, _, body = self.post_json('/tokenize', {'content': 'hello'})
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(body)['tokens'])
        # Idempotent unload while already unloaded.
        st, _, body = self.post_json('/models/unload', {})
        self.assertEqual(st, 200)
        self.assertFalse(json.loads(body)['loaded'])

        # The next inference request reloads the model with a cold slot state.
        prompt = ('reload-normal-prefill-' + str(time.time_ns()) +
                  ' The quick brown fox jumps over the lazy dog.')
        st, _, body = self.post_json('/v1/completions', {
            'prompt': prompt, 'max_tokens': 2, 'temperature': 0}, timeout=180)
        self.assertEqual(st, 200, body[:300])
        done = json.loads(body)
        self.assertGreater(done['usage']['completion_tokens'], 0)
        self.assertEqual(done['timings']['cache_n'], 0)
        self.assertEqual(done['timings']['prompt_n'],
                         done['usage']['prompt_tokens'])
        st, _, body = self.request('GET', '/models/status')
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(body)['loaded'])

    def test_zz_graceful_shutdown_drains_and_cleans_tmp(self):
        # Must run last: it terminates the shared test server.
        cache_dirs = [os.path.join(self.cache_dir, name)
                      for name in os.listdir(self.cache_dir)
                      if os.path.isdir(os.path.join(self.cache_dir, name))]
        self.assertTrue(cache_dirs, self.cache_dir)
        stale = os.path.join(cache_dirs[0], 'pstale.bin.tmp999')
        with open(stale, 'w') as f:
            f.write('stale')
        req = json.dumps({'prompt': 'Write a long paragraph.',
                          'max_tokens': 1024, 'temperature': 0,
                          'stream': True}).encode()
        body = b''
        with socket.create_connection(('127.0.0.1', self.port), timeout=30) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
                      b'Content-Length: ' + str(len(req)).encode() +
                      b'\r\n\r\n' + req)
            s.settimeout(30)
            first = b''
            while b'data: ' not in first:
                chunk = s.recv(4096)
                if not chunk:
                    break
                first += chunk
            self.assertTrue(first.startswith(b'HTTP/1.1 200'), first[:80])
            self.proc.terminate()
            s.settimeout(20)
            chunks = [first]
            while True:
                try:
                    chunk = s.recv(4096)
                except (socket.timeout, ConnectionResetError):
                    break
                if not chunk:
                    break
                chunks.append(chunk)
            body = b''.join(chunks)
        try:
            rc = self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            self.fail('server did not exit after SIGTERM')
        self.assertEqual(rc, 0, self.proc.stderr.read() if self.proc.stderr else '')
        self.assertIn(b'data: [DONE]', body)
        self.assertFalse(os.path.exists(stale), stale)

    def test_aborted_nonstream_cleans_up(self):
        req = json.dumps({'prompt': 'Write a long paragraph.',
                          'max_tokens': 256, 'temperature': 0}).encode()
        with socket.create_connection(('127.0.0.1', self.port), timeout=10) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
                      b'Content-Length: ' + str(len(req)).encode() + b'\r\n\r\n' + req)
        st, _, body = self.request('GET', '/health', timeout=5)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body), {'status': 'ok'})
        st, _, body = self.post_json('/v1/completions', {
            'prompt': 'Say hello', 'max_tokens': 2, 'temperature': 0})
        self.assertEqual(st, 200)
        self.assertGreater(json.loads(body)['usage']['completion_tokens'], 0)

    def test_aborted_stream_cleans_up(self):
        req = json.dumps({'prompt': 'Write a long paragraph.',
                          'max_tokens': 256, 'temperature': 0, 'stream': True}).encode()
        with socket.create_connection(('127.0.0.1', self.port), timeout=10) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: ' +
                      self.host_header() +
                      b'\r\nContent-Type: application/json\r\n'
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
