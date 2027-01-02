import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

import repro_check


class CacheTests(unittest.TestCase):
    def test_cache_n_reads_reported_prefix_hits(self):
        self.assertEqual(repro_check.cache_n({'timings': {'cache_n': 1239}}), 1239)
        self.assertEqual(repro_check.cache_n({'timings': {'cache_n': 0}}), 0)

    def test_cache_n_absent_or_not_a_number(self):
        self.assertIsNone(repro_check.cache_n({}))
        self.assertIsNone(repro_check.cache_n({'timings': {'cache_n': 'many'}}))
        self.assertIsNone(repro_check.cache_n({'timings': {'cache_n': None}}))


class CompareTests(unittest.TestCase):
    def test_identical_hashes_pass(self):
        ok, reason = repro_check.compare_runs(0, 0, 'ab' * 32, 'ab' * 32)
        self.assertTrue(ok, reason)

    def test_different_hashes_fail(self):
        ok, reason = repro_check.compare_runs(0, 0, 'ab' * 32, 'cd' * 32)
        self.assertFalse(ok)
        self.assertIn('differ', reason)

    def test_command_failure_fails(self):
        ok, reason = repro_check.compare_runs(1, 0, None, None)
        self.assertFalse(ok)
        self.assertIn('failed', reason)

    def test_missing_output_fails(self):
        ok, reason = repro_check.compare_runs(0, 0, None, None)
        self.assertFalse(ok)
        self.assertIn('not written', reason)

    def test_texts_identical_and_different(self):
        self.assertTrue(repro_check.compare_texts('hi', 'hi')[0])
        ok, reason = repro_check.compare_texts('hi', 'ho')
        self.assertFalse(ok)
        self.assertIn('differs', reason)

    def test_substitute_out_replaces_every_occurrence(self):
        argv = repro_check.substitute_out(['a', '--x={out}', '{out}'], '/tmp/z')
        self.assertEqual(argv, ['a', '--x=/tmp/z', '/tmp/z'])


class FileModeTests(unittest.TestCase):
    def test_identical_output_passes(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, 'a.bin')
            b = os.path.join(d, 'b.bin')
            tmpl = "python3 -c \"open('{out}','wb').write(b'x'*32)\""
            out = subprocess.run(
                [sys.executable, repro_check.__file__, 'file',
                 '--template', tmpl, '--a', a, '--b', b],
                capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.assertIn('PASS', out.stdout)

    def test_nondeterministic_output_fails(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, 'a.bin')
            b = os.path.join(d, 'b.bin')
            tmpl = ("python3 -c \"import os;open('{out}','wb')"
                    ".write(os.urandom(32))\"")
            out = subprocess.run(
                [sys.executable, repro_check.__file__, 'file',
                 '--template', tmpl, '--a', a, '--b', b],
                capture_output=True, text=True)
            self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
            self.assertIn('FAIL', out.stdout)

    def test_identical_stale_outputs_do_not_pass(self):
        # Both outputs exist with identical bytes, but the command writes nothing:
        # hashing what is on disk would report a false pass.
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, 'a.bin')
            b = os.path.join(d, 'b.bin')
            for p in (a, b):
                with open(p, 'wb') as f:
                    f.write(b'stale')
            out = subprocess.run(
                [sys.executable, repro_check.__file__, 'file',
                 '--template', 'true {out}', '--a', a, '--b', b],
                capture_output=True, text=True)
            self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
            self.assertIn('not written', out.stdout)

    def test_command_failure_exits_two(self):
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run(
                [sys.executable, repro_check.__file__, 'file',
                 '--template', 'false {out}',
                 '--a', os.path.join(d, 'a.bin'), '--b', os.path.join(d, 'b.bin')],
                capture_output=True, text=True)
            self.assertEqual(out.returncode, 2, out.stdout + out.stderr)

    def test_missing_output_file_fails(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, 'a.bin')
            b = os.path.join(d, 'b.bin')
            tmpl = 'python3 -c pass'
            out = subprocess.run(
                [sys.executable, repro_check.__file__, 'file',
                 '--template', tmpl, '--a', a, '--b', b],
                capture_output=True, text=True)
            self.assertEqual(out.returncode, 1, out.stdout + out.stderr)


class StubHandler(http.server.BaseHTTPRequestHandler):
    texts = ['alpha', 'alpha']
    timings = [{}, {}]
    seen = 0

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        i = min(StubHandler.seen, len(StubHandler.texts) - 1)
        j = min(StubHandler.seen, len(StubHandler.timings) - 1)
        text = StubHandler.texts[i]
        timings = StubHandler.timings[j]
        StubHandler.seen += 1
        body = json.dumps({'choices': [{'text': text}], 'timings': timings}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class HttpModeTests(unittest.TestCase):
    def setUp(self):
        StubHandler.seen = 0
        StubHandler.texts = ['alpha', 'alpha']
        StubHandler.timings = [{}, {}]
        self.server = http.server.HTTPServer(('127.0.0.1', 0), StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def run_http(self):
        return subprocess.run(
            [sys.executable, repro_check.__file__, 'http',
             '--port', str(self.port), '--prompt', 'hi', '--max-tokens', '2'],
            capture_output=True, text=True)

    def test_matching_text_passes(self):
        StubHandler.texts = ['alpha', 'alpha']
        out = self.run_http()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn('PASS', out.stdout)

    def test_differing_text_fails(self):
        StubHandler.texts = ['alpha', 'beta']
        out = self.run_http()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn('FAIL', out.stdout)

    def test_prefix_cache_hit_fails_instead_of_passing(self):
        # The second measured request came from the prefix cache, so no prompt
        # evaluation was compared; that must not read as a pass.
        StubHandler.texts = ['alpha', 'alpha']
        StubHandler.timings = [{}, {'cache_n': 1239}]
        out = self.run_http()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn('prefix cache', out.stdout)

    def test_cold_second_request_passes(self):
        StubHandler.texts = ['alpha', 'alpha']
        StubHandler.timings = [{'cache_n': 0}, {'cache_n': 0}]
        out = self.run_http()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn('PASS', out.stdout)


if __name__ == '__main__':
    unittest.main()
