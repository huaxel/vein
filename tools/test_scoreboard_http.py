import contextlib
import io
import json
import os
import socket
import tempfile
import unittest

import scoreboard_http


class ScheduleTests(unittest.TestCase):
    def test_abba_pairs_alternate_first_side(self):
        sched = scoreboard_http.abba_schedule(2)
        self.assertEqual([s['side'] for s in sched],
                         ['a', 'b', 'b', 'a', 'b', 'a', 'a', 'b'])
        self.assertEqual([s['pair'] for s in sched],
                         [0, 0, 0, 0, 1, 1, 1, 1])

    def test_rejects_zero_pairs(self):
        with self.assertRaises(ValueError):
            scoreboard_http.abba_schedule(0)


class TimingTests(unittest.TestCase):
    def test_extract_timings_keeps_numeric_fields(self):
        resp = {'timings': {
            'prompt_n': 512, 'prompt_ms': 400.5,
            'prompt_per_second': 1278.4, 'predicted_n': 64,
            'predicted_ms': 1000.0, 'predicted_per_second': 64.0,
            'cache_n': 0, 'draft_n': 3, 'draft_n_accepted': 2,
            'note': 'ignored', 'bad': None,
        }}
        got = scoreboard_http.extract_timings(resp)
        self.assertEqual(got['prompt_n'], 512)
        self.assertEqual(got['predicted_per_second'], 64.0)
        self.assertEqual(got['draft_n_accepted'], 2)
        self.assertNotIn('note', got)
        self.assertNotIn('bad', got)

    def test_extract_timings_missing(self):
        self.assertEqual(scoreboard_http.extract_timings({}), {})

    def test_summarize_ignores_none_and_strings(self):
        s = scoreboard_http.summarize([1.0, None, 'x', 3.0])
        self.assertEqual(s['n'], 2)
        self.assertEqual(s['median'], 2.0)
        self.assertEqual(s['min'], 1.0)
        self.assertEqual(s['max'], 3.0)


class PortTests(unittest.TestCase):
    def test_sees_a_listening_port(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(('127.0.0.1', 0))
        s.listen(1)
        try:
            self.assertTrue(scoreboard_http.port_in_use(s.getsockname()[1]))
        finally:
            s.close()

    def test_sees_a_free_port(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
        s.close()
        self.assertFalse(scoreboard_http.port_in_use(port))


class RefusalTests(unittest.TestCase):
    def test_refuses_a_port_that_already_answers(self):
        # A foreign listener on the port means an engine command that never comes
        # up would still be "measured", under that listener's numbers and model id.
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(('127.0.0.1', 0))
        s.listen(1)
        port = s.getsockname()[1]
        try:
            with tempfile.TemporaryDirectory() as d:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc = scoreboard_http.main([
                        '--a-cmd', 'sleep 5', '--b-cmd', 'sleep 5',
                        '--prompt', 'hi', '--port', str(port), '--lock', '',
                        '--settle', '0', '--out', d])
                self.assertEqual(rc, 2, err.getvalue())
                self.assertIn('already has a listener', err.getvalue())
                self.assertEqual(
                    os.path.getsize(os.path.join(d, 'runs.jsonl')), 0)
        finally:
            s.close()

    def test_report_needs_no_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'runs.jsonl'), 'w') as f:
                f.write(json.dumps({'engine': 'a', 'wall_s': 1.0}) + '\n')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = scoreboard_http.main(['--report', d])
            self.assertEqual(rc, 0)
            self.assertIn('runs: 1', out.getvalue())

    def test_running_without_a_prompt_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                scoreboard_http.main([
                    '--a-cmd', 'true', '--b-cmd', 'true',
                    '--out', d, '--lock', ''])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn('--prompt', err.getvalue())


if __name__ == '__main__':
    unittest.main()
