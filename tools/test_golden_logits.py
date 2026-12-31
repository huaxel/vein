import contextlib
import hashlib
import io
import json
import os
import struct
import tempfile
import unittest

import golden_logits


def write_f32(path, row):
    with open(path, 'wb') as f:
        f.write(struct.pack(f'<{len(row)}f', *row))


def write_u32(path, values):
    with open(path, 'wb') as f:
        f.write(struct.pack(f'<{len(values)}I', *values))


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = golden_logits.main(argv)
    return code, out.getvalue(), err.getvalue()


class TopKTests(unittest.TestCase):
    def test_top_k_orders_by_logit_descending(self):
        row = [0.5, 3.0, -1.0, 2.0, 1.0]
        self.assertEqual(golden_logits.top_k_ids(row, 3), [1, 3, 4])
        self.assertEqual(golden_logits.top_k_ids(row, 10), [1, 3, 4, 0, 2])

    def test_top_k_ties_break_by_lower_id(self):
        self.assertEqual(golden_logits.top_k_ids([1.0, 1.0, 1.0], 3), [0, 1, 2])
        self.assertEqual(golden_logits.top_k_ids([2.0, 2.0, 1.0], 2), [0, 1])
        self.assertEqual(golden_logits.top_k_ids([1.0, 2.0, 2.0], 2), [1, 2])

    def test_top_k_rejects_non_positive(self):
        with self.assertRaisesRegex(ValueError, 'positive'):
            golden_logits.top_k_ids([1.0], 0)


class FileTests(unittest.TestCase):
    def test_read_logits_rejects_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            empty = os.path.join(d, 'empty.f32')
            open(empty, 'wb').close()
            with self.assertRaisesRegex(ValueError, 'empty'):
                golden_logits.read_logits_file(empty)
            partial = os.path.join(d, 'partial.f32')
            with open(partial, 'wb') as f:
                f.write(b'\x00\x00\x00')
            with self.assertRaisesRegex(ValueError, 'multiple of 4'):
                golden_logits.read_logits_file(partial)
            bad = os.path.join(d, 'bad.f32')
            write_f32(bad, [1.0, float('nan')])
            with self.assertRaisesRegex(ValueError, 'non-finite'):
                golden_logits.read_logits_file(bad)

    def test_read_ids_hash_and_count(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'ids.u32')
            write_u32(path, [1, 42, 7])
            ids, digest, count = golden_logits.read_u32_ids(path)
            self.assertEqual(ids, [1, 42, 7])
            self.assertEqual(count, 3)
            self.assertEqual(
                digest,
                hashlib.sha256(struct.pack('<3I', 1, 42, 7)).hexdigest())
            with open(path, 'wb') as f:
                f.write(b'\x01\x02')
            with self.assertRaisesRegex(ValueError, 'multiple of 4'):
                golden_logits.read_u32_ids(path)
            empty = os.path.join(d, 'empty.u32')
            open(empty, 'wb').close()
            with self.assertRaisesRegex(ValueError, 'empty'):
                golden_logits.read_u32_ids(empty)


class RecordRoundTripTests(unittest.TestCase):
    def test_record_json_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            ids = os.path.join(d, 'ids.u32')
            logits = os.path.join(d, 'logits.f32')
            out = os.path.join(d, 'golden', 'g.json')
            write_u32(ids, [10, 20, 30])
            row = [0.1, 0.2, 5.0, 1.0, 4.0, -2.0, 3.0, 2.0, 0.0, 0.5]
            write_f32(logits, row)
            golden = golden_logits.build_golden(
                'gemma4', '/models/sub/gemma.gguf', ids, logits, top_k=4)
            golden_logits.write_golden(out, golden)
            loaded = golden_logits.load_golden(out)
            self.assertEqual(loaded, golden)
            self.assertEqual(loaded['schema'], 1)
            self.assertEqual(loaded['engine'], 'gemma4')
            self.assertEqual(loaded['model'], 'gemma.gguf')
            self.assertEqual(loaded['dtype'], 'f32')
            self.assertEqual(loaded['vocab_size'], len(row))
            self.assertEqual(loaded['top_k'], 4)
            self.assertEqual(loaded['token_count'], 3)
            self.assertEqual(loaded['top_ids'], [2, 4, 6, 7])
            self.assertEqual(loaded['top_logits'], [5.0, 4.0, 3.0, 2.0])
            # Compact output: one line of JSON plus newline.
            with open(out) as f:
                text = f.read()
            self.assertEqual(text.count('\n'), 1)
            self.assertNotIn(': ', text)

    def test_record_validation(self):
        with tempfile.TemporaryDirectory() as d:
            ids = os.path.join(d, 'ids.u32')
            logits = os.path.join(d, 'logits.f32')
            write_u32(ids, [1])
            write_f32(logits, [1.0, 2.0])
            with self.assertRaisesRegex(ValueError, 'top-k'):
                golden_logits.build_golden(
                    'qwen', 'm.gguf', ids, logits, top_k=3)
            with self.assertRaisesRegex(ValueError, 'engine'):
                golden_logits.build_golden(
                    'llama', 'm.gguf', ids, logits, top_k=1)

    def test_load_golden_rejects_malformed(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'bad.json')
            base = {
                'schema': 1, 'engine': 'qwen', 'model': 'm.gguf',
                'dtype': 'f32', 'vocab_size': 4, 'top_k': 2,
                'prompt_sha256': 'ab' * 32, 'token_count': 1,
                'top_ids': [1, 2], 'top_logits': [3.0, 2.0],
            }
            golden_logits.validate_golden(base)
            cases = [
                ({**base, 'schema': 2}, 'schema'),
                ({**base, 'dtype': 'f16'}, 'dtype'),
                ({**base, 'top_ids': [1], 'top_logits': [3.0, 2.0]}, 'lengths'),
                ({**base, 'top_k': 3}, 'expected 3'),
                ({**base, 'top_ids': [1, 1]}, 'duplicate'),
                ({**base, 'top_ids': [1, 9]}, 'out of range'),
                ({**base, 'top_logits': [float('nan'), 2.0]}, 'non-finite'),
            ]
            for bad, pattern in cases:
                with self.subTest(pattern=pattern):
                    with open(path, 'w') as f:
                        json.dump(bad, f)
                    with self.assertRaisesRegex(ValueError, pattern):
                        golden_logits.load_golden(path)


class CompareTests(unittest.TestCase):
    def make_golden(self, row, top_k=10):
        chosen = golden_logits.top_k_ids(row, top_k)
        return {
            'schema': 1, 'engine': 'gemma4', 'model': 'm.gguf',
            'dtype': 'f32', 'vocab_size': len(row), 'top_k': top_k,
            'prompt_sha256': '00' * 32, 'token_count': 1,
            'top_ids': chosen,
            'top_logits': [row[i] for i in chosen],
        }

    def test_identical_logits_pass(self):
        row = [float(i) for i in range(32)]
        golden = self.make_golden(row, top_k=10)
        result = golden_logits.compare_golden(golden, row)
        self.assertTrue(result['passed'])
        self.assertTrue(result['top1_match'])
        self.assertEqual(result['top_overlap'], 10)
        self.assertEqual(result['mean_abs_diff'], 0.0)
        self.assertEqual(result['top_k'], 10)

    def test_drifted_logits_fail_mean_diff(self):
        row = [float(i) for i in range(32)]
        golden = self.make_golden(row, top_k=10)
        drifted = [x + 0.2 for x in row]
        result = golden_logits.compare_golden(golden, drifted)
        self.assertFalse(result['passed'])
        self.assertTrue(result['top1_match'])
        self.assertEqual(result['top_overlap'], 10)
        self.assertAlmostEqual(result['mean_abs_diff'], 0.2, places=5)
        failed = {c['name'] for c in result['checks'] if not c['passed']}
        self.assertEqual(failed, {'mean_abs_diff'})

    def test_reordered_top_tokens_fail_overlap_and_top1(self):
        row = [float(i) for i in range(32)]
        golden = self.make_golden(row, top_k=10)
        # Swap logits of ids 31 and 30: top-1 changes but top-10 set does not.
        swapped = list(row)
        swapped[31], swapped[30] = swapped[30], swapped[31]
        result = golden_logits.compare_golden(golden, swapped)
        self.assertFalse(result['top1_match'])
        self.assertEqual(result['top_overlap'], 10)
        self.assertFalse(result['passed'])
        failed = {c['name'] for c in result['checks'] if not c['passed']}
        self.assertIn('top1_match', failed)

        # Push ids 31 and 30 to the bottom so the top-10 set changes too.
        shifted = list(row)
        shifted[31] = shifted[30] = -1.0
        result = golden_logits.compare_golden(
            golden, shifted, min_overlap=9, max_mean_diff=100.0)
        self.assertEqual(result['top_overlap'], 8)
        self.assertFalse(result['passed'])
        failed = {c['name'] for c in result['checks'] if not c['passed']}
        self.assertEqual(failed, {'top1_match', 'top_overlap'})

    def test_top_k_window_override(self):
        row = [float(i) for i in range(32)]
        golden = self.make_golden(row, top_k=10)
        # Changing the window to 5 still passes identical logits.
        result = golden_logits.compare_golden(golden, row, top_k=5)
        self.assertTrue(result['passed'])
        self.assertEqual(result['top_k'], 5)
        self.assertEqual(result['overlap_size'], 5)
        self.assertEqual(result['min_overlap'], 5)

    def test_vocab_mismatch_is_error(self):
        row = [float(i) for i in range(8)]
        golden = self.make_golden(row, top_k=4)
        with self.assertRaisesRegex(ValueError, 'vocab mismatch'):
            golden_logits.compare_golden(golden, row + [1.0])


class CliTests(unittest.TestCase):
    def test_record_check_list_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            ids = os.path.join(d, 'ids.u32')
            logits = os.path.join(d, 'logits.f32')
            golden_dir = os.path.join(d, 'golden')
            golden_path = os.path.join(golden_dir, 'sample.json')
            write_u32(ids, [5, 6, 7])
            row = [float(i) for i in range(32)]
            write_f32(logits, row)

            code, out, err = run_cli([
                'record', '--engine', 'qwen', '--model', '/m/qwen.gguf',
                '--ids', ids, '--logits', logits,
                '--out', golden_path, '--top-k', '10'])
            self.assertEqual(code, 0, err)
            self.assertIn('wrote', out)
            self.assertTrue(os.path.isfile(golden_path))

            code, out, err = run_cli([
                'check', '--golden', golden_path, '--logits', logits])
            self.assertEqual(code, 0, out + err)
            self.assertIn('gate: PASS', out)
            self.assertIn('top-10 overlap: 10/10', out)

            code, out, err = run_cli([
                'check', '--golden', golden_path, '--logits', logits,
                '--json'])
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload['passed'])
            self.assertEqual(payload['top_overlap'], 10)

            drifted = os.path.join(d, 'drifted.f32')
            write_f32(drifted, [x + 0.5 for x in row])
            code, out, err = run_cli([
                'check', '--golden', golden_path, '--logits', drifted])
            self.assertEqual(code, 1, out + err)
            self.assertIn('gate: FAIL', out)
            self.assertIn('mean_abs_diff', out)

            # Thresholds are configurable.
            code, out, err = run_cli([
                'check', '--golden', golden_path, '--logits', drifted,
                '--max-mean-diff', '1.0'])
            self.assertEqual(code, 0, out + err)

            code, out, err = run_cli(['list', '--dir', golden_dir])
            self.assertEqual(code, 0, err)
            self.assertIn('sample.json', out)
            self.assertIn('engine=qwen', out)
            self.assertIn('model=qwen.gguf', out)

            code, out, err = run_cli(['list', '--dir', d])
            self.assertEqual(code, 0, err)
            self.assertIn('no goldens', out)

    def test_invalid_inputs_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            ids = os.path.join(d, 'ids.u32')
            logits = os.path.join(d, 'logits.f32')
            golden = os.path.join(d, 'g.json')
            write_u32(ids, [1])
            write_f32(logits, [1.0, 2.0])
            code, _, err = run_cli([
                'record', '--engine', 'qwen', '--model', 'm.gguf',
                '--ids', ids, '--logits', logits, '--out', golden,
                '--top-k', '5'])
            self.assertEqual(code, 2)
            self.assertIn('top-k', err)

            write_f32(logits, [1.0, 2.0])
            code, _, _ = run_cli([
                'record', '--engine', 'qwen', '--model', 'm.gguf',
                '--ids', ids, '--logits', logits, '--out', golden,
                '--top-k', '2'])
            self.assertEqual(code, 0)
            missing = os.path.join(d, 'missing.f32')
            code, _, err = run_cli([
                'check', '--golden', golden, '--logits', missing])
            self.assertEqual(code, 2)
            self.assertIn('golden_logits:', err)

            code, _, err = run_cli(['list', '--dir', missing])
            self.assertEqual(code, 2)


if __name__ == '__main__':
    unittest.main()
