import contextlib
import io
import json
import math
import os
import stat
import struct
import sys
import tempfile
import unittest

import nll_gate


def write_f32(path, rows):
    flat = [x for row in rows for x in row]
    with open(path, 'wb') as f:
        f.write(struct.pack(f'<{len(flat)}f', *flat))


def write_u32(path, values):
    with open(path, 'wb') as f:
        f.write(struct.pack(f'<{len(values)}I', *values))


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = nll_gate.main(argv)
    return code, out.getvalue(), err.getvalue()


class MetricTests(unittest.TestCase):
    def test_read_logits_single_and_stacked(self):
        with tempfile.TemporaryDirectory() as d:
            single = os.path.join(d, 'single.f32')
            write_f32(single, [[1.0, 2.0, 3.0]])
            rows, vocab = nll_gate.read_logits_file(single)
            self.assertEqual(vocab, 3)
            self.assertEqual(rows, [[1.0, 2.0, 3.0]])

            stacked = os.path.join(d, 'stacked.f32')
            write_f32(stacked, [[1.0, 2.0], [3.0, 4.0]])
            rows, vocab = nll_gate.read_logits_file(stacked, expected_rows=2)
            self.assertEqual(vocab, 2)
            self.assertEqual(rows, [[1.0, 2.0], [3.0, 4.0]])
            rows, vocab = nll_gate.read_logits_file(stacked, vocab=2)
            self.assertEqual(len(rows), 2)
            with self.assertRaisesRegex(ValueError, 'rows of vocab'):
                nll_gate.read_logits_file(stacked, vocab=3)
            with self.assertRaisesRegex(ValueError, 'expected 3 rows'):
                nll_gate.read_logits_file(stacked, vocab=2, expected_rows=3)

    def test_read_logits_rejects_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            empty = os.path.join(d, 'empty.f32')
            open(empty, 'wb').close()
            with self.assertRaisesRegex(ValueError, 'empty'):
                nll_gate.read_logits_file(empty)
            partial = os.path.join(d, 'partial.f32')
            with open(partial, 'wb') as f:
                f.write(b'\x00\x00\x00')
            with self.assertRaisesRegex(ValueError, 'multiple of 4'):
                nll_gate.read_logits_file(partial)
            bad = os.path.join(d, 'bad.f32')
            write_f32(bad, [[1.0, float('nan')]])
            with self.assertRaisesRegex(ValueError, 'non-finite'):
                nll_gate.read_logits_file(bad)

    def test_log_softmax_and_nll(self):
        lp = nll_gate.log_softmax([0.0, 0.0])
        self.assertAlmostEqual(lp[0], -math.log(2.0))
        self.assertAlmostEqual(lp[1], -math.log(2.0))
        self.assertAlmostEqual(nll_gate.nll_for_row([0.0, 0.0], 0), math.log(2.0))
        self.assertAlmostEqual(nll_gate.nll_for_row([0.0, 1.0], 0),
                               math.log1p(math.exp(1.0)))
        with self.assertRaisesRegex(ValueError, 'out of range'):
            nll_gate.nll_for_row([0.0, 1.0], 2)
        with self.assertRaisesRegex(ValueError, 'out of range'):
            nll_gate.nll_for_row([0.0, 1.0], -1)

    def test_sample_standard_error(self):
        self.assertEqual(nll_gate.sample_standard_error([5.0]), 0.0)
        self.assertAlmostEqual(nll_gate.sample_standard_error([1.0, 3.0]), 1.0)
        self.assertAlmostEqual(
            nll_gate.sample_standard_error([1.0, 2.0, 3.0]),
            math.sqrt(1.0 / 3.0))
        with self.assertRaisesRegex(ValueError, 'empty'):
            nll_gate.sample_standard_error([])

    def test_score_rows_nll_ppl_and_se(self):
        a = math.log(2.0)
        b = math.log1p(math.exp(1.0))
        score = nll_gate.score_rows(
            [[0.0, 0.0], [0.0, 1.0]], [0, 0])
        self.assertAlmostEqual(score['nlls'][0], a)
        self.assertAlmostEqual(score['nlls'][1], b)
        expected_mean = (a + b) / 2.0
        self.assertAlmostEqual(score['mean_nll'], expected_mean)
        self.assertAlmostEqual(score['ppl'], math.exp(expected_mean))
        expected_se = math.sqrt(
            ((a - expected_mean) ** 2 + (b - expected_mean) ** 2) / 2.0)
        self.assertAlmostEqual(score['se'], expected_se)
        with self.assertRaisesRegex(ValueError, 'targets'):
            nll_gate.score_rows([[0.0, 0.0]], [0, 1])

    def test_kl_divergence(self):
        self.assertEqual(nll_gate.kl_divergence([1.0, 2.0], [1.0, 2.0]), 0.0)
        # ref = (0.5, 0.5), cand = (0.25, 0.75)
        kl = nll_gate.kl_divergence([0.0, 0.0], [0.0, math.log(3.0)])
        self.assertAlmostEqual(kl, 0.5 * math.log(4.0 / 3.0))
        self.assertGreater(
            nll_gate.kl_divergence([0.0, math.log(3.0)], [0.0, 0.0]), 0.0)
        with self.assertRaisesRegex(ValueError, 'vocab mismatch'):
            nll_gate.kl_divergence([0.0, 0.0], [0.0])

    def test_top_k_ties_are_deterministic(self):
        self.assertEqual(nll_gate.top_k_ids([1.0, 1.0, 1.0], 3), [0, 1, 2])
        self.assertEqual(nll_gate.top_k_ids([2.0, 2.0, 1.0], 2), [0, 1])
        self.assertEqual(nll_gate.top_k_ids([1.0, 2.0, 2.0], 2), [1, 2])
        self.assertEqual(nll_gate.top_k_ids([0.0, 1.0], 10), [1, 0])
        with self.assertRaisesRegex(ValueError, 'positive'):
            nll_gate.top_k_ids([0.0], 0)


class CompareTests(unittest.TestCase):
    def make_rows(self, vocab=12):
        rows = []
        for target in (1, 2):
            row = [0.0] * vocab
            row[target] = 6.0
            for rank, tok in enumerate([3, 4, 5, 6, 7, 8, 9, 10, 11], start=1):
                if tok < vocab:
                    row[tok] = 5.0 - 0.2 * rank
            rows.append(row)
        return rows

    def test_exact_match_passes(self):
        rows = self.make_rows()
        result = nll_gate.compare_logits(rows, [list(r) for r in rows], [1, 2])
        self.assertTrue(result['gate']['passed'])
        self.assertEqual(result['delta_nll'], 0.0)
        self.assertEqual(result['delta_se'], 0.0)
        self.assertEqual(result['top1_agreement'], 1.0)
        self.assertEqual(result['top10_overlap'], 1.0)
        self.assertEqual(result['top10_exact_agreement'], 1.0)
        self.assertEqual(result['max_kl'], 0.0)
        self.assertAlmostEqual(result['ref']['ppl'], result['cand']['ppl'])
        text = nll_gate.format_summary(result)
        self.assertIn('NLL gate: PASS', text)
        self.assertIn('top-1 agreement: 100.00%', text)

    def test_drifted_logits_fail_gate(self):
        ref = self.make_rows()
        cand = [list(r) for r in ref]
        for row in cand:
            row[0] = 9.0       # wrong top-1
            row[1] = 0.0       # suppress reference target
            row[2] = 8.0       # displace a second reference top-10 token
        result = nll_gate.compare_logits(ref, cand, [1, 2])
        self.assertFalse(result['gate']['passed'])
        self.assertGreater(result['delta_nll'], 1.0)
        self.assertEqual(result['top1_agreement'], 0.0)
        self.assertLess(result['top10_overlap'], 1.0)
        self.assertGreater(result['max_kl'], 0.1)
        failed = {c['name'] for c in result['gate']['checks'] if not c['passed']}
        self.assertEqual(
            failed, {'nll_delta', 'top1_agreement', 'top10_overlap', 'max_kl'})
        self.assertIn('NLL gate: FAIL', nll_gate.format_summary(result))

    def test_gate_thresholds_are_configurable(self):
        ref = self.make_rows()
        cand = [list(r) for r in ref]
        cand[0][0] = 9.0
        cand[0][1] = 0.0
        strict = nll_gate.compare_logits(ref, cand, [1, 2])
        self.assertFalse(strict['gate']['passed'])
        relaxed = nll_gate.compare_logits(
            ref, cand, [1, 2], max_nll_delta=100.0, max_kl=100.0,
            min_top1=0.0, min_top10=0.0)
        self.assertTrue(relaxed['gate']['passed'])

    def test_paired_delta_se(self):
        ref = [[0.0, 0.0], [0.0, 0.0]]
        cand = [[1.0, 0.0], [2.0, 0.0]]
        result = nll_gate.compare_logits(
            ref, cand, [0, 0], max_nll_delta=100.0, max_kl=100.0,
            min_top1=0.0, min_top10=0.0)
        d1 = math.log1p(math.exp(-1.0)) - math.log(2.0)
        d2 = math.log1p(math.exp(-2.0)) - math.log(2.0)
        self.assertAlmostEqual(result['delta_nlls'][0], d1)
        self.assertAlmostEqual(result['delta_nlls'][1], d2)
        self.assertAlmostEqual(result['delta_nll'], (d1 + d2) / 2.0)
        self.assertAlmostEqual(result['delta_se'], abs(d1 - d2) / 2.0)

    def test_mismatched_inputs_raise(self):
        with self.assertRaisesRegex(ValueError, 'rows'):
            nll_gate.compare_logits([[0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]], [0, 1])
        with self.assertRaisesRegex(ValueError, 'targets'):
            nll_gate.compare_logits([[0.0, 1.0]], [[0.0, 1.0]], [0, 1])
        with self.assertRaisesRegex(ValueError, 'vocab'):
            nll_gate.compare_logits([[0.0, 1.0]], [[0.0, 1.0, 2.0]], [0])
        with self.assertRaisesRegex(ValueError, 'no positions'):
            nll_gate.compare_logits([], [], [])


class CliTests(unittest.TestCase):
    def test_parser_defaults_and_positions(self):
        parser = nll_gate.build_parser()
        args = parser.parse_args(['compare', '--ref-logits', 'r.f32',
                                  '--cand-logits', 'c.f32', '--targets', 't.u32'])
        self.assertEqual(args.command, 'compare')
        self.assertEqual(args.max_nll_delta, nll_gate.DEFAULT_MAX_NLL_DELTA)
        self.assertEqual(args.max_kl, nll_gate.DEFAULT_MAX_KL)
        self.assertEqual(args.min_top1, nll_gate.DEFAULT_MIN_TOP1)
        self.assertEqual(args.min_top10, nll_gate.DEFAULT_MIN_TOP10)
        self.assertEqual(args.top_k, 10)
        args = parser.parse_args(['compare', '--ref-dir', 'r', '--cand-dir', 'c',
                                  '--positions', '128, 512', '--json'])
        self.assertEqual(args.positions, [128, 512])
        self.assertTrue(args.json)
        args = parser.parse_args(['run', '--engine', 'gemma4', '--model', 'm',
                                  '--ids', 'i.u32', '--positions', '32',
                                  '--out-dir', 'd'])
        self.assertEqual(args.max_ctx, 1024)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(['compare', '--positions', '1,x'])
            with self.assertRaises(SystemExit):
                parser.parse_args(['run', '--engine', 'other', '--model', 'm',
                                   '--ids', 'i', '--positions', '1',
                                   '--out-dir', 'd'])

    def test_positions_from_ids(self):
        ids = [10, 11, 12, 13]
        self.assertEqual(nll_gate.positions_from_ids(ids, [1, 3]), [11, 13])
        with self.assertRaisesRegex(ValueError, 'out of range'):
            nll_gate.positions_from_ids(ids, [0])
        with self.assertRaisesRegex(ValueError, 'out of range'):
            nll_gate.positions_from_ids(ids, [4])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            nll_gate.positions_from_ids(ids, [2, 2])
        with self.assertRaisesRegex(ValueError, 'no positions'):
            nll_gate.positions_from_ids(ids, [])

    def test_cli_compare_exact_and_drift_json(self):
        ref_rows = [[0.0, 5.0, 1.0, 0.5], [0.0, 1.0, 5.0, 0.5]]
        with tempfile.TemporaryDirectory() as d:
            ref = os.path.join(d, 'ref.f32')
            cand = os.path.join(d, 'cand.f32')
            targets = os.path.join(d, 'targets.u32')
            write_f32(ref, ref_rows)
            write_f32(cand, ref_rows)
            write_u32(targets, [1, 2])

            code, out, err = run_cli([
                'compare', '--ref-logits', ref, '--cand-logits', cand,
                '--targets', targets, '--json'])
            self.assertEqual(code, 0, err)
            result = json.loads(out)
            self.assertTrue(result['gate']['passed'])
            self.assertEqual(result['positions'], 2)
            self.assertEqual(result['vocab'], 4)

            drifted = [list(r) for r in ref_rows]
            drifted[0][0] = 9.0
            drifted[0][1] = 0.0
            write_f32(cand, drifted)
            code, out, err = run_cli([
                'compare', '--ref-logits', ref, '--cand-logits', cand,
                '--targets', targets])
            self.assertEqual(code, 1, err)
            self.assertIn('NLL gate: FAIL', out)

    def test_cli_compare_ids_positions(self):
        with tempfile.TemporaryDirectory() as d:
            ids = os.path.join(d, 'ids.u32')
            write_u32(ids, [0, 1, 2, 3])
            ref = os.path.join(d, 'ref.f32')
            cand = os.path.join(d, 'cand.f32')
            rows = [[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]]
            write_f32(ref, rows)
            write_f32(cand, rows)
            code, out, err = run_cli([
                'compare', '--ref-logits', ref, '--cand-logits', cand,
                '--ids', ids, '--positions', '1,3', '--per-position', '--json'])
            self.assertEqual(code, 0, err)
            result = json.loads(out)
            self.assertEqual(result['targets'], [1, 3])
            self.assertEqual(result['labels'], ['pos_1', 'pos_3'])

    def test_cli_invalid_inputs_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            ref = os.path.join(d, 'ref.f32')
            cand = os.path.join(d, 'cand.f32')
            targets = os.path.join(d, 'targets.u32')
            write_f32(ref, [[0.0, 1.0]])
            write_f32(cand, [[0.0, 1.0]])
            write_u32(targets, [0])
            code, _, err = run_cli([
                'compare', '--ref-logits', ref, '--cand-logits', cand])
            self.assertEqual(code, 2)
            self.assertIn('--targets', err)
            code, _, err = run_cli([
                'compare', '--ref-dir', os.path.join(d, 'missing'),
                '--cand-dir', os.path.join(d, 'missing')])
            self.assertEqual(code, 2)
            self.assertIn('manifest.json', err)
            code, _, err = run_cli([
                'compare', '--ref-logits', ref, '--cand-logits', cand,
                '--targets', targets, '--vocab', '3'])
            self.assertEqual(code, 2)
            self.assertIn('rows of vocab', err)
            ids = os.path.join(d, 'ids.u32')
            write_u32(ids, [1, 2])
            code, _, err = run_cli([
                'compare', '--ref-logits', ref, '--cand-logits', cand,
                '--ids', ids, '--positions', '5'])
            self.assertEqual(code, 2)
            self.assertIn('out of range', err)

    def make_fake_vein(self, directory, fail=False):
        path = os.path.join(directory, 'fake_vein.py')
        if fail:
            body = (
                f'#!{sys.executable}\n'
                'import sys\n'
                'sys.stderr.write("simulated GPU failure\\n")\n'
                'sys.exit(3)\n')
        else:
            body = (
                f'#!{sys.executable}\n'
                'import struct, sys\n'
                'prefix = open(sys.argv[4], "rb").read()\n'
                'n = len(prefix) // 4\n'
                'row = [0.0, 0.0, 0.0]\n'
                'row[n % 3] = 5.0\n'
                'open(sys.argv[5], "wb").write(struct.pack("<3f", *row))\n')
        with open(path, 'w') as f:
            f.write(body)
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        return path

    def test_cli_run_and_manifest_compare(self):
        with tempfile.TemporaryDirectory() as d:
            vein = self.make_fake_vein(d)
            ids = os.path.join(d, 'ids.u32')
            write_u32(ids, [1, 2, 0, 1])
            ref_dir = os.path.join(d, 'ref')
            cand_dir = os.path.join(d, 'cand')
            for out_dir in (ref_dir, cand_dir):
                code, out, err = run_cli([
                    'run', '--engine', 'qwen', '--vein', vein,
                    '--model', 'model.gguf', '--ids', ids,
                    '--positions', '1,2,3', '--out-dir', out_dir])
                self.assertEqual(code, 0, err)
                self.assertIn('wrote', out)
                with open(os.path.join(out_dir, 'manifest.json')) as f:
                    manifest = json.load(f)
                self.assertEqual(manifest['positions'], [1, 2, 3])
                self.assertEqual(manifest['targets'], [2, 0, 1])
                self.assertEqual(manifest['vocab'], 3)
                self.assertEqual(
                    manifest['dumps'],
                    ['logits_pos_1.f32', 'logits_pos_2.f32', 'logits_pos_3.f32'])
                self.assertEqual(manifest['shader'], 'shaders/mac/qwen.metal')
                self.assertEqual(manifest['max_ctx'], 1024)
                for name in manifest['dumps']:
                    self.assertTrue(os.path.isfile(os.path.join(out_dir, name)))
                leftovers = [n for n in os.listdir(out_dir)
                             if n.startswith('.ids_pos_')]
                self.assertEqual(leftovers, [])

            code, out, err = run_cli([
                'compare', '--ref-dir', ref_dir, '--cand-dir', cand_dir,
                '--json'])
            self.assertEqual(code, 0, err)
            self.assertTrue(json.loads(out)['gate']['passed'])

            # Drift one candidate dump and confirm the gate fails.
            write_f32(os.path.join(cand_dir, 'logits_pos_2.f32'),
                      [[9.0, 0.0, 0.0]])
            code, out, err = run_cli([
                'compare', '--ref-dir', ref_dir, '--cand-dir', cand_dir])
            self.assertEqual(code, 1, err)
            self.assertIn('NLL gate: FAIL', out)

            # Mismatched manifests are rejected.
            with open(os.path.join(cand_dir, 'manifest.json')) as f:
                manifest = json.load(f)
            manifest['positions'] = [1, 2, 4]
            with open(os.path.join(cand_dir, 'manifest.json'), 'w') as f:
                json.dump(manifest, f)
            code, _, err = run_cli([
                'compare', '--ref-dir', ref_dir, '--cand-dir', cand_dir])
            self.assertEqual(code, 2)
            self.assertIn('positions differ', err)

    def test_cli_run_runner_failure_and_bad_positions(self):
        with tempfile.TemporaryDirectory() as d:
            vein = self.make_fake_vein(d, fail=True)
            ids = os.path.join(d, 'ids.u32')
            write_u32(ids, [1, 2, 0])
            code, _, err = run_cli([
                'run', '--engine', 'gemma4', '--vein', vein,
                '--model', 'm.gguf', '--ids', ids, '--positions', '1',
                '--out-dir', os.path.join(d, 'out')])
            self.assertEqual(code, 2)
            self.assertIn('simulated GPU failure', err)
            code, _, err = run_cli([
                'run', '--engine', 'gemma4', '--vein', vein,
                '--model', 'm.gguf', '--ids', ids, '--positions', '9',
                '--out-dir', os.path.join(d, 'out2')])
            self.assertEqual(code, 2)
            self.assertIn('out of range', err)


if __name__ == '__main__':
    unittest.main()
