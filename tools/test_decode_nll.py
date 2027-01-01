"""GPU-free tests for tools/decode_nll.py (paired decode-path NLL/KL gate).

The fixtures write exactly what `blood-host decode-nll` writes — PREFIX.nll.txt,
PREFIX.p<pos>.f32 rows and PREFIX.manifest.json — so the comparison is exercised
without a model, a GPU or a tokenizer.
"""

import contextlib
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest

import decode_nll

K = 64
N = 128
STRIDE = 8
VOCAB = 4


def write_f32(path, rows):
    flat = [x for row in rows for x in row]
    with open(path, 'wb') as f:
        data = struct.pack(f'<{len(flat)}f', *flat)
        f.write(data + decode_nll.fnv1a64(data).to_bytes(8, 'little'))


def write_run(directory, prefix, nlls, top1s, rows=None, targets=None,
              env=None, k=K, stride=STRIDE, vocab=VOCAB, n=N):
    """Write one decode-nll run under `directory` and return its prefix."""
    if targets is None:
        targets = [(i * 3 + 1) % vocab for i in range(k)]
    if rows is None:
        rows = [[0.0] * vocab for _ in range(len(range(0, k, stride)))]
    positions = [n + i for i in range(k)]
    kl_positions = positions[::stride]
    os.makedirs(directory, exist_ok=True)
    dumps = []
    for at, pos in enumerate(kl_positions):
        name = f'{prefix}.p{pos}.f32'
        write_f32(os.path.join(directory, name), [rows[at]])
        dumps.append(name)
    nll_name = f'{prefix}.nll.txt'
    lines = ['# decode-nll: pos nll target top1']
    for i in range(k):
        lines.append(f'{positions[i]} {nlls[i]!r} {targets[i]} {top1s[i]}')
    with open(os.path.join(directory, nll_name), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    manifest = {
        'command': 'decode-nll',
        'n': n,
        'k': k,
        'stride': stride,
        'vocab': vocab,
        'positions': positions,
        'targets': targets,
        'kl_positions': kl_positions,
        'kl_dumps': dumps,
        'nll_file': nll_name,
        'env': env or {'VEIN_Q4_DENSE': '', 'VEIN_Q4_GROUPS': ''},
    }
    path = os.path.join(directory, f'{prefix}.manifest.json')
    with open(path, 'w') as f:
        json.dump(manifest, f, indent=2)
    return os.path.join(directory, prefix)


def uniform_run(directory, prefix, base_nll=2.0):
    nlls = [base_nll + 0.01 * (i % 5) for i in range(K)]
    top1s = [(i * 3 + 1) % VOCAB for i in range(K)]
    return write_run(directory, prefix, nlls, top1s)


TOL = '0.01'


def pair_args(ref, cand, *extra):
    """decode_nll CLI arguments, with the required NLL tolerance."""
    return ['pair', '--ref', ref, '--cand', cand,
            '--max-nll-delta', TOL, *extra]


def cmp2(ref, cand, **kwargs):
    """decode_nll.compare with the required NLL tolerance."""
    return decode_nll.compare(ref, cand, float(TOL), **kwargs)

def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = decode_nll.main(argv)
    return code, out.getvalue(), err.getvalue()


class IdenticalRunTests(unittest.TestCase):
    def test_identical_runs_show_no_change(self):
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            cand = uniform_run(d, 'base2')
            code, out, _ = run_cli(pair_args(ref, cand))
            self.assertEqual(code, 0, out)
            self.assertIn('PASS', out)
            self.assertIn('NLL delta (cand-ref): +0.000000', out)
            self.assertIn('mean 0.000000', out)

    def test_identical_runs_have_zero_block_and_naive_error(self):
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            result = cmp2(ref, ref)
            self.assertEqual(result['delta_nll'], 0.0)
            self.assertEqual(result['delta_se'], 0.0)
            self.assertEqual(result['naive_se'], 0.0)
            self.assertEqual(result['delta_nll_ucb'], 0.0)
            self.assertEqual(result['top1_agreement'], 1.0)
            self.assertEqual(result['max_kl'], 0.0)


class KnownBadTests(unittest.TestCase):
    def test_known_bad_nll_delta_must_fail(self):
        """+0.5 NLL on every position, uniform KL: the gate must reject it."""
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            nlls = [2.0 + 0.01 * (i % 5) + 0.5 for i in range(K)]
            top1s = [(i * 3 + 1) % VOCAB for i in range(K)]
            cand = write_run(d, 'bad', nlls, top1s)
            code, out, _ = run_cli(pair_args(ref, cand))
            self.assertEqual(code, 1, out)
            self.assertIn('FAIL', out)
            self.assertIn('gate nll_ucb', out)
            self.assertIn('FAIL  (paired NLL change upper', out)

    def test_known_bad_top1_loss_must_fail(self):
        """Identical NLL but every argmax flipped: top-1 agreement must fail."""
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            nlls = [2.0 + 0.01 * (i % 5) for i in range(K)]
            top1s = [(i * 3 + 2) % VOCAB for i in range(K)]
            cand = write_run(d, 'flip', nlls, top1s)
            code, out, _ = run_cli(pair_args(ref, cand))
            self.assertEqual(code, 1, out)
            self.assertIn('gate top1_agreement', out)
            self.assertIn('0.00%', out)

    def test_known_bad_kl_fails_only_when_asked(self):
        """Mean KL is reported but not gated; --max-kl turns it into a check."""
        with tempfile.TemporaryDirectory() as d:
            kl_rows = len(range(0, K, STRIDE))
            ref = uniform_run(d, 'base')
            nlls = [2.0 + 0.01 * (i % 5) for i in range(K)]
            top1s = [(i * 3 + 1) % VOCAB for i in range(K)]
            bad_rows = [[6.0, 0.0, 0.0, 0.0]] * kl_rows
            cand = write_run(d, 'peak', nlls, top1s, rows=bad_rows)
            code, out, _ = run_cli(pair_args(ref, cand))
            self.assertEqual(code, 0, out)
            self.assertIn('not gated', out)
            code, out, _ = run_cli(
                pair_args(ref, cand, '--max-kl', '0.01'))
            self.assertEqual(code, 1, out)
            self.assertIn('gate max_kl', out)


class BlockErrorTests(unittest.TestCase):
    def test_block_se_exceeds_naive_se_on_correlated_shift(self):
        """A run that shifts one half of the text must not look precise."""
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            nlls = [2.0 + 0.01 * (i % 5) + (0.2 if i >= K // 2 else 0.0)
                    for i in range(K)]
            top1s = [(i * 3 + 1) % VOCAB for i in range(K)]
            cand = write_run(d, 'shift', nlls, top1s)
            result = cmp2(ref, cand, block=8)
            self.assertGreater(result['delta_nll'], 0.09)
            self.assertGreater(result['delta_se'], 2.0 * result['naive_se'])
            self.assertGreater(result['delta_nll_ucb'], result['delta_nll'])

    def test_block_means_and_error_are_exact(self):
        values = [1.0, 1.0, 3.0, 3.0]
        self.assertEqual(decode_nll.block_means(values, 2), [1.0, 3.0])
        se, blocks = decode_nll.block_standard_error(values, 2)
        self.assertEqual(blocks, 2)
        # sample sd of [1, 3] is sqrt(2), SE = sqrt(2) / sqrt(2) = 1.0
        self.assertAlmostEqual(se, 1.0, places=12)

    def test_single_block_is_refused(self):
        """One block has no standard error, so the gate refuses rather than passes."""
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            nlls = [2.0 + 0.01 * (i % 5) + 0.001 for i in range(K)]
            top1s = [(i * 3 + 1) % VOCAB for i in range(K)]
            cand = write_run(d, 'small', nlls, top1s)
            with self.assertRaisesRegex(decode_nll.RunError, 'no standard error'):
                cmp2(ref, cand, block=K)
            code, _, err = run_cli(
                pair_args(ref, cand, '--block', str(K)))
            self.assertEqual(code, 2)
            self.assertIn('no standard error', err)
            result = cmp2(ref, cand, block=K // 2)
            self.assertEqual(result['blocks'], 2)

    def test_upper_confidence_bound_is_above_the_mean(self):
        ucb = decode_nll.upper_confidence_bound(0.01, 0.02, 0.95)
        self.assertAlmostEqual(ucb, 0.01 + 1.6448536269514722 * 0.02, places=9)
        two_sided = decode_nll.upper_confidence_bound(0.0, 0.0, 0.5)
        self.assertEqual(two_sided, 0.0)


class KlTests(unittest.TestCase):
    def test_kl_matches_the_closed_form(self):
        with tempfile.TemporaryDirectory() as d:
            kl_rows = len(range(0, K, STRIDE))
            ref_rows = [[0.0, 0.0, 0.0, 0.0]] * kl_rows
            cand_rows = [[1.0, 0.0, 0.0, 0.0]] * kl_rows
            ref = uniform_run(d, 'base')
            nlls = [2.0 + 0.01 * (i % 5) for i in range(K)]
            top1s = [(i * 3 + 1) % VOCAB for i in range(K)]
            cand = write_run(d, 'cand', nlls, top1s, rows=cand_rows)
            result = cmp2(ref, cand)
            p = [0.25] * 4
            log_q = decode_nll.nll_gate.log_softmax([1.0, 0.0, 0.0, 0.0])
            expected = sum(pi * (math.log(pi) - lq)
                           for pi, lq in zip(p, log_q))
            self.assertAlmostEqual(result['mean_kl'], expected, places=9)
            self.assertGreater(result['mean_kl'], 0.01)
            self.assertEqual(result['kl_positions'], len(range(0, K, STRIDE)))
            # the reference row's argmax is a tie at id 0; the candidate's is 0
            self.assertEqual(result['kl_top1_agreement'], 1.0)

    def test_damaged_dumps_are_invalid_input_not_a_gate_failure(self):
        for damage in (lambda d: d[:-8], lambda d: bytes([d[0] ^ 1]) + d[1:]):
            with tempfile.TemporaryDirectory() as tmp:
                ref = uniform_run(tmp, 'ref')
                cand = uniform_run(tmp, 'cand')
                with open(cand + '.manifest.json') as f:
                    path = json.load(f)['kl_dumps'][0]
                path = decode_nll._sibling(cand, path)
                with open(path, 'rb') as f:
                    data = f.read()
                with open(path, 'wb') as f:
                    f.write(damage(data))
                self.assertEqual(run_cli(pair_args(ref, cand))[0], 2)

    def test_checksum_matches_the_fnv1a_reference_vector(self):
        self.assertEqual(decode_nll.fnv1a64(b'a'), 0xaf63dc4c8601ec8c)

    def test_missing_dump_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            os.unlink(os.path.join(d, 'base.p128.f32'))
            code, _, err = run_cli(pair_args(ref, ref))
            self.assertEqual(code, 2)
            self.assertIn('missing logits dump', err)


class ValidationTests(unittest.TestCase):
    def test_max_nll_delta_is_required(self):
        """No default ceiling: argparse must refuse a pair without one."""
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            with self.assertRaises(SystemExit) as caught:
                run_cli(['pair', '--ref', ref, '--cand', ref])
            self.assertEqual(caught.exception.code, 2)

    def test_missing_manifest_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            code, _, err = run_cli(
                pair_args(os.path.join(d, 'nope'), os.path.join(d, 'nope')))
            self.assertEqual(code, 2)
            self.assertIn('missing', err)

    def test_different_targets_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            nlls = [2.0] * K
            top1s = [(i * 3 + 1) % VOCAB for i in range(K)]
            targets = [(i * 3 + 1) % VOCAB for i in range(K)]
            targets[0] = (targets[0] + 1) % VOCAB
            cand = write_run(d, 'cand', nlls, top1s, targets=targets)
            code, _, err = run_cli(pair_args(ref, cand))
            self.assertEqual(code, 2)
            self.assertIn('different targets', err)

    def test_different_k_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            cand = write_run(d, 'cand', [2.0] * 8, [0] * 8, k=8)
            code, _, err = run_cli(pair_args(ref, cand))
            self.assertEqual(code, 2)
            self.assertIn('k differs', err)

    def test_truncated_nll_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            path = os.path.join(d, 'base.nll.txt')
            with open(path) as f:
                lines = f.readlines()
            with open(path, 'w') as f:
                f.writelines(lines[:-1])
            code, _, err = run_cli(pair_args(ref, ref))
            self.assertEqual(code, 2)
            self.assertIn('positions for k=', err)

    def test_prefixed_file_names_are_resolved(self):
        """blood-host writes PREFIX.p<pos>.f32, prefix directory included."""
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            cand = uniform_run(d, 'base')
            # rewrite the candidate's manifest the way decode-nll writes it:
            # names carry the prefix, which already contains the directory
            path = os.path.join(d, 'base.manifest.json')
            with open(path) as f:
                manifest = json.load(f)
            manifest['kl_dumps'] = [
                os.path.join(d, name) for name in manifest['kl_dumps']]
            manifest['nll_file'] = os.path.join(d, manifest['nll_file'])
            with open(path, 'w') as f:
                json.dump(manifest, f)
            result = cmp2(ref, cand)
            self.assertEqual(result['kl_positions'], len(range(0, K, STRIDE)))
            self.assertEqual(result['max_kl'], 0.0)

    def test_json_output_carries_the_measurements(self):
        with tempfile.TemporaryDirectory() as d:
            ref = uniform_run(d, 'base')
            nlls = [2.0 + 0.01 * (i % 5) + 0.08 for i in range(K)]
            top1s = [(i * 3 + 1) % VOCAB for i in range(K)]
            cand = write_run(d, 'cand', nlls, top1s)
            code, out, _ = run_cli(pair_args(ref, cand, '--json'))
            self.assertEqual(code, 1)
            result = json.loads(out)
            self.assertAlmostEqual(result['delta_nll'], 0.08, places=9)
            self.assertEqual(result['delta_se'], 0.0)
            self.assertEqual(result['k'], K)
            self.assertEqual(result['positions'][0], N)
            self.assertFalse(result['gate']['passed'])


if __name__ == '__main__':
    sys.exit(unittest.main())
