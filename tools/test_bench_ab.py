import contextlib
import io
import json
import shlex
import sys
import unittest
from types import SimpleNamespace

import bench_ab


def ns(**overrides):
    base = dict(
        shader=None,
        draft_shader=None,
        model=None,
        draft_model=None,
        ids=None,
        max_ctx=512,
        max_layers=0,
        n_gen=32,
        n_draft=3,
        reps=3,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = bench_ab.main(argv)
    return code, out.getvalue(), err.getvalue()


class ParseMetricsTests(unittest.TestCase):
    def test_prefill_output(self):
        text = ('n_tokens=512 reps=3 prefill_ms=456.789 gpu_ms=400.123 '
                'tps=1120.5\n')
        self.assertEqual(bench_ab.parse_metrics(text), {
            'n_tokens': 512,
            'reps': 3,
            'prefill_ms': 456.789,
            'gpu_ms': 400.123,
            'tps': 1120.5,
        })

    def test_decode_output(self):
        text = ('reps=32 ms_per_token=19.400 gpu_ms_per_token=18.000 '
                'tps=51.55\n')
        metrics = bench_ab.parse_metrics(text)
        self.assertEqual(metrics['ms_per_token'], 19.4)
        self.assertEqual(metrics['gpu_ms_per_token'], 18.0)
        self.assertEqual(metrics['tps'], 51.55)
        self.assertEqual(metrics['reps'], 32)

    def test_dflash_spec_output(self):
        text = ('generated: 1 2 3\nspec_ms=123.456 tps=46.20 rounds=5 '
                'proposed=15 accepted=12 draft_ms=20.50 verify_ms=90.00 '
                'inject_ms=1.23 decode_steps=4 decode_ms=10.00\n')
        metrics = bench_ab.parse_metrics(text)
        self.assertEqual(metrics['spec_ms'], 123.456)
        self.assertEqual(metrics['draft_ms'], 20.5)
        self.assertEqual(metrics['verify_ms'], 90.0)
        self.assertEqual(metrics['decode_ms'], 10.0)
        self.assertEqual(metrics['accepted'], 12)
        self.assertNotIn('generated', metrics)

    def test_ignores_non_numeric_and_keeps_last_duplicate(self):
        text = 'foo=bar x=1.5 y=-2 z=3e-2 empty= tps=1 tps=2\n'
        self.assertEqual(bench_ab.parse_metrics(text), {
            'x': 1.5, 'y': -2, 'z': 0.03, 'tps': 2,
        })
        self.assertEqual(bench_ab.parse_metrics('no metrics here'), {})


class StatsAndSummaryTests(unittest.TestCase):
    def test_compute_stats(self):
        stats = bench_ab.compute_stats([10.0, 12.0, 14.0])
        self.assertEqual(stats['n'], 3)
        self.assertEqual(stats['median'], 12.0)
        self.assertEqual(stats['min'], 10.0)
        self.assertEqual(stats['max'], 14.0)
        self.assertEqual(stats['spread'], 4.0)
        self.assertAlmostEqual(stats['spread_pct'], 4.0 / 12.0 * 100.0)
        self.assertAlmostEqual(stats['mean'], 12.0)
        with self.assertRaisesRegex(ValueError, 'empty'):
            bench_ab.compute_stats([])
        single = bench_ab.compute_stats([5.0])
        self.assertEqual(single['stdev'], 0.0)
        self.assertIsNone(bench_ab.compute_stats([0.0])['spread_pct'])

    def test_metric_direction(self):
        self.assertFalse(bench_ab.metric_lower_is_better('tps'))
        self.assertTrue(bench_ab.metric_lower_is_better('prefill_ms'))
        self.assertTrue(bench_ab.metric_lower_is_better('ms_per_token'))
        self.assertTrue(bench_ab.metric_lower_is_better('spec_ms'))
        self.assertTrue(bench_ab.metric_lower_is_better('gpu_ms_per_token'))

    def test_abba_schedule(self):
        schedule = bench_ab.abba_schedule(2)
        self.assertEqual([row['side'] for row in schedule], [
            'baseline', 'candidate', 'candidate', 'baseline',
            'baseline', 'candidate', 'candidate', 'baseline',
        ])
        self.assertEqual([row['pair'] for row in schedule], [0, 0, 0, 0, 1, 1, 1, 1])
        with self.assertRaisesRegex(ValueError, 'pairs'):
            bench_ab.abba_schedule(0)

    def make_runs(self, base_vals, cand_vals):
        runs = []
        for pair, (a_vals, b_vals) in enumerate(zip(base_vals, cand_vals)):
            for side, values in (('baseline', a_vals), ('candidate', b_vals)):
                for value in values:
                    runs.append({
                        'pair': pair,
                        'side': side,
                        'wall_ms': 100.0,
                        'load_avg_before': [1.0, 1.0, 1.0],
                        'metrics': {'tps': value, 'prefill_ms': value},
                    })
        return runs

    def test_summarize_higher_is_better(self):
        runs = self.make_runs([[100, 102], [104, 106]], [[110, 112], [108, 110]])
        summary = bench_ab.summarize(runs, metric='tps', lower_is_better=False)
        self.assertEqual(summary['baseline']['median'], 103.0)
        self.assertEqual(summary['candidate']['median'], 110.0)
        self.assertEqual(summary['wins'], {'baseline': 0, 'candidate': 2, 'tie': 0})
        self.assertEqual(len(summary['paired']['pairs']), 2)
        self.assertEqual(summary['paired']['pairs'][0]['delta'], 10.0)
        self.assertAlmostEqual(summary['paired']['pairs'][0]['delta_pct'],
                               10.0 / 101.0 * 100.0)
        self.assertEqual(summary['paired']['median_delta'], 7.0)
        self.assertEqual(summary['paired']['aggregate_median_delta'], 7.0)
        self.assertIn('prefill_ms', summary['metrics'])
        self.assertEqual(summary['wall_ms']['baseline']['median'], 100.0)

    def test_summarize_lower_is_better(self):
        runs = self.make_runs([[100, 102], [104, 106]], [[90, 92], [110, 112]])
        summary = bench_ab.summarize(runs, metric='prefill_ms',
                                     lower_is_better=True)
        self.assertEqual(summary['wins'], {'baseline': 1, 'candidate': 1, 'tie': 0})
        self.assertEqual(summary['paired']['pairs'][0]['winner'], 'candidate')
        self.assertEqual(summary['paired']['pairs'][1]['winner'], 'baseline')
        self.assertLess(summary['paired']['pairs'][0]['delta'], 0)

    def test_summarize_missing_metric(self):
        runs = [{
            'pair': 0, 'side': 'baseline', 'wall_ms': 1.0,
            'load_avg_before': [], 'metrics': {'tps': 1.0},
        }, {
            'pair': 0, 'side': 'candidate', 'wall_ms': 1.0,
            'load_avg_before': [], 'metrics': {},
        }]
        with self.assertRaisesRegex(ValueError, 'no .tps. metric'):
            bench_ab.summarize(runs)
        with self.assertRaisesRegex(ValueError, 'no runs'):
            bench_ab.summarize([])


class CommandTests(unittest.TestCase):
    def test_presets(self):
        a = ns(model='M', ids='I')
        self.assertEqual(
            bench_ab.build_preset_command('gemma4-prefill', '/bin/base', a),
            ['/bin/base', 'gemma4', 'prefill-bench', 'M', 'I',
             'shaders/mac/gemma4.metal', '0', '3'])
        self.assertEqual(
            bench_ab.build_preset_command('gemma4-decode', '/bin/base', a),
            ['/bin/base', 'gemma4', 'bench', 'M', '3',
             'shaders/mac/gemma4.metal'])
        self.assertEqual(
            bench_ab.build_preset_command('qwen-prefill', '/bin/base', a),
            ['/bin/base', 'qwen', 'prefill-bench', 'M', 'I', '3',
             'shaders/mac/qwen.metal', '512'])
        self.assertEqual(
            bench_ab.build_preset_command('qwen-decode', '/bin/base', a),
            ['/bin/base', 'qwen', 'bench', 'M', '3',
             'shaders/mac/qwen.metal', '512'])
        spec = ns(model='M', draft_model='D', ids='I', shader='S',
                  draft_shader='DS', n_gen=16, n_draft=4)
        self.assertEqual(
            bench_ab.build_preset_command('gemma4-spec', '/bin/base', spec),
            ['/bin/base', 'gemma4', 'spec', 'M', 'D', 'I', '16', '4',
             'S', 'DS'])

    def test_preset_validation(self):
        with self.assertRaisesRegex(ValueError, 'requires --model'):
            bench_ab.build_preset_command('qwen-decode', '/bin/base', ns())
        with self.assertRaisesRegex(ValueError, 'requires --model and --ids'):
            bench_ab.build_preset_command('qwen-prefill', '/bin/base', ns())
        with self.assertRaisesRegex(ValueError, 'draft-model'):
            bench_ab.build_preset_command('gemma4-spec', '/bin/base',
                                          ns(model='M', ids='I'))
        with self.assertRaisesRegex(ValueError, 'unknown workload'):
            bench_ab.build_preset_command('nope', '/bin/base', ns())

    def test_substitute_reps_and_wrap(self):
        self.assertEqual(bench_ab.substitute_reps('run {reps}', 5), 'run 5')
        self.assertEqual(
            bench_ab.substitute_reps(['bin', '--reps', '{reps}'], 7),
            ['bin', '--reps', '7'])
        self.assertEqual(
            bench_ab.wrap_command(['echo', 'hi'], '/tmp/x.lock'),
            ['flock', '-x', '/tmp/x.lock', 'echo', 'hi'])
        self.assertEqual(
            bench_ab.wrap_command('echo hi', '/tmp/x.lock'),
            ['flock', '-x', '/tmp/x.lock', 'bash', '-c', 'echo hi'])
        self.assertEqual(bench_ab.wrap_command('echo hi', None),
                         ['bash', '-c', 'echo hi'])
        self.assertEqual(bench_ab.wrap_command(['echo'], ''),
                         ['echo'])


class RunBenchmarkTests(unittest.TestCase):
    def test_run_benchmark_interleaves_and_records_host_state(self):
        calls = []
        host_calls = []

        def fake_host():
            host_calls.append(len(host_calls))
            return {'uptime': f'up {len(host_calls)}', 'load_avg': [1.5, 1.0, 0.5]}

        class Proc:
            def __init__(self, stdout):
                self.returncode = 0
                self.stdout = stdout
                self.stderr = ''

        def fake_runner(argv, capture_output=True, text=True):
            cmd = argv[-1]
            calls.append(argv)
            if 'base' in cmd:
                return Proc('n_tokens=512 prefill_ms=100.0 tps=1000.0\n')
            return Proc('n_tokens=512 prefill_ms=90.0 tps=1100.0\n')

        ticks = iter(range(100))
        runs = bench_ab.run_benchmark(
            'base run {reps}', 'cand run {reps}', pairs=2, reps=5,
            lock='/tmp/test.lock', runner=fake_runner, host_fn=fake_host,
            clock=lambda: next(ticks))
        self.assertEqual([r['side'] for r in runs], [
            'baseline', 'candidate', 'candidate', 'baseline',
            'baseline', 'candidate', 'candidate', 'baseline',
        ])
        self.assertEqual([r['pair'] for r in runs], [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(calls[0][-1], 'base run 5')
        self.assertEqual(calls[1][-1], 'cand run 5')
        self.assertEqual(calls[0][:4], ['flock', '-x', '/tmp/test.lock', 'bash'])
        for run in runs:
            self.assertEqual(run['wall_ms'], 1000.0)
            self.assertEqual(run['load_avg_before'], [1.5, 1.0, 0.5])
            self.assertEqual(run['load_avg_after'], [1.5, 1.0, 0.5])
            self.assertTrue(run['uptime_before'].startswith('up '))
            self.assertTrue(run['uptime_after'].startswith('up '))
            self.assertIn('tps', run['metrics'])

        summary = bench_ab.summarize(runs, metric='tps',
                                     lower_is_better=False)
        self.assertEqual(summary['baseline']['median'], 1000.0)
        self.assertEqual(summary['candidate']['median'], 1100.0)
        self.assertEqual(summary['wins']['candidate'], 2)
        self.assertEqual(summary['paired']['median_delta'], 100.0)

    def test_run_benchmark_raises_on_command_failure(self):
        class Proc:
            returncode = 1
            stdout = ''
            stderr = 'boom'

        def fake_runner(*args, **kwargs):
            return Proc()

        with self.assertRaisesRegex(RuntimeError, 'exit 1.*boom'):
            bench_ab.run_benchmark(
                ['base'], ['cand'], pairs=1, lock=None,
                runner=fake_runner,
                host_fn=lambda: {'uptime': '', 'load_avg': []},
                clock=lambda: 0.0)


class CliTests(unittest.TestCase):
    def test_cli_generic_json(self):
        py = shlex.quote(sys.executable)
        base = (f"{py} -c \"print('n_tokens=512 prefill_ms=10.0 "
                f"tps=100.0')\"")
        cand = (f"{py} -c \"print('n_tokens=512 prefill_ms=9.0 "
                f"tps=111.1')\"")
        code, out, err = run_cli([
            '--baseline-cmd', base, '--candidate-cmd', cand,
            '--metric', 'tps', '--pairs', '1', '--reps', '1',
            '--lock', '', '--json',
        ])
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(report['config']['pairs'], 1)
        self.assertEqual(report['config']['reps'], 1)
        self.assertIsNone(report['config']['lock'])
        self.assertEqual(len(report['runs']), 4)
        self.assertEqual(report['summary']['candidate']['median'], 111.1)
        self.assertEqual(report['summary']['wins']['candidate'], 1)
        for run in report['runs']:
            self.assertIn('wall_ms', run)
            self.assertIn('load_avg_before', run)
            self.assertIn('uptime_before', run)

    def test_cli_text_and_auto_lower_metric(self):
        py = shlex.quote(sys.executable)
        base = f"{py} -c \"print('prefill_ms=10.0 tps=100.0')\""
        cand = f"{py} -c \"print('prefill_ms=9.0 tps=111.1')\""
        code, out, err = run_cli([
            '--baseline-cmd', base, '--candidate-cmd', cand,
            '--metric', 'prefill_ms', '--pairs', '1',
            '--lock', '', '--reps', '1',
        ])
        self.assertEqual(code, 0, err)
        self.assertIn('metric=prefill_ms (lower is better)', out)
        self.assertIn('wins: candidate 1, baseline 0, ties 0', out)
        self.assertIn('per-pair:', out)

    def test_cli_errors_exit_2(self):
        code, out, err = run_cli([])
        self.assertEqual(code, 2)
        self.assertIn('specify --workload', err)

        code, out, err = run_cli([
            '--baseline-cmd', 'echo tps=1',
            '--candidate-cmd', 'false',
            '--pairs', '1', '--lock', '',
        ])
        self.assertEqual(code, 2)
        self.assertIn('command failed', err)

        code, out, err = run_cli([
            '--baseline-cmd', 'echo hello',
            '--candidate-cmd', 'echo hello',
            '--pairs', '1', '--lock', '',
        ])
        self.assertEqual(code, 2)
        self.assertIn("no 'tps' metric", err)

        code, out, err = run_cli([
            '--workload', 'gemma4-prefill',
            '--baseline-cmd', 'true', '--candidate-cmd', 'true',
        ])
        self.assertEqual(code, 2)
        self.assertIn('use either --workload', err)


if __name__ == '__main__':
    unittest.main()
