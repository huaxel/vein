"""GPU-free tests for tools/rf09_decode_nll.sh.

The model, the GPU and blood-host are replaced by a fake host that records every
call (arguments and VEIN_* environment) and writes small valid decode-nll dumps.
That makes the script's own logic testable: which arm gets which switches, in
what order, and whether a failure actually stops the run.
"""

import json
import os
import stat
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, 'tools', 'rf09_decode_nll.sh')

FAKE_HOST = r'''#!/usr/bin/env python3
"""Stand-in for blood-host: records the call and writes tiny valid dumps."""
import json
import os
import struct
import sys

args = sys.argv[1:]
SWITCHES = ('VEIN_Q4_DENSE', 'VEIN_Q4_GROUPS', 'VEIN_Q4_MODE', 'VEIN_GDN_F16')
vein = {k: os.environ[k] for k in SWITCHES if k in os.environ}
record = os.environ.get('FAKE_RECORD')
if record:
    with open(record, 'a') as f:
        f.write(json.dumps({'argv': args, 'vein': vein}, sort_keys=True) + '\n')

cmd = args[0] if args else ''

if cmd in ('decode-gen', 'dflash-gen'):
    if os.environ.get('FAKE_FAIL_SPEED'):
        print('fake host: speed run fails on purpose', file=sys.stderr)
        sys.exit(1)
    no_gain = os.environ.get('FAKE_SPEED_GAIN', '1') == '0'
    noisy = os.environ.get('FAKE_SPEED_NOISY', '0') == '1'
    counter = os.environ.get('FAKE_SPEED_COUNT')
    index = 0
    if counter:
        if os.path.isfile(counter):
            with open(counter) as f:
                index = int(f.read().strip() or '0')
        with open(counter, 'w') as f:
            f.write(str(index + 1))
    on = 'VEIN_Q4_DENSE' in vein
    if noisy:
        # on runs at 0.90x and 1.05x of off: the intervals overlap
        ms = 15.0 * ((0.90 if index % 4 == 1 else 1.05) if on else 1.0)
    elif no_gain:
        ms = 15.0 * (1.1 if on else 1.0)
    else:
        ms = 15.0 * (0.85 if on else 1.0)
    tps = 1000.0 / ms
    if cmd == 'decode-gen':
        print('decode step (device, 40 layers + head): median %.3f ms = %.2f '
              'tokens/s; host input prep median 1.000 ms' % (ms, tps))
    else:
        print('dflash: 16 tokens in 8 passes = 2 per pass; drafts accepted 8/16, '
              'copied 8/8; mean %.3f ms = %.2f tokens/s (depth 7)' % (ms, tps))
    sys.exit(0)

if cmd != 'decode-nll':
    print('fake host: unexpected command: ' + ' '.join(args), file=sys.stderr)
    sys.exit(2)

shard1, shard2, tokens, n, k, stride, prefix = args[1:8]
n, k, stride = int(n), int(k), int(stride)

fail = os.environ.get('FAKE_FAIL_ARM')
if fail and prefix.endswith(fail):
    print('fake host: arm fails on purpose', file=sys.stderr)
    sys.exit(1)

shift = 0.5 if prefix.endswith('/q4all') else 0.0
if os.environ.get('FAKE_NO_BAD') and prefix.endswith('/q4all'):
    shift = 0.0
named = os.environ.get('FAKE_SHIFT_ARM')
if named and prefix.endswith(named):
    shift += 0.5

vocab = 4
positions = [n + i for i in range(k)]
targets = [(i * 3 + 1) % vocab for i in range(k)]
with open(prefix + '.nll.txt', 'w') as f:
    f.write('# decode-nll: pos nll target top1\n')
    for i in range(k):
        nll = 2.0 + 0.01 * (i % 5) + shift
        f.write('%d %r %d %d\n' % (positions[i], nll, targets[i], targets[i]))
dumps = []
for pos in positions[::stride]:
    name = prefix + '.p%d.f32' % pos
    with open(name, 'wb') as f:
        data = struct.pack('<4f', 0.0, 0.0, 0.0, 0.0)
        h = 0xcbf29ce484222325
        for byte in data:
            h = ((h ^ byte) * 0x100000001b3) & (2 ** 64 - 1)
        f.write(data + h.to_bytes(8, 'little'))
    dumps.append(name)
manifest = {
    'command': 'decode-nll',
    'n': n,
    'k': k,
    'stride': stride,
    'vocab': vocab,
    'positions': positions,
    'targets': targets,
    'kl_positions': positions[::stride],
    'kl_dumps': dumps,
    'nll_file': prefix + '.nll.txt',
    'env': vein,
}
with open(prefix + '.manifest.json', 'w') as f:
    json.dump(manifest, f)
sys.exit(0)
'''


class ScriptRun:
    """One execution of the script against the fake host."""

    def __init__(self, extra_env=None, args=None, write_out=True):
        self.tmp = tempfile.mkdtemp(prefix='rf09-script-test.')
        self.out = os.path.join(self.tmp, 'out')
        self.record = os.path.join(self.tmp, 'record.jsonl')
        self.lock = os.path.join(self.tmp, 'gpu.lock')
        fake = os.path.join(self.tmp, 'fake-host')
        with open(fake, 'w') as f:
            f.write(FAKE_HOST)
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR | stat.S_IXGRP)
        tokens = os.path.join(self.tmp, 'tokens.u32')
        if write_out:
            with open(tokens, 'wb') as f:
                f.write(b'\0' * 4 * 256)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith('VEIN_') and not k.startswith('FAKE_')}
        env.update({
            'HOST': fake,
            'VEIN_GPU_LOCK': self.lock,
            'FAKE_RECORD': self.record,
            'FAKE_SPEED_COUNT': os.path.join(self.tmp, 'speed-count'),
            'BLOCK': '32',
        })
        env.update(extra_env or {})
        argv = [SCRIPT] + (args if args is not None else
                           [self.out, 's1.gguf', 's2.gguf', tokens,
                            'dflash.gguf', '128', '64', '8'])
        proc = subprocess.run(argv, capture_output=True, text=True, env=env)
        self.returncode = proc.returncode
        self.stdout = proc.stdout
        self.stderr = proc.stderr

    def calls(self):
        if not os.path.isfile(self.record):
            return []
        with open(self.record) as f:
            return [json.loads(line) for line in f if line.strip()]

    def arms(self):
        return [c for c in self.calls() if c['argv'][0] == 'decode-nll']

    def speeds(self):
        return [c for c in self.calls()
                if c['argv'][0] in ('decode-gen', 'dflash-gen')]

    def path(self, name):
        return os.path.join(self.tmp, name)

    def read(self, name):
        path = self.path(name)
        if not os.path.isfile(path):
            return ''
        with open(path) as f:
            return f.read()


class HappyPathTests(unittest.TestCase):
    def setUp(self):
        self.run = ScriptRun()
        self.run_ok = self.run

    def test_exit_zero_and_all_arms_ran(self):
        run = self.run
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        prefixes = [c['argv'][-1].rsplit('/', 1)[-1] for c in run.arms()]
        self.assertEqual(prefixes, ['base', 'base2', 'plumb', 'q4mask3',
                                    'q4all'])

    def test_each_arm_gets_its_switches(self):
        run = self.run
        envs = {c['argv'][-1].rsplit('/', 1)[-1]: c['vein']
                for c in run.arms()}
        self.assertEqual(envs['base'], {})
        self.assertEqual(envs['base2'], {})
        self.assertEqual(envs['plumb'],
                         {'VEIN_Q4_DENSE': '1', 'VEIN_Q4_GROUPS': '0'})
        self.assertEqual(envs['q4mask3'], {'VEIN_Q4_DENSE': '1'})
        self.assertEqual(envs['q4all'],
                         {'VEIN_Q4_DENSE': '1', 'VEIN_Q4_GROUPS': '63'})

    def test_arm_arguments_match_the_documented_form(self):
        run = self.run
        argv = run.arms()[0]['argv']
        self.assertEqual(argv[0], 'decode-nll')
        self.assertEqual(argv[1], 's1.gguf')
        self.assertEqual(argv[2], 's2.gguf')
        self.assertTrue(argv[3].endswith('tokens.u32'))
        self.assertEqual(argv[4:7], ['128', '64', '8'])
        self.assertTrue(argv[7].endswith('/out/base'))

    def test_speed_ab_runs_before_the_arms_interleaved(self):
        run = self.run
        kinds = [c['argv'][0] for c in run.calls()]
        self.assertEqual(kinds[:8], ['dflash-gen'] * 4 + ['decode-gen'] * 4)
        self.assertEqual(kinds[8:], ['decode-nll'] * 5)
        dflash = run.speeds()[:4]
        self.assertEqual([c['vein'] for c in dflash],
                         [{}, {'VEIN_Q4_DENSE': '1'}, {'VEIN_Q4_DENSE': '1'}, {}])
        decode = run.speeds()[4:]
        self.assertEqual([c['vein'] for c in decode],
                         [{}, {'VEIN_Q4_DENSE': '1'}, {'VEIN_Q4_DENSE': '1'}, {}])
        self.assertTrue(os.path.isfile(run.path('out/speed-dflash-off-1.log')))
        self.assertTrue(os.path.isfile(run.path('out/speed-decode-gen-on-2.log')))

    def test_speed_verdict_is_reported(self):
        text = self.run.read('out/run.log')
        self.assertIn('gain resolved', text)
        self.assertIn('ms [', text)  # the off/on spread, not just the mean
        self.assertNotIn('no gain resolved', text)

    def test_lock_path_override_is_honoured(self):
        self.assertTrue(os.path.exists(self.run.lock))

    def test_controls_and_pairs_are_written(self):
        text = self.run.read('out/pairs.txt')
        for label in ('identical-run', 'plumbing-control', 'rf09-q4mask3',
                      'known-bad-q4all'):
            self.assertIn('### ' + label, text)
        self.assertIn('tolerance 0.01', self.run.read('out/run.log'))
        self.assertIn('+0.010000', text)
        self.assertIn('known-bad arm failed the gate as required',
                      self.run.read('out/run.log'))


class SpeedParseTests(unittest.TestCase):
    """The A/B regexes must keep matching what blood-host actually prints.

    If a host print is reworded the parse silently finds nothing, speed_ab says
    "could not read ms" and the early-exit logic degrades to "no measurement".
    These assertions make that drift a test failure instead.
    """

    def test_host_sources_still_print_the_parsed_fields(self):
        with open(os.path.join(ROOT, 'gufo_host', 'host', 'decode.blood')) as f:
            decode = f.read()
        with open(os.path.join(ROOT, 'gufo_host', 'host', 'dflash.blood')) as f:
            dflash = f.read()
        self.assertIn(
            'decode step (device, 40 layers + head): median $ms ms = $tps '
            'tokens/s', decode)
        self.assertIn('mean $ms ms = $tps tokens/s', dflash)

    def test_script_expressions_parse_rendered_host_lines(self):
        import re
        with open(SCRIPT) as f:
            script = f.read()
        exprs = re.findall(r"'(/\^[^']+)'", script)
        self.assertEqual(len(exprs), 2, exprs)
        decode_line = ('decode step (device, 40 layers + head): median 15.070 ms '
                       '= 66.36 tokens/s; host input prep median 1.235 ms')
        dflash_line = ('dflash: 16 tokens in 8 passes = 2 per pass; drafts '
                       'accepted 8/16, copied 8/8; mean 25.300 ms = 59.10 '
                       'tokens/s (depth 7)')
        out = {}
        for expr in exprs:
            for line in (decode_line, dflash_line):
                proc = subprocess.run(['sed', '-nE', expr],
                                      input=line + '\n', capture_output=True,
                                      text=True)
                if proc.stdout.strip():
                    out.setdefault(line.split()[0], []).append(
                        proc.stdout.strip())
        self.assertEqual(out.get('decode'), ['15.070'])
        self.assertEqual(out.get('dflash:'), ['25.300'])


class AbortTests(unittest.TestCase):
    def test_failing_arm_aborts_before_any_comparison(self):
        run = ScriptRun({'FAKE_FAIL_ARM': '/q4mask3'})
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertEqual([c['argv'][-1].rsplit('/', 1)[-1] for c in run.arms()],
                         ['base', 'base2', 'plumb', 'q4mask3'])
        self.assertIn("STOP: arm 'q4mask3' failed", run.read('out/run.log'))
        self.assertEqual(run.read('out/pairs.txt').strip(), '')

    def test_failing_speed_run_aborts_before_the_arms(self):
        run = ScriptRun({'FAKE_FAIL_SPEED': '1'})
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertEqual(run.arms(), [])
        self.assertIn("STOP: speed run 'dflash-off-1' failed",
                      run.read('out/run.log'))

    def test_differing_identical_run_aborts(self):
        run = ScriptRun({'FAKE_SHIFT_ARM': '/base2'})
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn('base and base2 differ', run.read('out/run.log'))
        text = run.read('out/pairs.txt')
        self.assertIn('### identical-run', text)
        self.assertNotIn('### rf09-q4mask3', text)

    def test_differing_plumbing_control_aborts(self):
        run = ScriptRun({'FAKE_SHIFT_ARM': '/plumb'})
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn('not numerically inert', run.read('out/run.log'))
        text = run.read('out/pairs.txt')
        self.assertIn('### plumbing-control', text)
        self.assertNotIn('### rf09-q4mask3', text)

    def test_overlapping_runs_do_not_resolve_a_gain(self):
        """Repeats differ by more than the effect: that is not evidence."""
        run = ScriptRun({'FAKE_SPEED_NOISY': '1'})
        log = run.read('out/run.log')
        self.assertIn('NO gain resolved (runs overlap)', log)
        # both A/Bs unresolved, so the run ends before the arms
        self.assertEqual(run.returncode, 3, run.stdout + run.stderr)
        self.assertEqual(run.arms(), [])

    def test_no_speed_gain_stops_the_experiment(self):
        run = ScriptRun({'FAKE_SPEED_GAIN': '0'})
        self.assertEqual(run.returncode, 3, run.stdout + run.stderr)
        self.assertEqual(run.arms(), [])
        self.assertIn('no gain resolved', run.read('out/run.log'))

    def test_no_speed_gain_continues_when_asked(self):
        run = ScriptRun({'FAKE_SPEED_GAIN': '0', 'SPEED_ABORT': '0'})
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(len(run.arms()), 5)
        self.assertIn('SPEED_ABORT=0', run.read('out/run.log'))

    def test_usage_exit_without_arguments(self):
        run = ScriptRun(args=[])
        self.assertEqual(run.returncode, 2)
        self.assertIn('speed A/B first', run.stderr)

    def test_long_quality_run_keeps_speed_runs_within_the_graph_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = ScriptRun(args=[os.path.join(tmp, 'out'), 's1', 's2', 'tok',
                                  'df', '1024', '4096', '512'])
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            with open(run.record) as f:
                argvs = [json.loads(line)['argv'] for line in f]
        speed_k = {a[5] for a in argvs if a[0] == 'decode-gen'}
        speed_k |= {a[6] for a in argvs if a[0] == 'dflash-gen'}
        self.assertEqual(speed_k, {'512'})
        self.assertEqual({a[5] for a in argvs if a[0] == 'decode-nll'}, {'4096'})

    def test_speed_run_past_the_graph_limit_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = ScriptRun(args=[os.path.join(tmp, 'out'), 's1', 's2', 'tok',
                                  'df', '1600', '4096'])
            self.assertEqual(run.returncode, 2)
            self.assertFalse(os.path.exists(run.record))

    def test_k_smaller_than_two_blocks_is_refused(self):
        out = tempfile.mkdtemp(prefix='rf09-script-k.')
        run = ScriptRun(args=[out, 's1', 's2', 't', 'd', '128', '32', '8'])
        self.assertEqual(run.returncode, 2)
        with open(os.path.join(out, 'run.log')) as f:
            self.assertIn('fewer than two blocks', f.read())


class SensitivityTests(unittest.TestCase):
    def test_tolerance_override_reaches_the_tool(self):
        run = ScriptRun({'MAX_NLL_DELTA': '0.004'})
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('tolerance 0.004', run.read('out/run.log'))
        self.assertIn('+0.004000', run.read('out/pairs.txt'))

    def test_insensitive_gate_is_reported(self):
        """A known-bad arm that passes must be called out, not trusted."""
        run = ScriptRun({'FAKE_NO_BAD': '1'})
        self.assertEqual(run.returncode, 5, run.stdout + run.stderr)
        log = run.read('out/run.log')
        self.assertIn('PASSED the gate', log)
        self.assertIn('before trusting rf09-q4mask3', log)

    def test_failed_candidate_is_visible_in_the_exit_status(self):
        run = ScriptRun({'FAKE_SHIFT_ARM': 'q4mask3'})
        self.assertEqual(run.returncode, 4, run.stdout + run.stderr)


if __name__ == '__main__':
    unittest.main()
