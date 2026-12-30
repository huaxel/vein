import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import burst_prefill
import check_hygiene
import check_manifest
import common
import gpuclients
import scoreboard
import server_protocol_test
import shared_prefix_bench

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class QuietWindowTests(unittest.TestCase):
    def test_quiet_resets_streak_when_foreign_process_appears(self):
        times = iter([0, 1, 2, 3, 4, 5, 6])
        with mock.patch.object(common.time, 'time', side_effect=lambda: next(times)), \
             mock.patch.object(common.time, 'sleep') as sleep, \
             mock.patch.object(common, '_mem_available_mib', return_value=64), \
             mock.patch.object(common, '_read_int_file', return_value=1), \
             mock.patch.object(common, '_load_average', return_value=0.5), \
             mock.patch.object(common, 'foreign', side_effect=[[], ['busy'], [], [], [], []]) as foreign:
            common.quiet(limit=100)
        self.assertEqual(foreign.call_count, 6)
        self.assertEqual(sleep.call_count, 5)

    def test_quiet_rejects_zero_timeout_and_negative_limit(self):
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            common.quiet(limit=-1)
        with mock.patch.object(common.time, 'time', return_value=0.0), \
             mock.patch.object(common, '_mem_available_mib') as mem:
            with self.assertRaisesRegex(RuntimeError, 'no quiet window'):
                common.quiet(limit=0)
        mem.assert_not_called()

    def test_foreign_keeps_malformed_lines_and_filters_idle_and_own_processes(self):
        lines = [
            '',
            '123 busy 0% gtt 10 MiB idle',
            '123 busy x% gtt 10 MiB malformed',
            'no busy field at all',
            '456 busy 5% gtt 0 MiB blood-host serve',
            '789 busy 5% gtt 0 MiB /bin/gufo serve',
            '790 busy 3% gtt 0 MiB python train.py',
        ]
        with mock.patch.object(common, '_gpuclients_lines', return_value=lines):
            out = common.foreign()
        self.assertEqual(out, [
            '123 busy x% gtt 10 MiB malformed',
            'no busy field at all',
            '790 busy 3% gtt 0 MiB python train.py',
        ])

    def test_parse_meminfo_and_loadavg_reject_malformed_values(self):
        with mock.patch('builtins.open', mock.mock_open(read_data='MemAvailable: lots\n')):
            with self.assertRaisesRegex(RuntimeError, 'MemAvailable'):
                common._mem_available_mib()
        with mock.patch('builtins.open', mock.mock_open(read_data='not-a-number 0.1\n')):
            with self.assertRaisesRegex(RuntimeError, 'loadavg'):
                common._load_average()


class GpuClientsUnitTests(unittest.TestCase):
    def test_snap_sums_engines_parses_gtt_and_skips_bad_files(self):
        good = (
            'drm-client-id:\t9\n'
            'drm-engine-gfx:\t100 ns\n'
            'drm-engine-compute:\t25 ns\n'
            'drm-resident-gtt:\t2048 KiB\n'
        )
        no_gtt = 'drm-client-id:\t10\ndrm-engine-gfx:\t7 ns\n'
        files = ['/proc/111/fdinfo/1', '/proc/222/fdinfo/2', '/proc/333/fdinfo/3', '/proc/444/fdinfo/4']

        def fake_open(path, *args, **kwargs):
            if path == files[0]:
                return io.StringIO(good)
            if path == files[1]:
                return io.StringIO(no_gtt)
            if path == files[2]:
                raise OSError('gone')
            return io.StringIO('pos:\t0\n')

        with mock.patch.object(gpuclients.glob, 'glob', return_value=files), \
             mock.patch('builtins.open', side_effect=fake_open):
            seen = gpuclients.snap()
        self.assertEqual(seen, {'9': ('111', 125, 2), '10': ('222', 7, 0)})

    def test_sample_uses_thresholds_ordering_and_unknown_cmdline(self):
        before = {'1': ('10', 0, 10), '2': ('20', 0, 10), '3': ('30', 0, 10)}
        after = {
            '1': ('10', 10_000_000, 10),   # 1% busy
            '2': ('20', 0, 80),            # 80 MiB held
            '3': ('30', 0, 5),             # idle and small
        }

        def fake_open(path, *args, **kwargs):
            if path == '/proc/10/cmdline':
                return io.StringIO('worker\0one')
            raise OSError('gone')

        with mock.patch.object(gpuclients, 'snap', side_effect=[before, after]), \
             mock.patch.object(gpuclients.time, 'sleep') as sleep, \
             mock.patch('builtins.open', side_effect=fake_open):
            lines = gpuclients.sample(interval=0)
        sleep.assert_called_once_with(0)
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith('20 busy 0% gtt 80 MiB ?'))
        self.assertEqual(lines[1], '10 busy 1% gtt 10 MiB worker one')

    def test_common_subprocess_fallback_reports_exit_and_stderr(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'gpuclients.py')
            with open(path, 'w') as f:
                f.write("print('legacy')\n")
            with mock.patch.object(common, 'T', d), \
                 mock.patch.object(common.subprocess, 'run',
                                   return_value=mock.Mock(returncode=2, stdout='', stderr='boom\n')):
                with self.assertRaisesRegex(RuntimeError, 'exit 2.*boom'):
                    common._gpuclients_lines()

    def test_common_missing_gpuclients_path_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(common, 'T', d), \
                 mock.patch.object(common.os.path, 'isfile', return_value=False):
                with self.assertRaisesRegex(RuntimeError, 'missing gpuclients.py'):
                    common.gpuclients_path()


class ServerProtocolUnitTests(unittest.TestCase):
    def test_json_request_builder_sets_body_and_headers(self):
        body, headers = server_protocol_test.json_request({'x': 'café', 'n': 2})
        self.assertEqual(json.loads(body), {'x': 'café', 'n': 2})
        self.assertEqual(headers['Content-Type'], 'application/json')
        self.assertEqual(headers['Content-Length'], str(len(body)))

    def test_sse_frames_parse_events_and_done(self):
        body = (b'event: message_start\ndata: {"type":"message_start"}\n\n'
                b'\n\n'
                b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                b'data: [DONE]\n\n')
        frames = server_protocol_test.sse_frames(body)
        self.assertEqual(frames[0], ('message_start', {'type': 'message_start'}))
        self.assertEqual(frames[1][0], None)
        self.assertEqual(frames[1][1]['choices'][0]['delta']['content'], 'hi')
        self.assertEqual(frames[2], (None, '[DONE]'))

    def test_anthropic_sse_parser_requires_event_and_data(self):
        body = (b'event: content_block_delta\n'
                b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"x"}}\n\n')
        events = server_protocol_test.parse_anthropic_sse_body(body)
        self.assertEqual(events[0][0], 'content_block_delta')
        self.assertEqual(server_protocol_test.ServerProtocolTest.parse_anthropic_sse(body), events)
        with self.assertRaises(AssertionError):
            server_protocol_test.parse_anthropic_sse_body(b'data: {"type":"x"}\n\n')
        with self.assertRaises(AssertionError):
            server_protocol_test.parse_anthropic_sse_body(b'event: x\n\n')

    def test_post_json_request_builder_without_server(self):
        class Fake:
            post_json = server_protocol_test.ServerProtocolTest.post_json

            def request(self, method, path, body=None, headers=None, timeout=120):
                self.seen = (method, path, body, headers, timeout)
                return (200, 'application/json', b'{}')

        fake = Fake()
        self.assertEqual(fake.post_json('/v1/x', {'a': 1}, timeout=7),
                         (200, 'application/json', b'{}'))
        method, path, body, headers, timeout = fake.seen
        self.assertEqual((method, path, timeout), ('POST', '/v1/x', 7))
        self.assertEqual(json.loads(body), {'a': 1})
        self.assertEqual(headers['Content-Type'], 'application/json')

    def test_free_port_returns_positive_port(self):
        port = server_protocol_test.free_port()
        self.assertIsInstance(port, int)
        self.assertGreater(port, 0)
        self.assertLessEqual(port, 65535)


class ScoreboardUnitTests(unittest.TestCase):
    def test_fmt_tps_handles_empty_missing_and_values(self):
        self.assertEqual(scoreboard.fmt_tps([]), '-')
        self.assertEqual(scoreboard.fmt_tps([None, 0]), '-')
        self.assertEqual(scoreboard.fmt_tps([10.0]), '10.0 [10.0-10.0] n1')
        self.assertEqual(scoreboard.fmt_tps([10.0, 20.0, 30.0]),
                         '20.0 [10.0-30.0] n3')

    def test_load_rows_handles_blank_lines_and_malformed_rows(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'runs.jsonl')
            with open(path, 'w') as f:
                f.write('\n{"engine":"vein off","case":"code","tps":1.0}\n\n')
            self.assertEqual(scoreboard.load_rows(path),
                             [{'engine': 'vein off', 'case': 'code', 'tps': 1.0}])
            with open(path, 'w') as f:
                f.write('{bad json}\n')
            with self.assertRaisesRegex(SystemExit, 'invalid JSON'):
                scoreboard.load_rows(path)
            with open(path, 'w') as f:
                f.write('[1,2,3]\n')
            with self.assertRaisesRegex(SystemExit, 'JSON object'):
                scoreboard.load_rows(path)
        with self.assertRaisesRegex(SystemExit, 'no runs file'):
            scoreboard.load_rows(os.path.join(d, 'missing.jsonl'))

    def test_report_tolerates_missing_columns_and_formats_numeric_cells(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'runs.jsonl'), 'w') as f:
                f.write(json.dumps({'engine': 'vein off', 'case': 'code', 'tps': 12.34}) + '\n')
                f.write(json.dumps({'engine': 'vein off', 'case': 'code', 'foreign': [], 'tps': 14.56}) + '\n')
                f.write(json.dumps({'engine': 'vein off', 'case': 'readme', 'foreign': ['x']}) + '\n')
                f.write(json.dumps({'engine': None, 'case': None}) + '\n')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                scoreboard.report(d)
        text = out.getvalue()
        self.assertIn('vein off', text)
        self.assertIn('13.4 [12.3-14.6] n2', text)
        self.assertIn('shared-GPU runs: 1 of 4', text)
        self.assertIn(' - ', text)

    def test_resets_counts_only_amdgpu_reset_or_timeout_lines(self):
        text = ('amdgpu 0000:01:00.0: ring gfx timeout\n'
                'amdgpu: GPU reset(7)\n'
                'other device timeout\n')
        with mock.patch.object(scoreboard.subprocess, 'run',
                               return_value=mock.Mock(stdout=text)) as run:
            self.assertEqual(scoreboard.resets(123), 2)
        self.assertEqual(run.call_args[0][0][:2], ['journalctl', '-k'])


class BurstPrefillUnitTests(unittest.TestCase):
    def test_packed_prefill_argv_and_validation(self):
        argv = burst_prefill.packed_prefill_argv('/tmp/out/blood-host', '/tmp/tokens.i32', 128, 8, 3)
        self.assertEqual(argv, ['/tmp/out/blood-host', 'packed-prefill',
                                burst_prefill.S1, burst_prefill.S2,
                                '/tmp/tokens.i32', '128', '8', '3'])
        for args in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (-1, 1, 1)):
            with self.assertRaises(ValueError):
                burst_prefill.packed_prefill_argv('b', 't', *args)

    def test_slices_exact_total_and_single_token_spread(self):
        toks = tuple(range(10))
        self.assertEqual(burst_prefill.slices(toks, 5, 2),
                         [(0, 1, 2, 3, 4), (5, 6, 7, 8, 9)])
        self.assertEqual(burst_prefill.slices(toks, 2, 3),
                         [(0, 1), (2, 3), (4, 5)])
        self.assertEqual(burst_prefill.slices(tuple(range(5)), 2, 4),
                         [(0, 1), (1, 2), (2, 3), (3, 4)])
        with self.assertRaises(ValueError):
            burst_prefill.slices(toks, -1, 2)
        with self.assertRaises(ValueError):
            burst_prefill.slices(toks, 2, -1)


class LlamaDumpArgTests(unittest.TestCase):
    def test_pure_argument_parser_compiles_and_validates(self):
        compiler = shutil.which('g++') or shutil.which('c++')
        if not compiler:
            self.skipTest('no C++ compiler available')
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, 'test_args.cpp')
            exe = os.path.join(d, 'test_args')
            with open(src, 'w') as f:
                f.write(r'''
#include "llama_dump_args.h"
#include <cassert>
#include <string>
int main() {
    DumpArgs out;
    std::string err;
    char a0[] = "llama_dump", a1[] = "m.gguf", a2[] = "ids.u32", a3[] = "out", a4[] = "blk";
    char * short_argv[] = {a0, a1, a2, a3, nullptr};
    assert(!parse_dump_args(4, short_argv, out, err));
    assert(err == "usage");
    char empty[] = "";
    char * empty_model[] = {a0, empty, a2, a3, a4, nullptr};
    assert(!parse_dump_args(5, empty_model, out, err));
    assert(err == "empty path argument");
    char * empty_filter[] = {a0, a1, a2, a3, empty, nullptr};
    assert(!parse_dump_args(5, empty_filter, out, err));
    assert(err == "empty NAME_SUBSTR filter");
    char * good[] = {a0, a1, a2, a3, a4, a2, nullptr};
    assert(parse_dump_args(6, good, out, err));
    assert(out.model_path == "m.gguf");
    assert(out.ids_path == "ids.u32");
    assert(out.outdir == "out");
    assert(out.filters.size() == 2);
    assert(out.filters[0] == "blk" && out.filters[1] == "ids.u32");
    return 0;
}
''')
            build = subprocess.run([compiler, '-std=c++17', '-I', os.path.join(ROOT, 'tools'),
                                    src, '-o', exe], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


class RepoHygieneTests(unittest.TestCase):
    def test_python_coverage_and_compile(self):
        self.assertEqual(check_hygiene.python_coverage_errors(), [])

    def test_all_shell_scripts_parse(self):
        self.assertEqual(check_hygiene.shell_syntax_errors(), [])

    def test_docs_and_scripts_have_no_conflict_markers_or_trailing_whitespace(self):
        self.assertEqual(check_hygiene.hygiene_errors(), [])

    def test_manifest_and_generated_launchers_are_consistent_and_idempotent(self):
        self.assertEqual(check_manifest.check(), [])
        self.assertEqual(check_manifest.check(), [])
        entries, errors = check_manifest.parse_manifest(
            'coop k_a\nwmma k_a\nbad k_b\ncoop nope\n')
        self.assertEqual(entries, [('coop', 'k_a'), ('wmma', 'k_a'),
                                   ('bad', 'k_b'), ('coop', 'nope')])
        self.assertTrue(any('duplicate' in e for e in errors))
        self.assertTrue(any('unknown kind' in e for e in errors))
        self.assertTrue(any('invalid kernel name' in e for e in errors))

    def test_build_scripts_syntax_quoting_and_fake_shader_dry_run(self):
        for rel in ('gufo_host/build.sh', 'shaders/build.sh'):
            path = os.path.join(ROOT, rel)
            result = subprocess.run(['bash', '-n', path], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        shellcheck = shutil.which('shellcheck')
        if shellcheck:
            result = subprocess.run([shellcheck, '-S', 'warning',
                                     os.path.join(ROOT, 'gufo_host/build.sh'),
                                     os.path.join(ROOT, 'shaders/build.sh')],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with tempfile.TemporaryDirectory(prefix='vein spaces ') as d:
            out = os.path.join(d, 'host out')
            missing_gufo = os.path.join(d, 'missing gufo')
            env = dict(os.environ, GUFO=missing_gufo, BLOOD_BIN_DIR=d)
            result = subprocess.run([os.path.join(ROOT, 'gufo_host', 'build.sh'), out],
                                    env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(missing_gufo, result.stdout + result.stderr)
            self.assertTrue(os.path.isdir(out))

            tools = os.path.join(d, 'tool dir')
            os.mkdir(tools)
            log = os.path.join(d, 'calls.log')
            glslc = os.path.join(tools, 'fake glslc')
            spirv = os.path.join(tools, 'fake spirv-val')
            with open(glslc, 'w') as f:
                f.write('#!/usr/bin/env bash\nset -euo pipefail\n'
                        'printf "%s\\n" "$@" >> "$VEIN_TEST_LOG"\n'
                        'prev=""\nfor a in "$@"; do\n'
                        '  if [ "$prev" = "-o" ]; then mkdir -p "$(dirname "$a")"; : > "$a"; fi\n'
                        '  prev="$a"\ndone\n')
            with open(spirv, 'w') as f:
                f.write('#!/usr/bin/env bash\nset -euo pipefail\n'
                        'printf "VAL %s\\n" "$@" >> "$VEIN_TEST_LOG"\n')
            os.chmod(glslc, 0o755)
            os.chmod(spirv, 0o755)
            shader_out = os.path.join(d, 'shader out')
            env = dict(os.environ, GLSLC=glslc, SPIRV_VAL=spirv, VEIN_TEST_LOG=log)
            result = subprocess.run([os.path.join(ROOT, 'shaders', 'build.sh'), shader_out],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(os.path.isfile(os.path.join(shader_out, 'routed_q4k.spv')))
            with open(log) as f:
                calls = f.read()
            self.assertIn(os.path.join(shader_out, 'routed_q4k.spv'), calls)
            self.assertIn('VAL --target-env\nVAL vulkan1.3', calls)


class SharedPrefixBenchTests(unittest.TestCase):
    def test_payloads_and_summary(self):
        system = shared_prefix_bench.make_system_prompt('m', 2)
        self.assertIn('m Follow this shared system instruction carefully.', system)
        req = shared_prefix_bench.build_request(system, 'Explain why ice floats.',
                                                64, 0.25)
        self.assertEqual(req['messages'][1]['content'], 'Explain why ice floats.')
        self.assertEqual(req['max_tokens'], 64)
        self.assertEqual(req['temperature'], 0.25)
        self.assertFalse(req['enable_thinking'])
        self.assertTrue(req['cache_prompt'])
        cold_req = shared_prefix_bench.build_request(
            system, 'Explain why ice floats.', 64, 0.25, cache_prompt=False)
        self.assertFalse(cold_req['cache_prompt'])
        with self.assertRaises(ValueError):
            shared_prefix_bench.make_system_prompt('m', 0)
        with self.assertRaises(ValueError):
            shared_prefix_bench.build_request(system, 'x', 0)
        results = [
            {'wall_s': 0.5, 'completion_tokens': 20,
             'timings': {'cache_n': 601, 'prompt_n': 21,
                         'predicted_per_second': 40.0, 'prompt_ms': 100.0},
             'usage': {'prompt_tokens': 622}},
            {'wall_s': 0.25, 'completion_tokens': 10,
             'timings': {'cache_n': 601, 'prompt_n': 20},
             'usage': {'prompt_tokens': 621}},
        ]
        out = shared_prefix_bench.summarize('conc', 601, 2, 64, 0.75, results)
        self.assertEqual(out['agg_tok_s'], 40.0)
        self.assertEqual(out['cache_n'], [601, 601])
        self.assertEqual(out['prompt_n'], [21, 20])
        self.assertEqual(out['completion_tokens'], 30)
        with self.assertRaises(ValueError):
            shared_prefix_bench.summarize('bad', 601, 1, 1, 1.0, results)
        with self.assertRaises(ValueError):
            shared_prefix_bench.summarize('seq', 601, 1, 1, 0.0, results)
        cold = shared_prefix_bench.summarize('cold', 0, 2, 64, 0.75, results)
        self.assertEqual(cold['mode'], 'cold')
        self.assertEqual(cold['prefix_n'], 0)
        with self.assertRaises(ValueError):
            shared_prefix_bench.summarize('cold', 601, 1, 1, 1.0, results)
        with self.assertRaises(ValueError):
            shared_prefix_bench.summarize('seq', 0, 1, 1, 1.0, results)

    def test_cold_prompts_and_reuse_checks(self):
        good = [
            {'wall_s': 0.5, 'completion_tokens': 20,
             'timings': {'cache_n': 601, 'prompt_n': 21},
             'usage': {'prompt_tokens': 622}},
        ]
        shared_prefix_bench.check_reuse('seq', 601, good)
        shared_prefix_bench.check_reuse('conc', 601, good)
        cold_good = [
            {'wall_s': 0.5, 'completion_tokens': 20,
             'timings': {'cache_n': 0, 'prompt_n': 622},
             'usage': {'prompt_tokens': 622}},
        ]
        shared_prefix_bench.check_reuse('cold', 0, cold_good)
        with self.assertRaises(RuntimeError):
            shared_prefix_bench.check_reuse('seq', 601, [
                {'wall_s': 0.5, 'completion_tokens': 20,
                 'timings': {'cache_n': 0, 'prompt_n': 622},
                 'usage': {'prompt_tokens': 622}}])
        with self.assertRaises(RuntimeError):
            shared_prefix_bench.check_reuse('seq', 601, [
                {'wall_s': 0.5, 'completion_tokens': 20,
                 'timings': {'cache_n': 601, 'prompt_n': 622},
                 'usage': {'prompt_tokens': 622}}])
        with self.assertRaises(RuntimeError):
            shared_prefix_bench.check_reuse('cold', 0, good)
        with self.assertRaises(RuntimeError):
            shared_prefix_bench.check_reuse('cold', 0, [
                {'wall_s': 0.5, 'completion_tokens': 20,
                 'timings': {'cache_n': 0, 'prompt_n': 600},
                 'usage': {'prompt_tokens': 622}}])
        with self.assertRaises(ValueError):
            shared_prefix_bench.check_reuse('bad', 0, [])
        slots = [
            {'id': 0, 'state': 'pinned', 'pinned': True, 'n_prompt_tokens': 100},
            {'id': 1, 'state': 'pinned', 'pinned': True, 'n_prompt_tokens': 600},
            {'id': 2, 'state': 'processing', 'pinned': False, 'n_prompt_tokens': 600},
        ]
        self.assertEqual(shared_prefix_bench.find_pinned_to_release(
            slots, {0}, 600), 1)
        self.assertEqual(shared_prefix_bench.find_pinned_to_release(
            slots, {0, 1}, 600), None)
        self.assertEqual(shared_prefix_bench.find_pinned_to_release(
            slots, set(), 999), None)


if __name__ == '__main__':
    unittest.main()
