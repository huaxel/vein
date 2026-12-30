import contextlib
import importlib.util
import io
import os
import re
import struct
import tempfile
import unittest
from unittest import mock

import burst_prefill
import common
import gpuclients
import scoreboard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_script(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CommonTests(unittest.TestCase):
    def test_gpuclients_path_prefers_vein_gh_dir(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'gpuclients.py')
            with open(path, 'w') as f:
                f.write('')
            with mock.patch.object(common, 'T', d):
                self.assertEqual(common.gpuclients_path(), path)

    def test_gpuclients_path_falls_back_to_tools(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(common, 'T', d):
                path = common.gpuclients_path()
        self.assertTrue(path.endswith(os.path.join('tools', 'gpuclients.py')))
        self.assertTrue(os.path.isfile(path))

    def test_clr_lib_prefers_env_and_resolves_nix(self):
        with mock.patch.dict(os.environ, {'VEIN_CLR': '/custom/clr'}):
            self.assertEqual(common.clr_lib(), '/custom/clr')
        with mock.patch.object(common, '_CLR_LIB_CACHE', None), \
             mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(common.subprocess, 'run',
                               return_value=mock.Mock(returncode=0, stdout='/nix/store/clr-1\n')) as run:
            self.assertEqual(common.clr_lib(), '/nix/store/clr-1/lib')
            self.assertEqual(common.clr_lib(), '/nix/store/clr-1/lib')
            self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args[0][0][:2], ['nix', 'build'])

    def test_foreign_filters_own_processes(self):
        lines = [
            '',
            '123 busy 10% gtt 100 MiB blood-host serve',
            '456 busy 5% gtt 50 MiB python train.py',
            '789 busy 1% gtt 10 MiB /bin/gufo serve',
            '790 busy 0% gtt 1106 MiB tts-server',
        ]
        with mock.patch.object(common, '_gpuclients_lines', return_value=lines):
            self.assertEqual(common.foreign(), ['456 busy 5% gtt 50 MiB python train.py'])

    def test_gpuclients_module_is_loaded_once(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'gpuclients.py')
            count = os.path.join(d, 'loads')
            with open(path, 'w') as f:
                f.write("import os\n"
                        "with open(os.environ['VEIN_TEST_LOADS'], 'a') as fh:\n"
                        "    fh.write('x')\n"
                        "def sample():\n    return ['1 busy 2% gtt 3 MiB x']\n")
            with mock.patch.dict(os.environ, {'VEIN_TEST_LOADS': count}), \
                 mock.patch.object(common, 'T', d):
                self.assertEqual(common._gpuclients_lines(), ['1 busy 2% gtt 3 MiB x'])
                self.assertEqual(common._gpuclients_lines(), ['1 busy 2% gtt 3 MiB x'])
            with open(count) as f:
                self.assertEqual(f.read(), 'x')

    def test_gpuclients_legacy_script_uses_subprocess(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'gpuclients.py')
            with open(path, 'w') as f:
                f.write("print('legacy top level')\n")
            with mock.patch.object(common, 'T', d), \
                 mock.patch.object(common.subprocess, 'run',
                                   return_value=mock.Mock(returncode=0, stdout='1 busy 2% gtt 3 MiB x\n', stderr='')) as run:
                lines = common._gpuclients_lines()
        self.assertEqual(lines, ['1 busy 2% gtt 3 MiB x'])
        self.assertEqual(run.call_args[0][0], ['python3', path])

    def test_ids_reads_little_endian_i32(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'sample.i32'), 'wb') as f:
                f.write(struct.pack('<3i', 1, -2, 3))
            with mock.patch.object(common, 'P', d):
                self.assertEqual(common.ids('sample'), (1, -2, 3))

    def test_ids_rejects_partial_word(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'sample.i32'), 'wb') as f:
                f.write(b'\x01\x02\x03')
            with mock.patch.object(common, 'P', d):
                with self.assertRaisesRegex(ValueError, 'not a multiple of 4'):
                    common.ids('sample')

    def test_read_int_file_reports_path(self):
        with self.assertRaisesRegex(RuntimeError, 'cannot read'):
            common._read_int_file('/nonexistent/vein-test-file')

    def test_quiet_rejects_negative_limit(self):
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            common.quiet(limit=-1)

    def test_meminfo_and_load_helpers_report_missing_data(self):
        with mock.patch('builtins.open', mock.mock_open(read_data='MemTotal: 1 kB\n')):
            with self.assertRaisesRegex(RuntimeError, 'MemAvailable'):
                common._mem_available_mib()
        with mock.patch('builtins.open', mock.mock_open(read_data='')):
            with self.assertRaisesRegex(RuntimeError, 'loadavg'):
                common._load_average()

    def test_meminfo_and_load_helpers_parse_values(self):
        with mock.patch('builtins.open', mock.mock_open(read_data='MemTotal: 1 kB\nMemAvailable: 67108864 kB\n')):
            self.assertEqual(common._mem_available_mib(), 64)
        with mock.patch('builtins.open', mock.mock_open(read_data='0.25 0.1 0.1 1/100 1234\n')):
            self.assertEqual(common._load_average(), 0.25)

    def test_vocab_uses_vein_cli(self):
        seen = {}
        def fake_run(args, **kwargs):
            seen['args'] = args
            seen['kwargs'] = kwargs
            with open(args[3], 'rb') as f:
                seen['ids'] = struct.unpack('<3I', f.read())
            return mock.Mock(stdout=b'ABC')
        with mock.patch.object(common, 'vein_bin', return_value='/bin/vein'), \
             mock.patch.object(common, 'S1', '/model.gguf'), \
             mock.patch.object(common.subprocess, 'run', side_effect=fake_run):
            decode = common.vocab()
            self.assertEqual(decode([7, 8, 9]), 'ABC')
        self.assertEqual(seen['args'][:3], ['/bin/vein', 'detokenize', '/model.gguf'])
        self.assertEqual(seen['ids'], (7, 8, 9))
        self.assertTrue(seen['kwargs']['check'])


class GpuClientsTests(unittest.TestCase):
    def test_snap_parses_fdinfo_engine_time_and_gtt(self):
        text = 'drm-client-id:\t7\n' \
               'drm-engine-gfx:\t12345 ns\n' \
               'drm-engine-compute:\t500 ns\n' \
               'drm-memory-gtt:\t4096 KiB\n'
        with mock.patch.object(gpuclients.glob, 'glob', return_value=['/proc/123/fdinfo/4']):
            with mock.patch('builtins.open', mock.mock_open(read_data=text)):
                seen = gpuclients.snap()
        self.assertEqual(seen, {'7': ('123', 12845, 4)})

    def test_snap_skips_files_without_drm_client_id(self):
        with mock.patch.object(gpuclients.glob, 'glob', return_value=['/proc/9/fdinfo/1']):
            with mock.patch('builtins.open', mock.mock_open(read_data='pos:\t0\n')):
                self.assertEqual(gpuclients.snap(), {})

    def test_sample_rejects_negative_interval(self):
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            gpuclients.sample(interval=-1)

    def test_sample_aggregates_busy_time_and_filters_idle(self):
        before = {'7': ('123', 0, 10), '8': ('456', 0, 10)}
        after = {'7': ('123', 500_000_000, 10), '8': ('456', 0, 10)}
        def fake_open(path, *args, **kwargs):
            if path == '/proc/123/cmdline':
                return io.StringIO('blood-host\0serve')
            if path == '/proc/456/cmdline':
                return io.StringIO('idle\0worker')
            raise AssertionError(path)
        with mock.patch.object(gpuclients, 'snap', side_effect=[before, after]):
            with mock.patch('builtins.open', side_effect=fake_open):
                with mock.patch.object(gpuclients.time, 'sleep'):
                    lines = gpuclients.sample(interval=0)
        self.assertEqual(len(lines), 1)
        self.assertIn('123 busy 50% gtt 10 MiB blood-host serve', lines[0])


class BurstPrefillTests(unittest.TestCase):
    def test_slices_contiguous_and_spread(self):
        toks = tuple(range(20))
        self.assertEqual(burst_prefill.slices(toks, 4, 2), [(0, 1, 2, 3), (4, 5, 6, 7)])
        self.assertEqual(burst_prefill.slices(toks, 8, 3),
                         [(0, 1, 2, 3, 4, 5, 6, 7), (6, 7, 8, 9, 10, 11, 12, 13),
                          (12, 13, 14, 15, 16, 17, 18, 19)])

    def test_slices_rejects_nonpositive_dimensions(self):
        with self.assertRaises(ValueError):
            burst_prefill.slices((1, 2), 0, 1)
        with self.assertRaises(ValueError):
            burst_prefill.slices((1, 2), 1, 0)

    def test_burst_rejects_nonpositive_reps(self):
        with self.assertRaisesRegex(ValueError, 'reps'):
            burst_prefill.gufo_burst(lambda x: '', (1, 2), reps=0)
        with self.assertRaisesRegex(ValueError, 'reps'):
            burst_prefill.vein_burst('/tmp/nonexistent', 'tokens.i32', reps=0)


class ScoreboardTests(unittest.TestCase):
    def test_report_missing_file_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                scoreboard.report(d)

    def test_report_reads_rows_and_ignores_blank_lines(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'runs.jsonl')
            with open(path, 'w') as f:
                f.write('{"engine": "vein off", "case": "code", "foreign": [], "tps": 10.0}\n\n')
            with mock.patch('builtins.print'):
                scoreboard.report(d)

    def test_main_rejects_zero_rounds_before_running(self):
        import sys
        with mock.patch.object(sys, 'argv', ['scoreboard.py', 'out', 'host', '0']):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    scoreboard.main()

    def test_main_rejects_missing_host_directory(self):
        import sys
        with mock.patch.object(sys, 'argv', ['scoreboard.py', 'out', '/nonexistent/host', '1']):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    scoreboard.main()

    def test_main_rejects_missing_output_directory(self):
        import sys
        with tempfile.TemporaryDirectory() as host:
            with mock.patch.object(sys, 'argv', ['scoreboard.py', '/nonexistent/out', host, '1']):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        scoreboard.main()

    def test_resets_reports_missing_journalctl(self):
        with mock.patch.object(scoreboard.subprocess, 'run', side_effect=OSError('no journalctl')):
            with self.assertRaisesRegex(RuntimeError, 'cannot read kernel journal'):
                scoreboard.resets(0)


class ScriptTests(unittest.TestCase):
    def test_exact_spv_marks_float_ops_and_fixes_barrier(self):
        exact_spv = load_script('exact_spv', 'blood_gpu/exact_spv.py')
        src = (
            '%uint = OpTypeInt 32 0\n'
            '%float = OpTypeFloat 32\n'
            '%one = OpFAdd %float %a %b\n'
            'OpControlBarrier %uint_2 %uint_2 %uint_16\n'
        )
        out, summary = exact_spv.transform(src)
        self.assertEqual(summary, (1, 1, 0))
        self.assertIn('OpDecorate %one NoContraction', out)
        self.assertIn('OpControlBarrier %uint_2 %uint_2 %vein_barrier_sem', out)
        self.assertIn('%vein_barrier_sem = OpConstant %uint 264', out)

    def test_exact_spv_moves_merge_before_branch(self):
        exact_spv = load_script('exact_spv', 'blood_gpu/exact_spv.py')
        src = 'block:\nOpSelectionMerge %m None\n%x = OpIAdd %t %a %b\nOpBranch %m\n'
        fixed, changed = exact_spv.fix_merges(src)
        self.assertEqual(changed, 1)
        self.assertEqual(fixed.splitlines()[1:], ['%x = OpIAdd %t %a %b', 'OpSelectionMerge %m None', 'OpBranch %m'])

    def test_exact_spv_rejects_barrier_without_uint_type(self):
        exact_spv = load_script('exact_spv', 'blood_gpu/exact_spv.py')
        with self.assertRaisesRegex(ValueError, '32-bit integer'):
            exact_spv.transform('%float = OpTypeFloat 32\nOpControlBarrier %a %a %uint_16\n')

    def test_simd_shim_cli_rejects_missing_arguments(self):
        simd_shim = load_script('simd_shim', 'blood_gpu/simd_shim.py')
        import sys
        with mock.patch.object(sys, 'argv', ['simd_shim.py']):
            with self.assertRaises(SystemExit):
                simd_shim.main()
        with mock.patch.object(sys, 'argv', ['simd_shim.py', 'bogus']):
            with self.assertRaises(SystemExit):
                simd_shim.main()

    def test_check_spills_parses_kernel_metadata(self):
        check_spills = load_script('check_spills', 'blood_gpu/check_spills.py')
        notes = (
            'amdhsa.kernels:\n'
            '  - .name: k_one\n'
            '    .vgpr_count: 10\n'
            '    .sgpr_count: 20\n'
            '    .vgpr_spill_count: 0\n'
            '    .sgpr_spill_count: 0\n'
            '    .group_segment_fixed_size: 128\n'
            '  - .name: k_two\n'
            '    .vgpr_count: 4\n'
        )
        kernels = check_spills.parse_kernels(notes)
        self.assertEqual([k['name'] for k in kernels], ['k_one', 'k_two'])
        self.assertEqual(kernels[0]['group_segment_fixed_size'], '128')

    def test_check_spills_reports_non_integer_field(self):
        check_spills = load_script('check_spills', 'blood_gpu/check_spills.py')
        with self.assertRaises(SystemExit):
            check_spills._int_field({'vgpr_count': 'oops'}, 'vgpr_count', 'a.hsaco', 'k')

    def test_docs_relative_links_resolve(self):
        files = ['README.md', 'VISION.md', 'blood_gpu/README.md']
        for pattern in ('docs/*.md', 'hub/*/*.md'):
            import glob
            files.extend(glob.glob(os.path.join(ROOT, pattern)))
        missing = []
        for rel in files:
            path = os.path.join(ROOT, rel)
            with open(path) as f:
                text = f.read()
            for m in re.finditer(r'\[[^\]]*\]\(([^)]+)\)', text):
                target = m.group(1).strip()
                if target.startswith(('http://', 'https://', '#', 'mailto:')) or '{{' in target:
                    continue
                local = target.split('#', 1)[0]
                if not local:
                    continue
                dest = os.path.normpath(os.path.join(os.path.dirname(path), local))
                if not os.path.exists(dest):
                    missing.append(f'{rel}: {target}')
        self.assertEqual(missing, [])


if __name__ == '__main__':
    unittest.main()
