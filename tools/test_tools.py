import io
import os
import struct
import tempfile
import unittest
from unittest import mock

import common
import gpuclients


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


if __name__ == '__main__':
    unittest.main()
