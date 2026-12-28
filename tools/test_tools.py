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

    def test_foreign_filters_own_processes(self):
        lines = [
            '',
            '123 busy 10% gtt 100 MiB blood-host serve',
            '456 busy 5% gtt 50 MiB python train.py',
            '789 busy 1% gtt 10 MiB /bin/gufo serve',
        ]
        with mock.patch.object(common, '_gpuclients_lines', return_value=lines):
            self.assertEqual(common.foreign(), ['456 busy 5% gtt 50 MiB python train.py'])

    def test_ids_reads_little_endian_i32(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'sample.i32'), 'wb') as f:
                f.write(struct.pack('<3i', 1, -2, 3))
            with mock.patch.object(common, 'P', d):
                self.assertEqual(common.ids('sample'), (1, -2, 3))

    def test_vocab_decodes_token_table(self):
        tokens = [b'A', b'B', b'C']
        buf = io.BytesIO()
        buf.write(b'\0' * 8)          # magic + version
        buf.write(struct.pack('<Q', 0))  # tensor count
        buf.write(struct.pack('<Q', 1))  # kv count
        key = b'tokenizer.ggml.tokens'
        buf.write(struct.pack('<Q', len(key)) + key)
        buf.write(struct.pack('<I', 9))  # array
        buf.write(struct.pack('<I', 8))  # string elements
        buf.write(struct.pack('<Q', len(tokens)))
        for t in tokens:
            buf.write(struct.pack('<Q', len(t)) + t)
        with tempfile.NamedTemporaryFile() as f:
            f.write(buf.getvalue())
            f.flush()
            with mock.patch.object(common, 'S1', f.name):
                decode = common.vocab()
        self.assertEqual(decode([0, 1, 2]), 'ABC')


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
