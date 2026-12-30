import os
import tempfile
import unittest
from unittest import mock

import backend_bench


class BackendBenchTests(unittest.TestCase):
    def test_parse_backends(self):
        self.assertEqual(backend_bench.parse_backends('llvm,x64'), ['llvm', 'x64'])
        with self.assertRaises(ValueError):
            backend_bench.parse_backends('llvm,bogus')
        with self.assertRaises(ValueError):
            backend_bench.parse_backends(' , ')

    def test_select_runs_expands_backends(self):
        labels = backend_bench.select_runs('all', ['llvm', 'x64'])
        self.assertEqual(labels, ['check', 'build-release', 'build-dev:llvm', 'build-dev:x64',
                                  'test-native:llvm', 'test-native:x64'])
        self.assertEqual(backend_bench.select_runs('build-dev', ['x64']), ['build-dev:x64'])
        self.assertEqual(backend_bench.select_runs('check,build-release', ['x64']),
                         ['check', 'build-release'])
        with self.assertRaises(ValueError):
            backend_bench.select_runs('nope', ['llvm'])

    def test_run_specs_set_isolated_db_and_backend(self):
        check = backend_bench.run_spec('check', '/out', '/db')
        self.assertEqual(check['cmd'][:2], ['blood', 'check'])
        self.assertIn('--db', check['cmd'])
        self.assertNotIn('BLOOD_DEV_BACKEND', check['env'])

        dev = backend_bench.run_spec('build-dev:x64', '/out', '/db')
        self.assertEqual(dev['env'], {'BLOOD_DEV_BACKEND': 'x64'})
        self.assertIn('--dev', dev['cmd'])
        self.assertIn('/out', dev['cmd'])

        release = backend_bench.run_spec('build-release', '/out', '/db')
        self.assertIn('--release', release['cmd'])
        self.assertNotIn('--dev', release['cmd'])

        native = backend_bench.run_spec('test-native:llvm', '/out', '/db')
        self.assertEqual(native['env'], {'BLOOD_DEV_BACKEND': 'llvm'})
        self.assertIn('--engine', native['cmd'])
        self.assertIn('native', native['cmd'])

    def test_copy_workspace_excludes_git_and_store_caches(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, 'src')
            dst = os.path.join(d, 'dst')
            os.makedirs(os.path.join(src, '.git'))
            os.makedirs(os.path.join(src, '.blood', 'store-main'))
            os.makedirs(os.path.join(src, '.blood', 'pkgs'))
            os.makedirs(os.path.join(src, 'gufo_host', 'host', '.blood', 'store-main'))
            os.makedirs(os.path.join(src, 'tools'))
            open(os.path.join(src, 'main.blood'), 'w').close()
            open(os.path.join(src, '.blood', 'pkgs', 'dep'), 'w').close()
            open(os.path.join(src, 'tools', 'x.py'), 'w').close()
            backend_bench.copy_workspace(src, dst)
            self.assertTrue(os.path.isfile(os.path.join(dst, 'main.blood')))
            self.assertTrue(os.path.isfile(os.path.join(dst, '.blood', 'pkgs', 'dep')))
            self.assertFalse(os.path.exists(os.path.join(dst, '.git')))
            self.assertFalse(os.path.exists(os.path.join(dst, '.blood', 'store-main')))
            self.assertFalse(os.path.exists(os.path.join(dst, 'gufo_host', 'host', '.blood', 'store-main')))

    def test_seed_cache_copies_pkgs_and_requires_base(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, 'base')
            os.makedirs(os.path.join(base, 'v1', 'pkgs'))
            open(os.path.join(base, 'v1', 'pkgs', 'receipt'), 'w').close()
            target = os.path.join(d, 'target')
            backend_bench.seed_cache(target, base)
            self.assertTrue(os.path.isfile(os.path.join(target, 'v1', 'pkgs', 'receipt')))
            with self.assertRaises(SystemExit):
                backend_bench.seed_cache(os.path.join(d, 'other'), os.path.join(d, 'missing'))

    def test_run_env_prepends_stub_and_preserves_existing(self):
        env = {'LIBRARY_PATH': '/existing', 'LD_LIBRARY_PATH': '/oldld'}
        with mock.patch.object(backend_bench, 'clr_lib_dir', return_value='/clr/lib'):
            out = backend_bench.run_env(env, '/stub', '/cache', {'BLOOD_DEV_BACKEND': 'x64'})
        self.assertEqual(out['BLOOD_CACHE_DIR'], '/cache')
        self.assertEqual(out['BLOOD_DEV_BACKEND'], 'x64')
        self.assertEqual(out['LIBRARY_PATH'], '/stub:/clr/lib:/existing')
        self.assertEqual(out['LD_LIBRARY_PATH'], '/stub:/clr/lib:/oldld')

    def test_tree_rss_parse_returns_zero_without_proc(self):
        with mock.patch('os.path.isdir', return_value=False):
            self.assertEqual(backend_bench._tree_rss_kb(123), (0, 0))


if __name__ == '__main__':
    unittest.main()
