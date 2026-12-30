import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CliTests(unittest.TestCase):
    def test_cli_docs_match_sources(self):
        import check_cli_docs
        self.assertEqual(check_cli_docs.check(), [])

    def test_cli_smoke_script_syntax(self):
        result = subprocess.run(['bash', '-n', os.path.join(ROOT, 'tools', 'cli_smoke_test.sh')],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_just_gpu_free_recipes_dry_run(self):
        just = shutil.which('just')
        if not just:
            self.skipTest('just is not installed')
        for recipe, needles in (
            ('check', ('blood check', 'blood lint', 'python3 -m py_compile', 'bash -n', 'gufo_host/check.sh')),
            ('test', ('blood test --engine vm --skip-tag native',)),
            ('ci-fast', ('blood check', 'blood test --engine vm --skip-tag native')),
        ):
            result = subprocess.run([just, '--dry-run', recipe], cwd=ROOT,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            shown = result.stdout + result.stderr
            for needle in needles:
                self.assertIn(needle, shown)
        listed = subprocess.run([just, '--list'], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(listed.returncode, 0, listed.stderr)
        for recipe in ('check', 'test', 'test-native', 'ci-fast'):
            self.assertIn(recipe, listed.stdout)

    def test_cli_smoke_with_built_binaries(self):
        vein = os.environ.get('VEIN_BIN')
        host = os.environ.get('BLOOD_HOST_BIN')
        if not vein or not host:
            self.skipTest('set VEIN_BIN and BLOOD_HOST_BIN to run CLI smoke tests')
        result = subprocess.run(['bash', os.path.join(ROOT, 'tools', 'cli_smoke_test.sh')],
                                env=dict(os.environ, VEIN_BIN=vein, BLOOD_HOST_BIN=host),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('cli-smoke: ok', result.stdout)


if __name__ == '__main__':
    unittest.main()
