import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import vein_tune as vt

ROOT = Path(__file__).resolve().parent.parent
KERNEL = "f32gemm"


def space_for(root=ROOT):
    return vt.load_space(KERNEL, Path(root))


def hand_feasible(tile_m, tile_n, w_pad):
    """Independent restatement of f32gemm.space.json's predicates."""
    threads = tile_m * tile_n
    stride = tile_n + w_pad
    staged = {threads + tr * stride + tc  # W slots the staging loop writes
              for tr in range(tile_m) for tc in range(tile_n)}
    read = {threads + tc * stride + kk for tc in range(tile_n) for kk in range(tile_n)}
    return (
        tile_n & (tile_n - 1) == 0
        and read <= staged
        and threads <= 1024
        and threads % 32 == 0
        and max(staged | read) < 4096  # std.gpu smem16 is [4096 x i32]
    )


class PredicateTests(unittest.TestCase):
    def test_arithmetic_and_caps(self):
        env = {"tile_m": 16, "tile_n": 64, "target": {"wave_size": 32}}
        self.assertEqual(vt.evaluate("tile_m * tile_n", env), 1024)
        self.assertEqual(vt.evaluate("target.wave_size", env), 32)
        self.assertTrue(vt.evaluate("(tile_n & (tile_n - 1)) == 0", env))
        self.assertEqual(vt.evaluate("log2(tile_n)", env), 6)
        self.assertEqual(vt.evaluate("ceil_div(1000, 64)", env), 16)
        self.assertFalse(vt.evaluate("tile_n <= 32", env))

    def test_boolean_operators_short_circuit_values(self):
        env = {"a": 1, "b": 0}
        self.assertTrue(vt.evaluate("a == 1 and b == 0", env))
        self.assertFalse(vt.evaluate("a == 1 and b == 1", env))
        self.assertTrue(vt.evaluate("not (a == 1 and b == 1)", env))

    def test_rejects_code_execution(self):
        env = {"tile_m": 16, "target": {"wave_size": 32}}
        for expr in (
            "__import__('os').system('true')",
            "tile_m.__class__",
            "target.__class__.mro()",
            "[x for x in (1, 2)]",
            "(lambda: 1)()",
            "tile_m if tile_m else 1",  # allowed syntactically, but must not escape
        ):
            with self.subTest(expr=expr):
                if expr == "tile_m if tile_m else 1":
                    self.assertEqual(vt.evaluate(expr, env), 16)
                    continue
                with self.assertRaises(vt.SpaceError):
                    vt.evaluate(expr, env)

    def test_unknown_name_and_helper_are_errors(self):
        with self.assertRaises(vt.SpaceError):
            vt.evaluate("missing_knob > 0", {})
        with self.assertRaises(vt.SpaceError):
            vt.evaluate("open('/etc/passwd')", {})

    def test_log2_rejects_non_powers(self):
        with self.assertRaises(vt.SpaceError):
            vt.evaluate("log2(48)", {})


class FeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.space = space_for()

    def test_feasible_matches_bruteforce(self):
        space = self.space
        expected = []
        for tile_m in (16, 32, 64):
            for tile_n in (16, 32, 64):
                for assume in (False, True):
                    for w_pad in (0, 1):
                        if hand_feasible(tile_m, tile_n, w_pad):
                            expected.append({"tile_m": tile_m, "tile_n": tile_n,
                                             "assume_multiple": assume, "w_pad": w_pad})
        self.assertEqual(space.feasible("rocm:gfx1151"), expected)

    def test_tiles_that_compile_but_compute_wrong_answers_are_rejected(self):
        # Both build cleanly and fail on a device (see docs/tuning-space.md).
        for tile_m, tile_n in ((16, 32), (16, 64)):
            for target in self.space.targets:
                with self.subTest(tile=(tile_m, tile_n), target=target):
                    violations = self.space.violations(
                        {"tile_m": tile_m, "tile_n": tile_n, "assume_multiple": False, "w_pad": 1}, target)
                    self.assertEqual([v["constraint"] for v in violations], ["w_tile_staged"])

    def test_wide_window_is_selected_exactly_when_smem_overflows(self):
        # smem is [1024 x i32]; staging takes one slot per thread for A and tile_m padded W rows.
        for config in self.space.feasible("rocm:gfx1151"):
            tile_m, tile_n = config["tile_m"], config["tile_n"]
            wide = tile_m * tile_n + tile_m * (tile_n + config["w_pad"]) > 1024
            with self.subTest(config=config):
                self.assertIn("pub const WIDE_SMEM: bool = %s\n" % str(wide).lower(),
                              vt.knobs_blood(self.space, config))

    def test_thread_cap_rejects_oversubscribed_groups(self):
        violations = self.space.violations(
            {"tile_m": 64, "tile_n": 32, "assume_multiple": True, "w_pad": 0}, "rocm:gfx1151")
        self.assertEqual([v["constraint"] for v in violations], ["threads_in_group"])

    def test_domain_violation_is_reported(self):
        ok, messages = vt.validate(
            self.space, {"tile_m": 48, "tile_n": 16, "assume_multiple": False, "w_pad": 1}, "rocm:gfx1151")
        self.assertFalse(ok)
        self.assertIn("outside its domain", messages[0])

    def test_schema_default_is_feasible(self):
        ok, messages = vt.validate(self.space, self.space.default, "rocm:gfx1151")
        self.assertTrue(ok, messages)

    def test_every_target_agrees_with_hand_predicate_for_pow2(self):
        for target in self.space.targets:
            for config in self.space.feasible(target):
                with self.subTest(target=target, config=config):
                    self.assertTrue(hand_feasible(
                        config["tile_m"], config["tile_n"], config["w_pad"]))


class ManifestTests(unittest.TestCase):
    def test_manifest_describes_the_contract(self):
        space = space_for()
        m = vt.manifest(space, "rocm:gfx1151")
        self.assertEqual(m["kernel"], KERNEL)
        self.assertEqual(m["symbol"], "k_f32gemm_kernel")
        self.assertEqual(m["feasible_count"], 16)
        self.assertEqual(m["combinations"], 36)
        self.assertEqual(m["rejected_count"], 20)
        self.assertEqual(m["knobs"]["tier1"], {"tile_m": [16, 32, 64], "tile_n": [16, 32, 64],
                                                  "w_pad": [0, 1]})
        self.assertEqual(m["knobs"]["tier2"], {"assume_multiple": [False, True]})
        self.assertEqual({c["id"] for c in m["constraints"]},
                         {"tile_n_pow2", "w_tile_staged", "threads_in_group", "warp_multiple", "lds_fits"})
        self.assertEqual(m["default"], dict(space.default))
        self.assertEqual(m["invariants"]["assume_multiple"][0], "m % tile_m == 0")
        self.assertEqual(m["validator"]["entry"], "validate")

    def test_manifest_validator_hash_tracks_the_space_file(self):
        space = space_for()
        m = vt.manifest(space, "rocm:gfx1151")
        self.assertEqual(m["validator"]["space_hash"], m["space_hash"])

    def test_manifest_roundtrips_through_json(self):
        space = space_for()
        text = json.dumps(vt.manifest(space, "vulkan:spirv"))
        self.assertEqual(json.loads(text)["target"], "vulkan:spirv")

    def test_launch_geometry_follows_the_tiles(self):
        space = space_for()
        launch = space.launch_for({"tile_m": 32, "tile_n": 32, "assume_multiple": False, "w_pad": 1},
                                 "rocm:gfx1151")
        self.assertEqual(launch["local"], [1024, 1, 1])
        self.assertEqual(launch["grid"], ["ceil_div(n, 32)", "ceil_div(m, 32)", 1])

    def test_launch_keeps_runtime_names_symbolic(self):
        space = space_for()
        grid = space.launch_for(dict(space.default), "rocm:gfx1151")["grid"]
        self.assertEqual(grid[0], "ceil_div(n, 16)")
        self.assertIn("m", grid[1])


class KnobsFileTests(unittest.TestCase):
    def setUp(self):
        self.space = space_for()

    def test_checked_in_knobs_match_the_schema_default(self):
        path = self.space.package_dir / self.space.knobs_file
        self.assertEqual(path.read_text(), vt.knobs_blood(self.space, self.space.default))

    def test_generated_knobs_carry_derived_values(self):
        text = vt.knobs_blood(self.space, {"tile_m": 32, "tile_n": 64,
                                           "assume_multiple": True, "w_pad": 1})
        self.assertIn("pub const TILE_M: i32 = 32", text)
        self.assertIn("pub const TILE_N: i32 = 64", text)
        self.assertIn("pub const LOG2_TILE_N: i32 = 6", text)
        # 32 * 64 would be 2048; the derived threads value is emitted literally.
        self.assertIn("pub const THREADS: i32 = 2048", text)
        self.assertIn("pub const ASSUME_MULTIPLE: bool = true", text)

    def test_specialize_copies_structure_verbatim(self):
        space = self.space
        with tempfile.TemporaryDirectory() as tmp:
            pkg = vt.specialize(space, {"tile_m": 32, "tile_n": 32,
                                        "assume_multiple": False, "w_pad": 1}, Path(tmp))
            self.assertEqual(pkg.name, KERNEL)
            for src in space.package_dir.glob("*.blood"):
                if src_name := (src.name if src.name != space.knobs_file else None):
                    self.assertEqual((pkg / src_name).read_bytes(), src.read_bytes())
            self.assertIn("TILE_M: i32 = 32", (pkg / space.knobs_file).read_text())

    def test_specialize_does_not_touch_the_repository(self):
        space = self.space
        before = (space.package_dir / space.knobs_file).read_text()
        with tempfile.TemporaryDirectory() as tmp:
            vt.specialize(space, {"tile_m": 64, "tile_n": 16, "assume_multiple": True, "w_pad": 1},
                          Path(tmp))
        self.assertEqual((space.package_dir / space.knobs_file).read_text(), before)


class LintTests(unittest.TestCase):
    def setUp(self):
        self.space = space_for()

    def test_repository_kernel_is_clean(self):
        self.assertEqual(vt.lint(self.space), [])

    def test_hardcoded_tile_width_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blood_gpu" / "tuning").mkdir(parents=True)
            (root / "blood_gpu" / "tuning" / ("%s.space.json" % KERNEL)).write_bytes(
                self.space.path.read_bytes())
            pkg = root / self.space.package
            pkg.mkdir(parents=True)
            for src in self.space.package_dir.glob("*.blood"):
                shutil.copy2(src, pkg / src.name)
            app = pkg / "app.blood"
            app.write_text(app.read_text().replace("let kk = 0i32",
                                                   "let kk = 0i32  // tuned?\n"
                                                   "        let hard = 16"))
            mutated = dataclasses.replace(self.space, root=root)
            findings = vt.lint(mutated)
            self.assertTrue(any("literal 16 is not an allowed structural constant" in f
                                for f in findings))

    def test_hardcoded_mask_is_caught(self):
        # The realistic failure: TILE_N - 1 inlined as 15, which is not itself a
        # knob value, so a forbid-list would miss it.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blood_gpu" / "tuning").mkdir(parents=True)
            (root / "blood_gpu" / "tuning" / ("%s.space.json" % KERNEL)).write_bytes(
                self.space.path.read_bytes())
            pkg = root / self.space.package
            pkg.mkdir(parents=True)
            for src in self.space.package_dir.glob("*.blood"):
                shutil.copy2(src, pkg / src.name)
            app = pkg / "app.blood"
            app.write_text(app.read_text().replace("let tc = t & (TILE_N - 1)",
                                                   "let tc = t & 15"))
            findings = vt.lint(dataclasses.replace(self.space, root=root))
            self.assertTrue(any("literal 15" in f for f in findings), findings)

    def test_allowlist_admits_structural_constants(self):
        self.assertEqual(vt.allowed_literals(self.space), {0, 1})

    def test_launch_bound_magic_number_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blood_gpu" / "tuning").mkdir(parents=True)
            (root / "blood_gpu" / "tuning" / ("%s.space.json" % KERNEL)).write_bytes(
                self.space.path.read_bytes())
            pkg = root / self.space.package
            pkg.mkdir(parents=True)
            for src in self.space.package_dir.glob("*.blood"):
                shutil.copy2(src, pkg / src.name)
            app = pkg / "app.blood"
            app.write_text(app.read_text().replace("std.gpu.launch_bounds(THREADS, 1)",
                                                   "std.gpu.launch_bounds(1024, 1)"))
            findings = vt.lint(dataclasses.replace(self.space, root=root))
            self.assertTrue(any("literal 1024" in f for f in findings))

    def test_stale_knobs_file_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blood_gpu" / "tuning").mkdir(parents=True)
            (root / "blood_gpu" / "tuning" / ("%s.space.json" % KERNEL)).write_bytes(
                self.space.path.read_bytes())
            pkg = root / self.space.package
            pkg.mkdir(parents=True)
            for src in self.space.package_dir.glob("*.blood"):
                shutil.copy2(src, pkg / src.name)
            (pkg / self.space.knobs_file).write_text(
                (pkg / self.space.knobs_file).read_text().replace("= 16", "= 32", 1))
            findings = vt.lint(dataclasses.replace(self.space, root=root))
            self.assertTrue(any("drifts from the schema" in f for f in findings))

    def test_unused_knob_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blood_gpu" / "tuning").mkdir(parents=True)
            (root / "blood_gpu" / "tuning" / ("%s.space.json" % KERNEL)).write_bytes(
                self.space.path.read_bytes())
            pkg = root / self.space.package
            pkg.mkdir(parents=True)
            for src in self.space.package_dir.glob("*.blood"):
                shutil.copy2(src, pkg / src.name)
            app = pkg / "app.blood"
            app.write_text(app.read_text().replace("ASSUME_MULTIPLE", "false"))
            findings = vt.lint(dataclasses.replace(self.space, root=root))
            self.assertTrue(any("never used by the kernel" in f for f in findings))

    def test_comment_and_string_literals_are_ignored(self):
        text = '// tile 16 here\nlet s = "k_16_kernel"\nlet x = TILE_M\n'
        cleaned = vt.strip_comments_and_strings(text)
        self.assertNotIn("16", cleaned)
        self.assertIn("TILE_M", cleaned)

    def test_float_literals_are_not_mistaken_for_knobs(self):
        cleaned = vt.strip_comments_and_strings("let v: f32 = 0.0f32\nlet w = t + 16\n")
        values = [int(m.group(0)) for m in vt._INT_RE.finditer(cleaned)]
        self.assertEqual(values, [16])


class CacheTests(unittest.TestCase):
    def test_key_is_stable_and_config_sensitive(self):
        space = space_for()
        tc = vt.Toolchain(blood="/bin/true", target="rocm:gfx1151",
                          triple="amdgcn-amd-amdhsa", cpu="gfx1151",
                          clang="/bin/true", llvm_bin="/tmp")
        a = vt.cache_key(space, {"tile_m": 16, "tile_n": 16, "assume_multiple": False, "w_pad": 1}, tc)
        b = vt.cache_key(space, {"tile_m": 16, "tile_n": 16, "assume_multiple": False, "w_pad": 1}, tc)
        c = vt.cache_key(space, {"tile_m": 16, "tile_n": 32, "assume_multiple": False, "w_pad": 1}, tc)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_key_tracks_the_linker_behind_a_stable_path(self):
        space = space_for()
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "ld.lld"
            tc = vt.Toolchain(blood="/bin/true", target="rocm:gfx1151",
                              triple="amdgcn-amd-amdhsa", cpu="gfx1151",
                              clang="/bin/true", llvm_bin="/tmp", lld_dir=tmp)
            keys = []
            for version in ("lld-22", "lld-23"):
                (Path(tmp) / version).touch()
                link.unlink(missing_ok=True)
                link.symlink_to(version)
                keys.append(vt.cache_key(space, dict(space.default), tc))
            self.assertNotEqual(*keys)

    def test_key_tracks_kernel_source(self):
        space = space_for()
        tc = vt.Toolchain(blood="/bin/true", target="rocm:gfx1151",
                          triple="amdgcn-amd-amdhsa", cpu="gfx1151",
                          clang="/bin/true", llvm_bin="/tmp")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blood_gpu" / "tuning").mkdir(parents=True)
            (root / "blood_gpu" / "tuning" / ("%s.space.json" % KERNEL)).write_bytes(
                space.path.read_bytes())
            pkg = root / space.package
            pkg.mkdir(parents=True)
            for src in space.package_dir.glob("*.blood"):
                shutil.copy2(src, pkg / src.name)
            copy_space = dataclasses.replace(space, root=root)
            config = dict(space.default)
            before = vt.cache_key(copy_space, config, tc)
            app = pkg / "app.blood"
            app.write_text(app.read_text() + "\n// restructured\n")
            self.assertNotEqual(before, vt.cache_key(copy_space, config, tc))


class SweepReportTests(unittest.TestCase):
    def test_no_build_report_states_what_is_unverified(self):
        space = space_for()
        with tempfile.TemporaryDirectory() as tmp:
            report = vt.sweep(space, "rocm:gfx1151", build=False, cache=Path(tmp))
        self.assertEqual(report["config_count"], 16)
        self.assertEqual(report["ok_count"], 0)
        self.assertTrue(all(c["status"] == "unbuilt" for c in report["configs"]))
        self.assertIsNone(report["timing"])
        self.assertTrue(report["requires_microbenchmark"])
        self.assertEqual(report["numeric_gate"]["state"], "unverified")
        self.assertIn("space-verify f32gemm", report["numeric_gate"]["how"])

    def test_boundary_saturation_names_the_blocking_predicate(self):
        space = space_for()
        with tempfile.TemporaryDirectory() as tmp:
            report = vt.sweep(space, "rocm:gfx1151", build=False, cache=Path(tmp))
        rows = {row["knob"]: row for row in report["boundary_saturation"]}
        tile_n = {v["value"]: v for v in rows["tile_n"]["values"]}
        self.assertEqual(tile_n[64]["feasible_configs"], 0)
        self.assertIn("lds_fits", tile_n[64]["blocked_by"])
        self.assertEqual(tile_n[16]["feasible_configs"], 12)
        self.assertEqual(tile_n[32]["feasible_configs"], 4)
        self.assertEqual(rows["tile_n"]["max_feasible"], 32)

    def test_vgpr_cap_rejects_on_measurement(self):
        outcomes = [
            vt.BuildOutcome({}, "ok", "", {"vgpr": 33}),
            vt.BuildOutcome({}, "ok", "", {"vgpr": 87}),
            vt.BuildOutcome({}, "rejected", "spill", {"vgpr": 200}),
        ]
        vt.apply_vgpr_cap(outcomes, 40)
        self.assertEqual([o.status for o in outcomes], ["ok", "rejected", "rejected"])
        self.assertIn("vgpr=87>40", outcomes[1].reason)


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.space = space_for()

    def test_cases_respect_invariants_and_derive_the_grid(self):
        def cases(tile_m, assume):
            config = {"tile_m": tile_m, "tile_n": 16, "assume_multiple": assume, "w_pad": 1}
            return [(tuple(s.values()), g)
                    for s, g in vt.verify_cases(self.space, config, "vulkan:spirv")]
        self.assertIn(((33, 17, 50), [2, 2]), cases(32, False))
        self.assertIn(((96, 80, 128), [5, 3]), cases(32, False))
        self.assertEqual([s for s, _ in cases(32, True)],
                         [(32, 16, 16), (64, 64, 64), (96, 80, 128), (128, 96, 64)])

    def test_every_feasible_config_has_a_case(self):
        for config in self.space.feasible("vulkan:spirv"):
            self.assertTrue(vt.verify_cases(self.space, config, "vulkan:spirv"), config)

    def run_rocm(self, runner_body, **kw):
        """verify() on gfx1151 with the compiler and the GPU replaced by a script."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        runner = d / "runner"
        runner.write_text("#!/bin/sh\necho \"$@\" >> %s/calls\n%s\n" % (d, runner_body))
        runner.chmod(0o755)
        configs = [{"config": c, "status": "ok", "reason": "", "artifact": "v%d" % i}
                   for i, c in enumerate(self.space.feasible("rocm:gfx1151"))]
        with mock.patch.object(vt, "rocm_env", return_value=dict(os.environ)), \
                mock.patch.object(vt, "sweep", return_value={"skipped": "", "configs": configs}), \
                mock.patch.object(vt, "build_runner", return_value=runner):
            report = vt.verify(self.space, "rocm:gfx1151", cache=d, **kw)
        return report, (d / "calls").read_text().splitlines()

    def test_rocm_passes_threads_and_fails_closed(self):
        # Rejects the short grid (64x64 at 3 columns), accepts everything else.
        report, calls = self.run_rocm('[ "$2 $5" = "64 3" ] && exit 1; exit 0', bench=True)
        self.assertTrue(report["ok"])
        self.assertIn("v0 33 17 50 2 3 256", calls)
        self.assertIn("v4 33 17 50 2 2 512", calls)
        # v1 is the schema default, so it is timed first as the baseline.
        geometry = ["4 4 256"] * 4 + ["4 2 512"] * 4 + ["2 2 1024"] * 4 + ["4 1 1024"] * 4
        order = [1, 0, *range(2, 16)]
        self.assertIn("--bench 48 64 64 64 " + " ".join(
            "v%d %s" % (i, geometry[i]) for i in order), calls)
        # A runner that accepts everything fails the negative control.
        report, calls = self.run_rocm("exit 0", bench=True)
        self.assertFalse(report["ok"])
        self.assertFalse(any("--bench" in c for c in calls), "timed an unverified variant")
        self.assertFalse(self.run_rocm("exit 1")[0]["ok"])

    def test_no_amd_gpu_is_unavailable_not_a_pass(self):
        with mock.patch.object(vt.Path, "exists", return_value=False):
            with self.assertRaises(vt.ToolchainError):
                vt.verify(self.space, "rocm:gfx1151")

    def test_vulkan_timing_is_refused(self):
        with self.assertRaises(vt.SpaceError):
            vt.verify(self.space, "vulkan:spirv", bench=True)


class ToolingTests(unittest.TestCase):
    def test_gate_builds_concurrently_with_the_resolved_compiler(self):
        # Both builds finish writing before either exits, so a shared temporary
        # file would be renamed away from the second one.
        script = """#!/bin/sh
[ "$BLOOD_CC" = /resolved/clang ] || { echo no clang >&2; exit 1; }
echo gate > "$4"
touch "%s/done.$$"
i=0
while [ "$(ls "%s" | grep -c done)" -lt 2 ] && [ $i -lt 100 ]; do sleep 0.05; i=$((i+1)); done
"""
        with tempfile.TemporaryDirectory() as tmp:
            root, cache = Path(tmp) / "root", Path(tmp) / "cache"
            (root / "blood_gpu" / "check_spills").mkdir(parents=True)
            blood = Path(tmp) / "blood"
            blood.write_text(script % (tmp, tmp))
            blood.chmod(0o755)
            tc = vt.Toolchain(blood=str(blood), target="rocm:gfx1151",
                              triple="amdgcn-amd-amdhsa", cpu="gfx1151",
                              clang="/resolved/clang")
            with ThreadPoolExecutor(2) as pool:
                outs = list(pool.map(lambda _: vt.gate_binary(root, cache, tc), range(2)))
            self.assertEqual(outs[0].read_text(), "gate\n")
            self.assertEqual([p.name for p in outs[0].parent.iterdir()], ["check_spills"])

    def test_gate_parser_matches_the_blood_gate_line(self):
        line = ("spill-gate: f32gemm.hsaco::k_f32gemm_kernel vgpr=33 sgpr=17 lds=12288B "
                "priv=0B spill=(v:0,s:0) ok")
        m = vt._GATE_RE.match(line)
        self.assertIsNotNone(m)
        self.assertEqual(m.group("kernel"), "k_f32gemm_kernel")
        self.assertEqual(int(m.group("vgpr")), 33)
        self.assertEqual(int(m.group("lds")), 12288)

    def test_unknown_kernel_is_a_schema_error(self):
        with self.assertRaises(vt.SpaceError):
            vt.load_space("no_such_kernel", ROOT)


if __name__ == "__main__":
    unittest.main()
