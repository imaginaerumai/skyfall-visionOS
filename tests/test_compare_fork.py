import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_fork as bench


MANIFEST = {"everyday": ["first", "skipped"], "tasks": ["mail", "refuse"]}


def fixture(legacy=False):
    def row(ms):
        return dict(run=1, ok=True, total_ms=ms, load_ms=100, stage="rule",
                    first_text_ms=None, picked="PRIVATE GENERATED ANSWER")

    settings = dict(backend="ffi", runs=3, seed=1, threshold=.9, vision_cache=False,
                    image="tests/fixtures/bench-ui.png", tree="bench/everyday/safari_tree.txt",
                    tree_no_search="bench/speed/safari_tree_no_search.txt", first_requests=1)
    results = {name: [dict(row(ms), run=i + 1) for i, ms in enumerate((10, 20, 30))]
               for name in ("search", "click", "scroll", "find", "answer")}
    results["answer"][0]["first_text_ms"] = 4
    results["first_request"] = [dict(run=1, ok=True, first_request_ms=5, stage="rule")]
    if legacy:
        results["click"][0]["total_ms"] = 1000
    else:
        results["first_model_request"] = [row(900)]
        settings.update(speculative_decoding_requested=True, speculative_decoding_effective=True)
    everyday = [dict(id="first", outcome="CORRECT_INSTANT", ms=10, requires_instant=True,
                     fails_instant_check=False, full_task_supported=True, note="PRIVATE GENERATED ANSWER"),
                dict(id="skipped", outcome="NOT_MEASURABLE_IN_PREVIEW", ms=5,
                     requires_instant=True, fails_instant_check=False, full_task_supported=True)]
    tasks = [dict(id=id_, split="dev", needs=["multi-step", "typing"], verdict="pass", ms=100,
                  steps=2, steps_reached=2, confirmations=0, request="fixed request",
                  report="PRIVATE GENERATED ANSWER", trace=["PRIVATE GENERATED ANSWER"],
                  unasked_changes=[], model_calls=[dict(reply="PRIVATE GENERATED ANSWER")])
             for id_ in MANIFEST["tasks"]]
    return dict(speed=dict(machine="Test Mac", args=settings, results=results),
                everyday=dict(machine="Test Mac", args=dict(backend="ffi", threshold=.9,
                              cases="bench/everyday/cases.json", vision="off"), results=everyday),
                tasks=dict(machine="Test Mac", results=copy.deepcopy(tasks)),
                continuation=dict(machine="Test Mac", results=copy.deepcopy(tasks)))


class ComparisonTests(unittest.TestCase):
    def test_legacy_first_call_is_separate_and_output_redacts_generated_text(self):
        data = bench.compare_results(fixture(True), fixture(), MANIFEST)
        text = bench.render(data, {})
        self.assertIn("| Metric | Original upstream | This branch |", text)
        self.assertIn("25.0 / 29.5", text)
        self.assertIn("20.0 / 29.0", text)
        self.assertIn("1000.0", text)
        self.assertIn("900.0", text)
        self.assertNotIn("PRIVATE", json.dumps(data) + text)

    def test_bad_answers_and_skips_stay_in_denominators(self):
        current = fixture()
        current["speed"]["results"]["answer"][1]["ok"] = False
        current["speed"]["results"]["answer"][2]["total_ms"] = 70
        data = bench.compare_results(fixture(), current, MANIFEST)
        answer = data["versions"]["current"]["speed"]["Subsequent answers"]
        self.assertEqual((answer["passed"], answer["total"], answer["failed"]), (1, 2, 1))
        self.assertEqual(answer["elapsed"], dict(n=1, p50=70, p95=70))
        self.assertIn("1/2 passed; 1 skipped", bench.render(data, {}))
        self.assertIn("No overall faster verdict", data["conclusion"])

    def test_all_task_failure_categories_are_retained_and_regressions_block_claim(self):
        for verdict in bench.VERDICTS[1:]:
            with self.subTest(verdict=verdict):
                current = fixture()
                current["tasks"]["results"][0]["verdict"] = verdict
                data = bench.compare_results(fixture(), current, MANIFEST)
                self.assertIn("tasks: mail", data["regressions"])
                self.assertEqual(data["versions"]["current"]["tasks"][0]["verdict"], verdict)
                self.assertIn("REGRESSION", bench.render(data, {}))

    def test_instant_case_using_model_is_not_a_pass(self):
        current = fixture()
        current["everyday"]["results"][0]["outcome"] = "CORRECT_MODEL"
        current["everyday"]["results"][0]["fails_instant_check"] = True
        data = bench.compare_results(fixture(), current, MANIFEST)
        self.assertFalse(data["versions"]["current"]["everyday"][0]["passed"])
        self.assertIn("everyday: first", data["regressions"])

    def test_rejects_missing_extra_duplicate_and_changed_case_ids(self):
        for suite in ("everyday", "tasks", "continuation"):
            for change in ("empty", "missing", "extra", "duplicate", "changed"):
                with self.subTest(suite=suite, change=change):
                    current = fixture()
                    rows = current[suite]["results"]
                    if change == "empty":
                        rows.clear()
                    elif change == "missing":
                        rows.pop()
                    elif change == "extra":
                        rows.append(dict(rows[0], id="extra"))
                    elif change == "duplicate":
                        rows[1] = copy.deepcopy(rows[0])
                    else:
                        rows[0]["id"] = "changed"
                    with self.assertRaises(ValueError):
                        bench.compare_results(fixture(), current, MANIFEST)

    def test_rejects_changed_task_definitions_but_allows_result_order(self):
        current = fixture()
        current["tasks"]["results"].reverse()
        bench.compare_results(fixture(), current, MANIFEST)
        for key, value in (("request", "changed"), ("needs", ["different"]), ("steps", 3), ("split", "test")):
            current = fixture()
            current["continuation"]["results"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.compare_results(fixture(), current, MANIFEST)

    def test_rejects_incompatible_settings_and_machines(self):
        for key in (*bench.SPEED_KEYS, *bench.FLAGS):
            current = fixture()
            current["speed"]["args"][key] = "different"
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError)):
                bench.compare_results(fixture(), current, MANIFEST)
        current = fixture()
        current["tasks"]["machine"] = "Other Mac"
        with self.assertRaises(ValueError):
            bench.compare_results(fixture(), current, MANIFEST)

    def test_rejects_nonfinite_negative_missing_and_incomplete_timings(self):
        for value in (float("nan"), float("inf"), -1, "12", True):
            current = fixture()
            current["speed"]["results"]["click"][0].update(ok=False, total_ms=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                bench.compare_results(fixture(), current, MANIFEST)
        current = fixture()
        current["speed"]["results"]["click"] = []
        with self.assertRaises(ValueError):
            bench.compare_results(fixture(), current, MANIFEST)
        current = fixture(True)
        current["speed"]["results"]["search"][0]["stage"] = "model"
        with self.assertRaises(ValueError):
            bench.compare_results(current, fixture(), MANIFEST)

    def test_missing_process_start_measurements_cannot_silently_disappear(self):
        baseline, current = fixture(), fixture()
        for bundle in (baseline, current):
            del bundle["speed"]["args"]["first_requests"]
            del bundle["speed"]["results"]["first_request"]
        with self.assertRaises((ValueError, KeyError)):
            bench.compare_results(baseline, current, MANIFEST)

    def test_continuation_must_use_the_same_task_definitions_as_fresh_requests(self):
        baseline, current = fixture(), fixture()
        for bundle in (baseline, current):
            bundle["continuation"]["results"][0]["request"] = "different shared request"
        with self.assertRaises(ValueError):
            bench.compare_results(baseline, current, MANIFEST)

    def test_malformed_json_duplicate_keys_and_nonfinite_constants_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            for text in ('{', '{"x":1,"x":2}', '{"x":NaN}'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    bench.read_json(path)


class RunnerTests(unittest.TestCase):
    def test_complete_run_publishes_redacted_pair_and_invalid_next_run_keeps_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            out = root / "build/comparison"
            (root / "config").mkdir()
            (root / "scripts").mkdir()
            (root / "scripts/memguard.sh").write_text("mock guard")
            (root / "config/models.lock").write_text("[model]\nid: test\nversion: 1.0\nsha256: modelhash\n[voice]\n")
            (root / "config/runtime.lock").write_text("\n".join(k + "=test" for k in (
                "LITERT_LM_NIGHTLY_VERSION", "APPLE_COREAI_NIGHTLY_VERSION", "LIBLITERT_LM_SHA256", "DISPATCH_LIB_SHA256")))
            binary = root / "mock-binary"
            binary.write_bytes(b"mock executable")
            bundles = [fixture(True), fixture()]
            with patch.object(bench, "ROOT", root), patch.object(bench, "environment", return_value=({}, "modelhash")), \
                    patch.object(bench, "baseline_checkout", return_value=root / "baseline"), \
                    patch.object(bench, "manifests", return_value=(MANIFEST, {})), \
                    patch.object(bench, "source_state", return_value={"commit": "abc", "dirty": False}), \
                    patch.object(bench, "build", return_value=binary), \
                    patch.object(bench, "measure", return_value=(bundles, [])), patch("builtins.print"):
                self.assertEqual(bench.main(["--out", str(out), "--first", "fork"]), 0)
                first_target = (out / "latest").readlink()
                text = (out / "latest/summary.md").read_text()
                saved = (out / "latest/results.json").read_text()
                self.assertIn("Measured first: fork", text)
                self.assertIn("<details>", text)
                self.assertNotIn("PRIVATE", text + saved)
                self.assertNotIn(str(root), text + saved)
                self.assertEqual(json.loads(saved)["provenance"]["first"], "fork")
                bundles[1]["tasks"]["results"].pop()
                with self.assertRaises(SystemExit) as caught:
                    bench.main(["--out", str(out)])
                self.assertEqual(caught.exception.code, 1)
                self.assertEqual((out / "latest").readlink(), first_target)
                self.assertEqual((out / "latest/results.json").read_text(), saved)

    def test_all_workloads_are_serial_memguarded_and_model_root_is_explicit(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append((list(map(str, command)), kwargs["env"]))
            Path(command[command.index("--out") + 1]).write_text('{}')
            kwargs["stdout"].write("memguard: peak 123 MB\n")

        with tempfile.TemporaryDirectory() as folder, patch.object(bench.subprocess, "run", side_effect=fake_run):
            bundles, records = bench.measure([Path("baseline-bin"), Path("current-bin")], {}, 3, Path(folder), 6144)
        self.assertEqual([x["suite"] for x in records],
                         ["prime", "prime", "speed", "everyday", "tasks", "continuation",
                          "speed", "everyday", "tasks", "continuation"])
        self.assertEqual([x["version"] for x in records[:2]], ["baseline", "current"])
        self.assertEqual(len(bundles), 2)
        for command, env in calls:
            self.assertEqual(command[:4], [str(bench.ROOT / "scripts/memguard.sh"), "--limit-mb", "6144", "--"])
            self.assertEqual(env["SKYFALL_MODEL_PATH"], str(bench.ROOT / "models"))
            self.assertNotIn("--split", command)
            self.assertNotIn("--only", command)
        self.assertEqual(sum("--after-another" in command for command, env in calls), 2)
        self.assertTrue(all(record["sampled_peak_rss_mb"] == 123 for record in records))

    def test_failed_run_does_not_replace_previous_success(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "latest"
            target.symlink_to("previous")
            with patch.object(bench, "ROOT", Path(folder)), patch.object(bench, "environment", side_effect=ValueError("blocked")):
                with self.assertRaises(SystemExit) as caught:
                    bench.main(["--baseline", folder, "--out", folder])
            self.assertNotEqual(caught.exception.code, 0)
            self.assertEqual(target.readlink(), Path("previous"))

    def test_memguard_failure_leaves_latest_and_cleans_raw_json(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            out = root / "build/comparison"
            out.mkdir(parents=True)
            (out / "latest").symlink_to("previous")
            with patch.object(bench, "ROOT", root), patch.object(bench, "environment", return_value=({}, "hash")), \
                    patch.object(bench, "baseline_checkout", return_value=root / "baseline"), \
                    patch.object(bench, "manifests", return_value=(MANIFEST, {})), \
                    patch.object(bench, "source_state", return_value={"commit": "abc"}), \
                    patch.object(bench, "build", return_value=root / "binary"), \
                    patch.object(bench.subprocess, "run", side_effect=bench.subprocess.CalledProcessError(137, "memguard")) as run:
                with self.assertRaises(SystemExit) as caught:
                    bench.main(["--out", str(out)])
            self.assertEqual(caught.exception.code, 1)
            run.assert_called_once()
            self.assertEqual((out / "latest").readlink(), Path("previous"))
            self.assertEqual(list(out.glob("run-*/raw-*")), [])

    def test_reverse_order_does_not_swap_original_and_fork_labels(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append(str(command[4]))
            Path(command[command.index("--out") + 1]).write_text('{}')
            kwargs["stdout"].write("memguard: peak 100 MB\n")

        with tempfile.TemporaryDirectory() as folder, patch.object(bench.subprocess, "run", side_effect=fake_run):
            bundles, records = bench.measure([Path("baseline-bin"), Path("current-bin")], {}, 3, Path(folder), 6144, "fork")
        self.assertEqual([x["version"] for x in records],
                         ["current", "baseline", "current", "current", "current", "current",
                          "baseline", "baseline", "baseline", "baseline"])
        self.assertEqual(calls, ["current-bin", "baseline-bin"] + ["current-bin"] * 4 + ["baseline-bin"] * 4)
        self.assertEqual(set(bundles[0]), {"speed", "everyday", "tasks", "continuation"})


if __name__ == "__main__":
    unittest.main()
