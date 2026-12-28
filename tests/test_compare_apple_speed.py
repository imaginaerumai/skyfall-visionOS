import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_apple_speed as speed


def report(legacy=False):
    def hit(ms):
        return {"ok": True, "total_ms": ms, "load_ms": 100, "picked": "private text"}

    args = dict(backend="ffi", runs=3, seed=1, threshold=.9, vision_cache=False,
                image="screen", tree="tree", tree_no_search="other")
    results = dict(search=[{"stage": "rule"}] * 3, click=[hit(10), hit(20), hit(30)],
                   answer=[hit(200), hit(50), hit(70)])
    if legacy:
        results["click"][0] = hit(1000)
    else:
        results["first_model_request"] = [hit(900)]
        args["speculative_decoding_effective"] = True
    return dict(revision="test", machine="Mac", args=args, results=results)


class CompareAppleSpeedTests(unittest.TestCase):
    def test_cold_and_warm_samples_do_not_overlap(self):
        table = speed.summary(report(legacy=True), report())
        self.assertIn("First model call (click) | 1/1 | 1000.0", table)
        self.assertIn("First model call (click) | 1/1 | 900.0", table)
        self.assertIn("Warm clicks | 2/2 | 25.0 / 29.5", table)
        self.assertIn("Warm clicks | 3/3 | 20.0 / 29.0", table)
        self.assertIn("First answer (loaded engine) | 1/1 | 200.0", table)
        self.assertIn("Subsequent answers | 2/2 | 60.0 / 69.0", table)
        self.assertNotIn("private text", table)

    def test_misses_are_counted_but_excluded_from_timings(self):
        current = report()
        current["results"]["answer"][1]["ok"] = False
        current["results"]["answer"][2]["first_text_ms"] = 30
        self.assertIn("Subsequent answers | 1/2 | 70.0 | 30.0", speed.summary(report(), current))

    def test_refuse_incompatible_runs(self):
        for key in ("seed", "threshold", "image", "speculative_decoding_effective"):
            baseline = report()
            baseline["args"][key] = "different"
            with self.subTest(key=key), self.assertRaises(ValueError):
                speed.summary(baseline, report())
        baseline = report(legacy=True)
        baseline["results"]["search"][0]["stage"] = "model"
        with self.assertRaises(ValueError):
            speed.summary(baseline, report())

    def test_preflight_rejects_macos_26_and_unpinned_files(self):
        with patch("platform.system", return_value="Darwin"), patch("platform.machine", return_value="arm64"), \
                patch("platform.mac_ver", return_value=("26.6.2", (), "")):
            with self.assertRaisesRegex(ValueError, "macOS 27"):
                speed.environment()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            path.write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                speed.verify(path, "0" * 64)
