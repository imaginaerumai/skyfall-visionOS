#!/usr/bin/env python3
"""Compare a baseline checkout with this checkout on the same Apple silicon Mac."""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

from bench_compare import ROOT, load, pct


def verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path} does not match the pinned SHA-256")


def environment() -> tuple[dict, str]:
    if (platform.system() != "Darwin" or platform.machine() != "arm64"
            or int(platform.mac_ver()[0].split(".")[0]) < 27):
        raise ValueError("This benchmark requires native Apple silicon, macOS 27+ and Xcode 27+.")
    xcode = subprocess.check_output(["xcodebuild", "-version"], text=True).split()
    if int(xcode[1].split(".")[0]) < 27:
        raise ValueError("Select Xcode 27 or later.")
    block = (ROOT / "config/models.lock").read_text().partition("[model]\n")[2].partition("\n[voice]")[0]
    model = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
    verify(ROOT / "models" / model["dest"], model["sha256"])
    lib = ROOT / "build/runtime/lib"
    pins = dict(line.split("=", 1) for line in (ROOT / "config/runtime.lock").read_text().splitlines()
                if "=" in line and not line.startswith("#"))
    verify(lib / "liblitert-lm.dylib", pins["LIBLITERT_LM_SHA256"])
    verify(lib / "libLiteRtDispatch_AppleCoreAI.dylib", pins["DISPATCH_LIB_SHA256"])
    return (dict(os.environ, SKYFALL_LITERT_LIB=str(lib / "liblitert-lm.dylib"),
                 SKYFALL_DISPATCH_LIB_DIR=str(lib)), model["sha256"])


def build(repo: Path, scratch: Path) -> Path:
    # repoRoot() walks up from the executable. Keeping both builds under
    # this checkout gives them the exact same model, trees and screenshot.
    command = ["swift", "build", "--package-path", repo / "swift",
               "--scratch-path", scratch, "-c", "release"]
    subprocess.run([*command, "--product", "skyfall"], check=True)
    return Path(subprocess.check_output([*command, "--show-bin-path"], text=True).strip()) / "skyfall"


def samples(report: dict):
    results = report["results"]
    clicks, answers = results["click"], results["answer"]
    if len(clicks) != report["args"]["runs"] or len(answers) != len(clicks) or len(clicks) < 2:
        raise ValueError("Incomplete benchmark or fewer than two runs.")
    if "first_model_request" in results:
        first, = results["first_model_request"]
    else:
        # Legacy reports repeat the engine load time on every model call.
        if any(row["stage"] != "rule" for row in results["search"]):
            raise ValueError("A baseline search may have loaded the model before the click.")
        first, clicks = clicks[0], clicks[1:]
    if first.get("load_ms") is None:
        raise ValueError("The first click did not load a model.")
    yield "First model call (click)", [first]
    yield "Warm clicks", clicks
    yield "First answer (loaded engine)", answers[:1]
    yield "Subsequent answers", answers[1:]


def timing(hits: list[dict], key: str) -> str:
    values = [row[key] for row in hits if row.get(key) is not None]
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{pct(values, .5):.1f} / {pct(values, .95):.1f}"


def summary(baseline: dict, current: dict) -> str:
    args = current["args"]
    keys = ("backend", "runs", "seed", "threshold", "vision_cache", "tree", "tree_no_search", "image")
    if args["vision_cache"] or baseline["machine"] != current["machine"] or any(
            baseline["args"][k] != args[k] for k in keys):
        raise ValueError("Incompatible machines or benchmark settings.")
    for key in ("speculative_decoding_requested", "speculative_decoding_effective"):
        if key in baseline["args"] and baseline["args"][key] != args.get(key):
            raise ValueError("Speculative decoding settings differ.")
    lines = ["# Apple silicon speed comparison", "", current["machine"], "",
             f'{args["runs"]} runs per scenario, seed {args["seed"]}, threshold {args["threshold"]}.',
             "Both builds prime the persistent engine cache before measurement in fresh processes.",
             "The screenshot fixture runs with vision caching off. Live OCR is outside this measurement.",
             "Timings use successful samples only. Pairs give p50 / p95 in milliseconds.", ""]
    for label, report in (("Baseline", baseline), ("Current", current)):
        effective = report["args"].get("speculative_decoding_effective", "unknown")
        lines += [f'## {label} `{report["revision"]}`', "",
                  f"Effective speculative decoding is {effective}.", "",
                  "| Request | Passed | Total (ms) | First text (ms) |", "|---|---:|---:|---:|"]
        for scenario, rows in samples(report):
            hits = [row for row in rows if row["ok"]]
            lines.append(f"| {scenario} | {len(hits)}/{len(rows)} "
                         f'| {timing(hits, "total_ms")} | {timing(hits, "first_text_ms")} |')
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Local checkout of the baseline revision")
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    if args.runs < 2 or args.baseline.resolve() == ROOT:
        parser.error("Provide a separate checkout and at least two runs.")
    out = ROOT / "build/apple-speed"
    try:
        env, model_hash = environment()
        repos = [args.baseline.resolve(), ROOT]
        binaries = [build(repo, out / name) for repo, name in zip(repos, ("baseline", "current"))]
        # The baseline JSON includes generated text. Only keep the summary.
        reports = []
        with tempfile.TemporaryDirectory(dir=out) as folder:
            def measure(binary: Path, runs: int, raw: Path) -> None:
                subprocess.run([ROOT / "scripts/memguard.sh", "--", binary, "bench", "speed",
                                "--runs", str(runs), "--seed", "1", "--out", raw],
                               cwd=ROOT, env=env, check=True)

            # Otherwise only the first checkout may pay for device graph compilation.
            for i, binary in enumerate(binaries):
                measure(binary, 1, Path(folder) / f"prime-{i}.json")
            for i, binary in enumerate(binaries):
                raw = Path(folder) / f"{i}.json"
                measure(binary, args.runs, raw)
                result = load(raw)
                result["revision"] = subprocess.check_output(
                    ["git", "describe", "--always", "--dirty"], cwd=repos[i], text=True).strip()
                reports.append(result)
        report = summary(*reports) + f"Model SHA-256 `{model_hash}`\n"
        (out / "summary.md").write_text(report)
        print(report)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
