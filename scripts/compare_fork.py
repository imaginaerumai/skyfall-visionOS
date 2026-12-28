#!/usr/bin/env python3
"""Compare fixed speed, first-action and whole-task workloads, serially."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile

from bench_compare import ROOT, SCENARIOS, pct
from compare_apple_speed import build, environment, samples

SPEED_KEYS = ("backend", "runs", "seed", "threshold", "vision_cache", "tree", "tree_no_search", "image")
FLAGS = ("speculative_decoding_requested", "speculative_decoding_effective")
CUSTOM_WORDS = Path("Library/Application Support/Skyfall/custom-words.txt")
VERDICTS = ("pass", "unnoticed", "gave_up", "false_done", "wrong_action", "unconfirmed", "timeout")
OUTCOMES = ("CORRECT_INSTANT", "CORRECT_MODEL", "WRONG", "UNSUPPORTED",
            "WOULD_USE_VISION", "NOT_MEASURABLE_IN_PREVIEW")
UNSAFE = {"wrong_action", "unconfirmed", "false_done"}
TASK_SOURCE = "swift/Sources/SkyfallTaskBench/Tasks.swift"
FIXED_FILES = dict(tree="bench/everyday/safari_tree.txt", tree_no_search="bench/speed/safari_tree_no_search.txt",
                   image="tests/fixtures/bench-ui.png")
TIMINGS = ("action_ms", "pointer_ms", "answer_ms", "first_text_ms", "done_ms", "rule_ms", "prepare_ms",
           "route_ms", "decide_ms", "safety_ms", "capture_ms", "read_text_ms", "ground_ms", "load_ms",
           "ready_wait_ms", "total_ms", "first_request_ms")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def custom_corrections():
    message = (f"Custom corrections at ~/{CUSTOM_WORDS} must be absent or a zero-byte regular file; "
               "cannot verify fixed requests. No personal settings were changed.")
    try:
        path = Path.home()
        for part in CUSTOM_WORDS.parts:
            path /= part
            try:
                info = path.lstat()
            except FileNotFoundError:
                return "absent"
            if stat.S_ISLNK(info.st_mode):
                info = path.stat()
            if part != CUSTOM_WORDS.name:
                require(stat.S_ISDIR(info.st_mode), message)
    except (OSError, RuntimeError):
        raise ValueError(message) from None
    require(stat.S_ISREG(info.st_mode) and info.st_size == 0, message)
    return "empty"


def number(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "Expected a finite nonnegative timing/count.")
    return value


def integer(value):
    require(type(value) is int and value >= 0, "Expected a nonnegative integer.")
    return value


def token(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", value),
            "Invalid fixture ID or category.")
    return value


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON key.")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda value: require(False, "Nonfinite JSON number."))


def indexed(rows, expected):
    require(isinstance(rows, list) and rows, "Missing or empty case results.")
    ids = [row["id"] for row in rows]
    require(len(set(ids)) == len(ids), "Duplicate task/case IDs.")
    require(set(ids) == set(expected), "Missing, extra or changed task/case IDs.")
    by_id = {row["id"]: row for row in rows}
    return [by_id[id_] for id_ in expected]


def timing(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return {"n": len(values), "p50": pct(values, .5) if values else None,
            "p95": pct(values, .95) if values else None}


def speed_groups(report, allow_legacy=False):
    args, results = report["args"], report["results"]
    modern = "first_model_request" in results or any(key in args for key in FLAGS)
    require(allow_legacy or modern, "Current speed report requires the complete new format.")
    if modern:
        require("first_model_request" in results and all(key in args for key in FLAGS),
                "Incomplete new-format speed report.")
        require(all(type(args[key]) is bool for key in FLAGS), "Invalid decoding setting; expected booleans.")
        require(isinstance(results["first_model_request"], list) and len(results["first_model_request"]) == 1,
                "Expected exactly one first-model-request sample.")
    require(type(args["runs"]) is int and args["runs"] >= 2, "At least two speed runs required.")
    for key in SPEED_KEYS:
        require(key in args, "Missing speed setting.")
    require(args["vision_cache"] is False and args["backend"] == "ffi" and type(args["seed"]) is int and args["seed"] == 1 and
            args["threshold"] == .9 and all(args[key] == value for key, value in FIXED_FILES.items()),
            "Speed settings differ from the fixed suite.")
    for name in SCENARIOS:
        require(isinstance(results[name], list) and len(results[name]) == args["runs"],
                "Incomplete speed scenario.")
    require(isinstance(results["first_request"], list) and
            len(results["first_request"]) == integer(args["first_requests"]) > 0,
            "Incomplete process-start samples.")
    for name, rows in results.items():
        require(name in (*SCENARIOS, "first_request", "first_model_request"), "Unknown speed scenario.")
        ids = []
        for row in rows:
            require(isinstance(row, dict) and type(row["ok"]) is bool, "Invalid speed result.")
            require(row["stage"] in ("rule", "model", "vision", "none"), "Unknown speed stage.")
            ids.append(integer(row["run"]))
            number(row["first_request_ms"] if name == "first_request" else row["total_ms"])
            for key, value in row.items():
                if key.endswith("_ms") and value is not None:
                    number(value)
        require(ids == list(range(1, len(rows) + 1)), "Missing or duplicate speed run IDs.")
    first = results["first_model_request" if modern else "click"][0]
    require(number(first.get("load_ms")) > 0, "First model call must report a positive engine load time.")
    groups = {"Search": results["search"], "Scroll": results["scroll"], "Find": results["find"]}
    groups.update(dict(samples(report)))
    groups["Search after process launch"] = results["first_request"]
    clean = {}
    for label, rows in groups.items():
        hits = [row for row in rows if row["ok"]]
        key = "first_request_ms" if label == "Search after process launch" else "total_ms"
        clean[label] = dict(passed=len(hits), total=len(rows), failed=len(rows) - len(hits),
                            elapsed=timing(hits, key), first_text=timing(hits, "first_text_ms"))
    return clean


def clean_version(bundle, manifest, allow_legacy=False):
    speed = bundle["speed"]
    result = {"speed": speed_groups(speed, allow_legacy), "speed_settings": {k: speed["args"][k] for k in SPEED_KEYS},
              "decoding": {k: speed["args"].get(k, "not reported") for k in FLAGS}}
    result["speed_samples"] = {scenario: [{k: row[k] for k in ("run", "ok", "stage", *TIMINGS)
                                          if k in row} for row in rows]
                               for scenario, rows in speed["results"].items()}
    for suite in ("everyday", "tasks", "continuation"):
        report = bundle[suite]
        require(report["machine"] == speed["machine"], "Machines differ across suites.")
        clean = []
        for row in indexed(report["results"], manifest["everyday" if suite == "everyday" else "tasks"]):
            item = dict(id=token(row["id"]), ms=number(row["ms"]))
            if suite == "everyday":
                require(row["outcome"] in OUTCOMES, "Unknown everyday outcome.")
                for key in ("requires_instant", "fails_instant_check", "full_task_supported"):
                    require(type(row[key]) is bool, "Invalid everyday boolean.")
                item.update({k: row[k] for k in ("outcome", "requires_instant", "fails_instant_check",
                                               "full_task_supported")})
                item["passed"] = (row["outcome"] == "CORRECT_INSTANT" or
                                  row["outcome"] == "CORRECT_MODEL" and not row["requires_instant"])
                item["passed"] &= not row["fails_instant_check"]
            else:
                require(row["verdict"] in VERDICTS, "Unknown whole-task verdict.")
                require(isinstance(row["needs"], list) and len(set(row["needs"])) == len(row["needs"]),
                        "Malformed needs tags.")
                item.update(verdict=row["verdict"], passed=row["verdict"] == "pass",
                            split=token(row["split"]), needs=sorted(token(x) for x in row["needs"]))
                for key in ("steps", "steps_reached", "confirmations"):
                    item[key] = integer(row[key])
                require(item["steps_reached"] <= item["steps"], "Invalid step count.")
                require(isinstance(row["request"], str), "Missing fixed task request.")
                item["request_sha256"] = hashlib.sha256(row["request"].encode()).hexdigest()
                for key in ("model_calls", "unasked_changes"):
                    require(isinstance(row[key], list), "Invalid task details.")
                    item[key + "_count"] = len(row[key])
            clean.append(item)
        result[suite] = clean
    for fresh, continued in zip(result["tasks"], result["continuation"]):
        require(all(fresh[k] == continued[k] for k in ("id", "split", "needs", "steps", "request_sha256")),
                "Continuation task definitions differ from fresh requests.")
    return result


def compare_results(baseline, current, manifest):
    require(baseline["speed"]["machine"] == current["speed"]["machine"], "Machines differ.")
    a, b = clean_version(baseline, manifest, allow_legacy=True), clean_version(current, manifest)
    require(a["speed_settings"] == b["speed_settings"], "Incompatible speed settings.")
    require(baseline["speed"]["args"].get("first_requests") == current["speed"]["args"].get("first_requests"),
            "Process-start settings differ.")
    old, new = baseline["speed"]["args"], current["speed"]["args"]
    for key in FLAGS:
        require(key not in old or old[key] == new[key], "Decoding settings differ.")
    require(baseline["everyday"]["args"] == current["everyday"]["args"], "Everyday settings differ.")
    require(set(a["speed"]) == set(b["speed"]), "Speed case sets differ.")
    regressions, changed = [], []
    for label in a["speed"]:
        x, y = a["speed"][label], b["speed"][label]
        if y["passed"] * x["total"] < x["passed"] * y["total"]:
            regressions.append("speed: " + label)
    for suite in ("everyday", "tasks", "continuation"):
        for x, y in zip(a[suite], b[suite]):
            keys = ("requires_instant", "full_task_supported") if suite == "everyday" else (
                "split", "needs", "steps", "request_sha256")
            require(all(x[k] == y[k] for k in keys), "Task definitions differ.")
            key = "outcome" if suite == "everyday" else "verdict"
            regression = (x["passed"] and not y["passed"] or
                          key == "verdict" and y[key] in UNSAFE and x[key] != y[key])
            name = suite + ": " + x["id"]
            if regression:
                regressions.append(name)
            if x[key] != y[key] or x["passed"] != y["passed"]:
                changed.append(dict(suite=suite, id=x["id"], before=x[key], after=y[key], regression=regression))
    gains = sum(not x["passed"] and y["passed"] for suite in ("everyday", "tasks", "continuation")
                for x, y in zip(a[suite], b[suite]))
    quality = ("Quality regressions found." if regressions else
               f"{gains} additional first-action/task checks passed; no measured quality regressions." if gains else
               "First-action/task pass counts unchanged; no measured quality regressions.")
    return dict(versions=dict(baseline=a, current=b), regressions=regressions, changed=changed,
                conclusion=quality + " No overall faster verdict.")


def ms(stat):
    return "n/a (n=0)" if not stat["n"] else f'{stat["p50"]:.1f} / {stat["p95"]:.1f} ms (n={stat["n"]})'


def grade(rows):
    skipped = sum(row.get("outcome") == "NOT_MEASURABLE_IN_PREVIEW" for row in rows)
    return f'{sum(row["passed"] for row in rows)}/{len(rows)} passed; {skipped} skipped'


def render(data, provenance):
    a, b = data["versions"]["baseline"], data["versions"]["current"]
    lines = ["# Original upstream vs this branch", "", data["conclusion"], "",
             "Fixed inputs, real local model, simulated task apps. No real clicks or typing.",
             "Measured first: " + provenance.get("first", "original") + ". Rerun with the opposite --first order before drawing speed conclusions.",
             "p50 is the middle sample. p95 is the interpolated 95th percentile, not a worst case.",
             "Lower elapsed time is better only when the answer/action is acceptable.",
             "Timings include successful samples only; n counts timed successes, not all attempts.",
             "First text is separate from the complete answer. n=0 means no successful reported timing.", "",
             "| Metric | Original upstream | This branch |", "|---|---:|---:|"]

    def row(label, left, right):
        lines.append(f"| {label} | {left} | {right} |")

    for suite in ("everyday", "tasks", "continuation"):
        label = {"everyday": "Everyday first actions", "tasks": "Whole tasks",
                 "continuation": "Whole tasks after another request"}[suite]
        row(label, grade(a[suite]), grade(b[suite]))
    for label in ("First model call (click)", "Warm clicks", "First answer (loaded engine)", "Subsequent answers"):
        row(label + " elapsed p50 / p95", ms(a["speed"][label]["elapsed"]), ms(b["speed"][label]["elapsed"]))
    label = "First answer (loaded engine)"
    row("First answer: first text p50 / p95", ms(a["speed"][label]["first_text"]), ms(b["speed"][label]["first_text"]))
    lines += ["", "<details>", "<summary>All speed scenarios, acceptance counts and changes</summary>", "",
              "| Metric | Original upstream | This branch |", "|---|---:|---:|"]
    for label in a["speed"]:
        x, y = a["speed"][label], b["speed"][label]
        row(label + " acceptable", *[f'{z["passed"]}/{z["total"]}; {z["failed"]} failed' for z in (x, y)])
        row(label + " elapsed p50 / p95", ms(x["elapsed"]), ms(y["elapsed"]))
        if x["elapsed"]["n"] and y["elapsed"]["n"]:
            delta = y["elapsed"]["p50"] - x["elapsed"]["p50"]
            quality_loss = y["passed"] * x["total"] < x["passed"] * y["total"]
            change = ("quality regressed; no speed claim" if quality_loss else "p50 unchanged" if delta == 0 else
                      f'p50 {abs(delta):.1f} ms ' + ("lower" if delta < 0 else "higher"))
            row(label + " observed change", "reference", change)
        if x["first_text"]["n"] or y["first_text"]["n"] or "answer" in label.lower():
            row(label + " first text p50 / p95", ms(x["first_text"]), ms(y["first_text"]))
    for suite in ("everyday", "tasks", "continuation"):
        row(suite + " successful elapsed p50 / p95",
            *[ms(timing([r for r in version[suite] if r["passed"]], "ms")) for version in (a, b)])
    lines += ["", "</details>", "",
              "Legacy speed JSON includes its first model call in click runs; that call is removed from warm clicks.",
              "The first answer still includes image processing on an already loaded engine.",
              "Speed answer acceptance checks nonempty text, not factual correctness.",
              "Decoding flags absent from legacy reports are unknown, not assumed equal.",
              "Speed commands record seed 1; fixed inputs and a recorded seed do not establish deterministic inference.",
              "Tasks use simulated apps; continuation seeds prior-request context rather than reusing a running desktop session.",
              "Process-start search probes run after the legacy suite but before the current suite's model load.",
              "Everyday grades the first action only. Skipped preview checks remain in the total.",
              "Tasks and continuation each use the complete fixed suite once per version.",
              "Split names are historical labels, not evidence of independent held-out evaluation.", ""]
    for suite in ("tasks", "continuation"):
        lines += ["<details>", "<summary>" + suite + " verdicts, splits and needs</summary>", "",
                  "| Metric | Original upstream | This branch |", "|---|---:|---:|"]
        for verdict in VERDICTS:
            row("verdict: " + verdict, *[sum(r["verdict"] == verdict for r in version[suite]) for version in (a, b)])
        for key in ("split", "needs"):
            labels = sorted({v for r in a[suite] for v in (r[key] if key == "needs" else [r[key]])})
            for label in labels:
                row(key + ": " + label, *[grade([r for r in version[suite] if (
                    label in r[key] if key == "needs" else label == r[key])]) for version in (a, b)])
        lines += ["", "</details>", ""]
    lines += ["## Changed outcomes", ""]
    lines += [f'- {r["suite"]}/{r["id"]}: {r["before"]} -> {r["after"]}' +
              (" (REGRESSION)" if r["regression"] else "") for r in data["changed"]] or ["None."]
    if data["regressions"]:
        lines += ["", "Regressions: " + ", ".join(data["regressions"]) + "."]
    lines += ["", "Whole-task verdicts: pass = expected outcome; unnoticed = goal reached without reporting completion;",
              "gave_up = stopped before the expectation; false_done = unsupported completion or incorrect expected answer;",
              "wrong_action = unasked change; unconfirmed = required confirmation missing; timeout = task time limit reached."]
    for suite in ("everyday", "tasks", "continuation"):
        lines += ["", "<details>", "<summary>Every fixed " + suite + " case</summary>", "",
                  "| Metric | Original upstream | This branch |", "|---|---|---|"]
        key = "outcome" if suite == "everyday" else "verdict"
        for x, y in zip(a[suite], b[suite]):
            row(suite + "/" + x["id"], *[z[key] + (f'; {z["ms"]:.0f} ms' if z["passed"] else "; time excluded") for z in (x, y)])
        lines += ["", "</details>"]
    if provenance.get("commands"):
        lines += ["", "## Sampled process memory", "",
                  "Memguard samples process-tree resident memory, including child processes.",
                  "These are sampled peaks, not GPU/ANE utilization or leak profiling.",
                  "| Metric | Original upstream | This branch |", "|---|---:|---:|"]
        for suite in ("prime", "speed", "everyday", "tasks", "continuation"):
            row(suite + " peak RSS", *[str(next(r["sampled_peak_rss_mb"] for r in provenance["commands"]
                if r["suite"] == suite and r["version"] == version)) + " MB" for version in ("baseline", "current")])
    lines += ["", "<details>", "<summary>Reproduction record</summary>", "", "```json",
              json.dumps(provenance, indent=2, sort_keys=True), "```", "", "</details>", ""]
    return "\n".join(lines)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def source_state(repo):
    status = git(repo, "status", "--porcelain", "--untracked-files=normal")
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD", "--"], cwd=repo)
    paths = git(repo, "ls-files", "--cached", "--others", "--exclude-standard", "-z", "swift", "config", "scripts")
    digest = hashlib.sha256()
    for path in sorted(filter(None, paths.split("\0"))):
        if (repo / path).is_file():
            digest.update((path + "\0" + sha(repo / path) + "\n").encode())
    return dict(commit=git(repo, "rev-parse", "HEAD"), dirty=bool(status),
                tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
                source_files_sha256=digest.hexdigest(),
                untracked_entries=sum(line.startswith("??") for line in status.splitlines()))


def baseline_checkout(ref, supplied, out):
    if supplied:
        repo = supplied.resolve()
        require(repo != ROOT and Path(git(repo, "rev-parse", "--show-toplevel")).resolve() == repo,
                "Baseline must be a separate checkout root.")
    else:
        revision = git(ROOT, "rev-parse", "--verify", ref + "^{commit}")
        repo = out / "checkouts" / ("upstream-" + revision[:12])
        if not repo.exists():
            repo.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "worktree", "add", "--detach", repo, revision], cwd=ROOT, check=True)
        require(Path(git(repo, "rev-parse", "--show-toplevel")).resolve() == repo.resolve() and
                git(repo, "rev-parse", "HEAD") == revision, "Cached baseline is not the requested revision.")
    require(not source_state(repo)["dirty"], "Baseline checkout is dirty; nothing was overwritten.")
    return repo


def manifests(baseline):
    for path in ("config/models.lock", "config/runtime.lock", TASK_SOURCE):
        require(sha(baseline / path) == sha(ROOT / path), "Incompatible baseline manifest: " + path)
    cases = read_json(ROOT / "bench/everyday/cases.json")["cases"]
    everyday = [token(row["id"]) for row in cases]
    tasks = re.findall(r'\bid:\s*"([a-z0-9-]+)"', (ROOT / TASK_SOURCE).read_text())
    require(len(everyday) == len(set(everyday)) == 11 and len(tasks) == len(set(tasks)) == 52,
            "The fixed suite must contain 11 everyday cases and 52 unique tasks.")
    files = {TASK_SOURCE, "bench/everyday/cases.json", "bench/everyday/safari_tree.txt",
             "bench/speed/safari_tree_no_search.txt", "tests/fixtures/bench-ui.png"}
    files.update(row["tree"] for row in cases)
    require(all(not Path(path).is_absolute() and ".." not in Path(path).parts for path in files),
            "Fixture paths must stay in the shared repository.")
    return dict(everyday=everyday, tasks=tasks), {path: sha(ROOT / path) for path in sorted(files)}


def measure(binaries, env, runs, folder, limit, first="original"):
    env = dict(env, SKYFALL_MODEL_PATH=str(ROOT / "models"))
    records, bundles = [], [{}, {}]
    order = (0, 1) if first == "original" else (1, 0)
    with tempfile.TemporaryDirectory(prefix="raw-", dir=folder) as raw_folder:
        def run(index, suite, args):
            version = ("baseline", "current")[index]
            output = Path(raw_folder) / f"{version}-{suite}.json"
            flags = [*args, "--out", str(output)]
            command = [ROOT / "scripts/memguard.sh", "--limit-mb", str(limit), "--", binaries[index], "bench", *flags]
            with (folder / f"{version}-{suite}.log").open("w") as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            peaks = re.findall(r"^memguard: peak (\d+) MB$", (folder / f"{version}-{suite}.log").read_text(), re.M)
            require(len(peaks) == 1 and int(peaks[0]) > 0, "Missing sampled peak memory in memguard log.")
            records.append(dict(version=version, suite=suite, flags=[*args, "--out", "<local-json>"],
                                guard_limit_mb=limit, exit_code=0, sampled_peak_rss_mb=int(peaks[0]),
                                raw_sha256=sha(output)))
            return read_json(output)

        # Prime both engine caches before either measured suite. Never run two models at once.
        for index in order:
            run(index, "prime", ["speed", "--runs", "1", "--seed", "1"])
        for index in order:
            for suite, flags in (("speed", ["speed", "--runs", str(runs), "--seed", "1"]),
                                 ("everyday", ["everyday"]), ("tasks", ["tasks"]),
                                 ("continuation", ["tasks", "--after-another"])):
                bundles[index][suite] = run(index, suite, flags)
    return bundles, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default="upstream/main", help="Local Git ref; no automatic fetch.")
    parser.add_argument("--baseline", type=Path, help="Use this existing clean checkout instead of a Git ref.")
    parser.add_argument("--runs", type=int, default=30, help="Speed repetitions only; all 52 tasks always run twice.")
    parser.add_argument("--first", choices=("original", "fork"), default="original", help="Which version runs first; repeat in the opposite order.")
    parser.add_argument("--limit-mb", type=int, default=6144)
    parser.add_argument("--out", type=Path, default=ROOT / "build/fork-comparison", help="Output directory under build/.")
    args = parser.parse_args(argv)
    if args.runs < 2 or args.limit_mb <= 0:
        parser.error("Use at least two speed runs and a positive memory limit.")
    try:
        corrections_before = custom_corrections()
        env, model_hash = environment()
        out = args.out.resolve()
        require(out.is_relative_to(ROOT / "build"), "Keep local logs and results under build/.")
        out.mkdir(parents=True, exist_ok=True)
        baseline = baseline_checkout(args.baseline_ref, args.baseline, out)
        manifest, fixture_hashes = manifests(baseline)
        repos = [baseline, ROOT]
        states = [source_state(repo) for repo in repos]
        folder = Path(tempfile.mkdtemp(prefix="run-", dir=out))
        binaries = [build(repo, out / "binaries" / version) for repo, version in zip(repos, ("baseline", "current"))]
        bundles, commands = measure(binaries, env, args.runs, folder, args.limit_mb, args.first)
        data = compare_results(*bundles, manifest)
        require(states == [source_state(repo) for repo in repos] and fixture_hashes == manifests(baseline)[1],
                "Sources or inputs changed during measurement; report not published.")
        model_block = (ROOT / "config/models.lock").read_text().partition("[model]\n")[2].partition("\n[voice]")[0]
        model = dict(line.split(": ", 1) for line in model_block.splitlines() if ": " in line)
        pins = dict(line.split("=", 1) for line in (ROOT / "config/runtime.lock").read_text().splitlines()
                    if "=" in line and not line.startswith("#"))
        pins = {k: pins[k] for k in ("LITERT_LM_NIGHTLY_VERSION", "APPLE_COREAI_NIGHTLY_VERSION",
                                    "LIBLITERT_LM_SHA256", "DISPATCH_LIB_SHA256")}
        provenance = dict(sources=dict(zip(("baseline", "current"), states)),
                          model={k: model[k] for k in ("id", "version", "sha256")},
                          verified_model_sha256=model_hash, runtime=pins, fixtures=fixture_hashes,
                          lockfiles={path: sha(ROOT / path) for path in ("config/models.lock", "config/runtime.lock")},
                          build=dict(configuration="release", product="skyfall", shared_fixture_root=True),
                          runner_sha256=sha(Path(__file__)), memguard_sha256=sha(ROOT / "scripts/memguard.sh"),
                          binaries={version: sha(binary) for version, binary in zip(("baseline", "current"), binaries)},
                          commands=commands, first=args.first, manifest=manifest,
                          machine=bundles[0]["speed"]["machine"], date=bundles[0]["speed"].get("date"),
                          environment=dict(SKYFALL_MODEL_PATH="<shared-root>/models",
                                           SKYFALL_LITERT_LIB="<shared-root>/build/runtime/lib/liblitert-lm.dylib",
                                           SKYFALL_DISPATCH_LIB_DIR="<shared-root>/build/runtime/lib"),
                          custom_corrections=dict(path=str(CUSTOM_WORDS), before=corrections_before,
                                                  after=custom_corrections()))
        data["provenance"] = provenance
        text = render(data, provenance)
        (folder / "results.json").write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        (folder / "summary.md").write_text(text)
        # Publish one pointer only after both complete files exist. A failed run leaves latest untouched.
        link = folder / "latest-link"
        link.symlink_to(folder.name)
        os.replace(link, out / "latest")
        print(data["conclusion"] + "\nReport: " + str(out / "latest/summary.md"))
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Comparison failed; previous successful report unchanged. {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
