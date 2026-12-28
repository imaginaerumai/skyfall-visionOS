# Compare the fork with original upstream

Run `scripts/compare_fork.py` to compare speed and task outcomes on the same Mac.
It builds both versions in release mode and writes a GitHub-readable side-by-side report.
The original version defaults to your local `upstream/main` reference.
The other version is the current checkout, including any local changes.

## Before running

- Use native Apple silicon with macOS 27 or later and Xcode 27 or later selected.
- Have the pinned model in `models/` and both pinned inference libraries in `build/runtime/lib/`.
  The runner verifies their SHA-256 hashes against `config/models.lock` and `config/runtime.lock`.
- Keep the baseline checkout clean.
  Its model lock, runtime lock and whole-task definitions must match this checkout exactly.
- `~/Library/Application Support/Skyfall/custom-words.txt` must be absent or zero-byte.
  Custom corrections can rewrite fixed requests, so even comments or whitespace cause rejection when the file is nonempty.
  The runner checks file metadata before building and before publishing without reading or changing the file or personal settings.
- Stop other model workloads before running.
  Keep the machine's power and thermal conditions comparable across repeated comparisons.
- Allow enough time for two release builds and the model evaluations.
  The full suite can take minutes; the runner does not predict its duration.

The runner does not download the model or runtime.
On a fresh checkout, run `scripts/fetch_runtime.sh` for the runtime libraries.
For the language model, use the URL in the `[model]` section of [`config/models.lock`](../config/models.lock).
Save that download under `models/` with the filename given by `dest` in the same section.
The runner checks its hash before building or measuring.
See [`APPLE_REALIGNMENT.md`](APPLE_REALIGNMENT.md) for the fork's integration context.
This benchmark runs the macOS CLI, despite the repository folder's name.

## Run a comparison

Refresh the local upstream reference when you want to test against its latest fetched revision:

If `git remote -v` does not list `upstream`, add it once:

```sh
git remote add upstream https://github.com/PycKamil/skyfall.git
```

Then fetch:

```sh
git fetch upstream
```

Run the full comparison from the repository root:

```sh
python3 -B scripts/compare_fork.py --baseline-ref upstream/main --runs 30
```

For fewer speed repetitions:

```sh
python3 -B scripts/compare_fork.py --baseline-ref upstream/main --runs 3
```

`--runs` changes only speed repetitions.
Both commands evaluate all 52 whole tasks twice per version, for 208 task evaluations in total, plus speed and everyday checks.
The three-run command is a speed smoke check, not a shortened task suite.

To reuse the existing clean upstream checkout instead of creating another worktree:

```sh
python3 -B scripts/compare_fork.py --baseline build/checkouts/upstream --runs 30
```

`--baseline` uses that checkout's current commit and ignores `--baseline-ref`.
Without `--baseline`, the runner creates or reuses a detached worktree under `build/fork-comparison/checkouts/`.
It never switches the current branch or cleans an existing checkout.
Record the commit hashes in the report when sharing a comparison.
The meaning of `upstream/main` can change after another fetch.

Repeat with the fork first to check whether the observed difference depends on execution order:

```sh
python3 -B scripts/compare_fork.py --baseline build/checkouts/upstream --runs 30 --first fork --out build/fork-comparison-fork-first
```

`--first original` is the default.
The chosen order applies to cache priming and the measured suites, and is recorded in the report.
The side-by-side columns retain their original/fork labels in either order.
Compare both reports before attributing a speed change to the fork.

Open these files after a successful run:

```text
build/fork-comparison/latest/summary.md
build/fork-comparison/latest/results.json
```

`latest` points to the last complete successful run.
Errors exit nonzero and leave that pointer unchanged.
A measured quality regression is a valid result, so it still produces a report.
Each run keeps separate local command logs under `build/fork-comparison/run-*/`.
Use `--out build/another-comparison` to keep a separate result series.
Output directories must remain under `build/`.

## What is measured

| Check | What it tells you | What it does not tell you |
|---|---|---|
| Five speed scenarios | Time and acceptance for search, click, scroll, find and answer | Performance across arbitrary requests |
| Eleven everyday cases | Whether the first proposed action passes the fixture's check | Whether a multi-step task finishes |
| All 52 whole tasks | Whether the real model and session loop reach the expected outcome in simulated apps | Reliability against actual desktop apps |
| The same 52 tasks with `--after-another` | Outcomes with previous-request context seeded before each task | Persistence across a continuously running real app session |
| Memguard sampled peak RSS | The largest sampled resident-memory sum for the process and its descendants | GPU/ANE utilization, allocation ownership or leak profiling |

Speed and everyday checks run in preview.
Whole-task checks use simulated apps with the real local model and session loop.
They do not issue real desktop clicks or type into your apps.
Continuation mode supplies the preceding fixture request as context; it does not execute that preceding request first.

Task coverage includes multi-step work, typing, two fields, two apps, same-name controls, confirmation, switches, scrolling and refusal.
The report derives split and needs breakdowns from each task's JSON rather than assuming equal category sizes.
Needs categories overlap, so their totals should not be added together.
Historical `dev`, `test`, `heldout` and `fresh` labels are preserved.
Comments in `swift/Sources/SkyfallTaskBench/Tasks.swift` disclose prior inspection and development use of these sets.
They are not independent held-out evidence.

## Read the result

The first table keeps key metrics side by side.
Expand the details sections for every speed scenario, verdict category, split, need and individual case.
Changed outcomes identify task-by-task regressions, including lost passes and newly unsafe verdicts.
The headline refuses an overall faster verdict when quality regresses.
Even without regressions, speed changes remain workload-specific observations.

- `passed/total` includes every attempt.
  A skipped everyday preview check stays in the total and is also counted as skipped.
- Timing percentiles use successful samples only.
  `n` states how many successful timings contributed, so failed answers cannot silently improve the success count.
- `p50` is the middle sample.
  `p95` uses linear interpolation at the 95th percentile.
  Lower milliseconds means less waiting on that measured check.
- First text measures when an answer starts appearing.
  Complete-answer elapsed time measures when that response finishes.
  Missing first-text data stays unavailable instead of being replaced with complete-answer time.
- A first model call is separate from warm clicks.
  Older upstream JSON includes that call in its click list, so its warm-click denominator is one smaller.
- The first answer uses an already loaded engine but can still pay image-processing costs.
  Subsequent answers are reported separately.
- A speed answer passes when it is nonempty.
  This acceptance check does not grade factual correctness.

Both versions prime their engine caches in separate processes before measurement.
Speed commands record seed 1 in their JSON.
That recorded value does not establish deterministic model inference; variability remains with fixed tasks and inputs.
All measured workloads run serially, in the chosen `--first` order.
One pair cannot establish a causal speedup or statistical significance.
An order-dependent difference does not identify its cause.
Do not infer hardware utilization, system load or a thermal explanation from these timings alone.
Legacy process-start search probes run after the speed suite.
Current probes run before its model load.
Those probes are not cold-model-load measurements.

Whole-task verdicts mean:

| Verdict | Meaning |
|---|---|
| `pass` | The benchmark's expected outcome was met |
| `unnoticed` | The goal was reached without the session reporting completion |
| `gave_up` | The session stopped, asked or declined before satisfying the expectation |
| `false_done` | Completion was claimed without the goal, or an answer failed the expected check |
| `wrong_action` | A change was outside the request's allowed changes |
| `unconfirmed` | A change requiring confirmation happened without it |
| `timeout` | The session reached the task timeout |

Only `pass` counts as a successful whole task.
All other verdicts remain visible, including when another failure becomes an unsafe outcome.

## Reproducibility and privacy

Each model command runs under `scripts/memguard.sh` with a default 6144 MB limit.
Use `--limit-mb N` only when intentionally changing that safety limit.
The runner records the limit and parses sampled process-tree peak memory from each guard log.
Sampling can miss short spikes and does not measure GPU/ANE utilization.

Both release executables live under the current checkout's `build/` directory.
They resolve the same model and fixture root.
The runner explicitly sets `SKYFALL_MODEL_PATH`, `SKYFALL_LITERT_LIB` and `SKYFALL_DISPATCH_LIB_DIR` for both versions.
It leaves persisted model settings unchanged.
Reported decoding flags are retained; missing legacy flags remain unknown.
Reported incompatible decoding settings cause an error.

Current speed JSON requires exactly one `results.first_model_request` sample and boolean `args.speculative_decoding_requested` and `args.speculative_decoding_effective` flags.
A baseline must either contain this complete format or omit all three markers for the legacy format.
Partial formats are rejected rather than interpreted as legacy.
The first model sample must report a positive, finite `load_ms`; legacy baselines use the first click sample instead.
An incorrect action with valid model-load timing remains a quality result, not a format error.

The reproduction record includes source commits, dirty state, source and binary hashes, fixture IDs and hashes, model/runtime pins and command order.
The runner rejects changed inputs during measurement.
Missing, extra or duplicate task IDs, incompatible settings, invalid timings and malformed JSON fail the run rather than disappearing from the report.
`provenance.custom_corrections` records the relative configuration path and its `absent` or `empty` state before builds and before publication.
Metadata access errors, nonfiles and dangling links fail the run without replacing `latest`.
The two metadata checks do not monitor intervening changes; do not edit custom corrections during a run.

Share `summary.md` and the allowlisted `results.json` after reviewing them.
Generated answers, model replies, task traces and chosen-action text are excluded from those files.
Absolute local paths are replaced with fixed root placeholders in recorded environment settings.
Temporary raw benchmark JSON is removed after collection.
Local logs can contain generated text and absolute paths; keep them private under ignored `build/`.
