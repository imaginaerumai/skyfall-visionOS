# Apple silicon fork realignment

The fork now includes upstream `f97dc2e`, fetched on 2026-12-28.
The original optimization branch was `40274cb`, based on `04da3e6`.
It had eight unique commits and lacked 142 commits present on upstream.
Those counts include merge commits.

This remains a macOS app.
`swift/Package.swift` targets macOS 27 and has no visionOS target.

## Retained scope

| Work | Decision | Scope after refresh |
|---|---|---|
| A1 | Keep as measurement infrastructure. | Separate first-model and warm requests, count submitted inference, and report effective speculative decoding. |
| A2 | Rework against upstream. | Scope vision reuse to its model, request, window, and crop; preserve focused-window selection and terminal safety questions. |
| A3 | Keep as retention work. | Allocate the voice output stream only when requested and retain one completed app timeline unless a benchmark opts into history. |
| A4 | Keep as runtime hardening. | Reject incomplete or non-finite score vectors and release native resources on failure. |

Upstream's duplicate-prefill removal, shortlist scoring, planner payload reuse, OCR language cache, and newer voice pipeline remain in place.
The generated speech-fixture fallback was removed because upstream now commits the fixture and checks transcript meaning.

## Safety integration

A failed capture or verification previously produced an ordinary question.
The session planner could replace that question with another action.
The new regression test observed simulated input after the failed verification.

Those failures now require an answer before planning continues.
Ordinary router uncertainty remains eligible for planning.
The open route preserves delegated safety questions.
The later-step overflow caller now handles verification errors before considering another part or an exploratory action.
A later acceptable, fully verified batch can still supply a target.

Regression coverage lives in:

- `swift/Tests/SkyfallCoreTests/VisionCacheTests.swift`
- `swift/Tests/SkyfallCoreTests/ScreenStateTests.swift`
- `swift/Tests/SkyfallSessionTests/RealSessionTests.swift`

The focused validation passed 143 tests after reproducing the failures.
Local evidence is in `build/validation/safety-red.log` and `build/validation/safety-green.log`.

## Local validation

Machine: Apple M5 Max, 36 GB memory, macOS 27.3.1, Xcode 27.3, Swift 6.4.4.

The release app built and passed local ad-hoc signature verification:

```sh
SIGN_IDENTITY=- scripts/build_app.sh --release
```

The app's offscreen rendering mode completed successfully:

```sh
build/Skyfall.app/Contents/MacOS/Skyfall --readme-frames build/validation/gui-smoke
```

This checks rendering without issuing live computer-control actions.
The app is at `build/Skyfall.app`.
It also launched successfully with `--demo` and was stopped after verification.
Models and downloaded runtimes are local ignored files.
For this Mac, the downloaded models were also copied to `~/Library/Application Support/Skyfall/models/` for normal app launches.
The destination did not exist before installation.
No existing model directory was overwritten.
Gemma, Parakeet, and Silero files matched `config/models.lock`.
The runtime libraries matched `config/runtime.lock`.

Run the app normally with:

```sh
open build/Skyfall.app
```

Complete the first-run setup and grant Accessibility and Screen Recording yourself.
Microphone permission is optional for voice input.

The focused voice suite passed all ten tests with the downloaded runtime selected explicitly.
It covered repeated Parakeet starts and stops, transcript meaning, silence, noise, and Apple SpeechAnalyzer replay.
This replay does not test the physical microphone.

The final full serial Swift run reported 1,213 tests: 1,199 passed and 14 optional tests skipped.
Real-model and live-input opt-ins were disabled for that run.

```sh
scripts/memguard.sh -- env -u CI -u SKYFALL_REAL_MODEL -u SKYFALL_LIVE_TESTS -u UPDATE_MODELS \
  SKYFALL_SHERPA_LIB="$PWD/build/runtime/lib/libsherpa-onnx-c-api.dylib" \
  swift test --package-path swift --no-parallel
```

The three real-model tests also passed:

```sh
SKYFALL_REAL_MODEL=1 \
SKYFALL_LITERT_LIB="$PWD/build/runtime/lib/liblitert-lm.dylib" \
SKYFALL_DISPATCH_LIB_DIR="$PWD/build/runtime/lib" \
  scripts/memguard.sh -- swift test --package-path swift --no-parallel --filter RealModelTests
```

They cover streamed text, an accessibility-element decision, and screenshot grounding.
The real-model run's sampled peak process-tree memory was 3,418 MB.
Local logs are `build/validation/integrated-tests-final.log` and `build/validation/real-model-tests.log`.

## Preliminary repeatability check

An initial 30-run speed comparison measured warm screenshot grounding at 478.3 ms upstream and 684.9 ms in the fork.
A subsequent reverse-order diagnostic measured 686.4 ms upstream and 691.2 ms in the fork.
That diagnostic had nine warm upstream samples and ten warm fork samples.
The legacy upstream benchmark includes its first model request among the requested runs.

The initial grounding gap did not reproduce in the reverse-order diagnostic.
Its cause is unverified.
These observations do not establish a general speed improvement.
Use the fixed-suite report described in [Compare the fork](BENCHMARKING.md) and repeat it in the opposite order before making performance claims.

The [recorded M5 Max comparison](../bench/results/fork-m5max-2026-12-28.md) retains the lower automatic completion score caused by preserving a disputed-target question.

## Measurement limits

The speed comparison uses the same Mac, model, runtime, fixtures, and release configuration.
It separates the first model request from later requests.
The first request follows a cache-priming run, so it is not a clean-install compilation measurement.

The static screenshot benchmark does not measure live OCR reuse or microphone latency.
It does not establish a memory reduction or test native allocation failures.
Window identity checks do not prove that content inside the same window is unchanged at input time.
Live window-switch and microphone interaction still need separate validation.

Treat A1, A3, and A4 as measurement or correctness changes unless a corresponding performance measurement establishes a gain.
Assess A2's live OCR performance separately from fixture inference latency.
