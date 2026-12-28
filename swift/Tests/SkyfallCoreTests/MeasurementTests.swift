import Foundation
import Testing
@testable import SkyfallCore

@Suite struct MeasurementTests {
    @Test func onlyTheFirstCallerPaysForALoad() throws {
        var state = EngineReadiness()
        var loads = 0
        func load() -> ModelResponse {
            loads += 1
            return .loaded(loadMs: 125, speculativeDecoding: false)
        }
        let first = try state.ensureReady(load)
        let warm = try state.ensureReady(load)
        #expect(first == 125)
        #expect(warm == 0)
        #expect(state.loadMs == 125)
        #expect(state.effectiveSpeculativeDecoding == false)
        #expect(loads == 1)

        let before = state.generation
        state.unload()
        #expect(before != state.generation)
        #expect(state.effectiveSpeculativeDecoding == nil)
        #expect(state.loadMs == 0)
        let next = try state.ensureReady(load)
        #expect(next == 125)
        #expect(loads == 2)
    }

    @Test func failedLoadsCanBeRetried() throws {
        var state = EngineReadiness()
        #expect(throws: (any Error).self) {
            try state.ensureReady { .failed("failed to load") }
        }
        #expect(state.effectiveSpeculativeDecoding == nil)
        let elapsed = try state.ensureReady { .loaded(loadMs: 11, speculativeDecoding: true) }
        #expect(elapsed == 11)
        #expect(state.effectiveSpeculativeDecoding == true)
    }

    @Test func countOnlySubmittedInferenceAndImages() {
        var counts = InferenceCounts()
        counts.record(.load)
        counts.record(.prepare([]))
        counts.record(.prepareRouter(appName: nil, summary: ""))
        counts.record(.prepareShuffled([]))
        #expect(counts.calls == 0)
        counts.record(.verify(label: "Save", role: "AXButton", task: "Save"))
        #expect(counts.calls == 1)
        #expect(counts.frames == 0)
        let image = URL(fileURLWithPath: "fixture.png")
        counts.record(.answer(image, question: "What is here?", progress: nil))
        counts.record(.ground(image, target: "Save"))
        #expect(counts.calls == 3)
        #expect(counts.frames == 2)
    }

    @Test func speedReportOmitsGeneratedText() {
        var decision = Decision(stage: .model, timings: Timings())
        decision.actions = [.answer(text: "private answer")]
        let run = speedRun(1, decision, model: nil, ok: true, pointer: false)
        #expect(run.picked == "[answer]")
        #expect(!JSON.stringify(run.jsonValue).contains("private answer"))
    }

    @Test func firstModelRequestIsOutsideWarmPercentiles() {
        var timings = Timings()
        timings.loadMs = 100
        timings.readyWaitMs = 110
        timings.totalMs = 130
        let first = speedRun(1, Decision(stage: .vision, timings: timings), model: nil, ok: true, pointer: true)
        timings.loadMs = 0
        timings.readyWaitMs = 0.1
        timings.totalMs = 20
        timings.firstTextMs = 7
        let warm = speedRun(1, Decision(stage: .model, timings: timings), model: nil, ok: true, pointer: false)
        #expect(first.jsonValue.get("ready_wait_ms") == .number(110))
        #expect(warm.jsonValue.get("load_ms") == .number(0))
        #expect(warm.modelFrames == 0)
        let summary = speedSummary(
            search: [], click: [], scroll: [], find: [], answer: [warm],
            firstRequest: [.object([("first_request_ms", .number(12))])], firstModel: first,
            out: URL(fileURLWithPath: "speed.json")
        )
        #expect(summary.contains("130 ms total"))
        #expect(summary.contains("20 / 20 ms"))
        #expect(summary.contains("7 / 7 ms"))
        #expect(summary.contains("12 / 12 ms"))
    }
}
