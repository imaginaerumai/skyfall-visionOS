import Foundation
import Testing
import SkyfallCore
@testable import SkyfallSession

// ---------------------------------------------------------------------------
// Voice pipeline — WAV replay through UnifiedVoiceSession for both engines.
// ---------------------------------------------------------------------------

// The voice models and Apple's speech assets are not in the repository, so a
// clean machine such as a CI runner skips these instead of failing.
private let hasParakeet = FileManager.default.fileExists(
    atPath: SkyfallCore.repoRoot().appendingPathComponent("models/voice/sherpa-onnx").path
)
private let onCI = ProcessInfo.processInfo.environment["CI"] != nil

@Suite struct VoicePipelineTests {
    private var repoRoot: URL { SkyfallCore.repoRoot() }
    private var fixtureWav: URL {
        repoRoot.appendingPathComponent("bench/voice/echo-reply.wav")
    }
    private var modelsRoot: URL {
        repoRoot.appendingPathComponent("models")
    }

    @Test("Handler-only voice sessions deliver events immediately without replaying a backlog")
    @MainActor
    func handlerOnly() async {
        let voice = UnifiedVoiceSession(kind: .parakeet)
        var delivered = 0
        voice.setHandler { _ in delivered += 1 }
        for i in 0..<10_000 {
            voice.emit(.partial(text: "partial \(i)", decodeMs: 1, startedAt: 0))
        }
        #expect(delivered == 10_000)
        voice.stop()
        var replayed = 0
        for await _ in voice.events { replayed += 1 }
        #expect(replayed == 0)
    }

    @Test("A delayed stream reader receives every subscribed event across a reset, in order")
    @MainActor
    func streamAndHandler() async {
        let voice = UnifiedVoiceSession(kind: .parakeet)
        func label(_ event: VoicePipelineEvent) -> String {
            switch event {
            case .activity(let speaking): return speaking ? "speaking" : "quiet"
            case .endpoint: return "endpoint"
            case .partial(let text, _, _, _), .final(let text, _, _, _): return text
            }
        }
        var handled: [String] = []
        voice.setHandler { handled.append(label($0)) }
        voice.emit(.activity(speaking: true))
        let events = voice.events
        voice.emit(.partial(text: "st", decodeMs: 1, startedAt: 0))
        voice.emit(.endpoint(startSample: 0, endSample: 100))
        voice.emit(.final(text: "stop", decodeMs: 1, startedAt: 0))
        await voice.reset()
        voice.emit(.final(text: "yes", decodeMs: 1, startedAt: 0))
        #expect(handled == ["speaking", "st", "endpoint", "stop", "yes"])
        voice.stop()
        var streamed: [String] = []
        for await event in events { streamed.append(label(event)) }
        #expect(streamed == ["st", "endpoint", "stop", "yes"])
    }

    @Test("The app retains only its last completed timeline and benchmarks retain every record")
    func timelineRetention() {
        let app = RealSession(micEnabled: false, liveSettings: .showOnly())
        let bench = RealSession(micEnabled: false, liveSettings: .showOnly(), retainAllTimelines: true)
        for driver in [app, bench] {
            for n in 1...4 {
                let timeline = UtteranceTimeline()
                timeline.noteEndpoint(at: Double(n))
                timeline.notePreviewSent()
                driver.timeline = timeline
                driver.notePreviewRendered()
            }
        }
        #expect(app.completedTimelineRecords.map(\.endpointMs) == [4])
        #expect(bench.completedTimelineRecords.map(\.endpointMs) == [1, 2, 3, 4])
    }

    @Test(
        "Parakeet replay through the unified voice session returns a transcript",
        .enabled(if: hasParakeet, "needs the voice models in models/voice")
    )
    func parakeetReplay() async throws {
        let driver = RealSession(
            micEnabled: false, modelsRoot: modelsRoot, voiceEngine: .parakeet
        )
        let text = try await driver.voiceCheck(wav: fixtureWav)
        #expect(!text.isEmpty)
    }

    @Test(
        "Apple SpeechAnalyzer replay through the unified voice session returns a transcript",
        .disabled(if: onCI, "CI runners do not have the speech assets")
    )
    func appleReplay() async throws {
        let driver = RealSession(
            micEnabled: false, modelsRoot: modelsRoot, voiceEngine: .appleSpeechAnalyzer
        )
        let text = try await driver.voiceCheck(wav: fixtureWav)
        #expect(!text.isEmpty)
    }
}
