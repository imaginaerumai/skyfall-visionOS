import Foundation
import Testing
@testable import SkyfallCore

final class ImageModel: Model {
    let name = "image-test"
    let loadMs = 0.0
    var visionCacheGeneration: UInt64 = 0
    var answers = 0
    var grounds = 0
    var pick: Int?
    var fail = false

    func ensureReady() throws -> Double { 0 }
    func prepare(_ elements: [ModelElement]) throws -> Double { 0 }
    func decide(_ elements: [ModelElement], task: String, shortlist: Int?) throws -> ModelDecision {
        ModelDecision(index: elements.isEmpty ? nil : pick, p: pick == nil ? 0 : 1)
    }
    func ground(image: URL, target: String) throws -> GroundPoint {
        grounds += 1
        return GroundPoint(y: 0, x: 0)
    }
    func answer(image: URL, question: String) throws -> AnswerResult {
        answers += 1
        if fail { throw SkyfallError("answer failed") }
        return AnswerResult(text: "answer", firstTokenMs: 1, totalMs: 2)
    }
}

@Suite struct VisionCacheTests {
    private let cache = VisionCache()
    private let model = ImageModel()
    private let display = DisplayGeometry(id: 1, x: -800, y: 0, width: 800, height: 600, captureIndex: 2)

    private func args(_ task: String) -> ActArgs {
        ActArgs(
            task: task, treeFile: nil, image: nil, threshold: 0.9, noVision: false, shortlist: nil,
            model: URL(fileURLWithPath: "/model"), litertLib: nil, dispatchDir: nil, visionCache: cache
        )
    }

    private func source() throws -> VisionSource {
        let file = try writeCapture(in: nil) { try Data([1]).write(to: $0) }
        let window = VisionCache.Window(
            pid: 123, id: 45, frame: CGRect(x: -700, y: 20, width: 500, height: 400),
            display: display, pixelWidth: 1600, pixelHeight: 1200
        )
        return VisionSource(
            path: file.path, display: (800, 600), origin: (-800, 0), captureDir: file.dir, screen: display, window: window
        )
    }

    @Test("A live click needs an identified window before and after the capture")
    func captureIdentity() throws {
        let file = try source()
        defer { file.removeCapture() }
        let dir = try #require(file.captureDir)
        let unknown = try liveVisionSource(route: .click, readDisplay: { (display, nil) }) { _ in
            Issue.record("captured without a window")
            return (file.path, dir)
        }
        #expect(unknown == nil)
        var current = file.window
        let lost = try liveVisionSource(route: .click, readDisplay: { (display, current) }) { _ in
            current = nil
            return (file.path, dir)
        }
        #expect(lost == nil)
        #expect(!FileManager.default.fileExists(atPath: file.path.path))
    }

    @Test("Missing live window identity causes a question before or after grounding", arguments: [false, true])
    func lostWindow(afterGround: Bool) throws {
        var file = try source()
        defer { file.removeCapture() }
        file.screen = nil // Avoid requesting a real OCR crop in a unit test.
        if !afterGround { file.window = nil }
        var timings = Timings()
        let decision = try routeTurn(
            .click, model, args: args("Click the blue button"), elements: [], modelElements: [],
            phrase: "blue", summary: "", note: nil, timings: &timings, frontApp: nil,
            totalStarted: .now(), capture: { _, _, _ in file }, currentWindow: { nil }, readText: { _ in [] }
        )
        #expect(model.grounds == (afterGround ? 1 : 0))
        #expect(decision.click == nil)
        guard case .ask? = decision.actions.first else { Issue.record("expected a retry"); return }
        #expect(decision.requiresAnswer)
        #expect(!decision.isDisputed)
        #expect(!FileManager.default.fileExists(atPath: file.path.path))
    }

    @Test("A capture identity mismatch cannot be replaced by a planner step", arguments: [Route.click, .answer])
    func captureMismatchRequiresAnswer(_ route: Route) throws {
        var timings = Timings()
        let decision = try routeTurn(
            route, model, args: args("Click the blue button"), elements: [], modelElements: [],
            phrase: "blue", summary: "", note: nil, timings: &timings, frontApp: nil,
            totalStarted: .now(), capture: { _, _, _ in nil }
        )
        guard case .ask? = decision.actions.first else { Issue.record("expected a retry"); return }
        #expect(decision.requiresAnswer)
        #expect(!decision.isDisputed)
        #expect(model.grounds == 0)
    }

    @Test("Ordinary router and element uncertainty remains eligible for planning", arguments: [Route.ask, .click])
    func ordinaryUncertaintyDoesNotRequireAnswer(_ route: Route) throws {
        var request = args("Click the blue button")
        request.noVision = true
        var timings = Timings()
        let decision = try routeTurn(
            route, model, args: request, elements: [], modelElements: [],
            phrase: "blue", summary: "", note: nil, timings: &timings, frontApp: nil, totalStarted: .now()
        )
        guard case .ask? = decision.actions.first else { Issue.record("expected uncertainty"); return }
        #expect(!decision.requiresAnswer)
        #expect(!decision.isDisputed)
    }

    @Test("A supplied image can yield a preview point without authorizing live input")
    func previewOnly() throws {
        let file = try source()
        defer { file.removeCapture() }
        let image = VisionSource(path: file.path, display: file.display, origin: (0, 0), captureDir: nil)
        var request = args("Click the blue button")
        request.image = image.path
        var timings = Timings()
        let decision = try routeTurn(
            .click, model, args: request, elements: [], modelElements: [],
            phrase: "blue", summary: "", note: nil, timings: &timings, frontApp: nil,
            totalStarted: .now(), capture: { _, _, _ in image }, readText: { _ in [] }
        )
        #expect(decision.click != nil)
        #expect(decision.vision?.targetWindowIsCurrent == false)
    }

    @Test("The full command distinguishes names that normalize identically", arguments: [
        ["Click My Fonts", "Click Fonts"], ["Click Fonts", "Click My Fonts"],
    ])
    func exactTarget(_ tasks: [String]) throws {
        let file = try source()
        defer { file.removeCapture() }
        let image = VisionSource(path: file.path, display: file.display, origin: (0, 0), captureDir: nil)
        for task in tasks {
            let phrase = normalizePhrase(task)
            #expect(phrase == "fonts")
            let key = try cache.key(for: image, args: args(task), target: phrase, model: model)
            let x: Int64 = task == "Click My Fonts" ? 100 : 700
            let point = image.writtenOrCached(cache, key: key, model: model) { GroundPoint(y: 100, x: x) }
            #expect(point?.x == x)
            #expect(cache.ground(key, model: model)?.x == x)
        }
    }

    @Test("An OCR verification error returns no line and rules out a guessed click")
    func failedVerification() throws {
        model.pick = 0
        // ImageModel uses the default verifier, which throws.
        let line = ScreenLine(text: "Delete Sheet", frame: CGRect(x: 0, y: 0, width: 1, height: 1))
        var failed = false
        let picked = try pickedLine(
            "Remove this sheet", in: [line], model: model, threshold: 0.9,
            onVerificationFailure: { failed = true }
        )
        #expect(picked == nil)
        #expect(failed)
    }

    @Test("A failed verification asks instead of falling back to a vision click", arguments: [false, true])
    func unverifiedClick(overflow: Bool) throws {
        let file = try source()
        defer { file.removeCapture() }
        let image = VisionSource(path: file.path, display: file.display, origin: (0, 0), captureDir: nil)
        model.pick = 0
        var request = args("Click the blue button")
        request.image = image.path
        if overflow {
            request.noSafetyCheck = true
            request.overflow = [Element(id: "A", role: "AXButton", label: "Next", x: 1, y: 1, width: 10, height: 10, enabled: true)]
        }
        var timings = Timings()
        var captured = false
        let decision = try routeTurn(
            .click, model, args: request, elements: [], modelElements: [],
            phrase: "blue", summary: "", note: nil, timings: &timings, frontApp: nil,
            totalStarted: .now(), capture: { _, _, _ in
                captured = true
                return image
            }, readText: { _ in [ScreenLine(text: "Next", frame: CGRect(x: 0, y: 0, width: 1, height: 1))] }
        )
        #expect(captured == !overflow)
        #expect(model.grounds == 0)
        #expect(decision.click == nil)
        guard case .ask? = decision.actions.first else { Issue.record("expected a question"); return }
        #expect(decision.requiresAnswer)
        #expect(!decision.isDisputed)
    }

    @Test("A live OCR point cannot be reused from the display JPEG alone")
    func separateFrames() throws {
        let image = try source()
        defer { image.removeCapture() }
        let key = try cache.key(for: image, args: args("Click Fonts"), target: "fonts", model: model)
        let first = image.writtenOrCached(cache, key: key, model: model) { GroundPoint(y: 100, x: 5) }
        #expect(first?.x == 5)
        #expect(cache.ground(key, model: model) == nil)
        cache.storeGround(key, GroundPoint(y: 50, x: 10), model: model)
        let next = image.writtenOrCached(cache, key: key, model: model) { GroundPoint(y: 100, x: 15) }
        #expect(next?.x == 15)
        #expect(cache.ground(key, model: model)?.x == 10)
    }

    @Test("Both slots require the same pixels, window, command, target, confidence and model")
    func identity() throws {
        var image = try source()
        defer { image.removeCapture() }
        var request = args("Click Fonts")
        func key(_ target: String = "fonts") throws -> VisionCache.Key? {
            try cache.key(for: image, args: request, target: target, model: model)
        }
        let original = try #require(try key())
        cache.storeGround(original, GroundPoint(y: 2, x: 3), model: model)
        cache.storeAnswer(original, AnswerResult(text: "yes", firstTokenMs: 1, totalMs: 2), model: model)
        func miss(_ candidate: VisionCache.Key?, using other: ImageModel) {
            #expect(cache.ground(candidate, model: other) == nil)
            #expect(cache.answer(candidate, model: other) == nil)
        }
        #expect(cache.ground(original, model: model)?.x == 3)
        #expect(cache.answer(original, model: model)?.text == "yes")
        miss(original, using: ImageModel())
        miss(try key("other"), using: model)
        request.task = "Click My Fonts"
        miss(try key(), using: model)
        request.task = "Click Fonts"
        request.threshold = 0.99
        miss(try key(), using: model)
        request.threshold = 0.9
        let window = try #require(image.window)
        #expect(window.isCurrent { image.window })
        let changes: [(inout VisionCache.Window) -> Void] = [
            { $0.pid += 1 }, { $0.id += 1 }, { $0.frame.origin.x += 1 },
            { $0.display.id += 1 }, { $0.display.x += 1 }, { $0.pixelWidth *= 2 },
        ]
        for change in changes {
            var changed = window
            change(&changed)
            image.window = changed
            #expect(!window.isCurrent { image.window })
            miss(try key(), using: model)
        }
        image.window = nil
        #expect(!window.isCurrent { image.window })
        #expect(try key() == nil)
        image.window = window
        #expect(try key() == original)
        try Data([2]).write(to: image.path)
        miss(try key(), using: model)
        try Data([1]).write(to: image.path)
        model.visionCacheGeneration += 1
        miss(try key(), using: model)
    }

    @Test("Successful, cached and throwing answers clean owned captures and leave supplied files alone")
    func cleanup() throws {
        func answer(_ source: VisionSource) throws {
            var timings = Timings()
            _ = try routeTurn(
                .answer, model, args: args("Which item?"), elements: [], modelElements: [],
                phrase: "which item", summary: "", note: nil, timings: &timings, frontApp: nil,
                totalStarted: .now(), capture: { _, _, _ in source }
            )
        }
        for _ in 0..<2 {
            let capture = try source()
            try answer(capture)
            #expect(!FileManager.default.fileExists(atPath: capture.path.path))
        }
        #expect(model.answers == 1)
        model.fail = true
        model.visionCacheGeneration += 1
        let capture = try source()
        defer { capture.removeCapture() }
        let supplied = VisionSource(path: capture.path, display: capture.display, origin: (0, 0), captureDir: nil)
        #expect(throws: SkyfallError.self) { try answer(supplied) }
        #expect(FileManager.default.fileExists(atPath: capture.path.path))
        #expect(throws: SkyfallError.self) { try answer(capture) }
        #expect(!FileManager.default.fileExists(atPath: capture.path.deletingLastPathComponent().path))
        #expect(model.answers == 3)
    }

    @Test("An unreadable capture is cleaned up before image inference", arguments: [Route.click, .answer])
    func failedRead(_ route: Route) throws {
        let capture = try source()
        defer { capture.removeCapture() }
        try FileManager.default.removeItem(at: capture.path)
        var timings = Timings()
        #expect(throws: (any Error).self) {
            try routeTurn(
                route, model, args: args("Click the blue button"), elements: [], modelElements: [],
                phrase: "blue", summary: "", note: nil, timings: &timings, frontApp: nil,
                totalStarted: .now(), capture: { _, _, _ in capture }
            )
        }
        #expect(!FileManager.default.fileExists(atPath: capture.path.deletingLastPathComponent().path))
        #expect(model.answers == 0)
    }

    @Test("Failed JPEG writes remove just the files and directories that Skyfall owns")
    func failedWrite() throws {
        let supplied = try source()
        defer { supplied.removeCapture() }
        for directory in [nil, supplied.captureDir] {
            var partial: URL?
            #expect(throws: SkyfallError.self) {
                try writeCapture(in: directory) { path in
                    partial = path
                    try Data([2]).write(to: path)
                    throw SkyfallError("encoding failed")
                }
            }
            let path = try #require(partial)
            #expect(!FileManager.default.fileExists(atPath: path.path))
            #expect(FileManager.default.fileExists(atPath: path.deletingLastPathComponent().path) == (directory != nil))
            #expect(try Data(contentsOf: supplied.path) == Data([1]))
        }
    }
}
