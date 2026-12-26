//! Safe Swift wrappers over the LiteRT-LM C ABI: engine, sessions, scored
//! responses, conversations, and the streamed message send.
//!
//! Mirrors `src/llm/mod.rs`: `Engine` owns one loaded library and engine
//! handle; `Session` is a KV-cache-backed prefill/clone/score unit created
//! from the engine with a [`SessionConfig`]; `Conversation` exchanges
//! serialized messages over the engine. Handles are only touched from the
//! inference thread.

import Foundation
import Synchronization

extension Engine {
    fileprivate static func check(
        _ status: LitertStatus, _ lib: LitertLib, _ funcName: String
    ) throws {
        guard status != STATUS_OK else { return }
        throw SkyfallError(litertStatusMessage(lib, funcName: funcName, status: status))
    }

    /// The caller owns a handle only after the C function succeeds. Check
    /// status before any cleanup can overwrite the thread-local error.
    fileprivate static func makeHandle(
        _ lib: LitertLib, _ name: String,
        _ create: (UnsafeMutablePointer<UnsafeMutableRawPointer?>) -> LitertStatus
    ) throws -> UnsafeMutableRawPointer {
        var handle: UnsafeMutableRawPointer?
        try check(create(&handle), lib, name)
        guard let handle else { throw SkyfallError("\(name) returned no handle") }
        return handle
    }
}

// ---------------------------------------------------------------------------
// Input data
// ---------------------------------------------------------------------------

/// One text input data item, owned by the caller until deleted.
final class InputData {
    let pointer: UnsafeMutableRawPointer
    private let lib: LitertLib

    init(text: String, lib: LitertLib) throws {
        self.lib = lib
        let bytes = Array(text.utf8)
        self.pointer = try bytes.withUnsafeBufferPointer { buffer in
            try Engine.makeHandle(lib, "litert_lm_input_data_create") {
                lib.inputDataCreate(
                    INPUT_DATA_TYPE_TEXT, UnsafeMutableRawPointer(mutating: buffer.baseAddress), buffer.count, $0
                )
            }
        }
    }

    deinit { _ = lib.inputDataDelete(pointer) }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Session-level knobs, set only when `Some` (mirrors the Python bindings).
public struct SessionConfig {
    public var applyPromptTemplate: Bool?
    public var maxOutputTokens: Int32?
    public var topK: Int32?
    public var temperature: Float?

    public init(
        applyPromptTemplate: Bool? = nil, maxOutputTokens: Int32? = nil,
        topK: Int32? = nil, temperature: Float? = nil
    ) {
        self.applyPromptTemplate = applyPromptTemplate
        self.maxOutputTokens = maxOutputTokens
        self.topK = topK
        self.temperature = temperature
    }
}

/// Pack UTF-8 strings into one contiguous null-terminated C buffer and the
/// byte offset of each string's start. Eliminates per-target `strdup`/`free`.
public func packCStrings(_ targets: [String]) -> (buffer: [CChar], offsets: [Int]) {
    var offsets: [Int] = []
    offsets.reserveCapacity(targets.count)
    var totalBytes = 0
    for target in targets {
        totalBytes += target.utf8.count + 1
    }
    var buffer: [CChar] = []
    buffer.reserveCapacity(totalBytes)
    for target in targets {
        offsets.append(buffer.count)
        for byte in target.utf8 {
            buffer.append(CChar(bitPattern: byte))
        }
        buffer.append(0)
    }
    return (buffer, offsets)
}

/// `kLiteRtLmSpeculativeDecodingModeOn` in LiteRT-LM's `c/engine.h`.
private let SPECULATIVE_DECODING_MODE_ON: Int32 = 1

/// The drafter only saves time, and not every chip may run it: when `create`
/// fails with it, try once more without. Returns whether it is in use.
public func withDrafterFallback<T>(
    speculativeDecoding: Bool, create: (_ speculativeDecoding: Bool) throws -> T
) throws -> (created: T, speculativeDecoding: Bool) {
    if speculativeDecoding {
        do {
            return (try create(true), true)
        } catch {
            FileHandle.standardError.write(Data("faster answers are off, the drafter failed: \(error)\n".utf8))
        }
    }
    return (try create(false), false)
}

/// A loaded engine: one `.litertlm` model, NPU text, GPU vision, CPU audio.
public final class Engine {
    public let lib: LitertLib
    /// The successful configuration after any fallback, independent of the preference.
    public let speculativeDecoding: Bool
    private let engine: UnsafeMutableRawPointer

    /// `settings_create(model, "npu", "gpu", "cpu")` + dispatch dir + 4096 max
    /// tokens, then `engine_create` — the configuration the cascade runs with.
    /// The cache directory is a stable per-model `litert-cache/` next to the
    /// model file: without it the runtime compiles the decode graph into a
    /// fresh `$TMPDIR/litert_coreai_*` folder per process.
    public init(model: String, dispatchDir: String, libPath: String, speculativeDecoding: Bool = true) throws {
        let lib = try LitertLib.open(path: libPath)
        self.lib = lib

        let cacheDir = (model as NSString).deletingLastPathComponent + "/litert-cache"
        try FileManager.default.createDirectory(
            atPath: cacheDir, withIntermediateDirectories: true
        )
        let result = try withDrafterFallback(speculativeDecoding: speculativeDecoding) {
            try Engine.create(
                lib, model: model, dispatchDir: dispatchDir, cacheDir: cacheDir, speculativeDecoding: $0
            )
        }
        engine = result.created
        self.speculativeDecoding = result.speculativeDecoding
    }

    /// Settings of its own for each try: what a failed one left behind is gone.
    private static func create(
        _ lib: LitertLib, model: String, dispatchDir: String, cacheDir: String, speculativeDecoding: Bool
    ) throws -> UnsafeMutableRawPointer {
        let settings = try makeHandle(lib, "litert_lm_engine_settings_create") {
            lib.engineSettingsCreate(model, "npu", "gpu", "cpu", $0)
        }
        defer { _ = lib.engineSettingsDelete(settings) }
        try check(
            lib.engineSettingsSetLitertDispatchLibDir(settings, dispatchDir), lib,
            "litert_lm_engine_settings_set_litert_dispatch_lib_dir"
        )
        try check(lib.engineSettingsSetCacheDir(settings, cacheDir), lib, "litert_lm_engine_settings_set_cache_dir")
        try check(lib.engineSettingsSetMaxNumTokens(settings, 4096), lib, "litert_lm_engine_settings_set_max_num_tokens")
        if speculativeDecoding { try turnOnSpeculativeDecoding(settings, lib) }
        return try makeHandle(lib, "litert_lm_engine_create") { lib.engineCreate(settings, $0) }
    }

    /// Let the small drafter in the model file guess the next tokens, which the
    /// model then checks together. Its own choice still counts, so this makes
    /// longer texts faster; scoring decodes nothing.
    private static func turnOnSpeculativeDecoding(_ settings: UnsafeMutableRawPointer, _ lib: LitertLib) throws {
        let config = try makeHandle(lib, "litert_lm_speculative_decoding_config_create") {
            lib.speculativeDecodingConfigCreate($0)
        }
        defer { lib.speculativeDecodingConfigDelete(config) }
        try check(
            lib.speculativeDecodingConfigSetMode(config, SPECULATIVE_DECODING_MODE_ON), lib,
            "litert_lm_speculative_decoding_config_set_mode"
        )
        try check(
            lib.engineSettingsSetSpeculativeDecodingConfig(settings, config), lib,
            "litert_lm_engine_settings_set_speculative_decoding_config"
        )
    }

    /// Both sessions and conversations copy the settings during creation.
    /// Keep the sampler alive until the session config has been released.
    private func withSessionConfig<T>(
        _ config: SessionConfig, _ body: (UnsafeMutableRawPointer) throws -> T
    ) throws -> T {
        var sampler: UnsafeMutableRawPointer?
        defer { if let sampler { _ = lib.samplerParamsDelete(sampler) } }
        if config.topK != nil || config.temperature != nil {
            sampler = try Engine.makeHandle(lib, "litert_lm_sampler_params_create") {
                lib.samplerParamsCreate(SAMPLER_TYPE_UNSPECIFIED, $0)
            }
            if let topK = config.topK {
                try Engine.check(lib.samplerParamsSetTopK(sampler, topK), lib, "litert_lm_sampler_params_set_top_k")
            }
            if let temperature = config.temperature {
                try Engine.check(
                    lib.samplerParamsSetTemperature(sampler, temperature), lib,
                    "litert_lm_sampler_params_set_temperature"
                )
            }
        }

        let settings = try Engine.makeHandle(lib, "litert_lm_session_config_create") { lib.sessionConfigCreate($0) }
        defer { _ = lib.sessionConfigDelete(settings) }
        if let apply = config.applyPromptTemplate {
            try Engine.check(
                lib.sessionConfigSetApplyPromptTemplate(settings, apply), lib,
                "litert_lm_session_config_set_apply_prompt_template"
            )
        }
        if let sampler {
            try Engine.check(
                lib.sessionConfigSetSamplerParams(settings, sampler), lib, "litert_lm_session_config_set_sampler_params"
            )
        }
        if let maxOutputTokens = config.maxOutputTokens {
            try Engine.check(
                lib.sessionConfigSetMaxOutputTokens(settings, maxOutputTokens), lib,
                "litert_lm_session_config_set_max_output_tokens"
            )
        }
        return try body(settings)
    }

    public func createSession(_ config: SessionConfig) throws -> Session {
        try withSessionConfig(config) { settings in
            let session = try Engine.makeHandle(lib, "litert_lm_engine_create_session") {
                lib.engineCreateSession(engine, settings, $0)
            }
            return Session(pointer: session, lib: lib)
        }
    }

    /// A conversation with thinking disabled, greedy sampling, and the given output budget.
    public func createConversation(maxOutputTokens: Int32) throws -> Conversation {
        let thinking = try Engine.makeHandle(lib, "litert_lm_thinking_config_create") { lib.thinkingConfigCreate($0) }
        defer { _ = lib.thinkingConfigDelete(thinking) }
        try Engine.check(
            lib.thinkingConfigSetEnableThinking(thinking, false), lib,
            "litert_lm_thinking_config_set_enable_thinking"
        )
        try Engine.check(
            lib.thinkingConfigSetThinkingTokenBudget(thinking, 0), lib,
            "litert_lm_thinking_config_set_thinking_token_budget"
        )

        let config = SessionConfig(maxOutputTokens: maxOutputTokens, topK: 1, temperature: 0.0)
        return try withSessionConfig(config) { sessionConfig in
            let settings = try Engine.makeHandle(lib, "litert_lm_conversation_config_create") {
                lib.conversationConfigCreate($0)
            }
            defer { _ = lib.conversationConfigDelete(settings) }
            try Engine.check(
                lib.conversationConfigSetSessionConfig(settings, sessionConfig), lib,
                "litert_lm_conversation_config_set_session_config"
            )
            try Engine.check(
                lib.conversationConfigSetThinkingConfig(settings, thinking), lib,
                "litert_lm_conversation_config_set_thinking_config"
            )
            let conversation = try Engine.makeHandle(lib, "litert_lm_conversation_create") {
                lib.conversationCreate(engine, settings, $0)
            }
            return Conversation(pointer: conversation, lib: lib)
        }
    }

    deinit {
        _ = lib.engineDelete(engine)
    }
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

/// Only a rejected scoring request may be retried with different token labels.
/// A failed response read or malformed vector must stop the decision.
public struct ScoringRequestError: Error, CustomStringConvertible {
    public let description: String
}

public enum InvalidScores: Error {
    case missingResponse
    case cardinality(expected: Int, received: UInt)
    case missingOrNonFinite(index: UInt)
}

/// A KV-cache-backed session: prefill text, clone, score candidate strings.
public final class Session {
    let pointer: UnsafeMutableRawPointer
    private let lib: LitertLib
    /// The delete is idempotent: a session whose last Swift reference can
    /// outlive the engine (a release that lands on the inference thread
    /// after teardown) must not delete into a dead environment.
    private let deleted = Mutex(false)

    init(pointer: UnsafeMutableRawPointer, lib: LitertLib) {
        self.pointer = pointer
        self.lib = lib
    }

    /// Prefill one UTF-8 text chunk into the session's KV cache.
    public func prefill(_ text: String) throws {
        let data = try InputData(text: text, lib: lib)
        defer { withExtendedLifetime(data) {} }
        // One handle per call: the count is the number of input items, not
        // the byte length of the text.
        var inputs: [UnsafeMutableRawPointer?] = [data.pointer]
        let status = inputs.withUnsafeMutableBufferPointer { buffer in
            lib.sessionRunPrefill(pointer, buffer.baseAddress, 1)
        }
        try Engine.check(status, lib, "litert_lm_session_run_prefill")
    }

    /// A copy of this session's KV cache, for clone-and-score flows.
    public func clone() throws -> Session {
        let session = try Engine.makeHandle(lib, "litert_lm_session_clone") { lib.sessionClone(pointer, $0) }
        return Session(pointer: session, lib: lib)
    }

    /// A candidate's position identifies an action. Never compact a partial
    /// response, which could associate a later score with a different action.
    static func checkedScores(
        expected: Int, count: UInt, read: (UInt) throws -> Float?
    ) throws -> [Double] {
        guard expected > 0, count == UInt(expected) else {
            throw InvalidScores.cardinality(expected: expected, received: count)
        }
        return try (0..<count).map { index in
            guard let score = try read(index), score.isFinite else {
                throw InvalidScores.missingOrNonFinite(index: index)
            }
            return Double(score)
        }
    }

    /// Return exactly one finite log-likelihood per target in input order.
    public func score(targets: [String]) throws -> [Double] {
        guard !targets.isEmpty else { throw SkyfallError("scoring requires at least one target") }
        let (packed, offsets) = packCStrings(targets)
        var output: UnsafeMutableRawPointer?
        let status = packed.withUnsafeBufferPointer { rawBuffer in
            withUnsafeTemporaryAllocation(
                of: UnsafePointer<CChar>?.self, capacity: offsets.count
            ) { pointerBuffer in
                if let base = rawBuffer.baseAddress {
                    for (index, offset) in offsets.enumerated() {
                        pointerBuffer.initializeElement(at: index, to: base.advanced(by: offset))
                    }
                }
                return lib.sessionRunTextScoring(
                    pointer, UnsafePointer(pointerBuffer.baseAddress), pointerBuffer.count, false, &output
                )
            }
        }
        guard status == STATUS_OK else {
            throw ScoringRequestError(description: litertStatusMessage(
                lib, funcName: "litert_lm_session_run_text_scoring", status: status
            ))
        }
        guard let responses = output else { throw InvalidScores.missingResponse }
        defer { _ = lib.responsesDelete(responses) }
        var count: UInt = 0
        try Engine.check(
            lib.responsesGetNumCandidates(responses, &count), lib, "litert_lm_responses_get_num_candidates"
        )
        return try Session.checkedScores(expected: targets.count, count: count) { index in
            var hasScore = false
            try Engine.check(
                lib.responsesHasScoreAt(responses, index, &hasScore), lib, "litert_lm_responses_has_score_at"
            )
            guard hasScore else { return nil }
            var score = Float.nan
            try Engine.check(
                lib.responsesGetScoreAt(responses, index, &score), lib, "litert_lm_responses_get_score_at"
            )
            return score
        }
    }

    /// Deletes the underlying session exactly once, whether called from
    /// deinit or from the inference thread's teardown.
    public func delete() {
        deleted.withLock { wasDeleted in
            guard !wasDeleted else { return }
            wasDeleted = true
            _ = lib.sessionDelete(pointer)
        }
    }

    deinit { delete() }
}

// ---------------------------------------------------------------------------
// Conversation
// ---------------------------------------------------------------------------

/// A conversation: multi-turn message exchange over the engine.
public final class Conversation {
    let pointer: UnsafeMutableRawPointer
    private let lib: LitertLib
    /// Boxed [`StreamContext`]s handed to the library as stream callbacks'
    /// user data. The library may invoke a chunk callback after the send call
    /// has returned (chunks arrive on its execution thread), so the boxes
    /// live until the conversation is dropped.
    private var contexts: [Unmanaged<StreamContext>] = []
    /// The channel of the in-flight send, so a drop mid-stream unblocks `recv`.
    private var activeChannel: StreamChannel?

    init(pointer: UnsafeMutableRawPointer, lib: LitertLib) {
        self.pointer = pointer
        self.lib = lib
    }

    /// Send one serialized message and hand over each streamed chunk text as
    /// it arrives, on the calling thread, until the final chunk (or a chunk
    /// error).
    public func sendStream(
        message: String, context: String, maxOutputTokens: Int32?,
        onChunk: (String) -> Void
    ) throws {
        let optional = try Engine.makeHandle(lib, "litert_lm_conversation_optional_args_create") {
            lib.conversationOptionalArgsCreate($0)
        }
        defer { _ = lib.conversationOptionalArgsDelete(optional) }
        if let maxOutputTokens {
            try Engine.check(
                lib.conversationOptionalArgsSetMaxOutputTokens(optional, maxOutputTokens), lib,
                "litert_lm_conversation_optional_args_set_max_output_tokens"
            )
        }

        let channel = StreamChannel()
        activeChannel = channel
        defer { activeChannel = nil }
        let ctx = StreamContext(lib: lib, channel: channel)
        let box = Unmanaged.passRetained(ctx)
        contexts.append(box)

        let status = message.withCString { message in
            context.withCString { context -> LitertStatus in
                lib.conversationSendMessageStream(
                    pointer,
                    message,
                    context,
                    optional,
                    { userData, chunk -> Void in
                        guard let userData else { return }
                        let ctx = Unmanaged<StreamContext>.fromOpaque(userData).takeUnretainedValue()
                        ctx.onChunk(chunk)
                    },
                    box.toOpaque()
                )
            }
        }
        try Engine.check(status, lib, "litert_lm_conversation_send_message_stream")

        try channel.recv(onChunk)
    }

    deinit {
        _ = lib.conversationDelete(pointer)
        activeChannel?.senderDied()
        for box in contexts { box.release() }
    }
}

// ---------------------------------------------------------------------------
// Stream collection
// ---------------------------------------------------------------------------

/// What the stream callback needs: the collector channel plus the symbol
/// table. `lib` stays valid for the whole blocking send call.
final class StreamContext {
    fileprivate let lib: LitertLib
    fileprivate let channel: StreamChannel

    init(lib: LitertLib, channel: StreamChannel) {
        self.lib = lib
        self.channel = channel
    }

    fileprivate func onChunk(_ chunk: UnsafeMutableRawPointer?) {
        guard let chunk else { return }
        var errorPointer: UnsafePointer<CChar>?
        if lib.streamChunkGetError(chunk, &errorPointer) == STATUS_OK, let errorPointer {
            var code: Int32 = 0
            _ = lib.streamChunkGetStatusCode(chunk, &code)
            channel.push(.error(code, String(cString: errorPointer)))
            return
        }
        var textPointer: UnsafePointer<CChar>?
        _ = lib.streamChunkGetText(chunk, &textPointer)
        var isFinal: Bool = false
        _ = lib.streamChunkIsFinal(chunk, &isFinal)
        let text = textPointer.map { String(cString: $0) }
        channel.push(.text(text, isFinal))
    }
}

enum StreamEvent {
    case text(String?, Bool)
    case error(Int32, String)
}

/// Lock + condition-protected event queue. `recv` passes chunks on until a
/// final chunk or a chunk error arrives; the sender dies with the last conversation.
final class StreamChannel: @unchecked Sendable {
    private var condition = NSCondition()
    private var events: [StreamEvent] = []
    private var died = false

    fileprivate func push(_ event: StreamEvent) {
        condition.lock()
        events.append(event)
        condition.broadcast()
        condition.unlock()
    }

    fileprivate func senderDied() {
        condition.lock()
        died = true
        condition.broadcast()
        condition.unlock()
    }

    func recv(_ onChunk: (String) -> Void) throws {
        condition.lock()
        while true {
            while !events.isEmpty {
                let event = events.removeFirst()
                switch event {
                case .error(let code, let message):
                    condition.unlock()
                    throw SkyfallError("stream chunk error (status \(code)): \(message)")
                case .text(let text, let isFinal):
                    // Never under the lock: the library's thread pushes the
                    // next chunk while this one is shown.
                    condition.unlock()
                    if let text { onChunk(text) }
                    if isFinal { return }
                    condition.lock()
                }
            }
            if died {
                condition.unlock()
                throw SkyfallError("the stream ended without a final chunk")
            }
            condition.wait()
        }
    }
}