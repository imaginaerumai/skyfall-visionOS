import CoreGraphics
import CryptoKit
import Foundation

/// One point and one answer. A model reload invalidates both, even if the
/// model file has the same path. Never keep a retired engine alive for a hit.
public final class VisionCache: @unchecked Sendable {
    struct Window: Equatable, Sendable {
        var pid: pid_t
        var id: CGWindowID
        var frame: CGRect
        var display: DisplayGeometry
        var pixelWidth: Int
        var pixelHeight: Int

        /// The front app can stay the same while its window changes.
        func isCurrent(_ readWindow: () -> Window?) -> Bool {
            readWindow() == self
        }
    }

    struct Key: Equatable {
        let image: SHA256.Digest
        let task: SHA256.Digest
        let target: String
        let threshold: Double
        let window: Window?
        let generation: UInt64
        var ocrFrame: OCRFrame?

        /// Live OCR reads a second, higher-resolution capture. Two identical
        /// display JPEGs can hide a change to the text in that capture.
        func withOCRFrame(_ image: CGImage, in area: CGRect) -> Key? {
            guard window != nil, !area.isEmpty, image.decode == nil,
                let space = image.colorSpace, let pixels = image.dataProvider?.data,
                CFDataGetLength(pixels) > 0
            else { return nil }
            var key = self
            key.ocrFrame = OCRFrame(
                area: area, width: image.width, height: image.height, bytesPerRow: image.bytesPerRow,
                bitsPerPixel: image.bitsPerPixel, bitsPerComponent: image.bitsPerComponent,
                bitmapInfo: image.bitmapInfo, colorSpace: space, intent: image.renderingIntent,
                interpolate: image.shouldInterpolate, pixels: SHA256.hash(data: pixels as Data)
            )
            return key
        }
    }

    struct OCRFrame: Equatable {
        let area: CGRect
        let width: Int
        let height: Int
        let bytesPerRow: Int
        let bitsPerPixel: Int
        let bitsPerComponent: Int
        let bitmapInfo: CGBitmapInfo
        let colorSpace: CGColorSpace
        let intent: CGColorRenderingIntent
        let interpolate: Bool
        let pixels: SHA256.Digest
    }

    private struct Entry<Value> {
        weak var model: (any Model)?
        let key: Key
        let value: Value

        func matching(_ key: Key?, model: any Model) -> Value? {
            self.model === model && self.key == key ? value : nil
        }
    }

    private let lock = NSLock()
    private var point: Entry<GroundPoint>?
    private var reply: Entry<AnswerResult>?

    public init() {}

    /// A live image needs stable window and display metadata. A supplied
    /// image has its own pixel coordinates, independent of the desktop.
    func key(for source: VisionSource, args: ActArgs, target: String, model: any Model) throws -> Key? {
        guard source.screen == nil || source.window != nil else { return nil }
        return Key(
            image: SHA256.hash(data: try Data(contentsOf: source.path)),
            task: SHA256.hash(data: Data(args.task.utf8)), target: target, threshold: args.threshold,
            window: source.window, generation: model.visionCacheGeneration
        )
    }

    func ground(_ key: Key?, model: any Model) -> GroundPoint? {
        lock.withLock { point?.matching(key, model: model) }
    }

    func storeGround(_ key: Key?, _ value: GroundPoint, model: any Model) {
        guard let key else { return }
        lock.withLock { point = Entry(model: model, key: key, value: value) }
    }

    func answer(_ key: Key?, model: any Model) -> AnswerResult? {
        lock.withLock { reply?.matching(key, model: model) }
    }

    func storeAnswer(_ key: Key?, _ value: AnswerResult, model: any Model) {
        guard let key else { return }
        lock.withLock { reply = Entry(model: model, key: key, value: value) }
    }
}
