import CoreGraphics
import CryptoKit
import Foundation
import Testing
@testable import SkyfallCore

@Suite struct OCRFrameTests {
    private let area = CGRect(x: 0.1, y: 0, width: 0.5, height: 1)

    private func key(live: Bool = true) -> VisionCache.Key {
        let display = DisplayGeometry(id: 1, x: 0, y: 0, width: 800, height: 600, captureIndex: 1)
        let window = VisionCache.Window(
            pid: 123, id: 45, frame: CGRect(x: 80, y: 0, width: 400, height: 600),
            display: display, pixelWidth: 1600, pixelHeight: 1200
        )
        return VisionCache.Key(
            image: SHA256.hash(data: Data([1])), task: SHA256.hash(data: Data([2])),
            target: "fonts", threshold: 0.9, window: live ? window : nil, generation: 1
        )
    }

    private func crop(
        green: UInt8 = 0, width: Int = 2, alpha: CGImageAlphaInfo = .premultipliedLast,
        colorSpace: CFString = CGColorSpace.sRGB
    ) throws -> CGImage {
        let bytes = Data([255, green, 0, 255, 255, 0, 0, 255])
        let provider = try #require(CGDataProvider(data: bytes as CFData))
        let space = try #require(CGColorSpace(name: colorSpace))
        return try #require(CGImage(
            width: width, height: 2 / width, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: space, bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue), provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
    }

    @Test("Only the same live OCR pixels at the same location can reuse a point")
    func identity() throws {
        let jpeg = key()
        let image = try crop()
        let original = try #require(jpeg.withOCRFrame(image, in: area))
        let repeated = try crop()
        let changed = try crop(green: 1)
        #expect(jpeg.withOCRFrame(repeated, in: area) == original)
        #expect(jpeg.withOCRFrame(changed, in: area) != original)
        #expect(jpeg.withOCRFrame(image, in: area.offsetBy(dx: 0.1, dy: 0)) != original)
        #expect(jpeg != original)
        #expect(key(live: false).withOCRFrame(image, in: area) == nil)
        #expect(jpeg.withOCRFrame(image, in: .zero) == nil)
    }

    @Test("Repeat crops skip OCR, changed crops and timeouts require a fresh read")
    func reuse() throws {
        let jpeg = key()
        let window = try #require(jpeg.window)
        let cache = VisionCache()
        let model = ImageModel()
        model.visionCacheGeneration = jpeg.generation
        let source = VisionSource(
            path: URL(fileURLWithPath: "/screen.jpg"), display: (800, 600), origin: (0, 0),
            captureDir: nil, screen: window.display, window: window
        )
        let args = ActArgs(
            task: "Click Fonts", treeFile: nil, image: nil, threshold: jpeg.threshold, noVision: false,
            shortlist: nil, model: URL(fileURLWithPath: "/model"), litertLib: nil, dispatchDir: nil, visionCache: cache
        )
        var reads = 0
        var timings = Timings()
        func lookup(_ green: UInt8, x: Double?) throws -> GroundPoint? {
            let image = try crop(green: green)
            return try writtenTarget(
                "fonts", source: source, timings: &timings, model: model, args: args, key: jpeg,
                readText: { _ in [ScreenLine(text: "Fonts", frame: CGRect(x: 0.4, y: 0.1, width: 0.1, height: 0.1))] },
                captureText: { _, area in
                    ScreenTextFrame(image: image, area: area) {
                        reads += 1
                        guard let x else { return nil }
                        return [ScreenLine(text: "Fonts", frame: CGRect(x: x, y: 0.1, width: 0.1, height: 0.1))]
                    }
                }, onVerificationFailure: { Issue.record("unexpected verification failure") }
            )
        }
        #expect(try lookup(0, x: 0.1)?.x == 150)
        #expect(try lookup(0, x: 0.1)?.x == 150)
        #expect(reads == 1)
        #expect(cache.ground(jpeg, model: model) == nil)
        #expect(try lookup(1, x: nil)?.x == 450)
        #expect(try lookup(1, x: 0.2)?.x == 250)
        #expect(reads == 3)
    }

    @Test("Identical bytes with different geometry, pixel layout or color space invalidate OCR")
    func format() throws {
        let jpeg = key()
        let image = try crop()
        let original = try #require(jpeg.withOCRFrame(image, in: area))
        let variants = try [crop(width: 1), crop(alpha: .premultipliedFirst), crop(colorSpace: CGColorSpace.displayP3)]
        for variant in variants {
            #expect(jpeg.withOCRFrame(variant, in: area) != original)
        }
    }
}
