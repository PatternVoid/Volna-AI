// macOS build tool. Usage: xcrun --sdk macosx swift ios/icon.swift <app-dir>
import CoreGraphics
import Foundation
import ImageIO

guard CommandLine.arguments.count == 2 else {
    fputs("Usage: swift icon.swift <output-directory>\n", stderr)
    exit(2)
}
let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

let space = CGColorSpace(name: CGColorSpace.sRGB)!
func color(_ rgb: UInt32) -> CGColor {
    let components = [16, 8, 0].map { CGFloat((rgb >> $0) & 255) / 255 }
    return CGColor(colorSpace: space, components: components + [1])!
}

// assets/brand/mark.svg in its original 64-unit coordinate space.
let waves = CGMutablePath()
for y: CGFloat in [28, 39, 50] {
    waves.move(to: CGPoint(x: 8, y: y))
    waves.addCurve(to: CGPoint(x: 32, y: y - 14),
                   control1: CGPoint(x: 19, y: y), control2: CGPoint(x: 20, y: y - 14))
    waves.addCurve(to: CGPoint(x: 56, y: y),
                   control1: CGPoint(x: 44, y: y - 14), control2: CGPoint(x: 45, y: y))
}
let surf = CGGradient(colorsSpace: space,
                      colors: [color(0x80ffdf), color(0x28dfff), color(0x8793ff)] as CFArray,
                      locations: [0, 0.5, 1])!

for scale in [2, 3] {
    let pixels = 60 * scale
    let ctx = CGContext(data: nil, width: pixels, height: pixels, bitsPerComponent: 8,
                        bytesPerRow: 0, space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    // Preserve the insets of assets/brand/icon.svg. iOS supplies its own corner mask.
    let unit = CGFloat(pixels) / 1024
    ctx.translateBy(x: 0, y: CGFloat(pixels))
    ctx.scaleBy(x: unit, y: -unit)
    ctx.setFillColor(color(0x071027))
    ctx.fill(CGRect(x: 0, y: 0, width: 1024, height: 1024))
    ctx.translateBy(x: 64, y: 64)
    ctx.scaleBy(x: 14, y: 14)
    ctx.addPath(waves.copy(strokingWithWidth: 5, lineCap: .round, lineJoin: .round, miterLimit: 10))
    ctx.clip()
    // SVG gradients use the unstroked object bounding box by default.
    let box = waves.boundingBoxOfPath
    ctx.translateBy(x: box.minX, y: box.minY)
    ctx.scaleBy(x: box.width, y: box.height)
    ctx.drawLinearGradient(surf, start: .zero, end: CGPoint(x: 1, y: 0.8),
                           options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    let file = directory.appendingPathComponent("Icon60@\(scale)x.png")
    guard let image = ctx.makeImage(),
          let png = CGImageDestinationCreateWithURL(file as CFURL, "public.png" as CFString, 1, nil)
    else { throw CocoaError(.fileWriteUnknown) }
    CGImageDestinationAddImage(png, image, nil)
    guard CGImageDestinationFinalize(png) else { throw CocoaError(.fileWriteUnknown) }
}
