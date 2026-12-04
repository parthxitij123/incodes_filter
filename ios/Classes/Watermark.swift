import CoreVideo
import UIKit

/// The "INCODESBEAUTY" watermark drawn on every processed frame while the license is not valid.
/// MIRROR of Android `Watermark.kt`: tiled, tilted white text with a dark outline, built once per
/// (frame size, rotation, mirroring) so that it reads upright after WebRTC applies the frame rotation. While
/// `mirrored` is set (front camera) the text is flipped first: apps show the selfie camera mirrored, on the host
/// preview and on the viewers, and that flip turns it back.
final class IncodesWatermark {
  private static let text = "INCODESBEAUTY"

  /// True while the front camera is open (set from Dart; the camera starts on the front one).
  /// Written on the main thread, read once per frame on the processing thread.
  static var mirrored = true

  private var cached: CGImage?
  private var cachedKey = ""

  /// Draws into a 32BGRA pixel buffer in place. Call only from the frame processing thread.
  func draw(into buffer: CVPixelBuffer, rotation: Int) {
    let w = CVPixelBufferGetWidth(buffer)
    let h = CVPixelBufferGetHeight(buffer)
    guard let image = pattern(width: w, height: h, rotation: ((rotation % 360) + 360) % 360) else { return }

    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let base = CVPixelBufferGetBaseAddress(buffer),
          let space = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: base, width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: space,
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
    else { return }
    context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
  }

  private func pattern(width w: Int, height h: Int, rotation: Int) -> CGImage? {
    let flip = Self.mirrored
    let key = "\(w)x\(h)@\(rotation)\(flip ? "m" : "")"
    if key == cachedKey, let cached { return cached }

    let sideways = rotation == 90 || rotation == 270
    let uw = CGFloat(sideways ? h : w)
    let uh = CGFloat(sideways ? w : h)
    let size = max(min(uw, uh) * 0.06, 14)

    let font = UIFont.boldSystemFont(ofSize: size)
    // A positive strokeWidth draws the outline only; the fill is drawn on top of it.
    let outline: [NSAttributedString.Key: Any] = [
      .font: font, .strokeColor: UIColor.black.withAlphaComponent(0.35), .strokeWidth: 14,
    ]
    let fill: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: UIColor.white.withAlphaComponent(0.47)]
    let textWidth = (Self.text as NSString).size(withAttributes: fill).width
    let stepX = textWidth * 1.6
    let stepY = size * 4.5
    let diagonal = (uw * uw + uh * uh).squareRoot()

    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    format.opaque = false
    let image = UIGraphicsImageRenderer(size: CGSize(width: w, height: h), format: format).image { renderer in
      let context = renderer.cgContext
      context.translateBy(x: CGFloat(w) / 2, y: CGFloat(h) / 2)
      // Undo the rotation WebRTC will apply (clockwise), then tilt the text.
      context.rotate(by: -CGFloat(rotation) * .pi / 180)
      if flip { context.scaleBy(x: -1, y: 1) } // in viewer space, so before the rotation
      context.rotate(by: -28 * .pi / 180)
      var row = 0
      var y = -diagonal / 2
      while y < diagonal / 2 {
        var x = -diagonal / 2 - (row % 2 == 0 ? 0 : stepX / 2)
        while x < diagonal / 2 {
          let point = CGPoint(x: x, y: y)
          (Self.text as NSString).draw(at: point, withAttributes: outline)
          (Self.text as NSString).draw(at: point, withAttributes: fill)
          x += stepX
        }
        y += stepY
        row += 1
      }
    }.cgImage

    cached = image
    cachedKey = key
    return image
  }
}
