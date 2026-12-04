import CoreVideo
import QuartzCore
import UIKit

/// What the viewers see while the license is not valid, written into every processed frame.
/// MIRROR of Android `Watermark.kt`:
///  1. A news-style amber banner at 20% of the picture height. The banner stands still; a warning icon and the
///     message run through it from right to left, endlessly.
///  2. The word INCODESBEAUTY (white, no background, the size the old tiled watermark had) at 65%, running from
///     left to right, endlessly.
///
/// Each part is a small image built once per frame size and cached; a scrolling one is drawn two or three times
/// side by side at a moving offset, so the loop has no seam and no per-frame text layout. Drawing is done in the
/// picture the VIEWER sees: the frame's rotation is undone first, and while `mirrored` is set (front camera) the
/// picture is flipped, because apps show the selfie camera mirrored (host preview and viewers), so everything
/// reads normally and moves in the right direction on screen.
final class IncodesWatermark {
  private static let text = "Your Live Filter License Is Not Activated \u{2013} Contact +91 9909515320 to Get Started!"
  private static let brand = "INCODESBEAUTY"

  /// Where each part starts (share of the display height), the banner height (share of the shorter display side)
  /// and the scroll speed (display widths per second). Same numbers as Android.
  private static let bannerTopShare: CGFloat = 0.20
  private static let brandTopShare: CGFloat = 0.65
  private static let bannerHeightShare: CGFloat = 0.075
  private static let speed: Double = 0.2

  /// True while the front camera is open (set from Dart; the camera starts on the front one).
  /// Written on the main thread, read once per frame on the processing thread.
  static var mirrored = true

  private struct Layers {
    let key: String
    let bannerBackground: UIImage
    let bannerMessage: UIImage
    let brand: UIImage
    let bannerTop: CGFloat
    let brandTop: CGFloat
  }

  private var cached: Layers?

  /// Draws into a 32BGRA pixel buffer in place. Call only from the frame processing thread.
  func draw(into buffer: CVPixelBuffer, rotation: Int) {
    let w = CVPixelBufferGetWidth(buffer)
    let h = CVPixelBufferGetHeight(buffer)
    let rot = ((rotation % 360) + 360) % 360
    let sideways = rot == 90 || rot == 270
    let upW = CGFloat(sideways ? h : w)
    let upH = CGFloat(sideways ? w : h)
    let layers = layersFor(upW: upW, upH: upH)

    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let base = CVPixelBufferGetBaseAddress(buffer),
          let space = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: base, width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: space,
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
    else { return }

    // Top-left origin, y down (what UIKit drawing expects).
    context.translateBy(x: 0, y: CGFloat(h))
    context.scaleBy(x: 1, y: -1)
    UIGraphicsPushContext(context)
    defer { UIGraphicsPopContext() }

    // Origin in the middle of the viewer's picture: undo the rotation WebRTC will apply (clockwise), then flip
    // for the front camera (in viewer space, so after the rotation).
    context.translateBy(x: CGFloat(w) / 2, y: CGFloat(h) / 2)
    context.rotate(by: -CGFloat(rot) * .pi / 180)
    if Self.mirrored { context.scaleBy(x: -1, y: 1) }

    let left = -upW / 2
    let seconds = CACurrentMediaTime()

    // 1. Banner: still background, then the message sliding right to left, clipped to the banner.
    let bannerY = -upH / 2 + layers.bannerTop
    context.saveGState()
    context.clip(to: CGRect(x: left, y: bannerY, width: upW, height: layers.bannerBackground.size.height))
    layers.bannerBackground.draw(at: CGPoint(x: left, y: bannerY))
    scroll(layers.bannerMessage, left: left, y: bannerY, upW: upW, seconds: seconds, rightToLeft: true)
    context.restoreGState()

    // 2. INCODESBEAUTY, left to right, no background.
    scroll(layers.brand, left: left, y: -upH / 2 + layers.brandTop, upW: upW, seconds: seconds, rightToLeft: false)
  }

  /// Draws [image] repeatedly across the picture, shifted by how far it has travelled. Whole pixels, so the
  /// repeats meet exactly. Wall clock, so the speed does not depend on the FPS.
  private func scroll(_ image: UIImage, left: CGFloat, y: CGFloat, upW: CGFloat, seconds: Double, rightToLeft: Bool) {
    let width = Int(image.size.width)
    let shift = Int(seconds * Double(upW) * Self.speed) % width
    var x = left + CGFloat(rightToLeft ? -shift : shift - width)
    while x < left + upW {
      image.draw(at: CGPoint(x: x, y: y))
      x += CGFloat(width)
    }
  }

  // ---------------------------------------------------------------- building the images

  private func layersFor(upW: CGFloat, upH: CGFloat) -> Layers {
    let key = "\(Int(upW))x\(Int(upH))"
    if let cached, cached.key == key { return cached }

    let bannerH = max((min(upW, upH) * Self.bannerHeightShare).rounded(.down), 24)
    let bannerTop = min(upH * Self.bannerTopShare, upH - bannerH).rounded(.down)
    let brandSize = max(min(upW, upH) * 0.06, 14)
    let brandH = (brandSize * 1.7).rounded(.down)
    let brandTop = min(upH * Self.brandTopShare, upH - brandH).rounded(.down)

    let built = Layers(
      key: key,
      bannerBackground: Self.bannerBackground(width: upW, height: bannerH),
      bannerMessage: Self.bannerMessage(height: bannerH),
      brand: Self.brandImage(size: brandSize, height: brandH),
      bannerTop: bannerTop,
      brandTop: brandTop)
    cached = built
    return built
  }

  private static func render(width: CGFloat, height: CGFloat, _ draw: (CGContext) -> Void) -> UIImage {
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    format.opaque = false
    return UIGraphicsImageRenderer(size: CGSize(width: width, height: height), format: format).image { draw($0.cgContext) }
  }

  /// Amber gradient with two slanted light stripes near each end, like a TV breaking-news bar.
  private static func bannerBackground(width w: CGFloat, height h: CGFloat) -> UIImage {
    render(width: w, height: h) { context in
      let colors = [
        UIColor(red: 1.0, green: 0.725, blue: 0.18, alpha: 1).cgColor,
        UIColor(red: 0.94, green: 0.55, blue: 0.055, alpha: 1).cgColor,
        UIColor(red: 0.79, green: 0.41, blue: 0.024, alpha: 1).cgColor,
      ] as CFArray
      if let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0, 0.55, 1]) {
        context.drawLinearGradient(gradient, start: .zero, end: CGPoint(x: 0, y: h), options: [])
      }

      context.setFillColor(UIColor.white.withAlphaComponent(0.33).cgColor)
      let lean = h * 0.7 // how far the stripes slant to the right over the band's height
      func stripe(at x: CGFloat, width: CGFloat) {
        context.beginPath()
        context.move(to: CGPoint(x: x + lean, y: 0))
        context.addLine(to: CGPoint(x: x + lean + width, y: 0))
        context.addLine(to: CGPoint(x: x + width, y: h))
        context.addLine(to: CGPoint(x: x, y: h))
        context.closePath()
        context.fillPath()
      }
      let wide = h * 0.55
      let thin = h * 0.18
      let gap = h * 0.28
      stripe(at: w * 0.035, width: wide)
      stripe(at: w * 0.035 + wide + gap, width: thin)
      stripe(at: w * 0.945, width: wide)
      stripe(at: w * 0.945 + wide + gap, width: thin)

      // A thin light line on the top edge and a dark one at the bottom give the bar some depth.
      context.setFillColor(UIColor.white.withAlphaComponent(0.4).cgColor)
      context.fill(CGRect(x: 0, y: 0, width: w, height: 1))
      context.setFillColor(UIColor.black.withAlphaComponent(0.33).cgColor)
      context.fill(CGRect(x: 0, y: h - 1, width: w, height: 1))
    }
  }

  /// Warning icon + the message + a gap, repeated while it scrolls right to left over the banner.
  private static func bannerMessage(height h: CGFloat) -> UIImage {
    let size = h * 0.5
    let shadow = NSShadow()
    shadow.shadowColor = UIColor.black.withAlphaComponent(0.67)
    shadow.shadowBlurRadius = size * 0.12
    shadow.shadowOffset = CGSize(width: 0, height: size * 0.07)
    let attributes: [NSAttributedString.Key: Any] = [
      .font: UIFont.boldSystemFont(ofSize: size), .foregroundColor: UIColor.white, .shadow: shadow,
    ]
    let message = text as NSString
    let textSize = message.size(withAttributes: attributes)
    let iconH = h * 0.7
    let iconW = iconH * 1.1
    let textX = size * 1.5 + iconW + size * 0.7
    let width = (textX + textSize.width + size * 5).rounded(.up) // gap before the icon comes round again
    return render(width: width, height: h) { context in
      Self.drawWarningIcon(context, x: size * 1.5, y: (h - iconH) / 2, width: iconW, height: iconH)
      message.draw(at: CGPoint(x: textX, y: (h - textSize.height) / 2), withAttributes: attributes)
    }
  }

  /// Yellow rounded warning triangle with a dark exclamation mark.
  private static func drawWarningIcon(_ context: CGContext, x: CGFloat, y: CGFloat, width w: CGFloat, height h: CGFloat) {
    let outline = h * 0.09
    context.beginPath()
    context.move(to: CGPoint(x: x + w / 2, y: y + outline))
    context.addLine(to: CGPoint(x: x + w - outline, y: y + h - outline))
    context.addLine(to: CGPoint(x: x + outline, y: y + h - outline))
    context.closePath()
    context.setLineJoin(.round)
    context.setLineWidth(outline * 2)
    context.setFillColor(UIColor(red: 1.0, green: 0.776, blue: 0.169, alpha: 1).cgColor)
    context.setStrokeColor(UIColor(red: 1.0, green: 0.776, blue: 0.169, alpha: 1).cgColor)
    context.drawPath(using: .fillStroke)

    context.setFillColor(UIColor(red: 0.231, green: 0.165, blue: 0.063, alpha: 1).cgColor)
    let cx = x + w / 2
    let bar = CGRect(x: cx - h * 0.06, y: y + h * 0.34, width: h * 0.12, height: h * 0.32)
    context.addPath(UIBezierPath(roundedRect: bar, cornerRadius: h * 0.05).cgPath)
    context.fillPath()
    context.fillEllipse(in: CGRect(x: cx - h * 0.07, y: y + h * 0.79 - h * 0.07, width: h * 0.14, height: h * 0.14))
  }

  /// INCODESBEAUTY as the old tiled watermark drew it: white, a little see-through, soft dark outline.
  private static func brandImage(size: CGFloat, height h: CGFloat) -> UIImage {
    let font = UIFont.boldSystemFont(ofSize: size)
    // A positive strokeWidth draws the outline only; the fill is drawn on top of it.
    let outline: [NSAttributedString.Key: Any] = [
      .font: font, .strokeColor: UIColor.black.withAlphaComponent(0.35), .strokeWidth: 14,
    ]
    let fill: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: UIColor.white.withAlphaComponent(0.47)]
    let word = brand as NSString
    let wordSize = word.size(withAttributes: fill)
    let width = (wordSize.width * 1.6 + size).rounded(.up) // same spacing the tiled watermark had
    return render(width: width, height: h) { _ in
      let point = CGPoint(x: size * 0.5, y: (h - wordSize.height) / 2)
      word.draw(at: point, withAttributes: outline)
      word.draw(at: point, withAttributes: fill)
    }
  }
}
