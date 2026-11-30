import CoreGraphics
import Foundation

/// Decoded RGBA makeup texture in canonical-UV space (v = 0 is the TOP row —
/// image convention; see tool/makeupgen.py). Bytes are STRAIGHT (un-premultiplied)
/// RGBA, row-major, so texel math matches Android's Bitmap decode exactly.
/// MIRROR of Android `MakeupTexture`.
final class MakeupTexture {
  let rgba: [UInt8]
  let width: Int
  let height: Int

  init?(cgImage: CGImage) {
    let w = cgImage.width
    let h = cgImage.height
    guard w > 0, h > 0 else { return nil }
    var buf = [UInt8](repeating: 0, count: w * h * 4)
    let ok = buf.withUnsafeMutableBytes { raw -> Bool in
      guard let ctx = CGContext(
        data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8,
        bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
      // Bitmap-context memory row 0 is the TOP row of the drawn image → matches
      // the v=0-top texture convention with no flip.
      ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
      return true
    }
    guard ok else { return nil }
    // Un-premultiply so texel RGB is straight alpha (== Android). a==0 stays 0.
    var i = 0
    while i < buf.count {
      let a = Int(buf[i + 3])
      if a > 0 && a < 255 {
        buf[i] = UInt8(min(255, (Int(buf[i]) * 255 + a / 2) / a))
        buf[i + 1] = UInt8(min(255, (Int(buf[i + 1]) * 255 + a / 2) / a))
        buf[i + 2] = UInt8(min(255, (Int(buf[i + 2]) * 255 + a / 2) / a))
      }
      i += 4
    }
    self.rgba = buf
    self.width = w
    self.height = h
  }
}

/// Parsed `assets/makeup/mesh_data.bin` ('UMK1' v1, little-endian; emitted by
/// tool/makeupgen.py `--emit-mesh`): canonical MediaPipe 468-landmark UV table +
/// aperture-free triangle list + per-feature triangle subsets.
///
/// - UVs use v=0-at-TOP (never the OBJ `vt` order — mediapipe#4910 index trap).
/// - The base list already EXCLUDES eye/mouth aperture triangles (structural
///   open-mouth/blink guarantee; the D-phase teeth guard is the pixel backstop).
/// - Subsets hold TRIANGLE indices into the base list. Sidedness caveat
///   (tool/README.md): eyeL/blushL are image-LEFT but browL is image-RIGHT.
///
/// `parse` fails CLOSED (nil) on any structural violation — the caller keeps
/// the legacy procedural renderer. MIRROR Android `MakeupMesh` + the Dart
/// `parseMeshData` parity contract (test/parity/parity_makeup_math.dart).
final class MakeupMesh {
  /// 2·468 canonical UVs, interleaved u0,v0,u1,v1,…
  let uv: [Float]
  /// 3·triCount vertex indices (each < 468; iris 468–477 never appears).
  let tris: [UInt16]
  private let features: [[UInt16]?]

  var triCount: Int { tris.count / 3 }

  /// Triangle-index subset for `featureId`, or nil when absent.
  func feature(_ featureId: Int) -> [UInt16]? {
    (0..<Self.featureCount).contains(featureId) ? features[featureId] : nil
  }

  static let landmarks = 468

  // Feature ids — MIRROR tool/makeupgen.py + the Dart parity constants.
  static let featureLips = 0
  static let featureEyeL = 1
  static let featureEyeR = 2
  static let featureBlushL = 3
  static let featureBlushR = 4
  static let featureBrowL = 5
  static let featureBrowR = 6
  // Round 2: authored face-sculpt layers (single subset each, both sides).
  static let featureContour = 7
  static let featureHighlight = 8
  static let featureCount = 9

  private init(uv: [Float], tris: [UInt16], features: [[UInt16]?]) {
    self.uv = uv
    self.tris = tris
    self.features = features
  }

  static func parse(_ data: Data) -> MakeupMesh? {
    let b = [UInt8](data)
    var o = 0
    func rd16() -> Int? {
      guard o + 2 <= b.count else { return nil }
      let v = Int(b[o]) | (Int(b[o + 1]) << 8)
      o += 2
      return v
    }
    func rdF32() -> Float? {
      guard o + 4 <= b.count else { return nil }
      let bits = UInt32(b[o]) | (UInt32(b[o + 1]) << 8) | (UInt32(b[o + 2]) << 16) | (UInt32(b[o + 3]) << 24)
      o += 4
      return Float(bitPattern: bits)
    }
    guard b.count >= 8, b[0] == 0x55, b[1] == 0x4D, b[2] == 0x4B, b[3] == 0x31 else { return nil } // 'UMK1'
    o = 4
    guard let version = rd16(), version == 1,
          let lm = rd16(), lm == landmarks else { return nil }
    var uv = [Float](repeating: 0, count: 2 * lm)
    for i in 0..<(2 * lm) {
      guard let f = rdF32(), f >= 0, f <= 1 else { return nil } // NaN fails both
      uv[i] = f
    }
    guard let triCount = rd16() else { return nil }
    var tris = [UInt16](repeating: 0, count: 3 * triCount)
    for i in 0..<(3 * triCount) {
      guard let v = rd16(), v < lm else { return nil }
      tris[i] = UInt16(v)
    }
    guard o < b.count else { return nil }
    let featureCount = Int(b[o])
    o += 1
    var features = [[UInt16]?](repeating: nil, count: Self.featureCount)
    for _ in 0..<featureCount {
      guard o < b.count else { return nil }
      let id = Int(b[o])
      o += 1
      guard let n = rd16() else { return nil }
      var arr = [UInt16](repeating: 0, count: n)
      for i in 0..<n {
        guard let t = rd16(), t < triCount else { return nil }
        arr[i] = UInt16(t)
      }
      if id < Self.featureCount { features[id] = arr }
    }
    return MakeupMesh(uv: uv, tris: tris, features: features)
  }
}
