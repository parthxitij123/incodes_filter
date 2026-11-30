import CoreImage
import CoreGraphics
import CoreVideo
import Foundation
import Metal

/// Face makeup on the GPU — everything that used to be painted per pixel by the CPU in
/// `FaceEffects.draw` (eyeshadow + shimmer, eyeliner, brows, blush, contour, highlight, iris
/// colour, teeth whitening, sclera brightening, under-eye lift), except lipstick (`LipstickGpu`)
/// and the PNG accessories (still Core Graphics).
///
/// WHY. The CPU pass locked the rendered BGRA buffer and ran Swift loops over every painted
/// pixel (plus mesh rasterisation, SDF liner loops, histograms, box blurs), which forces a
/// GPU→CPU sync on every frame and scales with the size of the painted area.
///
/// HOW. Same recipe as the GPU lipstick:
///   1. `MakeupMaskMetal` rasterizes the landmark-driven geometry (textured mesh features,
///      eye / mouth polygons, liner ribbons, skin-sample discs) into five small IOSurface-backed
///      "coverage" masks, sized to the face bbox. Only geometry — no colour maths.
///   2. A handful of `CIAreaAverage` reductions replace the CPU statistics passes (skin luma
///      reference, brow hair-gate percentiles, teeth luma band).
///   3. Two CoreImage colour kernels (`mkA`, `mkB`) apply every effect in the same order and
///      with the same maths as the CPU code (linear-light Multiply / Soft-Light / Screen,
///      W3C "Color" blend for the iris, ...), inside the grade's CoreImage graph.
/// Nothing is read back and no extra render pass is needed.
final class MakeupGpu {

  // MARK: request

  struct Liner {
    var x: [Float], y: [Float], hw: [Float]   // densified centre line + per-sample half width (px)
    var gate: Float                            // open-eye gate x opacity x visibility
  }

  struct Eye {
    var cx: Float, cy: Float, r: Float         // iris centre / radius (px, y-down)
    var irisGate: Float                        // opacity x open x visible (eye colour)
    var scleraAmt: Float                       // amount x open x visible (whites)
    var ring: [Float]                          // eye-opening polygon, interleaved px
  }

  struct Request {
    let snapshot: FaceLandmarks.Snapshot
    let mesh: MakeupMesh?
    let lowFx: Bool
    var frame: Float = 0

    var contourTex: MakeupTexture?
    var contourAmt: Float = 0
    var highlightTex: MakeupTexture?
    var highlightAmt: Float = 0

    var shadowTex: MakeupTexture?
    var shadowOp: Float = 0
    var t1: (Float, Float, Float) = (0, 0, 0)    // sRGB, already graded
    var t2: (Float, Float, Float) = (0, 0, 0)
    var shimmerW: Float = 0
    var yawShift: Float = 0

    var liners: [Liner] = []
    var linerTint: (Float, Float, Float) = (0, 0, 0)

    var browTex: MakeupTexture?
    var browOp: Float = 0
    var browTint: (Float, Float, Float) = (0, 0, 0)

    var blushTex: MakeupTexture?
    var blushOp: Float = 0
    var blushTint: (Float, Float, Float) = (0, 0, 0)

    var eyeColorTint: (Float, Float, Float)?
    var eyes: [Eye] = []
    var eyeSigma: Float = 1.2

    var teethAmt: Float = 0
    var teethRing: [Float] = []

    var underEyeAmt: Float = 0
    var underEyes: [(Float, Float, Float, Float)] = []   // ucx, ucy, rx, ry (y-down px)
    var underEyeCa: Float = 1
    var underEyeSa: Float = 0
  }

  // MARK: kernels

  private var kA: CIColorKernel?
  private var kB: CIColorKernel?
  private var skinStatK: CIColorKernel?
  private var browStatK: CIColorKernel?
  private var teethStatK: CIColorKernel?
  private var compiled = false
  private let warmLock = NSLock()
  private var xy = [Float](repeating: 0, count: 2 * MakeupMesh.landmarks)
  private let zeroStat: CIImage = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 0))
    .cropped(to: CGRect(x: 0, y: 0, width: 1, height: 1)).clampedToExtent()

  private static let skinSample = [50, 280, 101, 330, 205, 425, 36, 266, 4, 195, 5, 1, 197, 151, 9, 8]

  func warm() {
    if compiled { return }
    warmLock.lock(); defer { warmLock.unlock() }
    if compiled { return }
    let h = LutVideoProcessor.ciklHelpers + Self.common
    kA = CIColorKernel(source: h + Self.sourceAll)
    kB = kA
    skinStatK = CIColorKernel(source: h + Self.skinStatSource)
    browStatK = CIColorKernel(source: h + Self.browStatSource)
    teethStatK = CIColorKernel(source: h + Self.teethStatSource)
    if kA == nil || kB == nil || skinStatK == nil || browStatK == nil || teethStatK == nil {
      utdLog("[UtdVideoFx] makeup GPU kernels failed to compile → GPU makeup disabled")
    }
    _ = MakeupMaskMetal.shared
    compiled = true
  }

  var isReady: Bool { warm(); return kA != nil && kB != nil && MakeupMaskMetal.shared != nil }

  // MARK: apply

  func apply(_ img: CIImage, _ r: Request, w: Int, h: Int, frameRect: CGRect) -> CIImage {
    warm()
    guard let kA = kA, let kB = kB, let skinK = skinStatK, let browK = browStatK,
          let teethK = teethStatK, let gpu = MakeupMaskMetal.shared else { return img }
    let snap = r.snapshot
    MeshRaster.project(snap.xy, w, h, into: &xy)

    // ---- face bbox (y-down px) ---------------------------------------------------
    var minX = Float.greatestFiniteMagnitude, minY = Float.greatestFiniteMagnitude
    var maxX = -Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
    for i in 0..<MakeupMesh.landmarks {
      let x = xy[2 * i], y = xy[2 * i + 1]
      if x < minX { minX = x }; if x > maxX { maxX = x }
      if y < minY { minY = y }; if y > maxY { maxY = y }
    }
    let faceW = hypot((snap.xy[2 * 454] - snap.xy[2 * 234]) * Float(w),
                      (snap.xy[2 * 454 + 1] - snap.xy[2 * 234 + 1]) * Float(h))
    if faceW < 8 || !(maxX > minX) || !(maxY > minY) { return img }
    let pad = 10
    let x0 = max(0, Int(minX.rounded(.down)) - pad), x1 = min(w - 1, Int(maxX.rounded(.up)) + pad)
    let y0 = max(0, Int(minY.rounded(.down)) - pad), y1 = min(h - 1, Int(maxY.rounded(.up)) + pad)
    if x0 >= x1 || y0 >= y1 { return img }
    let bw = x1 - x0 + 1, bh = y1 - y0 + 1
    if bw < 16 || bh < 16 { return img }
    let ciRect = CGRect(x: x0, y: h - y0 - bh, width: bw, height: bh)

    // ---- mask pass (GPU) ------------------------------------------------------------
    var job = MakeupMaskMetal.Job(xy: xy, mesh: r.mesh, x0: x0, y0: y0, bw: bw, bh: bh,
                                  ciMinY: Int(ciRect.minY), lowFx: r.lowFx)
    job.frame = r.frame
    if let mesh = r.mesh {
      if let t = r.shadowTex, r.shadowOp > 0 {
        let eyeL = mesh.feature(MakeupMesh.featureEyeL), eyeR = mesh.feature(MakeupMesh.featureEyeR)
        if eyeL != nil || eyeR != nil {
          job.shadowTex = t
          job.shadowSubsets = [(eyeL ?? [], 0.29 + r.yawShift), (eyeR ?? [], 0.71 + r.yawShift)]
          job.shimmerW = r.shimmerW
        }
      }
      if let t = r.blushTex, r.blushOp > 0 {
        job.blushTex = t
        job.blushSubset = (mesh.feature(MakeupMesh.featureBlushL) ?? []) + (mesh.feature(MakeupMesh.featureBlushR) ?? [])
      }
      if let t = r.contourTex, r.contourAmt > 0, let s = mesh.feature(MakeupMesh.featureContour) {
        job.contourTex = t; job.contourSubset = s
      }
      if let t = r.highlightTex, r.highlightAmt > 0, let s = mesh.feature(MakeupMesh.featureHighlight) {
        job.highlightTex = t; job.highlightSubset = s
      }
      if let t = r.browTex, r.browOp > 0 {
        job.browTex = t
        job.browSubset = (mesh.feature(MakeupMesh.featureBrowL) ?? []) + (mesh.feature(MakeupMesh.featureBrowR) ?? [])
      }
    }
    job.eyeFans = r.eyes.filter { $0.ring.count >= 6 && ($0.irisGate > 0 || $0.scleraAmt > 0) }.map { $0.ring }
    if r.teethAmt > 0 && r.teethRing.count >= 6 { job.teethFan = r.teethRing }
    job.liners = r.liners
    let needSkin = (r.shadowOp > 0 && r.shadowTex != nil) || r.underEyeAmt > 0
    if needSkin {
      var pts = [Float](); pts.reserveCapacity(Self.skinSample.count * 2)
      for id in Self.skinSample { pts.append(xy[2 * id]); pts.append(xy[2 * id + 1]) }
      job.skinDiscs = pts
      job.skinRadius = max(2.0, faceW * 0.012)
    }
    guard let masks = gpu.render(job) else { return img }

    // Eye / mouth polygons are soft-edged by a small blur (replaces the CPU box-blur feather).
    let hasFans = !job.eyeFans.isEmpty || job.teethFan != nil
    let mD: CIImage = hasFans
      ? masks.d.clampedToExtent().applyingGaussianBlur(sigma: Double(max(0.8, r.eyeSigma))).cropped(to: ciRect)
      : masks.d

    // ---- statistics (GPU reductions) -----------------------------------------------------
    var skin = zeroStat
    if needSkin {
      var sx0 = Float.greatestFiniteMagnitude, sy0 = Float.greatestFiniteMagnitude
      var sx1 = -Float.greatestFiniteMagnitude, sy1 = -Float.greatestFiniteMagnitude
      for id in Self.skinSample {
        sx0 = min(sx0, xy[2 * id]); sx1 = max(sx1, xy[2 * id])
        sy0 = min(sy0, xy[2 * id + 1]); sy1 = max(sy1, xy[2 * id + 1])
      }
      let rad = job.skinRadius + 2
      if let rc = Self.ciRect(sx0 - rad, sy0 - rad, sx1 + rad, sy1 + rad, w, h),
         let st = skinK.apply(extent: rc, arguments: [img.cropped(to: rc), masks.e.cropped(to: rc)]),
         let avg = Self.average(st, rc) {
        skin = avg
      }
    }

    var browStL = zeroStat, browStR = zeroStat
    var browTintLuma: Float = 0, browSplit: Float = 0
    var browArea = SIMD2<Float>(0, 0)
    if r.browOp > 0, let mesh = r.mesh, let tex = r.browTex, tex.width > 0,
       let sL = mesh.feature(MakeupMesh.featureBrowL), let sR = mesh.feature(MakeupMesh.featureBrowR) {
      func box(_ s: [UInt16]) -> (Float, Float, Float, Float) {
        var a = Float.greatestFiniteMagnitude, b = Float.greatestFiniteMagnitude
        var c = -Float.greatestFiniteMagnitude, d = -Float.greatestFiniteMagnitude
        for t in s { for k in 0..<3 {
          let i = Int(mesh.tris[3 * Int(t) + k]); let x = xy[2 * i], y = xy[2 * i + 1]
          a = min(a, x); c = max(c, x); b = min(b, y); d = max(d, y)
        } }
        return (a, b, c, d)
      }
      var boxes = [box(sL), box(sR)]
      boxes.sort { $0.0 < $1.0 }   // image-left first
      let rcs = boxes.map { Self.ciRect($0.0 - 2, $0.1 - 2, $0.2 + 2, $0.3 + 2, w, h) }
      if let rcL = rcs[0], let rcR = rcs[1],
         let sl = browK.apply(extent: rcL, arguments: [img.cropped(to: rcL), masks.c.cropped(to: rcL)]),
         let sr = browK.apply(extent: rcR, arguments: [img.cropped(to: rcR), masks.c.cropped(to: rcR)]),
         let al = Self.average(sl, rcL), let ar = Self.average(sr, rcR) {
        browStL = al; browStR = ar
        browSplit = Float((boxes[0].2 + boxes[1].0) * 0.5)
        browArea = SIMD2<Float>(Float(rcL.width * rcL.height), Float(rcR.width * rcR.height))
      }
      browTintLuma = 0.30 * r.browTint.0 + 0.59 * r.browTint.1 + 0.11 * r.browTint.2
    }

    var teethSt = zeroStat
    var teethArea: Float = 0
    if job.teethFan != nil {
      var a = Float.greatestFiniteMagnitude, b = Float.greatestFiniteMagnitude
      var c = -Float.greatestFiniteMagnitude, d = -Float.greatestFiniteMagnitude
      var i = 0
      while i + 1 < r.teethRing.count {
        a = min(a, r.teethRing[i]); c = max(c, r.teethRing[i])
        b = min(b, r.teethRing[i + 1]); d = max(d, r.teethRing[i + 1]); i += 2
      }
      if let rc = Self.ciRect(a - 3, b - 3, c + 3, d + 3, w, h),
         let st = teethK.apply(extent: rc, arguments: [img.cropped(to: rc), mD.cropped(to: rc)]),
         let avg = Self.average(st, rc) {
        teethSt = avg
        teethArea = Float(rc.width * rc.height)
      }
    }

    // ---- ONE kernel for every effect (sculpt, eyeshadow, liner, brows, blush, iris, teeth, sclera,
    // under-eye). Two chained kernels (A then B) made CoreImage smear the area around the face. ----
    var out = img
    let anyA = r.contourAmt > 0 || r.highlightAmt > 0 || r.shadowOp > 0 || !r.liners.isEmpty ||
      r.browOp > 0 || r.blushOp > 0
    let irisOn = r.eyeColorTint != nil && r.eyes.contains { $0.irisGate > 0 }
    let scleraOn = r.eyes.contains { $0.scleraAmt > 0 }
    if anyA || irisOn || scleraOn || r.teethAmt > 0 || r.underEyeAmt > 0 {
      func eyeVec(_ i: Int, iris: Bool) -> CIVector {
        guard i < r.eyes.count else { return CIVector(x: 0, y: 0, z: 1, w: 0) }
        let e = r.eyes[i]
        return CIVector(x: CGFloat(e.cx), y: CGFloat(e.cy), z: CGFloat(e.r),
                        w: CGFloat(iris ? e.irisGate : e.scleraAmt))
      }
      func ueVec(_ i: Int) -> CIVector {
        guard i < r.underEyes.count else { return CIVector(x: 0, y: 0, z: 0, w: 0) }
        let u = r.underEyes[i]
        return CIVector(x: CGFloat(u.0), y: CGFloat(u.1), z: CGFloat(u.2), w: CGFloat(u.3))
      }
      let tint = r.eyeColorTint ?? (0, 0, 0)
      let tc = ((r.t1.0 + r.t2.0) * 0.5, (r.t1.1 + r.t2.1) * 0.5, (r.t1.2 + r.t2.2) * 0.5)
      let args: [Any] = [
        out, masks.a, masks.b, masks.c, masks.e, mD,
        skin, browStL, browStR, teethSt,
        CIVector(x: CGFloat(r.contourAmt), y: CGFloat(r.highlightAmt),
                 z: CGFloat(job.shadowTex != nil ? r.shadowOp : 0), w: CGFloat(r.browOp)),
        Self.lin(CIVector(x: 0.545, y: 0.439, z: 0.376)),
        Self.linV(r.t1), Self.linV(tc), Self.linV(r.t2),
        CIVector(x: CGFloat(Self.luma(r.t1)), y: CGFloat(Self.luma(tc)), z: CGFloat(Self.luma(r.t2))),
        Self.linV(r.linerTint),
        Self.linV(r.browTint),
        CIVector(x: CGFloat(browTintLuma), y: CGFloat(browSplit), z: CGFloat(browArea.x), w: CGFloat(browArea.y)),
        Self.linV(r.blushTint),
        job.blushTex != nil ? r.blushOp : 0,
        Float(h),
        Self.linV(tint), eyeVec(0, iris: true), eyeVec(1, iris: true),
        eyeVec(0, iris: false), eyeVec(1, iris: false),
        CIVector(x: CGFloat(r.teethAmt), y: CGFloat(teethArea), z: 0, w: 0),
        CIVector(x: CGFloat(r.underEyeAmt), y: CGFloat(r.underEyeCa), z: CGFloat(r.underEyeSa), w: 0),
        ueVec(0), ueVec(1),
      ]
      // Full-frame extent on purpose. With a bbox-limited extent + composited(over:), CoreImage rendered the
      // area OUTSIDE the face box as a clamped copy of the box edge (dump: input clean, output smeared).
      // The masks are zero outside the box (transparent when sampled), so every pixel out there passes through.
      if let k = kA.apply(extent: frameRect, arguments: args) { out = k }
    }
    return out.cropped(to: frameRect)
  }

  // MARK: helpers

  /// y-down pixel box → clipped CoreImage (y-up) rect, nil when empty.
  private static func ciRect(_ x0: Float, _ y0: Float, _ x1: Float, _ y1: Float, _ w: Int, _ h: Int) -> CGRect? {
    let ax = max(0, Int(x0.rounded(.down))), bx = min(w, Int(x1.rounded(.up)) + 1)
    let ay = max(0, Int(y0.rounded(.down))), by = min(h, Int(y1.rounded(.up)) + 1)
    if bx - ax < 2 || by - ay < 2 { return nil }
    return CGRect(x: ax, y: h - by, width: bx - ax, height: by - ay)
  }

  private static func average(_ image: CIImage, _ rect: CGRect) -> CIImage? {
    guard let f = CIFilter(name: "CIAreaAverage") else { return nil }
    f.setValue(image, forKey: kCIInputImageKey)
    f.setValue(CIVector(cgRect: rect), forKey: kCIInputExtentKey)
    return f.outputImage?.clampedToExtent()
  }

  private static func s2l(_ v: Float) -> Float {
    let c = min(1, max(0, v))
    return c <= 0.04045 ? c / 12.92 : powf((c + 0.055) / 1.055, 2.4)
  }
  private static func linV(_ c: (Float, Float, Float)) -> CIVector {
    CIVector(x: CGFloat(s2l(c.0)), y: CGFloat(s2l(c.1)), z: CGFloat(s2l(c.2)))
  }
  private static func lin(_ v: CIVector) -> CIVector {
    CIVector(x: CGFloat(s2l(Float(v.x))), y: CGFloat(s2l(Float(v.y))), z: CGFloat(s2l(Float(v.z))))
  }
  private static func luma(_ c: (Float, Float, Float)) -> Float { 0.30 * c.0 + 0.59 * c.1 + 0.11 * c.2 }

  // MARK: kernels (legacy CIKL; inputs are working-LINEAR)

  private static let common = """
  float mkss(float e0, float e1, float x){
    if (e0 == e1) return x < e0 ? 0.0 : 1.0;
    float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }
  float mkLum(vec3 c){ return dot(c, vec3(0.30, 0.59, 0.11)); }
  float mkLum709(vec3 c){ return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
  vec3 mkSoftLight(vec3 base, vec3 pig){
    vec3 a = clamp(base, 0.0, 1.0);
    vec3 b = clamp(pig, 0.0, 1.0);
    vec3 lo = 2.0 * a * b + a * a * (vec3(1.0) - 2.0 * b);
    vec3 hi = sqrt(a) * (2.0 * b - vec3(1.0)) + 2.0 * a * (vec3(1.0) - b);
    return mix(lo, hi, step(vec3(0.5), b));
  }
  // Multiply (wMul=1) <-> Soft-Light (wMul=0) pigment over base at coverage a; linear light.
  vec3 mkTint(vec3 c, vec3 tl, float a, float wMul){
    vec3 target = mix(mkSoftLight(c, tl), c * tl, wMul);
    return c + (target - c) * a;
  }
  """

  private static let skinStatSource = """
  kernel vec4 mkSkinStat(__sample s, __sample m){
    float y = mkLum(lin2srgb(s.rgb));
    return vec4(y * m.g, m.g, 0.0, 1.0);
  }
  """

  private static let browStatSource = """
  kernel vec4 mkBrowStat(__sample s, __sample m){
    float y = mkLum(lin2srgb(s.rgb));
    return vec4(y * m.b, y * y * m.b, m.b, 1.0);
  }
  """

  private static let teethStatSource = """
  kernel vec4 mkTeethStat(__sample s, __sample m){
    vec3 o = lin2srgb(s.rgb);
    float y = mkLum(o);
    float mx = max(o.r, max(o.g, o.b)), mn = min(o.r, min(o.g, o.b));
    float sat = mx > 1e-3 ? (mx - mn) / mx : 0.0;
    float w = (m.g > 0.05 && mkss(0.25, 0.5, y) > 0.0 && (1.0 - mkss(0.35, 0.6, sat)) > 0.0) ? 1.0 : 0.0;
    return vec4(y * w, y * y * w, w, 1.0);
  }
  """

  private static let sourceAll = """
  vec3 mkSetLum(vec3 c, float l){
    float d = l - mkLum709(c);
    c = c + vec3(d);
    float cl = mkLum709(c);
    float n = min(c.r, min(c.g, c.b));
    float x = max(c.r, max(c.g, c.b));
    if (n < 0.0) {
      float den = cl - n;
      if (den > 0.000001) c = vec3(cl) + (c - vec3(cl)) * cl / den;
    }
    if (x > 1.0) {
      float den = x - cl;
      if (den > 0.000001) c = vec3(cl) + (c - vec3(cl)) * (1.0 - cl) / den;
    }
    return c;
  }
  vec3 mkReanchor(vec3 c, vec3 t, float y){
    float tlm = mkLum709(t);
    vec3 tcv = t - vec3(tlm);
    float tChroma = length(tcv);
    if (tChroma < 0.0001) return c;
    vec3 cc = c - vec3(y);
    float cChroma = length(cc);
    if (cChroma < 0.00001) return c;
    float k = tChroma / cChroma;
    if (k < 1.0) return c;
    k = min(k, 1.6);
    float cmax = max(c.r, max(c.g, c.b));
    float cmin = min(c.r, min(c.g, c.b));
    float kRoom = k;
    if (cmax > y) kRoom = min(kRoom, (1.0 - y) / (cmax - y));
    if (cmin < y) kRoom = min(kRoom, y / (y - cmin));
    k = max(1.0, kRoom);
    return vec3(y) + cc * k;
  }
  // Iris recolour: W3C "Color" blend (keeps the iris's own luminance), pupil carved out,
  // catch-light protected. `e` = (cx, cy, R, gate); `p` = pixel (y-down px).
  vec3 mkIris(vec3 c, vec2 p, vec4 e, vec3 tint, float eyeA){
    if (e.w <= 0.0 || eyeA <= 0.0) return c;
    float R = e.z;
    float pupilR = 0.42 * R;
    float d = length(p - e.xy);
    float irisM = mkss(R, 0.92 * R, d);
    if (irisM <= 0.0) return c;
    float pupilM = mkss(0.8 * pupilR, pupilR, d);
    float specM = 1.0 - mkss(0.80, 0.92, mkLum(lin2srgb(c)));
    float m = irisM * pupilM * specM * eyeA * e.w;
    if (m <= 0.0) return c;
    vec3 lb = clamp(c, 0.0, 1.0);
    float ly = mkLum709(lb);
    vec3 t = mkSetLum(tint, ly);
    t = mkReanchor(t, tint, ly);
    return lb + (t - lb) * m;
  }
  vec3 mkSclera(vec3 c, vec2 p, vec4 e, float eyeA){
    if (e.w <= 0.0 || eyeA <= 0.0) return c;
    float R = e.z;
    float d = length(p - e.xy);
    float scleraM = mkss(R * 0.95, R * 1.05, d);
    if (scleraM <= 0.0) return c;
    vec3 o = lin2srgb(c);
    float bright = mkss(0.35, 0.6, mkLum(o));
    // Whites are near-neutral; skin is not. If the eye mask trails a moving eye, this keeps the lift
    // off the lid / skin around it.
    float mxc = max(o.r, max(o.g, o.b)), mnc = min(o.r, min(o.g, o.b));
    float satc = mxc > 0.001 ? (mxc - mnc) / mxc : 0.0;
    float neutral = 1.0 - mkss(0.22, 0.42, satc);
    float a = eyeA * e.w * scleraM * bright * neutral;
    if (a <= 0.0) return c;
    float avgGB = (o.g + o.b) * 0.5;
    vec3 n = vec3(o.r - max(0.0, o.r - avgGB) * 0.55, o.g, o.b);
    n = n + (vec3(1.0) - n) * 0.30;
    return srgb2lin(o + (clamp(n, 0.0, 1.0) - o) * a);
  }
  vec3 mkUnderEye(vec3 c, vec2 p, vec4 u, float amt, float ca, float sa, float ref){
    if (u.z < 0.5) return c;
    vec2 o2 = p - u.xy;
    float dxr = o2.x * ca + o2.y * sa;
    float dyr = -o2.x * sa + o2.y * ca;
    float nd = length(vec2(dxr / u.z, dyr / u.w));
    if (nd >= 1.0) return c;
    float t = mkss(1.0, 0.0, nd);
    float aMask = t * t;
    vec3 o = lin2srgb(c);
    float y = mkLum(o);
    float skinish = mkss(0.22 * ref, 0.59 * ref, y);
    float a = aMask * amt * skinish * 0.7;
    if (a <= 0.0) return c;
    vec3 n = o + (vec3(1.0) - o) * vec3(0.12, 0.10, 0.07);
    return srgb2lin(o + (n - o) * a);
  }

  kernel vec4 mkAll(__sample s, __sample mA, __sample mB, __sample mC, __sample mE, __sample mD,
                  __sample sk, __sample bsL, __sample bsR, __sample ts,
                  vec4 sc, vec3 contourTint,
                  vec3 t1, vec3 tc, vec3 t2, vec3 tl,
                  vec3 linerTint,
                  vec3 browTint, vec4 browP,
                  vec3 blushTint, float blushOp,
                  float H,
                  vec3 ecTint, vec4 ec0, vec4 ec1, vec4 sc0, vec4 sc1,
                  vec4 teeth, vec4 ue, vec4 ue0, vec4 ue1){
    vec3 c = s.rgb;
    float ref = sk.g > 0.00001 ? clamp(sk.r / sk.g, 0.12, 0.95) : 0.68;

    // ---- sculpt (contour = multiply toward a warm neutral, highlight = screen) ----
    float aCt = mC.r * sc.x * 0.8;
    if (aCt > 0.002) c = c + (c * contourTint - c) * aCt;
    float gH = mC.g * sc.y * 0.30;
    if (gH > 0.002) c = c + gH * (vec3(1.0) - c);

    // ---- eyeshadow: lid / crease / outer-V tints + shimmer ----
    float op = sc.z;
    if (op > 0.0) {
      float a1 = mA.r * op, aC = mA.g * op, a2 = mA.b * op;
      // Multiply for tints darker than the skin, Soft-Light for lighter ones; crossfaded so the
      // switch can't flicker (the CPU path hard-switched on an EMA-smoothed reference).
      if (a1 > 0.002) c = mkTint(c, t1, a1, 1.0 - mkss(ref * 0.93, ref * 1.07, tl.x));
      if (aC > 0.002) c = mkTint(c, tc, aC, 1.0 - mkss(ref * 0.93, ref * 1.07, tl.y));
      if (a2 > 0.002) c = mkTint(c, t2, a2, 1.0 - mkss(ref * 0.93, ref * 1.07, tl.z));
      float shim = mB.r * op;
      if (shim > 0.003) {
        float duo = mB.g;
        c.r = c.r + shim * (1.0 - duo * 0.2) * (1.0 - c.r);
        c.g = c.g + shim * (1.0 - duo * 0.6) * (1.0 - c.g);
        c.b = c.b + shim * (1.0 - c.b);
      }
    }

    // ---- eyeliner: multiply toward the liner colour ----
    float la = mE.r;
    if (la > 0.003) c = c + (c * linerTint - c) * la;

    // ---- brows: recolour hair pixels only (hair gate from the region's own luma stats) ----
    float bc = mC.b;
    if (browP.w > 0.0 && sc.w > 0.0 && bc > 0.004) {
      bool left = destCoord().x < browP.y;
      vec4 st = mix(bsR, bsL, left ? 1.0 : 0.0);
      float area = left ? browP.z : browP.w;
      float cvg = max(st.b, 0.000001);
      float mu = st.r / cvg;
      float sg = sqrt(max(st.g / cvg - mu * mu, 0.0));
      if (st.b * area >= 2.0) {
        float p40 = mu - 0.2533 * sg;
        float p70 = max(mu + 0.5244 * sg, p40 + 0.0314);
        float luma = mkLum(lin2srgb(c));
        float gate = 1.0 - mkss(p40, p70, luma);
        float a = bc * sc.w * gate;
        if (a > 0.003) c = mkTint(c, browTint, a, 1.0 - mkss(p40 - 0.03, p40 + 0.03, browP.x));
      }
    }

    // ---- blush: multiply ----
    float ba = mB.b * blushOp;
    if (ba > 0.002) c = c + (c * blushTint - c) * ba;
    vec2 dc = destCoord();
    vec2 p = vec2(dc.x - 0.5, H - dc.y - 0.5);          // y-down integer pixel, like the CPU loops

    // iris colour
    c = mkIris(c, p, ec0, ecTint, mD.r);
    c = mkIris(c, p, ec1, ecTint, mD.r);

    // teeth whitening (sRGB maths, like the CPU path)
    float tm = mD.g;
    if (teeth.x > 0.0 && tm > 0.004) {
      vec3 o = lin2srgb(c);
      float y = mkLum(o);
      float bright = mkss(0.25, 0.5, y);
      float mx = max(o.r, max(o.g, o.b)), mn = min(o.r, min(o.g, o.b));
      float sat = mx > 0.001 ? (mx - mn) / mx : 0.0;
      float satGate = 1.0 - mkss(0.35, 0.6, sat);
      float a = tm * teeth.x * bright * satGate;
      if (a > 0.0) {
        float rg = (o.r + o.g) * 0.5;
        float yellowGate = mkss(0.02, 0.12, max(0.0, rg - o.b));
        vec3 n = vec3(o.r, o.g, o.b + (rg - o.b) * 0.6 * yellowGate);
        n = n + (vec3(1.0) - n) * 0.18;
        float cvg = max(ts.b, 0.000001);
        float mu = ts.r / cvg;
        float sg = sqrt(max(ts.g / cvg - mu * mu, 0.0));
        float pLo = mu - 0.8416 * sg, pHi = mu + 0.8416 * sg;
        if (ts.b * teeth.y >= 24.0 && pHi - pLo > 0.02 && y > 0.001) {
          float tt = clamp((y - pLo) / (pHi - pLo), 0.0, 1.0);
          float target = 0.55 + tt * (0.92 - 0.55);
          float scl = 1.0 + (target / y - 1.0) * 0.30;
          n = n * scl;
        }
        c = srgb2lin(o + (clamp(n, 0.0, 1.0) - o) * a);
      }
    }

    // sclera brightening
    c = mkSclera(c, p, sc0, mD.r);
    c = mkSclera(c, p, sc1, mD.r);

    // under-eye lift
    if (ue.x > 0.0) {
      c = mkUnderEye(c, p, ue0, ue.x, ue.y, ue.z, ref);
      c = mkUnderEye(c, p, ue1, ue.x, ue.y, ue.z, ref);
    }
    return vec4(c, s.a);
  }
  """
}


/// GPU mask rasterizer for `MakeupGpu` — the iOS counterpart of Android `GlMakeup`'s mask passes.
/// Renders five RGB coverage masks over the face bbox (alpha is always 1 so CoreImage never
/// premultiplies the data):
///   a: R lid, G crease, B outer-V   (eyeshadow zone weights, already divided by max(1, sum))
///   b: R shimmer flake, G duochrome, B blush
///   c: R contour, G highlight, B brow coverage
///   d: R eye openings, G inner mouth        (soft-edged later by a CI blur)
///   e: R eyeliner, G skin-sample discs
/// It shares the lipstick Metal queue, so these passes are ordered before CoreImage's render
/// with no CPU wait.
final class MakeupMaskMetal {
  static let shared: MakeupMaskMetal? = MakeupMaskMetal()

  struct Job {
    var xy: [Float]
    var mesh: MakeupMesh?
    var x0: Int, y0: Int, bw: Int, bh: Int
    var ciMinY: Int
    var lowFx: Bool
    var frame: Float = 0
    var shadowTex: MakeupTexture?
    var shadowSubsets: [([UInt16], Float)] = []   // (triangles, canonical-u of the catch-light band)
    var shimmerW: Float = 0
    var blushTex: MakeupTexture?
    var blushSubset: [UInt16] = []
    var contourTex: MakeupTexture?
    var contourSubset: [UInt16] = []
    var highlightTex: MakeupTexture?
    var highlightSubset: [UInt16] = []
    var browTex: MakeupTexture?
    var browSubset: [UInt16] = []
    var eyeFans: [[Float]] = []
    var teethFan: [Float]?
    var liners: [MakeupGpu.Liner] = []
    var skinDiscs: [Float] = []
    var skinRadius: Float = 3
  }

  struct Masks { let a: CIImage, b: CIImage, c: CIImage, d: CIImage, e: CIImage }

  private let device: MTLDevice
  private let queue: MTLCommandQueue
  private var cvCache: CVMetalTextureCache
  private let linearSampler: MTLSamplerState
  private let nearestSampler: MTLSamplerState
  private var pso: [String: MTLRenderPipelineState] = [:]

  private var uploaded: [(src: MakeupTexture, mtl: MTLTexture)] = []
  private struct SlotSet {
    let pbs: [CVPixelBuffer]; let cvTex: [CVMetalTexture]; let mtl: [MTLTexture]; let w: Int; let h: Int
  }
  private var ring: [SlotSet?] = [nil, nil, nil]
  private var ringIdx = 0
  private static let nMasks = 5

  private static let source = """
  #include <metal_stdlib>
  using namespace metal;
  struct MV { float2 pos; float2 uv; float2 cuv; };
  struct MO { float4 position [[position]]; float2 uv; float2 cuv; };
  vertex MO mkVS(uint vid [[vertex_id]], const device MV* v [[buffer(0)]], constant float4& view [[buffer(1)]]) {
    MO o;
    float2 p = v[vid].pos;
    o.position = float4((p.x - view.x) / view.z * 2.0 - 1.0, 1.0 - (p.y - view.y) / view.w * 2.0, 0.0, 1.0);
    o.uv = v[vid].uv; o.cuv = v[vid].cuv;
    return o;
  }
  // Same integer hash as FaceEffects.hash01 (low 32 bits of the Int maths).
  static float hash01(int cx, int cy, int salt) {
    uint n = (uint(cx) * 1973u + uint(cy) * 9277u + uint(salt) * 26699u) & 0x7fffffffu;
    n = (n ^ (n >> 13)) * 1274126177u;
    n = n ^ (n >> 16);
    return float((n >> 8) & 0xFFFFu) / 65536.0;
  }
  fragment float4 shadowFS(MO in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]]) {
    float4 t = tex.sample(s, in.uv);
    float zs = t.r + t.g + t.b;
    if (t.a <= 0.004 || zs <= 0.004) { discard_fragment(); }
    float k = t.a / max(1.0, zs);
    return float4(t.r * k, t.g * k, t.b * k, 1.0);
  }
  struct ShimU { float shimW; float uc; float frame; float pad; };
  fragment float4 shimFS(MO in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]],
                         constant ShimU& u [[buffer(0)]]) {
    float4 t = tex.sample(s, in.uv);
    float zs = t.r + t.g + t.b;
    if (t.a <= 0.004 || zs <= 0.004) { discard_fragment(); }
    float a = t.a * min(1.0, zs);
    int cu = int(floor(in.cuv.x * 1024.0 / 2.0));
    int cv = int(floor(in.cuv.y * 1024.0 / 2.0));
    float pop = smoothstep(0.86, 0.92, hash01(cu, cv, 11));
    if (pop <= 0.0) { discard_fragment(); }
    float tw = 0.5 + 0.5 * sin(u.frame * 0.35 + hash01(cu, cv, 13) * 6.2832);
    float du = (in.cuv.x - u.uc) / 0.06;
    float band = 1.0 + 0.8 * exp(-du * du);
    float shim = hash01(cu, cv, 17) * tw * 0.5 * u.shimW * a * band * pop;
    float duo = hash01(cu, cv, 19);
    float duoW = duo > 0.5 ? (duo - 0.5) * 2.0 * 0.4 : 0.0;
    return float4(clamp(shim, 0.0, 1.0), duoW, 0.0, 1.0);
  }
  // mode 0: cov*density*k   1: cov*k   2: tanh(cov*density*k)
  fragment float4 chanFS(MO in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]],
                         constant float2& prm [[buffer(0)]]) {
    float4 t = tex.sample(s, in.uv);
    if (t.a <= 0.004) { discard_fragment(); }
    float v = prm.x < 0.5 ? t.a * t.r * prm.y : (prm.x < 1.5 ? t.a * prm.y : tanh(t.a * t.r * prm.y));
    return float4(v, v, v, 1.0);
  }
  fragment float4 fanFS(MO in [[stage_in]]) { return float4(1.0, 1.0, 1.0, 1.0); }

  struct LnV { float2 pos; float2 a; float2 b; float2 hw; float gate; float pad; };
  struct LnOut { float4 position [[position]]; float2 pix; float2 a [[flat]]; float2 b [[flat]]; float2 hw [[flat]]; float gate [[flat]]; };
  vertex LnOut lnVS(uint vid [[vertex_id]], const device LnV* v [[buffer(0)]], constant float4& view [[buffer(1)]]) {
    LnOut o;
    float2 p = v[vid].pos;
    o.position = float4((p.x - view.x) / view.z * 2.0 - 1.0, 1.0 - (p.y - view.y) / view.w * 2.0, 0.0, 1.0);
    o.pix = p; o.a = v[vid].a; o.b = v[vid].b; o.hw = v[vid].hw; o.gate = v[vid].gate;
    return o;
  }
  fragment float4 linerFS(LnOut in [[stage_in]]) {
    float2 ab = in.b - in.a;
    float vv = dot(ab, ab);
    float2 w = in.pix - in.a;
    float ts = vv > 1e-6 ? clamp(dot(w, ab) / vv, 0.0, 1.0) : 0.0;
    float d = length(w - ab * ts);
    float hw = mix(in.hw.x, in.hw.y, ts);
    float c = (1.0 - smoothstep(hw - 0.75, hw + 0.75, d)) * in.gate;
    return float4(c, c, c, 1.0);
  }
  fragment float4 discFS(LnOut in [[stage_in]]) {
    float d = length(in.pix - in.a);
    float r = in.b.x;
    float c = 1.0 - smoothstep(r - 1.0, r, d);
    return float4(c, c, c, 1.0);
  }
  """

  private init?() {
    guard let dev = LipMaskMetal.shared?.device, let q = LipMaskMetal.shared?.queue,
          let lib = try? dev.makeLibrary(source: Self.source, options: nil) else { return nil }
    var cache: CVMetalTextureCache?
    guard CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache) == kCVReturnSuccess,
          let c = cache else { return nil }
    let sd = MTLSamplerDescriptor()
    sd.minFilter = .linear; sd.magFilter = .linear
    sd.sAddressMode = .clampToEdge; sd.tAddressMode = .clampToEdge
    let nd = MTLSamplerDescriptor()
    nd.minFilter = .nearest; nd.magFilter = .nearest
    nd.sAddressMode = .clampToEdge; nd.tAddressMode = .clampToEdge
    guard let s1 = dev.makeSamplerState(descriptor: sd), let s2 = dev.makeSamplerState(descriptor: nd) else { return nil }
    device = dev; queue = q; cvCache = c; linearSampler = s1; nearestSampler = s2

    func make(_ key: String, vs: String, fs: String, mask: MTLColorWriteMask, maxBlend: Bool) -> Bool {
      let d = MTLRenderPipelineDescriptor()
      d.vertexFunction = lib.makeFunction(name: vs)
      d.fragmentFunction = lib.makeFunction(name: fs)
      let ca = d.colorAttachments[0]!
      ca.pixelFormat = .bgra8Unorm
      ca.writeMask = mask
      if maxBlend {
        ca.isBlendingEnabled = true
        ca.rgbBlendOperation = .max
        ca.alphaBlendOperation = .max
        ca.sourceRGBBlendFactor = .one; ca.destinationRGBBlendFactor = .one
        ca.sourceAlphaBlendFactor = .one; ca.destinationAlphaBlendFactor = .one
      }
      guard let p = try? dev.makeRenderPipelineState(descriptor: d) else { return false }
      pso[key] = p
      return true
    }
    let rgb: MTLColorWriteMask = [.red, .green, .blue]
    let rg: MTLColorWriteMask = [.red, .green]
    let ok = make("shadow", vs: "mkVS", fs: "shadowFS", mask: rgb, maxBlend: false)
      && make("shim", vs: "mkVS", fs: "shimFS", mask: rg, maxBlend: false)
      && make("chanR", vs: "mkVS", fs: "chanFS", mask: .red, maxBlend: false)
      && make("chanG", vs: "mkVS", fs: "chanFS", mask: .green, maxBlend: false)
      && make("chanB", vs: "mkVS", fs: "chanFS", mask: .blue, maxBlend: false)
      && make("fanR", vs: "mkVS", fs: "fanFS", mask: .red, maxBlend: true)
      && make("fanG", vs: "mkVS", fs: "fanFS", mask: .green, maxBlend: true)
      && make("liner", vs: "lnVS", fs: "linerFS", mask: .red, maxBlend: true)
      && make("disc", vs: "lnVS", fs: "discFS", mask: .green, maxBlend: true)
    if !ok { return nil }
  }

  private func gpuTexture(_ t: MakeupTexture) -> MTLTexture? {
    if let hit = uploaded.first(where: { $0.src === t }) { return hit.mtl }
    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: t.width,
                                                       height: t.height, mipmapped: false)
    td.usage = .shaderRead
    guard let m = device.makeTexture(descriptor: td) else { return nil }
    t.rgba.withUnsafeBytes {
      m.replace(region: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0,
                withBytes: $0.baseAddress!, bytesPerRow: t.width * 4)
    }
    if uploaded.count >= 12 { uploaded.removeAll() }
    uploaded.append((t, m))
    return m
  }

  private func slotSet(_ bw: Int, _ bh: Int) -> SlotSet? {
    ringIdx = (ringIdx + 1) % ring.count
    if let s = ring[ringIdx], s.w >= bw, s.h >= bh { return s }
    let cw = (bw + 63) & ~63, ch = (bh + 63) & ~63
    var pbs = [CVPixelBuffer](), cvs = [CVMetalTexture](), mtls = [MTLTexture]()
    for _ in 0..<Self.nMasks {
      var pb: CVPixelBuffer?
      let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                    kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()]
      guard CVPixelBufferCreate(kCFAllocatorDefault, cw, ch, kCVPixelFormatType_32BGRA,
                                attrs as CFDictionary, &pb) == kCVReturnSuccess, let buf = pb else { return nil }
      var cvT: CVMetalTexture?
      guard CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cvCache, buf, nil, .bgra8Unorm,
                                                      cw, ch, 0, &cvT) == kCVReturnSuccess,
            let cv = cvT, let mtl = CVMetalTextureGetTexture(cv) else { return nil }
      pbs.append(buf); cvs.append(cv); mtls.append(mtl)
    }
    let s = SlotSet(pbs: pbs, cvTex: cvs, mtl: mtls, w: cw, h: ch)
    ring[ringIdx] = s
    return s
  }

  /// Fold-over parity of the whole mesh (same rule as MeshRaster.rasterize / LipMaskMetal).
  private func parity(_ xy: [Float], _ mesh: MakeupMesh) -> Float {
    var p: Float = 0
    for t in 0..<(mesh.tris.count / 3) {
      let i0 = Int(mesh.tris[3 * t]), i1 = Int(mesh.tris[3 * t + 1]), i2 = Int(mesh.tris[3 * t + 2])
      p += MeshRaster.edgeFn(xy[2 * i0], xy[2 * i0 + 1], xy[2 * i1], xy[2 * i1 + 1], xy[2 * i2], xy[2 * i2 + 1])
        * MeshRaster.edgeFn(mesh.uv[2 * i0], mesh.uv[2 * i0 + 1], mesh.uv[2 * i1], mesh.uv[2 * i1 + 1],
                            mesh.uv[2 * i2], mesh.uv[2 * i2 + 1])
    }
    return p
  }

  /// Interleaved (pos, sample-uv, canonical-uv) vertices for `subset`; folded triangles culled.
  private func meshVerts(_ xy: [Float], _ mesh: MakeupMesh, _ subset: [UInt16], _ tex: MakeupTexture,
                         _ parity: Float) -> [Float] {
    let tw = Float(tex.width), th = Float(tex.height)
    var verts = [Float](); verts.reserveCapacity(subset.count * 18)
    for t16 in subset {
      let t = Int(t16)
      let i = [Int(mesh.tris[3 * t]), Int(mesh.tris[3 * t + 1]), Int(mesh.tris[3 * t + 2])]
      let area2 = MeshRaster.edgeFn(xy[2 * i[0]], xy[2 * i[0] + 1], xy[2 * i[1]], xy[2 * i[1] + 1], xy[2 * i[2]], xy[2 * i[2] + 1])
      let uvA2 = MeshRaster.edgeFn(mesh.uv[2 * i[0]], mesh.uv[2 * i[0] + 1], mesh.uv[2 * i[1]], mesh.uv[2 * i[1] + 1],
                                   mesh.uv[2 * i[2]], mesh.uv[2 * i[2] + 1])
      if parity != 0 && area2 * uvA2 * parity < 0 { continue }
      if abs(area2) < 1e-6 { continue }
      for k in 0..<3 {
        let v = i[k]
        verts.append(xy[2 * v]); verts.append(xy[2 * v + 1])
        verts.append((mesh.uv[2 * v] * (tw - 1) + 0.5) / tw)
        verts.append((mesh.uv[2 * v + 1] * (th - 1) + 0.5) / th)
        verts.append(mesh.uv[2 * v]); verts.append(mesh.uv[2 * v + 1])
      }
    }
    return verts
  }

  /// Triangle fan around the centroid of a (roughly convex) closed polygon, as mesh vertices.
  private func fanVerts(_ pts: [Float]) -> [Float] {
    let n = pts.count / 2
    if n < 3 { return [] }
    var cx: Float = 0, cy: Float = 0
    for i in 0..<n { cx += pts[2 * i]; cy += pts[2 * i + 1] }
    cx /= Float(n); cy /= Float(n)
    var v = [Float](); v.reserveCapacity(n * 18)
    for i in 0..<n {
      let j = (i + 1) % n
      for p in [(cx, cy), (pts[2 * i], pts[2 * i + 1]), (pts[2 * j], pts[2 * j + 1])] {
        v += [p.0, p.1, 0, 0, 0, 0]
      }
    }
    return v
  }

  func render(_ job: Job) -> Masks? {
    guard let slot = slotSet(job.bw, job.bh), let cb = queue.makeCommandBuffer() else { return nil }
    let sampler = job.lowFx ? nearestSampler : linearSampler
    var view = SIMD4<Float>(Float(job.x0), Float(job.y0), Float(job.bw), Float(job.bh))
    let par = job.mesh.map { parity(job.xy, $0) } ?? 0

    func buffer(_ a: [Float]) -> MTLBuffer? {
      a.isEmpty ? nil : device.makeBuffer(bytes: a, length: a.count * 4, options: .storageModeShared)
    }
    func begin(_ idx: Int) -> MTLRenderCommandEncoder? {
      let rp = MTLRenderPassDescriptor()
      rp.colorAttachments[0].texture = slot.mtl[idx]
      rp.colorAttachments[0].loadAction = .clear
      rp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
      rp.colorAttachments[0].storeAction = .store
      guard let enc = cb.makeRenderCommandEncoder(descriptor: rp) else { return nil }
      enc.setViewport(MTLViewport(originX: 0, originY: 0, width: Double(job.bw), height: Double(job.bh), znear: 0, zfar: 1))
      enc.setScissorRect(MTLScissorRect(x: 0, y: 0, width: job.bw, height: job.bh))
      return enc
    }
    func drawMesh(_ enc: MTLRenderCommandEncoder, _ key: String, _ verts: [Float], _ tex: MTLTexture?,
                  fragmentBytes: UnsafeRawPointer? = nil, _ fragmentLen: Int = 0) {
      guard let vb = buffer(verts), let p = pso[key] else { return }
      enc.setRenderPipelineState(p)
      enc.setVertexBuffer(vb, offset: 0, index: 0)
      enc.setVertexBytes(&view, length: MemoryLayout<SIMD4<Float>>.size, index: 1)
      if let t = tex { enc.setFragmentTexture(t, index: 0); enc.setFragmentSamplerState(sampler, index: 0) }
      if let fb = fragmentBytes { enc.setFragmentBytes(fb, length: fragmentLen, index: 0) }
      enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: verts.count / 6)
    }

    // ---- a: eyeshadow zones -------------------------------------------------------------
    if let enc = begin(0) {
      if let mesh = job.mesh, let tex = job.shadowTex, let g = gpuTexture(tex) {
        var v = [Float]()
        for s in job.shadowSubsets { v += meshVerts(job.xy, mesh, s.0, tex, par) }
        drawMesh(enc, "shadow", v, g)
      }
      enc.endEncoding()
    }
    // ---- b: shimmer (R,G) + blush (B) ---------------------------------------------------
    if let enc = begin(1) {
      if let mesh = job.mesh {
        if let tex = job.shadowTex, let g = gpuTexture(tex), job.shimmerW > 0 {
          for s in job.shadowSubsets where !s.0.isEmpty {
            var u = SIMD4<Float>(job.shimmerW, s.1, job.frame, 0)
            drawMesh(enc, "shim", meshVerts(job.xy, mesh, s.0, tex, par), g,
                     fragmentBytes: &u, MemoryLayout<SIMD4<Float>>.size)
          }
        }
        if let tex = job.blushTex, let g = gpuTexture(tex), !job.blushSubset.isEmpty {
          var prm = SIMD2<Float>(2, 1.75)   // tanh(cov*density*blushGain)
          drawMesh(enc, "chanB", meshVerts(job.xy, mesh, job.blushSubset, tex, par), g,
                   fragmentBytes: &prm, MemoryLayout<SIMD2<Float>>.size)
        }
      }
      enc.endEncoding()
    }
    // ---- c: contour (R), highlight (G), brows (B) -----------------------------------------
    if let enc = begin(2) {
      if let mesh = job.mesh {
        if let tex = job.contourTex, let g = gpuTexture(tex), !job.contourSubset.isEmpty {
          var prm = SIMD2<Float>(0, 1)
          drawMesh(enc, "chanR", meshVerts(job.xy, mesh, job.contourSubset, tex, par), g,
                   fragmentBytes: &prm, MemoryLayout<SIMD2<Float>>.size)
        }
        if let tex = job.highlightTex, let g = gpuTexture(tex), !job.highlightSubset.isEmpty {
          var prm = SIMD2<Float>(0, 1)
          drawMesh(enc, "chanG", meshVerts(job.xy, mesh, job.highlightSubset, tex, par), g,
                   fragmentBytes: &prm, MemoryLayout<SIMD2<Float>>.size)
        }
        if let tex = job.browTex, let g = gpuTexture(tex), !job.browSubset.isEmpty {
          var prm = SIMD2<Float>(1, 1)
          // Brows are never sampled nearest (matches the CPU path).
          drawMesh(enc, "chanB", meshVerts(job.xy, mesh, job.browSubset, tex, par), g,
                   fragmentBytes: &prm, MemoryLayout<SIMD2<Float>>.size)
        }
      }
      enc.endEncoding()
    }
    // ---- d: eye openings (R) + inner mouth (G) --------------------------------------------
    if let enc = begin(3) {
      var eyes = [Float]()
      for f in job.eyeFans { eyes += fanVerts(f) }
      drawMesh(enc, "fanR", eyes, nil)
      if let t = job.teethFan { drawMesh(enc, "fanG", fanVerts(t), nil) }
      enc.endEncoding()
    }
    // ---- e: eyeliner ribbons (R) + skin-sample discs (G) --------------------------------------
    if let enc = begin(4) {
      var lv = [Float]()
      let aa: Float = 0.75
      for ln in job.liners where ln.x.count >= 2 {
        let maxHw = (ln.hw.max() ?? 1)
        let reach = maxHw + aa + 1
        for i in 0..<(ln.x.count - 1) {
          let ax = ln.x[i], ay = ln.y[i], bx = ln.x[i + 1], by = ln.y[i + 1]
          let lx = min(ax, bx) - reach, hx = max(ax, bx) + reach
          let ly = min(ay, by) - reach, hy = max(ay, by) + reach
          for c in [(lx, ly), (hx, ly), (lx, hy), (hx, ly), (hx, hy), (lx, hy)] {
            lv += [c.0, c.1, ax, ay, bx, by, ln.hw[i], ln.hw[i + 1], ln.gate, 0]
          }
        }
      }
      func drawLn(_ key: String, _ data: [Float]) {
        guard !data.isEmpty, let vb = device.makeBuffer(bytes: data, length: data.count * 4, options: .storageModeShared),
              let p = pso[key] else { return }
        enc.setRenderPipelineState(p)
        enc.setVertexBuffer(vb, offset: 0, index: 0)
        enc.setVertexBytes(&view, length: MemoryLayout<SIMD4<Float>>.size, index: 1)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: data.count / 10)
      }
      drawLn("liner", lv)
      var dv = [Float]()
      let r = job.skinRadius
      var i = 0
      while i + 1 < job.skinDiscs.count {
        let cx = job.skinDiscs[i], cy = job.skinDiscs[i + 1]
        for c in [(cx - r - 1, cy - r - 1), (cx + r + 1, cy - r - 1), (cx - r - 1, cy + r + 1),
                  (cx + r + 1, cy - r - 1), (cx + r + 1, cy + r + 1), (cx - r - 1, cy + r + 1)] {
          dv += [c.0, c.1, cx, cy, r, 0, 0, 0, 1, 0]
        }
        i += 2
      }
      drawLn("disc", dv)
      enc.endEncoding()
    }
    cb.commit()

    // Bbox sits in the top-left bw x bh corner of each buffer → CI strip [slot.h - bh, slot.h).
    let cropY = slot.h - job.bh
    func img(_ k: Int) -> CIImage {
      CIImage(cvPixelBuffer: slot.pbs[k], options: [.colorSpace: NSNull()])
        .cropped(to: CGRect(x: 0, y: cropY, width: job.bw, height: job.bh))
        .transformed(by: CGAffineTransform(translationX: CGFloat(job.x0), y: CGFloat(job.ciMinY - cropY)))
    }
    return Masks(a: img(0), b: img(1), c: img(2), d: img(3), e: img(4))
  }
}
