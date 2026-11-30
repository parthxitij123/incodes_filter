import Foundation
import CoreVideo
import CoreGraphics
import UIKit

/// Draws the FaceLandmarker-driven overlays (eye color, lipstick, eyeshadow,
/// blush, PNG accessories) into the processed BGRA `CVPixelBuffer`, after the
/// CoreImage color/blur chain has rendered into it.
///
/// **Realism model.** The makeup effects are *not* flat alpha fills (which wash
/// the original luminance toward one solid color and read as a sticker). Each
/// effect builds a feathered mask from the landmarks and composites with a
/// **luminance-preserving** blend that keeps the underlying texture/shading and
/// only swaps hue/chroma:
///   * eye color — W3C "Color" blend (keep iris luminance → fibers, pupil and
///     catch-light survive), masked to the iris, pupil carved out, catch-light
///     protected, clipped to the eye opening and faded out on blink (EAR);
///   * lipstick — "Color" recolor (re-shaded by the lip's own light/dark so the
///     lip line shows) + an additive near-white gloss term, masked to the
///     outer-minus-inner lip annulus so teeth aren't painted;
///   * eyeshadow / blush — Soft-Light through heavily feathered masks so skin
///     texture is preserved (translucent pigment, not paint).
/// All math runs per pixel over each region's small bounding box directly on the
/// locked BGRA bytes (`premultipliedFirst | byteOrder32Little` → in-memory
/// B,G,R,A; camera frames are opaque so premultiplied == straight). Polygon
/// masks are rasterized into a reused grayscale context and box-blurred to
/// feather. Accessories still composite via Core Graphics (a transparent PNG
/// drawn SRC_OVER is correct).
///
/// Landmarks are temporally smoothed upstream (One Euro filter in FaceLandmarks)
/// so the masks don't shimmer. MediaPipe already returns coords in the original
/// (unrotated) input-image space, so [pt] is a plain normalized→pixel scale.
public class FaceEffects {

  public var eyeColor: UIColor?
  public var eyeColorOpacity: CGFloat = 0.5
  public var lipstick: UIColor?
  public var lipstickOpacity: CGFloat = 0.6
  public var eyeshadow: UIColor?
  public var eyeshadowOpacity: CGFloat = 0.45
  public var eyeshadowColor2: UIColor?   // darker lash-line stop for a 2-tone gradient
  // Batch E: LUT tint harmonizer, set by LutVideoProcessor (samples the active
  // CIColorCube data + filterIntensity on the CPU). nil → identity. Makeup draws
  // AFTER the LUT grade, so product tints must be graded separately or a
  // stylized LUT (noir, teal-orange) never touches product chroma and the
  // pigment reads pasted-on. Capture-thread reads only. MIRROR Android.
  public var tintGrader: ((Float, Float, Float) -> (Float, Float, Float))?
  public var eyeshadowShimmer: CGFloat = 0
  // Adaptive-degradation gate (3.1, L1): set per frame by LutVideoProcessor.
  public var suppressShimmer = false
  // A.3: set per frame by the processor — true while the tracker runs frame-exact
  // sync landmarks, which disables the mask-stability EMA (its residual mid-band
  // trail is pure harm once landmark staleness is zero). MIRROR Android.
  public var trackingSync = false
  public var blush: UIColor?
  public var blushOpacity: CGFloat = 0.4
  public var brows: UIColor?
  public var browOpacity: CGFloat = 0.6
  public var eyeliner: UIColor?
  public var eyelinerOpacity: CGFloat = 0.7
  // Eyeliner style: "classic" (lash-line stroke) | "wing" (adds an outer flick).
  public var eyelinerStyle = "classic"
  // Dodge/burn sculpt (scalar intensities; fixed cool-gray / warm-white tints).
  public var contour: CGFloat = 0
  public var highlight: CGFloat = 0
  // Lip style: "full" | "ombre" | "blurred".
  public var lipStyle = "full"
  // Lip finish: "matte" | "satin" (specular sheen strength).
  public var lipFinish = "satin"

  // Selective brightening (landmark-masked retouch).
  public var teethWhitening: CGFloat = 0
  public var eyeBrightening: CGFloat = 0
  public var underEyeBrightening: CGFloat = 0

  public var glasses = false
  public var crown = false
  public var catEars = false
  public var sunglasses = false
  public var flowerCrown = false
  public var partyHat = false
  public var bunnyEars = false
  public var mustache = false
  public var halo = false
  public var glassesImage: CGImage?
  public var crownImage: CGImage?
  public var catEarsImage: CGImage?
  public var sunglassesImage: CGImage?
  public var flowerCrownImage: CGImage?
  public var partyHatImage: CGImage?
  public var bunnyEarsImage: CGImage?
  public var mustacheImage: CGImage?
  public var haloImage: CGImage?

  // B.2 canonical-UV mesh renderer assets (makeup rework): the parsed mesh +
  // the debug-grid texture. Loaded lazily by the plugin (decode OUTSIDE the
  // config lock, publish under it) and copied to the draw twin in
  // syncDrawConfigLocked like every other ref. MIRROR Android.
  var makeupMesh: MakeupMesh? // internal: MakeupMesh/MakeupTexture are module-internal types
  var makeupDebugTex: MakeupTexture?
  // D.1 lip density textures (colorless: A = coverage, RGB = neutral density;
  // runtime tint keeps the hex+opacity API). One per lipStyle, lazy-loaded.
  var lipTexFull: MakeupTexture?
  var lipTexOmbre: MakeupTexture?
  var lipTexBlurred: MakeupTexture?
  // D.2/D.4/D.5 feature textures: eyeshadow zones (R=lid/G=crease/B=outer-V,
  // A=coverage), blush density, brow footprint. Lazy-loaded like the lips.
  var eyeshadowTex: MakeupTexture?
  var blushTex: MakeupTexture?
  var browTex: MakeupTexture?
  // R2 authored face-sculpt textures (contour shadow / highlight sheen).
  var contourTex: MakeupTexture?
  var highlightTex: MakeupTexture?
  // Shared 32-bin coverage-weighted luma-histogram scratch (lips gloss
  // thresholds, brow hair-gate percentiles). Capture thread only.
  private var meshHist = [Float](repeating: 0, count: 32)
  // R2/E degrade levers (set per frame by the processor) — see the Android
  // twins: softStep = soft-layer block size (1/2/3 — the look never disappears,
  // it only gets coarser); meshLowFx = nearest fetch + gloss/liner off (L3).
  public var softStep = 1
  public var meshLowFx = false
  // R2 shared SDF scratch (eyeliner centerline ≤41 samples + ≤10 knots;
  // lip-liner ring 60 samples) — zero per-frame allocation. Capture thread only.
  private var sdfCx = [Float](repeating: 0, count: 12)
  private var sdfCy = [Float](repeating: 0, count: 12)
  private var sdfHw = [Float](repeating: 0, count: 12)
  private var sdfX = [Float](repeating: 0, count: 64)
  private var sdfY = [Float](repeating: 0, count: 64)
  private var sdfW = [Float](repeating: 0, count: 64)

  private func lipTexForStyle() -> MakeupTexture? {
    switch lipStyle {
    case "ombre": return lipTexOmbre
    case "blurred": return lipTexBlurred
    default: return lipTexFull
    }
  }
  // Projected screen coords for the 468 mesh landmarks (capture thread only).
  private var meshXy = [Float](repeating: 0, count: 2 * MakeupMesh.landmarks)

  private var fw: CGFloat = 0
  private var fh: CGFloat = 0

  // Per-face skin-luminance reference (EMA, capture thread only). The brow
  // hair-gate and the contour/under-eye skin gates scale by this so they track the
  // actual skin lightness instead of fixed constants that over-darken / under-apply
  // on darker (or very light) skin. <0 until first sampled; the 0.68 fallback
  // reproduces the legacy hardcoded thresholds (no regression).
  private var skinLumaEma: Float = -1

  // Per-frame counter (capture thread only) driving the animated eyeshadow shimmer
  // twinkle. Incremented once per draw(); wrapped to keep the sin() argument small.
  private var frameCounter = 0

  // Reused grayscale mask scratch (flipped to top-left to match landmark space).
  private var maskData: UnsafeMutablePointer<UInt8>?
  private var maskCtx: CGContext?
  private var maskRowBytes = 0
  private var mw = 0
  private var mh = 0
  private var blurA = [UInt8]()
  private var blurB = [UInt8]()
  // #45 Region-local luma histogram scratch (32 bins) for the lightThin P85 threshold.
  private var regionHist = [Int](repeating: 0, count: FaceEffects.regionHistBins)

  // Mask-stability EMA state (1.1). Per slot: the previous frame's blended mask alpha
  // (bbox-relative, row-major) + the bbox it covered, so the new mask can be aligned to it
  // by absolute pixel and temporally blended. Reset on resize / first use. (12 = maskSlots.)
  private var emaAlpha = [[UInt8]?](repeating: nil, count: 12)
  private var emaX0 = [Int](repeating: 0, count: 12)
  private var emaY0 = [Int](repeating: 0, count: 12)
  private var emaW = [Int](repeating: 0, count: 12)
  private var emaH = [Int](repeating: 0, count: 12)
  private var emaValid = [Bool](repeating: false, count: 12)
  // Face width (234↔454) in px, set per draw() — normalizes the per-region motion gate.
  private var faceWpx: Float = 0

  deinit { maskData?.deallocate() }

  public func hasActiveEffect() -> Bool {
    return eyeColor != nil || lipstick != nil || eyeshadow != nil || blush != nil ||
      brows != nil || eyeliner != nil || contour > 0 || highlight > 0 ||
      teethWhitening > 0 || eyeBrightening > 0 || underEyeBrightening > 0 ||
      (glasses && glassesImage != nil) || (crown && crownImage != nil) ||
      (catEars && catEarsImage != nil) ||
      (sunglasses && sunglassesImage != nil) || (flowerCrown && flowerCrownImage != nil) ||
      (partyHat && partyHatImage != nil) || (bunnyEars && bunnyEarsImage != nil) ||
      (mustache && mustacheImage != nil) || (halo && haloImage != nil) ||
      Self.makeupDebugGrid // B.3: the grid must render with no product active
  }

  // MARK: - GPU makeup plan

  /// Which makeup effects the GPU stage (`MakeupGpu`) renders this frame. Everything not covered here
  /// (PNG accessories, the debug grid, and any effect whose mesh/texture isn't loaded yet or when Metal
  /// is unavailable) is still painted by the CPU pass in [draw].
  struct GpuPlan {
    var shadow = false, liner = false, brows = false, blush = false
    var contour = false, highlight = false
    var eyeColor = false, teeth = false, sclera = false, underEye = false
    var any: Bool {
      shadow || liner || brows || blush || contour || highlight || eyeColor || teeth || sclera || underEye
    }
  }

  /// Master switch (kill-switch to A/B against the legacy CPU pass).
  static var gpuMakeup = true

  /// Set when [makeupRequest] already advanced the shimmer clock this frame, so [draw] doesn't double it.
  private var gpuAdvancedFrame = false
  // Head-motion fade for the GPU makeup (own state; lipstick keeps its own).
  private var mkSpeedSmoothed: Float = 0
  private var mkGateSmoothed: Float = 1

  func gpuPlan() -> GpuPlan {
    var p = GpuPlan()
    guard Self.gpuMakeup, MakeupMaskMetal.shared != nil else { return p }
    let mesh = makeupMesh
    let meshOk = Self.meshMakeup && mesh != nil
    p.shadow = eyeshadow != nil && meshOk && mesh!.feature(MakeupMesh.featureEyeL) != nil && eyeshadowTex != nil
    p.liner = eyeliner != nil && Self.meshMakeup
    p.brows = brows != nil && meshOk && mesh!.feature(MakeupMesh.featureBrowL) != nil && browTex != nil
    p.blush = blush != nil && meshOk && mesh!.feature(MakeupMesh.featureBlushL) != nil && blushTex != nil
    p.contour = contour > 0 && meshOk && mesh!.feature(MakeupMesh.featureContour) != nil && contourTex != nil
    p.highlight = highlight > 0 && meshOk && mesh!.feature(MakeupMesh.featureHighlight) != nil && highlightTex != nil
    p.eyeColor = eyeColor != nil
    p.teeth = teethWhitening > 0
    p.sclera = eyeBrightening > 0
    p.underEye = underEyeBrightening > 0
    return p
  }



  /// True when the GPU makeup stage has something to render.
  public func hasGpuMakeup() -> Bool { gpuPlan().any }

  /// Makeup that must still be painted by the CPU pass (effects the GPU plan doesn't cover).
  private func cpuMakeupRemaining(_ g: GpuPlan) -> Bool {
    return (eyeColor != nil && !g.eyeColor) || (eyeshadow != nil && !g.shadow) || (blush != nil && !g.blush) ||
      (brows != nil && !g.brows) || (eyeliner != nil && !g.liner) ||
      (contour > 0 && !g.contour) || (highlight > 0 && !g.highlight) ||
      (teethWhitening > 0 && !g.teeth) || (eyeBrightening > 0 && !g.sclera) ||
      (underEyeBrightening > 0 && !g.underEye)
  }

  /// True when something still has to be painted by the CPU pass ([draw]): the PNG accessories, the debug
  /// grid, and any makeup effect the GPU plan can't render right now. Lipstick and the GPU-planned makeup
  /// render inside the CoreImage graph, so a look made only of those never locks/reads back the buffer.
  public func hasCpuEffect() -> Bool {
    return cpuMakeupRemaining(gpuPlan()) ||
      (glasses && glassesImage != nil) || (crown && crownImage != nil) ||
      (catEars && catEarsImage != nil) ||
      (sunglasses && sunglassesImage != nil) || (flowerCrown && flowerCrownImage != nil) ||
      (partyHat && partyHatImage != nil) || (bunnyEars && bunnyEarsImage != nil) ||
      (mustache && mustacheImage != nil) || (halo && haloImage != nil) ||
      Self.makeupDebugGrid
  }

  /// Everything the GPU lipstick stage needs for this frame, or nil when there is no
  /// lipstick / no usable mesh. Strength is faded by track confidence and extreme head
  /// pose exactly as [draw] fades the other products; the tint goes through the active
  /// LUT ([gradedTint]) so the pigment harmonises with the scene grade.
  private var lipOpSmoothed: Float = 0

  /// Is the lip landmark set plausible *relative to the face*? Fast mouth motion / extrapolation can throw the
  /// lip landmarks far off (smeared or displaced lipstick on the cheek). `aspect` = frameHeight / frameWidth
  /// (landmarks are normalized per axis). Pure geometry in face-width units, so it is pose/scale independent.
  private func lipsPlausible(_ s: FaceLandmarks.Snapshot, aspect: Float) -> Bool {
    func P(_ i: Int) -> (Float, Float) { (s.xy[2 * i], s.xy[2 * i + 1] * aspect) }
    func D(_ a: (Float, Float), _ b: (Float, Float)) -> Float { ((a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1)).squareRoot() }
    let fW = D(P(234), P(454))
    if fW < 1e-4 { return false }
    let c0 = P(61), c1 = P(291), top = P(0), bot = P(17)
    let mw = D(c0, c1) / fW, mh = D(top, bot) / fW
    if mw < 0.10 || mw > 0.8 || mh > 0.7 { return false }
    // Mouth centre must sit on the nose->chin axis, at the lower part of the face.
    let cx = (c0.0 + c1.0 + top.0 + bot.0) / 4, cy = (c0.1 + c1.1 + top.1 + bot.1) / 4
    let n = P(1), ch = P(152)
    let ax = ch.0 - n.0, ay = ch.1 - n.1
    let al2 = ax * ax + ay * ay
    if al2 < 1e-8 { return false }
    let t = ((cx - n.0) * ax + (cy - n.1) * ay) / al2
    let lat = abs((cx - n.0) * ay - (cy - n.1) * ax) / al2.squareRoot() / fW
    return t > 0.15 && t < 1.0 && lat < 0.28
  }

  private var lipLastGood: FaceLandmarks.Snapshot?
  private var lipHoldFrames = 0
  private var lipDbgFrames = 0
  private var lipSpeedSmoothed: Float = 0

  func lipstickRequest(snapshot snapIn: FaceLandmarks.Snapshot, lowFx: Bool, ageMs: Float = 0, aspect: Float = 1) -> LipstickGpu.Request? {
    // Invalid lip geometry this frame -> keep drawing the last good lips for a few frames (no hide/show blink,
    // no smear). Past the hold the lipstick fades out through the opacity smoother below.
    var snap = snapIn
    var holdPenalty: Float = 1
    if snapIn.count >= 478 {
      if lipsPlausible(snapIn, aspect: aspect) {
        lipLastGood = snapIn; lipHoldFrames = 0
      } else if let g = lipLastGood, lipHoldFrames < 6 {
        snap = g; lipHoldFrames += 1
      } else {
        holdPenalty = 0
      }
    }
    guard let c = lipstick, snap.count >= 478,
          let mesh = makeupMesh, let tex = lipTexForStyle() else { return nil }
    var cf = snap.confidence
    if snap.hasPose {
      cf *= (1 - smoothstep(50, 75, abs(snap.headYaw))) * (1 - smoothstep(40, 65, abs(snap.headPitch)))
    }
    // Stale-landmark gate. The lip mask is now rasterized on the GPU from the landmarks themselves, so it
    // follows the lips; the only remaining way to paint skin is landmarks that are badly OUT OF DATE (async
    // tracking, a skipped frame) while the HEAD moves fast. So this looks at HEAD motion only (nose tip,
    // forehead, both cheeks) — never at the lip landmarks: opening/closing the mouth while talking moves those
    // fast and must not hide the lipstick. Thresholds are tuned so ordinary head movement stays well below them while a fast
    // shake trips them, and it is a smooth fade, not an on/off switch, so it cannot flicker.
    var motionGate: Float = 1
    if let v = snap.velocity, v.count >= 2 * 478 {
      let faceWn = abs(snap.xy[2 * 454] - snap.xy[2 * 234])
      if faceWn > 1e-4 {
        var sp: Float = 0
        for a in [1, 10, 234, 454] { sp += (v[2 * a] * v[2 * a] + v[2 * a + 1] * v[2 * a + 1]).squareRoot() }
        let rawSpeed = (sp / 4) / faceWn                 // head speed, face-widths per second
        // The tracker's velocity is noisy even for a still head (device logs showed the gate flipping 1<->0 with
        // yaw/pitch ~0, making the lipstick flicker). Low-pass it so one noisy sample can't trip the gate.
        lipSpeedSmoothed += (rawSpeed - lipSpeedSmoothed) * 0.15
        let relSpeed = lipSpeedSmoothed
        let drift = relSpeed * max(ageMs, 16) / 1000     // face-widths the landmarks may trail by
        // Only a genuinely fast head shake fades the lipstick; ordinary movement / talking / a still face never does.
        motionGate = (1 - smoothstep(0.6, 1.4, drift)) * (1 - smoothstep(4.5, 8.0, relSpeed))
      }
    }
    let target = Float(lipstickOpacity) * cf * motionGate * holdPenalty
    lipDbgFrames += 1
    if lipDbgFrames % 30 == 0 {
      utdLog("[LipDbg] target=\(target) conf=\(snap.confidence) cf=\(cf) motionGate=\(motionGate) hold=\(holdPenalty) holdFrames=\(lipHoldFrames) smoothed=\(lipOpSmoothed) ageMs=\(ageMs) yaw=\(snap.headYaw) pitch=\(snap.headPitch)")
    }
    // Temporal hysteresis: instant attack, slow release (~8 frames). A single noisy frame (confidence dip,
    // velocity spike, pout) can no longer blink the lipstick off and on — it only dips a little.
    let op: Float = target >= lipOpSmoothed
      ? lipOpSmoothed + (target - lipOpSmoothed) * 0.4                      // ease back in after a fast move
      : lipOpSmoothed + (target - lipOpSmoothed) * (motionGate < 0.99 ? 0.5 : 0.12) // fast out on motion, slow on noise
    lipOpSmoothed = op
    if op <= 0.004 { if target <= 0.004 { lipOpSmoothed = 0 }; return nil }
    let (r, g, b) = rgb(gradedTint(c))
    return LipstickGpu.Request(
      snapshot: snap, mesh: mesh, texture: tex, tint: (r, g, b), opacity: op,
      finish: lipFinish, style: lipStyle, lowFx: lowFx)
  }

  public func draw(into pixelBuffer: CVPixelBuffer, snapshot snap: FaceLandmarks.Snapshot) {
    // Advance the shimmer clock first — before any early return — so a momentary
    // track loss doesn't freeze the twinkle and make it stutter on re-acquire.
    if gpuAdvancedFrame { gpuAdvancedFrame = false } else { frameCounter = (frameCounter &+ 1) % 100000 }
    guard snap.count >= 478 else { return }
    let gp = gpuPlan()
    let cpuMakeup = cpuMakeupRemaining(gp)
    // #98 Snapshot the nine accessory flag/image pairs ONCE, up front — the anyAccessory
    // gate and drawAccessories both read this snapshot, never the fields. On iOS the draw
    // twin is already synced per-frame under the processor lock (no mid-frame writes reach
    // this instance), so this is a structural MIRROR of Android AccessorySnap, not a race fix.
    let acc = AccessorySnap(
      glasses: glasses ? glassesImage : nil,
      crown: crown ? crownImage : nil,
      catEars: catEars ? catEarsImage : nil,
      sunglasses: sunglasses ? sunglassesImage : nil,
      flowerCrown: flowerCrown ? flowerCrownImage : nil,
      partyHat: partyHat ? partyHatImage : nil,
      bunnyEars: bunnyEars ? bunnyEarsImage : nil,
      mustache: mustache ? mustacheImage : nil,
      halo: halo ? haloImage : nil)
    CVPixelBufferLockBaseAddress(pixelBuffer, [])
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
    let w = CVPixelBufferGetWidth(pixelBuffer)
    let h = CVPixelBufferGetHeight(pixelBuffer)
    guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
    let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
    ensureMask(w, h)
    guard maskData != nil else { return }
    fw = CGFloat(w); fh = CGFloat(h)
    // Face width for the mask-EMA motion gate (1.1).
    do { let l = pt(snap, 234), r = pt(snap, 454); faceWpx = Float(hypot(r.x - l.x, r.y - l.y)) }
    let px = base.assumingMemoryBound(to: UInt8.self)

    // Fade overlay strength by the track confidence so a momentary loss eases the
    // makeup out (the snapshot coasts on the last good landmarks), and by an
    // extreme-head-pose gate so makeup fades at big turn/nod angles where the
    // landmark masks smear (sign-robust — uses yaw/pitch magnitude only).
    var cf = snap.confidence
    if snap.hasPose {
      cf *= (1 - smoothstep(50, 75, abs(snap.headYaw))) * (1 - smoothstep(40, 65, abs(snap.headPitch)))
    }
    if cf <= 0 { return }

    // Sample the face's skin lightness so the luminance gates below adapt to it (CPU effects only —
    // the GPU stage measures its own skin reference).
    if cpuMakeup { updateSkinLuma(px, rowBytes, w, h, snap) }

    // Sculpt first (base dodge/burn), then makeup layers composite over it.
    if contour > 0 && !gp.contour { drawContour(px, rowBytes, w, h, snap, Float(contour) * cf) }
    if highlight > 0 && !gp.highlight { drawHighlight(px, rowBytes, w, h, snap, Float(highlight) * cf) }
    // E.3: at degrade L4 the soft layers (eyeshadow/blush) shed entirely —
    // lips/liner/brows carry the look (never a fallback to the legacy renderer).
    // Batch E: tints graded through the active LUT (tintGrader) so pigments
    // harmonize with the scene grade. MIRROR Android draw() dispatch.
    if let c = eyeshadow, !gp.shadow { drawEyeshadow(px, rowBytes, w, h, snap, gradedTint(c), Float(eyeshadowOpacity) * cf) }
    if let c = eyeliner, !gp.liner { drawEyeliner(px, rowBytes, w, h, snap, gradedTint(c), Float(eyelinerOpacity) * cf) }
    if let c = brows, !gp.brows { drawBrows(px, rowBytes, w, h, snap, gradedTint(c), Float(browOpacity) * cf) }
    if let c = blush, !gp.blush { drawBlush(px, rowBytes, w, h, snap, gradedTint(c), Float(blushOpacity) * cf) }
    // Lipstick is NOT drawn here any more: it runs on the GPU as a CoreImage stage
    // (LipstickGpu), fed by lipstickRequest(). Nothing for the CPU pass to do.
    if let c = eyeColor, !gp.eyeColor { drawEyeColor(px, rowBytes, w, h, snap, gradedTint(c), Float(eyeColorOpacity) * cf) }
    if teethWhitening > 0 && !gp.teeth { drawTeethWhiten(px, rowBytes, w, h, snap, Float(teethWhitening) * cf) }
    if eyeBrightening > 0 && !gp.sclera { drawEyeBrighten(px, rowBytes, w, h, snap, Float(eyeBrightening) * cf) }
    if underEyeBrightening > 0 && !gp.underEye { drawUnderEye(px, rowBytes, w, h, snap, Float(underEyeBrightening) * cf) }

    // B.3 debug grid: the UV checker warped by the live mesh — the on-device
    // shape-correctness check (diagnostics overlay; plain sRGB alpha-over).
    if Self.makeupDebugGrid { drawDebugGrid(px, rowBytes, w, h, snap) }

    if acc.any { drawAccessories(base, rowBytes, w, h, snap, acc, cf) }
  }

  /// Batch E: grade one product tint through [tintGrader] (identity when nil).
  /// MIRROR Android `gradedTint`.
  private func gradedTint(_ c: UIColor) -> UIColor {
    guard let grade = tintGrader else { return c }
    var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
    guard c.getRed(&r, green: &g, blue: &b, alpha: &a) else { return c }
    let out = grade(Float(r), Float(g), Float(b))
    return UIColor(red: CGFloat(out.0), green: CGFloat(out.1), blue: CGFloat(out.2), alpha: a)
  }

  /// B.3 diagnostics: renders the debug-grid texture over the full aperture-free
  /// mesh with plain sRGB alpha-over — proves the landmark→UV→triangle mapping
  /// on device (grid lines must hug lip/eye/brow contours through smile, open
  /// mouth, blink and yaw) before any realism work sits on it. MIRROR Android.
  private func drawDebugGrid(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                             _ snap: FaceLandmarks.Snapshot) {
    guard let mesh = makeupMesh, let tex = makeupDebugTex else { return }
    MeshRaster.project(snap.xy, w, h, into: &meshXy)
    MeshRaster.rasterize(screenXy: meshXy, uv: mesh.uv, tris: mesh.tris, subset: nil, w: w, h: h) { x, y, u, v in
      let c = MeshRaster.bilinearFetchRgba(tex, u, v)
      if c.a > 0 {
        let p = y * rowBytes + x * 4
        // BGRA byte order (matches every per-pixel writer in this file).
        let b0 = Int(px[p]), g0 = Int(px[p + 1]), r0 = Int(px[p + 2])
        px[p] = UInt8(b0 + ((c.b - b0) * c.a) / 255)
        px[p + 1] = UInt8(g0 + ((c.g - g0) * c.a) / 255)
        px[p + 2] = UInt8(r0 + ((c.r - r0) * c.a) / 255)
      }
    }
  }

  // MARK: - geometry / shared math

  private func pt(_ snap: FaceLandmarks.Snapshot, _ idx: Int) -> CGPoint {
    CGPoint(x: CGFloat(snap.xy[2 * idx]) * fw, y: CGFloat(snap.xy[2 * idx + 1]) * fh)
  }

  private func rgb(_ c: UIColor) -> (Float, Float, Float) {
    var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
    c.getRed(&r, green: &g, blue: &b, alpha: &a)
    return (Float(r), Float(g), Float(b))
  }

  private func lum(_ r: Float, _ g: Float, _ b: Float) -> Float { 0.30 * r + 0.59 * g + 0.11 * b }

  /// Mean luminance of the face's skin, EMA-smoothed. Sampled from reliable
  /// mid-face landmarks against the same buffer the gates read.
  private func updateSkinLuma(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                              _ snap: FaceLandmarks.Snapshot) {
    var sum: Float = 0, cnt = 0
    for idx in Self.skinSample {
      let q = pt(snap, idx)
      // #12 bilinear (2×2) sample at the sub-pixel landmark instead of one nearest pixel, so a
      // pore / specular fleck can't make skinRef jump (it gates brows/contour/blush/shimmer/
      // under-eye). MIRROR of Android updateSkinLuma.
      let fx = Float(q.x) - 0.5, fy = Float(q.y) - 0.5
      if fx < -1 || fx > Float(w) || fy < -1 || fy > Float(h) { continue }
      let x0 = Int(floor(fx)), y0 = Int(floor(fy))
      let tx = fx - Float(x0), ty = fy - Float(y0)
      let l00 = lumAt(px, rowBytes, w, h, x0, y0), l10 = lumAt(px, rowBytes, w, h, x0 + 1, y0)
      let l01 = lumAt(px, rowBytes, w, h, x0, y0 + 1), l11 = lumAt(px, rowBytes, w, h, x0 + 1, y0 + 1)
      let yTop = l00 + (l10 - l00) * tx, yBot = l01 + (l11 - l01) * tx
      let y = yTop + (yBot - yTop) * ty
      if y < 0.04 || y > 0.99 { continue }
      sum += y; cnt += 1
    }
    if cnt < 3 { return }
    let m = sum / Float(cnt)
    skinLumaEma = skinLumaEma < 0 ? m : skinLumaEma * 0.85 + m * 0.15
  }

  /// Luma of the (clamped) BGRA pixel at [x],[y] — the bilinear corner fetch for updateSkinLuma.
  private func lumAt(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                     _ x: Int, _ y: Int) -> Float {
    let xx = min(max(x, 0), w - 1), yy = min(max(y, 0), h - 1)
    let p = yy * rowBytes + xx * 4
    return lum(Float(px[p + 2]) / 255, Float(px[p + 1]) / 255, Float(px[p]) / 255)
  }

  /// Skin-luminance reference for the relative gates; the 0.68 fallback makes the
  /// scaled thresholds match the original hardcoded constants.
  private func skinRef() -> Float { skinLumaEma > 0 ? skinLumaEma : 0.68 }

  /// Light-aware opacity factor (1 → ~0.7): thins makeup over the face's own
  /// catch-lights (pixels brighter than the skin reference) so highlights read
  /// through the pigment instead of being painted flat (cheap relighting). On/below
  /// the skin tone it's 1, so flat-lit faces are unchanged.
  /// #45: the old [ref*1.05, ref*1.45] window with a 0.4 floor sat squarely in the
  /// DIFFUSE range on deeper skin (ref≈0.25 → band 0.26–0.36), so lighter-than-skin
  /// lips/lids (physiologically common) were thinned up to 60% — a systematic
  /// demographic bias. Now the floor is 0.7 (thin at most 30%) and the threshold is
  /// region-local when the caller measured one: max(ref*1.15, `regionP85`), where
  /// regionP85 is the region's approximate 85th-percentile luma (see `maskP85`), so
  /// only the region's own bright outliers — actual catch-lights — are thinned.
  /// Callers that pass no P85 (<0) keep the skin-relative floor. MIRROR of Android.
  private func lightThin(_ y: Float, _ regionP85: Float = -1) -> Float {
    let ref = skinRef()
    let lo = max(ref * 1.15, regionP85)
    return 1 - 0.3 * smoothstep(lo, lo + ref * 0.40, y)
  }

  /// #44/R4 Face-relative geometry: radii/feathers/stroke widths that must track the
  /// FACE scale by `faceWpx` (the 234↔454 cheek width, set each `draw`) instead of the
  /// frame width. kFace = 2·kFrame keeps typical selfie framing (face ≈ half the frame
  /// wide) pixel-identical while small/distant faces stop getting quarter-face blush
  /// discs and eye-sized corner dabs. Falls back to the legacy fw basis if faceWpx is
  /// unset. Existing floors (max / +constant) stay at every call site. MIRROR of Android.
  private func faceScale(_ kFace: Float, _ kFrame: Float) -> Float {
    faceWpx > 0 ? faceWpx * kFace : Float(fw) * kFrame
  }
  private func clamp01(_ v: Float) -> Float { min(1, max(0, v)) }
  private func to8(_ v: Float) -> UInt8 { UInt8(max(0, min(255, Int(v * 255 + 0.5)))) }

  private func smoothstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
    if e0 == e1 { return x < e0 ? 0 : 1 }
    let t = min(1, max(0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)
  }

  private func softLight(_ a: Float, _ b: Float) -> Float {
    b < 0.5 ? 2 * a * b + a * a * (1 - 2 * b) : a.squareRoot() * (2 * b - 1) + 2 * a * (1 - b)
  }

  // MARK: - linear-light compositing (2.1)
  // Makeup blends are physically a light interaction, but the buffer is sRGB
  // (gamma-encoded). Running Soft-Light/Multiply/screen/Color directly on the
  // encoded bytes darkens/dirties mid-tone composites. When `linearBlend` is on the
  // composite operators decode to linear light (Rec.709 luma for the Color blend),
  // blend + alpha-lerp there, then re-encode. DEFAULT OFF: it shifts every product
  // and REQUIRES on-device re-tuning of the per-product opacities. MIRROR of Android
  // — keep the transfer constants and Rec.709 weights identical.

  private func lum709(_ r: Float, _ g: Float, _ b: Float) -> Float { 0.2126 * r + 0.7152 * g + 0.0722 * b }

  /// Rec.601 (sRGB working space) or Rec.709 (linear working space) luma.
  private func lumOf(_ r: Float, _ g: Float, _ b: Float, _ linear: Bool) -> Float {
    linear ? lum709(r, g, b) : lum(r, g, b)
  }

  /// sRGB(0..1) → linear-light, exact IEC 61966-2-1 transfer (table builder).
  private static func s2lExact(_ v: Float) -> Float {
    let c = min(1, max(0, v))
    return c <= 0.04045 ? c / 12.92 : powf((c + 0.055) / 1.055, 2.4)
  }

  /// linear-light → sRGB(0..1), exact transfer (table builder).
  private static func l2sExact(_ v: Float) -> Float {
    let c = min(1, max(0, v))
    return c <= 0.0031308 ? c * 12.92 : 1.055 * powf(c, 1.0 / 2.4) - 0.055
  }

  // 12-bit quantized sRGB↔linear tables — drop-in fast path for the exact transfer
  // (≤1 LSB after byte rounding; replaces per-pixel pow). Index = round(v·4096).
  // MIRROR of Android — quantization convention must stay identical.
  private let s2lTab: [Float] = (0...4096).map { FaceEffects.s2lExact(Float($0) / 4096) }
  private let l2sTab: [Float] = (0...4096).map { FaceEffects.l2sExact(Float($0) / 4096) }

  private func s2l(_ v: Float) -> Float { s2lTab[Int(clamp01(v) * 4096 + 0.5)] }
  private func l2s(_ v: Float) -> Float { l2sTab[Int(clamp01(v) * 4096 + 0.5)] }

  /// Soft-Light pigment `p` over base `b` at coverage `a`; linear when `linearBlend`.
  private func cSoftLight(_ b: Float, _ p: Float, _ a: Float) -> Float {
    if Self.linearBlend { let lb = s2l(b); return l2s(lb + (softLight(lb, s2l(p)) - lb) * a) }
    return b + (softLight(b, p) - b) * a
  }

  /// Multiply pigment `p` over base `b` at coverage `a`; linear when `linearBlend`.
  private func cMultiply(_ b: Float, _ p: Float, _ a: Float) -> Float {
    if Self.linearBlend { let lb = s2l(b); return l2s(lb + (lb * s2l(p) - lb) * a) }
    return b + (b * p - b) * a
  }

  /// Screen-add highlight amount `g` (0..1) onto `b`; linear when `linearBlend`.
  private func cScreenAdd(_ b: Float, _ g: Float) -> Float {
    if Self.linearBlend { let lb = s2l(b); return l2s(lb + g * (1 - lb)) }
    return b + g * (1 - b)
  }

  /// Cheap integer hash → [0,1) for the eyeshadow flake field. Bit-identical to the
  /// Android Int mirror (Swift `*` traps on overflow, so mix in UInt32 with `&*`).
  private func hash01(_ cx: Int, _ cy: Int, _ salt: Int) -> Float {
    var n = UInt32(truncatingIfNeeded: cx &* 1973 &+ cy &* 9277 &+ salt &* 26699) & 0x7fffffff
    n = (n ^ (n >> 13)) &* 1274126177
    n = n ^ (n >> 16)
    return Float((n >> 8) & 0xFFFF) / 65536.0
  }

  /// Smoothstep-weighted bilinear value noise over the integer hash01 lattice (salt 7). The
  /// continuous bilerp + material multiplier are parity-locked; the lattice hash is the shared
  /// shimmer hash. MIRROR Android.
  private func valNoise(_ x: Float, _ y: Float) -> Float {
    let x0 = Int(floor(x)), y0 = Int(floor(y))
    let fx = x - Float(x0), fy = y - Float(y0)
    let sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy)
    let n00 = hash01(x0, y0, 7), n10 = hash01(x0 + 1, y0, 7)
    let n01 = hash01(x0, y0 + 1, 7), n11 = hash01(x0 + 1, y0 + 1, 7)
    let a = n00 + (n10 - n00) * sx, b = n01 + (n11 - n01) * sx
    return a + (b - a) * sy
  }

  /// Box-UV procedural eyeshadow material (2.3 bootstrap): a subtle lid-anchored powder texture
  /// in lid-local UV. Returns a pigment-density multiplier ~1.0. **Swap point:** replace the body
  /// with an authored canonical-UV texture fetch (sample a PNG at u,v). MIRROR Android.
  private func sampleEyeMaterial(_ u: Float, _ v: Float) -> Float {
    // Two octaves (2026-07-05 round-2): the single-octave lattice read as smooth
    // blotches, not pressed powder. Weights sum to 1 (range preserved); offsets
    // decorrelate the lattices. MIRROR of Android byte-for-byte (shared hash lattice).
    let n = 0.65 * valNoise(u * Self.eyeMaterialFreq, v * Self.eyeMaterialFreq) +
      0.35 * valNoise(u * Self.eyeMaterialFreq * 2.7 + 11.3, v * Self.eyeMaterialFreq * 2.7 + 7.1)
    return max(0, 1 + Self.eyeMaterialW * (n - 0.5) * 2)
  }

  /// Bin-center luma at cumulative `frac` of a luma histogram (2.6 tone-even percentile).
  private func percentile(_ hist: [Int], _ total: Int, _ frac: Float) -> Float {
    let target = frac * Float(total)
    var cum = 0
    for i in 0..<hist.count { cum += hist[i]; if Float(cum) >= target { return (Float(i) + 0.5) / Float(hist.count) } }
    return 1
  }

  /// Canonical-target remap of `y` from [pLo,pHi] → [tLo,tHi], clamped (2.6). MIRROR Android +
  /// the toneEvenMap parity contract.
  private func toneEvenMap(_ y: Float, _ pLo: Float, _ pHi: Float, _ tLo: Float, _ tHi: Float) -> Float {
    if pHi - pLo < 1e-3 { return y }
    let t = min(1, max(0, (y - pLo) / (pHi - pLo)))
    return tLo + t * (tHi - tLo)
  }

  /// Per-pixel luma scale toward the evened target, blended by `w` (2.6). MIRROR Android.
  private func toneEvenScale(_ y: Float, _ pLo: Float, _ pHi: Float, _ tLo: Float, _ tHi: Float, _ w: Float) -> Float {
    if y < 1e-3 { return 1 }
    let s = toneEvenMap(y, pLo, pHi, tLo, tHi) / y
    return 1 + (s - 1) * w
  }

  /// W3C "Color" blend: set `c` to luminance `l`, keeping its hue+saturation.
  private func setLum(_ c: inout [Float], _ l: Float, _ linear: Bool = false) {
    let d = l - lumOf(c[0], c[1], c[2], linear)
    c[0] += d; c[1] += d; c[2] += d
    let cl = lumOf(c[0], c[1], c[2], linear)
    let n = min(c[0], min(c[1], c[2]))
    let x = max(c[0], max(c[1], c[2]))
    if n < 0 {
      let den = cl - n
      if den > 1e-6 {
        c[0] = cl + (c[0] - cl) * cl / den
        c[1] = cl + (c[1] - cl) * cl / den
        c[2] = cl + (c[2] - cl) * cl / den
      }
    }
    if x > 1 {
      let den = x - cl
      if den > 1e-6 {
        let k = 1 - cl
        c[0] = cl + (c[0] - cl) * k / den
        c[1] = cl + (c[1] - cl) * k / den
        c[2] = cl + (c[2] - cl) * k / den
      }
    }
  }

  /// Iris saturation re-anchor (2.7): `setLum`'s ClipColor desaturates the iris on
  /// bright (catch-light) pixels and makes chroma depend on baseline luma. Restore
  /// chroma toward the target color's saturation by scaling the iso-luminance chroma
  /// vector `(c−y)` (hue-preserving). Only boosts (k≥1 ⇒ no regression where setLum
  /// kept saturation), bounded by `irisSatCap` + a [0,1] headroom guard (no re-clip).
  /// MIRROR of Android.
  private func reanchorSat(_ c: inout [Float], _ tr: Float, _ tg: Float, _ tb: Float, _ y: Float, _ linear: Bool = false) {
    let tl = lumOf(tr, tg, tb, linear)
    let tcr = tr - tl, tcg = tg - tl, tcb = tb - tl
    let tChroma = (tcr * tcr + tcg * tcg + tcb * tcb).squareRoot()
    if tChroma < 1e-4 { return } // achromatic target → nothing to restore
    let cr = c[0] - y, cg = c[1] - y, cb = c[2] - y
    let cChroma = (cr * cr + cg * cg + cb * cb).squareRoot()
    if cChroma < 1e-5 { return } // fully gray (e.g. white catch-light) → leave it
    var k = tChroma / cChroma
    if k < 1 { return } // never reduce saturation
    k = min(k, Self.irisSatCap)
    let cmax = max(c[0], max(c[1], c[2]))
    let cmin = min(c[0], min(c[1], c[2]))
    var kRoom = k
    if cmax > y { kRoom = min(kRoom, (1 - y) / (cmax - y)) }
    if cmin < y { kRoom = min(kRoom, y / (y - cmin)) }
    k = max(1, kRoom)
    c[0] = y + cr * k; c[1] = y + cg * k; c[2] = y + cb * k
  }

  // MARK: - masking

  private struct Bbox { let x0: Int; let y0: Int; let w: Int; let h: Int }

  private func bbox(_ pts: [CGPoint], pad: CGFloat, _ w: Int, _ h: Int) -> Bbox? {
    var minx = CGFloat.greatestFiniteMagnitude, miny = CGFloat.greatestFiniteMagnitude
    var maxx = -CGFloat.greatestFiniteMagnitude, maxy = -CGFloat.greatestFiniteMagnitude
    for p in pts {
      minx = min(minx, p.x); maxx = max(maxx, p.x)
      miny = min(miny, p.y); maxy = max(maxy, p.y)
    }
    let x0 = max(0, min(w - 1, Int(minx - pad)))
    let y0 = max(0, min(h - 1, Int(miny - pad)))
    let x1 = max(1, min(w, Int(maxx + pad) + 1))
    let y1 = max(1, min(h, Int(maxy + pad) + 1))
    if x1 <= x0 || y1 <= y0 { return nil }
    return Bbox(x0: x0, y0: y0, w: x1 - x0, h: y1 - y0)
  }

  private func ensureMask(_ w: Int, _ h: Int) {
    if mw == w && mh == h && maskCtx != nil { return }
    maskData?.deallocate()
    let rb = (w + 15) & ~15
    let data = UnsafeMutablePointer<UInt8>.allocate(capacity: rb * h)
    data.initialize(repeating: 0, count: rb * h)
    guard let ctx = CGContext(data: data, width: w, height: h, bitsPerComponent: 8,
                              bytesPerRow: rb, space: CGColorSpaceCreateDeviceGray(),
                              bitmapInfo: CGImageAlphaInfo.none.rawValue) else {
      data.deallocate(); maskData = nil; maskCtx = nil; return
    }
    ctx.translateBy(x: 0, y: CGFloat(h)) // flip to top-left (matches landmarks)
    ctx.scaleBy(x: 1, y: -1)
    ctx.setAllowsAntialiasing(true)
    maskData = data; maskCtx = ctx; maskRowBytes = rb; mw = w; mh = h
    for i in 0..<emaValid.count { emaValid[i] = false } // mask EMA history invalid after a resize
  }

  private func addRing(_ p: CGMutablePath, _ snap: FaceLandmarks.Snapshot, _ idx: [Int]) {
    let raw = idx.map { pt(snap, $0) }
    let pts = Self.contourSmooth ? smoothRing(raw) : raw
    for (i, q) in pts.enumerated() {
      if i == 0 { p.move(to: q) } else { p.addLine(to: q) }
    }
    p.closeSubpath()
  }

  /// Closed-loop centripetal Catmull-Rom (α=0.5) densifier — MIRROR of Android smoothRing. Emits
  /// `contourSeg` interpolated points per landmark edge so the sparse makeup polygons (lips / eyes
  /// / eyeshadow / brows) render as smooth curves, not faceted chords. Both platforms feed identical
  /// pt()-scaled landmarks so the curves match. Returns `pts` unchanged if it has < 4 points.
  private func smoothRing(_ pts: [CGPoint]) -> [CGPoint] {
    let n = pts.count
    if n < 4 { return pts }
    let seg = Self.contourSeg
    var out = [CGPoint](); out.reserveCapacity(n * seg)
    for i in 0..<n {
      let p0 = pts[(i - 1 + n) % n], p1 = pts[i], p2 = pts[(i + 1) % n], p3 = pts[(i + 2) % n]
      let t0: CGFloat = 0
      let t1 = t0 + knot(p0, p1), t2 = t1 + knot(p1, p2), t3 = t2 + knot(p2, p3)
      if t2 - t1 < 1e-4 { out.append(p1); continue }
      for s in 0..<seg {
        let t = t1 + (t2 - t1) * (CGFloat(s) / CGFloat(seg))
        let a1 = bary(p0, p1, t0, t1, t), a2 = bary(p1, p2, t1, t2, t), a3 = bary(p2, p3, t2, t3, t)
        let b1 = bary(a1, a2, t0, t2, t), b2 = bary(a2, a3, t1, t3, t)
        out.append(bary(b1, b2, t1, t2, t))
      }
    }
    return out
  }

  /// α=0.5 (centripetal) knot spacing = √|b−a|, floored so coincident points don't divide by ~0.
  private func knot(_ a: CGPoint, _ b: CGPoint) -> CGFloat {
    return max(1e-3, hypot(b.x - a.x, b.y - a.y).squareRoot())
  }

  /// Linear interpolate a→b by the knot parameter t in [ta,tb] (returns b if the span ~0).
  private func bary(_ a: CGPoint, _ b: CGPoint, _ ta: CGFloat, _ tb: CGFloat, _ t: CGFloat) -> CGPoint {
    let d = tb - ta
    if d < 1e-6 { return b }
    let wgt = (t - ta) / d
    return CGPoint(x: a.x + (b.x - a.x) * wgt, y: a.y + (b.y - a.y) * wgt)
  }

  /// Rasterizes `build`'s white path into the mask context over `bb`, then box-
  /// blurs by `feather` so the alpha edge is soft.
  private func rasterMask(_ build: (CGContext) -> Void, feather: Int, _ bb: Bbox, slot: Int = -1) {
    guard let ctx = maskCtx, let data = maskData else { return }
    for y in bb.y0..<(bb.y0 + bb.h) { memset(data + y * maskRowBytes + bb.x0, 0, bb.w) }
    ctx.saveGState()
    ctx.setFillColor(gray: 1, alpha: 1)
    build(ctx)
    ctx.restoreGState()
    if feather > 0 { boxBlur(bb, radius: feather) }
    if slot >= 0 { stabilizeMask(slot, bb) }
  }

  /// Temporally smooths the just-rasterized `slot` mask (alpha in `maskData` over `bb`,
  /// absolute coords) against the previous frame to kill still-face edge crawl (1.1).
  /// Motion-gated: when the region moves perceptibly the new mask passes through unchanged,
  /// so it never ghosts during motion. The blended alpha is stored as the next frame's
  /// history. MIRROR of Android `stabilizeMask`.
  private func stabilizeMask(_ slot: Int, _ bb: Bbox) {
    guard Self.maskEMA, !trackingSync, let md = maskData else { return }
    let n = bb.w * bb.h
    var alpha: Float = 1
    if emaValid[slot] && faceWpx > 1 {
      let pcx = Float(emaX0[slot]) + Float(emaW[slot]) * 0.5
      let pcy = Float(emaY0[slot]) + Float(emaH[slot]) * 0.5
      let ccx = Float(bb.x0) + Float(bb.w) * 0.5
      let ccy = Float(bb.y0) + Float(bb.h) * 0.5
      let move = ((ccx - pcx) * (ccx - pcx) + (ccy - pcy) * (ccy - pcy)).squareRoot()
      let sizeChg = Float(abs(bb.w - emaW[slot]) + abs(bb.h - emaH[slot]))
      let m = (move + sizeChg) / faceWpx
      alpha = Self.maskEmaAlpha + (1 - Self.maskEmaAlpha) * smoothstep(Self.maskMoveLo, Self.maskMoveHi, m)
    }
    if alpha < 0.999, let prev = emaAlpha[slot] {
      let px0 = emaX0[slot], py0 = emaY0[slot], pw = emaW[slot], ph = emaH[slot]
      let ib = 1 - alpha
      for yy in 0..<bb.h {
        let ry = (bb.y0 + yy) - py0
        let drow = (bb.y0 + yy) * maskRowBytes + bb.x0
        for xx in 0..<bb.w {
          let cur = Float(md[drow + xx])
          var pv = cur
          if ry >= 0 && ry < ph {
            let rx = (bb.x0 + xx) - px0
            if rx >= 0 && rx < pw { pv = Float(prev[ry * pw + rx]) }
          }
          md[drow + xx] = UInt8(max(0, min(255, Int(alpha * cur + ib * pv + 0.5))))
        }
      }
    }
    // Store the (now blended) alpha as the previous frame for next time.
    // #71 Reuse the per-slot history buffer (grow-only, like Android) instead of
    // allocating a fresh [UInt8] per region per frame. Detach it from the slot first
    // so the in-place writes can't trigger a copy-on-write clone; the blend above
    // already consumed it as `prev`, so overwriting is safe here.
    var buf = emaAlpha[slot] ?? []
    emaAlpha[slot] = nil
    if buf.count < n { buf = [UInt8](repeating: 0, count: n) }
    for yy in 0..<bb.h {
      let srow = (bb.y0 + yy) * maskRowBytes + bb.x0
      let drow = yy * bb.w
      for xx in 0..<bb.w { buf[drow + xx] = md[srow + xx] }
    }
    emaAlpha[slot] = buf
    emaX0[slot] = bb.x0; emaY0[slot] = bb.y0; emaW[slot] = bb.w; emaH[slot] = bb.h
    emaValid[slot] = true
  }

  private func boxBlur(_ bb: Bbox, radius: Int) {
    guard radius > 0, let m = maskData else { return }
    let bw = bb.w, bh = bb.h, n = bw * bh
    if blurA.count < n { blurA = [UInt8](repeating: 0, count: n); blurB = [UInt8](repeating: 0, count: n) }
    blurA.withUnsafeMutableBufferPointer { A in
      blurB.withUnsafeMutableBufferPointer { B in
        for y in 0..<bh {
          let s = (bb.y0 + y) * maskRowBytes + bb.x0
          for x in 0..<bw { A[y * bw + x] = m[s + x] }
        }
        // #78 Sliding-window accumulator: add the pixel entering the window, subtract the
        // one leaving — O(1) per pixel instead of the O(radius) inner rescan. The clamped
        // count divisor keeps edge averages identical to the old loops.
        for y in 0..<bh {
          let row = y * bw
          var sum = 0, cnt = 0
          var k = 0
          while k <= min(radius, bw - 1) { sum += Int(A[row + k]); cnt += 1; k += 1 }
          for x in 0..<bw {
            B[row + x] = UInt8(sum / cnt)
            let add = x + radius + 1
            if add < bw { sum += Int(A[row + add]); cnt += 1 }
            let rem = x - radius
            if rem >= 0 { sum -= Int(A[row + rem]); cnt -= 1 }
          }
        }
        for x in 0..<bw {
          var sum = 0, cnt = 0
          var k = 0
          while k <= min(radius, bh - 1) { sum += Int(B[k * bw + x]); cnt += 1; k += 1 }
          for y in 0..<bh {
            A[y * bw + x] = UInt8(sum / cnt)
            let add = y + radius + 1
            if add < bh { sum += Int(B[add * bw + x]); cnt += 1 }
            let rem = y - radius
            if rem >= 0 { sum -= Int(B[rem * bw + x]); cnt -= 1 }
          }
        }
        for y in 0..<bh {
          let d = (bb.y0 + y) * maskRowBytes + bb.x0
          for x in 0..<bw { m[d + x] = A[y * bw + x] }
        }
      }
    }
  }

  /// #45 Region-local brightness reference: approximate 85th-percentile luma of the
  /// just-rasterized region (pixels with mask alpha > 0 inside `bb`) via a cheap 32-bin
  /// histogram over the frame. Feeds `lightThin`'s threshold so the catch-light gate keys
  /// off the region's own tonal range instead of the mid-face skin EMA. Returns -1 when
  /// the region is empty (lightThin then keeps its skin-relative floor). MIRROR of Android.
  private func maskP85(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ bb: Bbox) -> Float {
    guard let md = maskData else { return -1 }
    for i in 0..<regionHist.count { regionHist[i] = 0 }
    var total = 0
    for yy in 0..<bb.h {
      let mrow = (bb.y0 + yy) * maskRowBytes + bb.x0
      let prow = (bb.y0 + yy) * rowBytes + bb.x0 * 4
      for xx in 0..<bb.w {
        if md[mrow + xx] == 0 { continue }
        let p = prow + xx * 4
        let y = lum(Float(px[p + 2]) / 255, Float(px[p + 1]) / 255, Float(px[p]) / 255)
        var bin = Int(y * Float(Self.regionHistBins - 1))
        if bin < 0 { bin = 0 } else if bin >= Self.regionHistBins { bin = Self.regionHistBins - 1 }
        regionHist[bin] += 1; total += 1
      }
    }
    return total > 0 ? percentile(regionHist, total, 0.85) : -1
  }

  // MARK: - effects

  /// Coverage-weighted luma-histogram percentile → byte value (bin centers).
  /// Feeds the gloss thresholds (P70/P95 of the ORIGINAL lip pixels).
  private func histPercentileByte(_ hist: [Float], _ total: Float, _ q: Float) -> Float {
    let target = total * q
    var acc: Float = 0
    for i in 0..<hist.count {
      acc += hist[i]
      if acc >= target { return Float(i) * 8 + 4 }
    }
    return 252
  }

  private func drawEyeColor(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                            _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float) {
    drawOneIris(px, rowBytes, w, h, snap, color, op * eyeVisibleGate(snap, Self.ear0, Self.ear1), Self.iris0Center, Self.iris0Ring, Self.eyeRing0, Self.ear0, snap.blinkRight, Self.slotIris0)
    drawOneIris(px, rowBytes, w, h, snap, color, op * eyeVisibleGate(snap, Self.ear1, Self.ear0), Self.iris1Center, Self.iris1Ring, Self.eyeRing1, Self.ear1, snap.blinkLeft, Self.slotIris1)
  }

  private func drawOneIris(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                           _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float,
                           _ center: Int, _ ring: [Int], _ eyeRing: [Int], _ ear: [Int], _ blink: Float, _ slot: Int) {
    let cpt = pt(snap, center)
    var rr: CGFloat = 0
    for id in ring { let e = pt(snap, id); rr += hypot(e.x - cpt.x, e.y - cpt.y) }
    rr /= CGFloat(ring.count)
    if rr < 2 { return }
    let gate = eyeOpenGate(snap, ear, blink) * op // fade out on blink
    if gate <= 0 { return }
    let R = Float(rr), pupilR = 0.42 * R
    let pad = rr * 1.25
    guard let bb = bbox([CGPoint(x: cpt.x - pad, y: cpt.y - pad), CGPoint(x: cpt.x + pad, y: cpt.y + pad)],
                        pad: 0, w, h), let md = maskData else { return }
    rasterMask({ ctx in ctx.addPath(self.path(snap, eyeRing)); ctx.fillPath() }, feather: Int(R * 0.12), bb, slot: slot)
    let (tr, tg, tb) = rgb(color)
    // Linear-light target (2.1): decoded once per eye; used only when linearBlend.
    let ltr = s2l(tr), ltg = s2l(tg), ltb = s2l(tb)
    var c = [Float](repeating: 0, count: 3)
    let cx = Float(cpt.x), cy = Float(cpt.y)
    for yy in 0..<bb.h {
      let py = bb.y0 + yy
      for xx in 0..<bb.w {
        let eyeA = Float(md[py * maskRowBytes + bb.x0 + xx]) / 255
        if eyeA <= 0 { continue }
        let dx = Float(bb.x0 + xx) - cx, dy = Float(py) - cy
        let d = (dx * dx + dy * dy).squareRoot()
        let irisM = smoothstep(R, 0.92 * R, d) // 1 inside limbus → 0 at edge
        if irisM <= 0 { continue }
        let pupilM = smoothstep(0.8 * pupilR, pupilR, d) // 0 in pupil → 1 outside
        let p = py * rowBytes + (bb.x0 + xx) * 4
        let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
        let y = lum(bR, bG, bB)
        let specM = 1 - smoothstep(0.80, 0.92, y) // protect the catch-light
        let m = irisM * pupilM * specM * eyeA * gate
        if m <= 0 { continue }
        if Self.linearBlend {
          // Color blend in linear light: keep the iris's own (linear) luminance,
          // take the target hue/sat, then alpha-lerp in linear before re-encoding.
          let lbr = s2l(bR), lbg = s2l(bG), lbb = s2l(bB)
          let ly = lum709(lbr, lbg, lbb)
          c[0] = ltr; c[1] = ltg; c[2] = ltb
          setLum(&c, ly, true)
          reanchorSat(&c, ltr, ltg, ltb, ly, true)
          px[p] = to8(l2s(lbb + (c[2] - lbb) * m))
          px[p + 1] = to8(l2s(lbg + (c[1] - lbg) * m))
          px[p + 2] = to8(l2s(lbr + (c[0] - lbr) * m))
        } else {
          c[0] = tr; c[1] = tg; c[2] = tb
          setLum(&c, y) // keep original luminance, take target hue+sat
          reanchorSat(&c, tr, tg, tb, y) // restore sat ClipColor crushed on catch-lights (2.7)
          px[p] = to8(bB + (c[2] - bB) * m)
          px[p + 1] = to8(bG + (c[1] - bG) * m)
          px[p + 2] = to8(bR + (c[0] - bR) * m)
        }
      }
    }
  }

  /// Eye aspect ratio over `idx` = [P1,P2,P3,P4,P5,P6] (px space).
  private func earOf(_ snap: FaceLandmarks.Snapshot, _ idx: [Int]) -> Float {
    let p1 = pt(snap, idx[0]), p2 = pt(snap, idx[1]), p3 = pt(snap, idx[2])
    let p4 = pt(snap, idx[3]), p5 = pt(snap, idx[4]), p6 = pt(snap, idx[5])
    let v1 = hypot(p2.x - p6.x, p2.y - p6.y), v2 = hypot(p3.x - p5.x, p3.y - p5.y)
    let hgt = hypot(p1.x - p4.x, p1.y - p4.y)
    return hgt < 1e-3 ? 0 : Float((v1 + v2) / (2 * hgt))
  }

  /// Eye-openness gate (1 = open → effect on, 0 = closed → effect hidden). Prefers
  /// the MediaPipe blendshape eyeBlink (`blink` = 0 open → 1 closed), which is far
  /// smoother and less jittery than the landmark EAR; falls back to EAR when the
  /// model doesn't emit blendshapes.
  private func eyeOpenGate(_ snap: FaceLandmarks.Snapshot, _ ear: [Int], _ blink: Float) -> Float {
    snap.hasBlend ? 1 - smoothstep(0.35, 0.60, blink) : smoothstep(0.20, 0.25, earOf(snap, ear))
  }

  /// Mouth openness with no blendshapes: the inner-lip gap (13→14) over the face's own
  /// vertical span (10→152). Both in the same pixel space, so the ratio survives frame
  /// aspect, subject distance and face size. Replaces a fallback that returned a constant
  /// 1.0 — "assume the mouth is always open" — which whitened the pressed-lip seam.
  /// MIRROR Android `jawOpenGeo`.
  private func jawOpenGeo(_ snap: FaceLandmarks.Snapshot) -> Float {
    let u = pt(snap, 13), l = pt(snap, 14)
    let top = pt(snap, 10), chin = pt(snap, 152)
    let faceH = hypot(chin.x - top.x, chin.y - top.y)
    if faceH < 1 { return 0 }
    return Float(hypot(l.x - u.x, l.y - u.y) / faceH)
  }

  /// How much of this eye the camera can actually SEE.
  ///
  /// The mesh always emits all 478 landmarks, including for an eye hidden behind the nose
  /// on a profile — it simply estimates where that eye would be. Without this gate the iris
  /// tint, liner and sclera lift are painted onto whatever skin the estimate lands on
  /// (device report 2026-09-11: colour on the brow and lid during a head turn).
  ///
  /// A turned-away eye foreshortens while the near eye keeps its width, so the RATIO of the
  /// two corner-to-corner spans is the signal — no head-size, distance or anatomy
  /// calibration and no yaw sign convention. MIRROR Android `eyeVisibleGate`.
  private func eyeVisibleGate(_ snap: FaceLandmarks.Snapshot, _ mine: [Int], _ other: [Int]) -> Float {
    let mw = cornerSpan(snap, mine)
    let ow = cornerSpan(snap, other)
    if ow < 1 { return 1 }
    return smoothstep(Self.eyeVisLo, Self.eyeVisHi, mw / ow)
  }

  /// Corner-to-corner span of an `ear0`/`ear1`-shaped ring: P1 → P4. MIRROR Android.
  private func cornerSpan(_ snap: FaceLandmarks.Snapshot, _ ear: [Int]) -> Float {
    let a = pt(snap, ear[0]), b = pt(snap, ear[3])
    return Float(hypot(b.x - a.x, b.y - a.y))
  }

  /// D.2 canonical-UV zoned eyeshadow — see the Android `drawEyeshadowMesh` doc
  /// comment (parity: `shadowUsesMultiply` / `eyeshadowCreaseTint`). Zone-weighted
  /// Multiply/Soft-Light per tint (lid / crease / outer-V); shimmer flakes anchored
  /// in canonical UV. BGRA buffer. MIRROR Android.
  private func drawEyeshadowMesh(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                                 _ snap: FaceLandmarks.Snapshot, _ mesh: MakeupMesh, _ tex: MakeupTexture,
                                 _ color: UIColor, _ op: Float) {
    MeshRaster.project(snap.xy, w, h, into: &meshXy)
    let (t1r, t1g, t1b) = rgb(color)
    var t2r = t1r * 0.65, t2g = t1g * 0.65, t2b = t1b * 0.65
    if let c2 = eyeshadowColor2 { (t2r, t2g, t2b) = rgb(gradedTint(c2)) } // Batch E: harmonize like tint1
    let ref = skinRef()
    let mul1 = (0.30 * t1r + 0.59 * t1g + 0.11 * t1b) < ref
    let mul2 = (0.30 * t2r + 0.59 * t2g + 0.11 * t2b) < ref
    // Batch D 3-zone gradation (parity: eyeshadowCreaseTint): the authored
    // texture carries lid/crease/outer-V weights but the product carries two
    // tints — merging lid+crease onto tint1 collapsed the authored crease
    // step. The crease gets the per-channel midpoint of the two product tints
    // (no catalog/API change), with its own Multiply-vs-Soft-Light pick
    // against the same skin reference, decided once per draw. MIRROR Android.
    let tcr = (t1r + t2r) * 0.5, tcg = (t1g + t2g) * 0.5, tcb = (t1b + t2b) * 0.5
    let mulC = (0.30 * tcr + 0.59 * tcg + 0.11 * tcb) < ref
    let shimmerOn = eyeshadowShimmer > 0 && !suppressShimmer
    let shimW = Float(eyeshadowShimmer)
    let lowFx = meshLowFx
    let st = softStep
    for f in [MakeupMesh.featureEyeL, MakeupMesh.featureEyeR] {
      guard let subset = mesh.feature(f) else { continue }
      // R2 yaw catch-light band center for this eye (canonical-u; slides with
      // yaw — the same moving-key-light cue a real pearl lid gives on a turn).
      let shift: Float = snap.hasPose ? min(1, max(-1, snap.headYaw / 45)) * 0.06 : 0
      let uc: Float = (f == MakeupMesh.featureEyeL ? 0.29 : 0.71) + shift
      MeshRaster.rasterize(screenXy: meshXy, uv: mesh.uv, tris: mesh.tris, subset: subset, w: w, h: h, step: st) { x, y, u, v in
        let t = lowFx ? MeshRaster.nearestFetchRgba(tex, u, v) : MeshRaster.bilinearFetchRgba(tex, u, v)
        let cov = Float(t.a) / 255
        if cov > 0.004 {
          let wLid = Float(t.r) / 255
          let wCrease = Float(t.g) / 255
          let wV = Float(t.b) / 255
          let zsum = wLid + wCrease + wV
          if zsum > 0.004 {
            // Batch D: three zone alphas (lid → tint1, crease → midpoint tint,
            // outer-V → tint2); total pigment alpha `a` unchanged. MIRROR Android.
            let a = cov * min(1, zsum) * op
            let a1 = a * wLid / zsum
            let aC = a * wCrease / zsum
            let a2 = a * wV / zsum
            // Shimmer terms once per block (flakes are UV-stable anyway).
            var shim: Float = 0
            var duoW: Float = 0
            if shimmerOn {
              let cu = Int(u * 1024 / Self.shimmerCell)
              let cvq = Int(v * 1024 / Self.shimmerCell)
              // Batch D: soft population edge (parity: shimmerPopulation) —
              // the hard hash>THR on/off made subpixel binary sparkles
              // scintillate as pixel centers resample the cell under motion;
              // flakes now fade in/out over [THR, THR+shimmerThrW]. MIRROR Android.
              let pop = self.smoothstep(Self.shimmerThr, Self.shimmerThr + Self.shimmerThrW,
                                        self.hash01(cu, cvq, 11))
              if pop > 0 {
                let tw = 0.5 + 0.5 * sinf(Float(self.frameCounter) * 0.35 + self.hash01(cu, cvq, 13) * 6.2832)
                let du = (u - uc) / 0.06
                let band = 1 + 0.8 * expf(-du * du)
                shim = self.hash01(cu, cvq, 17) * tw * 0.5 * shimW * a * band * pop
                // R2 duochrome: a hash-stable subset of flakes screens in a
                // cool-shifted sparkle instead of neutral white.
                let duo = self.hash01(cu, cvq, 19)
                if duo > 0.5 { duoW = (duo - 0.5) * 2 * 0.4 }
              }
            }
            // Blend per pixel of the (possibly 2×2) block against its OWN base.
            let yEnd = min(y + st, h)
            let xEnd = min(x + st, w)
            var byi = y
            while byi < yEnd {
              var bxi = x
              while bxi < xEnd {
                let p = byi * rowBytes + bxi * 4
                var bb = Float(px[p]) / 255
                var gg = Float(px[p + 1]) / 255
                var rr = Float(px[p + 2]) / 255
                if a1 > 0.002 {
                  rr = mul1 ? self.cMultiply(rr, t1r, a1) : self.cSoftLight(rr, t1r, a1)
                  gg = mul1 ? self.cMultiply(gg, t1g, a1) : self.cSoftLight(gg, t1g, a1)
                  bb = mul1 ? self.cMultiply(bb, t1b, a1) : self.cSoftLight(bb, t1b, a1)
                }
                if aC > 0.002 {
                  rr = mulC ? self.cMultiply(rr, tcr, aC) : self.cSoftLight(rr, tcr, aC)
                  gg = mulC ? self.cMultiply(gg, tcg, aC) : self.cSoftLight(gg, tcg, aC)
                  bb = mulC ? self.cMultiply(bb, tcb, aC) : self.cSoftLight(bb, tcb, aC)
                }
                if a2 > 0.002 {
                  rr = mul2 ? self.cMultiply(rr, t2r, a2) : self.cSoftLight(rr, t2r, a2)
                  gg = mul2 ? self.cMultiply(gg, t2g, a2) : self.cSoftLight(gg, t2g, a2)
                  bb = mul2 ? self.cMultiply(bb, t2b, a2) : self.cSoftLight(bb, t2b, a2)
                }
                if shim > 0.003 {
                  rr = self.cScreenAdd(rr, shim * (1 - duoW * 0.2))
                  gg = self.cScreenAdd(gg, shim * (1 - duoW * 0.6))
                  bb = self.cScreenAdd(bb, shim)
                }
                px[p] = self.to8(bb); px[p + 1] = self.to8(gg); px[p + 2] = self.to8(rr)
                bxi += 1
              }
              byi += 1
            }
          }
        }
      }
    }
  }

  /// D.4 canonical-UV blush — authored density × runtime tint via Multiply
  /// (GPUPixel/Visage convention). Placement lives in the texture. MIRROR Android.
  private func drawBlushMesh(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                             _ snap: FaceLandmarks.Snapshot, _ mesh: MakeupMesh, _ tex: MakeupTexture,
                             _ color: UIColor, _ op: Float) {
    MeshRaster.project(snap.xy, w, h, into: &meshXy)
    let (tr, tg, tb) = rgb(color)
    let lowFx = meshLowFx
    let st = softStep
    for f in [MakeupMesh.featureBlushL, MakeupMesh.featureBlushR] {
      guard let subset = mesh.feature(f) else { continue }
      MeshRaster.rasterize(screenXy: meshXy, uv: mesh.uv, tris: mesh.tris, subset: subset, w: w, h: h, step: st) { x, y, u, v in
        let t = lowFx ? MeshRaster.nearestFetchRgba(tex, u, v) : MeshRaster.bilinearFetchRgba(tex, u, v)
        let cov = Float(t.a) / 255
        if cov > 0.004 {
          let density = Float(t.r) / 255
          // blushGain: the authored falloff peaks soft by design; pure Multiply
          // at raw coverage measured a ~5.5-byte mean delta on the fixture
          // (reads as "no blush") — the gain lands it in the clearly-visible
          // band (probe: mesh_strength_probe_test.dart). MIRROR Android.
          // Batch D: tanh soft-saturation replaces the hard min(1,·) — the
          // clamp plateaued the inner ~75% of the authored super-gaussian
          // into a constant-alpha disc (the "sticker" tell); tanh stays
          // ≈linear where the clamp was linear and keeps a live falloff
          // gradient through the core (parity: blushSoftSat). MIRROR Android.
          let a = tanhf(cov * density * Self.blushGain) * op
          if a > 0.002 {
            let yEnd = min(y + st, h)
            let xEnd = min(x + st, w)
            var byi = y
            while byi < yEnd {
              var bxi = x
              while bxi < xEnd {
                let p = byi * rowBytes + bxi * 4
                px[p] = self.to8(self.cMultiply(Float(px[p]) / 255, tb, a))
                px[p + 1] = self.to8(self.cMultiply(Float(px[p + 1]) / 255, tg, a))
                px[p + 2] = self.to8(self.cMultiply(Float(px[p + 2]) / 255, tr, a))
                bxi += 1
              }
              byi += 1
            }
          }
        }
      }
    }
  }

  /// D.5 canonical-UV brows — recolor-in-place gated by the region-relative hair
  /// gate (parity: `browHairGate` / `browUsesMultiply`); per-side histograms.
  /// MIRROR Android.
  private func drawBrowsMesh(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                             _ snap: FaceLandmarks.Snapshot, _ mesh: MakeupMesh, _ tex: MakeupTexture,
                             _ color: UIColor, _ op: Float) {
    MeshRaster.project(snap.xy, w, h, into: &meshXy)
    let (tr, tg, tb) = rgb(color)
    for f in [MakeupMesh.featureBrowL, MakeupMesh.featureBrowR] {
      guard let subset = mesh.feature(f) else { continue }
      for i in 0..<meshHist.count { meshHist[i] = 0 }
      var tot: Float = 0
      MeshRaster.rasterize(screenXy: meshXy, uv: mesh.uv, tris: mesh.tris, subset: subset, w: w, h: h) { x, y, u, v in
        let t = MeshRaster.bilinearFetchRgba(tex, u, v)
        let cov = Float(t.a) / 255
        if cov > 0.004 {
          let p = y * rowBytes + x * 4
          let luma = 0.30 * Float(px[p + 2]) + 0.59 * Float(px[p + 1]) + 0.11 * Float(px[p])
          self.meshHist[min(31, max(0, Int(luma) >> 3))] += cov
          tot += cov
        }
      }
      if tot < 2 { continue }
      let p40 = histPercentileByte(meshHist, tot, 0.40)
      let p70 = max(histPercentileByte(meshHist, tot, 0.70), p40 + 8)
      // Batch D brow lighten (parity: browUsesMultiply): Multiply can only
      // DARKEN — recoloring dark brows toward a lighter tint (blonde/auburn
      // on black hair) was impossible. Per side: Multiply when the tint is
      // darker than the P40 hair reference (today's behavior), Soft-Light
      // otherwise (lightens toward the tint without crushing hair texture),
      // with the same gate·op alpha. MIRROR Android.
      let tintLuma = (0.30 * tr + 0.59 * tg + 0.11 * tb) * 255 // byte scale, like p40
      let mulBrow = tintLuma < p40
      MeshRaster.rasterize(screenXy: meshXy, uv: mesh.uv, tris: mesh.tris, subset: subset, w: w, h: h) { x, y, u, v in
        let t = MeshRaster.bilinearFetchRgba(tex, u, v)
        let cov = Float(t.a) / 255
        if cov > 0.004 {
          let p = y * rowBytes + x * 4
          let bb0 = Float(px[p]) / 255, gg0 = Float(px[p + 1]) / 255, rr0 = Float(px[p + 2]) / 255
          let luma = (0.30 * rr0 + 0.59 * gg0 + 0.11 * bb0) * 255
          let gate = 1 - self.smoothstep(p40, p70, luma)
          let a = cov * op * gate
          if a > 0.003 {
            px[p] = self.to8(mulBrow ? self.cMultiply(bb0, tb, a) : self.cSoftLight(bb0, tb, a))
            px[p + 1] = self.to8(mulBrow ? self.cMultiply(gg0, tg, a) : self.cSoftLight(gg0, tg, a))
            px[p + 2] = self.to8(mulBrow ? self.cMultiply(rr0, tr, a) : self.cSoftLight(rr0, tr, a))
          }
        }
      }
    }
  }

  private func drawEyeshadow(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                             _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float) {
    // D.2 mesh path (see drawEyeshadowMesh); legacy polygon fill = kill-switch.
    if Self.meshMakeup, let mesh = makeupMesh, mesh.feature(MakeupMesh.featureEyeL) != nil,
       let tex = eyeshadowTex {
      drawEyeshadowMesh(px, rowBytes, w, h, snap, mesh, tex, color, op)
      return
    }
    // color = crease (lighter, top); color2 = lash line (darker, bottom).
    let (pr, pg, pb) = rgb(color)
    let (qr, qg, qb) = eyeshadowColor2.map { rgb(gradedTint($0)) } ?? (pr, pg, pb) // Batch E
    let shimmer = Float(eyeshadowShimmer)
    // Face roll axis (234↔454) so the shimmer flake cells live in a lid-local frame and
    // stay anchored to the lid as the head rolls (2.4 roll-stable shimmer), instead of
    // crawling across a screen-aligned grid.
    let fl0 = pt(snap, 234), frp0 = pt(snap, 454)
    let rollA = Float(atan2(frp0.y - fl0.y, frp0.x - fl0.x))
    let rca = cosf(rollA), rsa = sinf(rollA)
    for (ri, region) in [Self.leftEyeshadow, Self.rightEyeshadow].enumerated() {
      let pts = region.map { pt(snap, $0) }
      let feather = Int(faceScale(0.024, 0.012)) + 2 // #44 face-width basis
      guard let bb = bbox(pts, pad: CGFloat(feather) + 2, w, h), let md = maskData else { continue }
      // #8(a) carve the eye OPENING out of the shadow mask so pigment/shimmer never
      // tint the sclera or iris of an open eye. On iOS 16+ a true boolean DIFFERENCE
      // replaces the even-odd dual-contour: the region and eye rings are near-tangent
      // at the eye corners and their independent Catmull-Rom densifications can
      // overshoot into a crossing — under even-odd the crossed overlap INVERTS into
      // painted slivers that flicker frame to frame; subtracting just removes whatever
      // overlaps. Pre-16 keeps the even-odd carve (drawLips keeps even-odd everywhere:
      // its inner ring sits well inside the outer, no tangency). MIRROR of Android
      // Path.op(DIFFERENCE). Both rings go through addRing, so they are Catmull-Rom
      // smoothed when contourSmooth is on.
      let eyeRing = ri == 0 ? Self.eyeRing0 : Self.eyeRing1
      rasterMask({ ctx in
        let outer = CGMutablePath()
        self.addRing(outer, snap, region)
        let hole = CGMutablePath()
        self.addRing(hole, snap, eyeRing)
        if #available(iOS 16.0, *) {
          ctx.addPath(outer.subtracting(hole, using: .winding))
          ctx.fillPath(using: .winding)
        } else {
          let p = CGMutablePath()
          p.addPath(outer); p.addPath(hole)
          ctx.addPath(p); ctx.fillPath(using: .evenOdd)
        }
      }, feather: feather, bb, slot: Self.slotShadowL + ri)
      let p85 = maskP85(px, rowBytes, bb) // #45 region-local lightThin threshold
      let cxc = Float(pts.reduce(CGFloat(0)) { $0 + $1.x }) / Float(pts.count) // centroid x (flake anchor)
      let cyc = Float(pts.reduce(CGFloat(0)) { $0 + $1.y }) / Float(pts.count) // centroid y (lid-local origin)
      // Lid-local UV extents (2.3 box-UV material): roll-aligned region bounds → stable UV space.
      // #8(b) upper-lid V normalization: lvMin comes from the CREASE arc only (the
      // region's first creaseArcN landmarks — its brow-side ring) and lvMax from the
      // UPPER-LASH ring, so tv=1 IS the upper lash line. The old whole-region extents
      // put lvMax on the polygon bottom — the under-eye row — so the darker
      // eyeshadowColor2 'lash line' stop rendered BELOW the eye. The roll-aligned axis
      // math itself is unchanged; below the lash tv>1 fades pigment out (underFade).
      var luMin = Float.greatestFiniteMagnitude, luMax = -Float.greatestFiniteMagnitude
      var lvMin = Float.greatestFiniteMagnitude, lvMax = -Float.greatestFiniteMagnitude
      for (i, p) in pts.enumerated() {
        let ox = Float(p.x) - cxc, oy = Float(p.y) - cyc
        let lu = ox * rca + oy * rsa
        luMin = min(luMin, lu); luMax = max(luMax, lu)
        if i < Self.creaseArcN {
          let lv = -ox * rsa + oy * rca
          lvMin = min(lvMin, lv)
        }
      }
      let lash = ri == 0 ? Self.lashUp0 : Self.lashUp1
      for id in lash {
        let p = pt(snap, id)
        let ox = Float(p.x) - cxc, oy = Float(p.y) - cyc
        let lv = -ox * rsa + oy * rca
        lvMax = max(lvMax, lv)
      }
      let luSpan = max(1, luMax - luMin), lvSpan = max(1, lvMax - lvMin)
      for yy in 0..<bb.h {
        let py = bb.y0 + yy
        for xx in 0..<bb.w {
          let mm = Float(md[py * maskRowBytes + bb.x0 + xx]) / 255
          if mm <= 0 { continue }
          let p = py * rowBytes + (bb.x0 + xx) * 4
          let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
          let y = lum(bR, bG, bB)
          // Light-aware: thin pigment over catch-lights so highlights show through.
          let hf = (1 - smoothstep(0.85, 1, y)) * lightThin(y, p85)
          // Lid-local frame (#14 + 2.3 box-UV material): rotate the pixel into the roll-aligned
          // lid frame once; drive the crease→lash COLOR + DENSITY + material from it so they
          // rotate WITH the eye on head roll (was screen-vertical Y). At zero roll tv ≡ old t.
          let ox = Float(bb.x0 + xx) - cxc, oy = Float(py) - cyc
          let lu = ((ox * rca + oy * rsa) - luMin) / luSpan
          let tvRaw = ((-ox * rsa + oy * rca) - lvMin) / lvSpan
          let tv = clamp01(tvRaw) // 0 crease → 1 lash
          // Below the upper-lash line (tvRaw > 1) the clamped ramp painted the darkest
          // color2 at full density across the visible under-eye strip (device-confirmed
          // smudge, 2026-07-05): fade pigment out below the lash instead — shadow lives
          // on the lid, not under the eye. 10% floor keeps a whisper of soft falloff.
          // MIRROR Android underFade.
          let underFade = 1 - 0.9 * smoothstep(1.0, 1.4, tvRaw)
          let ppr = pr + (qr - pr) * tv, ppg = pg + (qg - pg) * tv, ppb = pb + (qb - pb) * tv
          let vgrad = clamp01(0.6 + 0.4 * tv)
          // Material V is UNCLAMPED (matches Android + HEAD) so edge texture isn't pinned to 0/1.
          let matMul: Float = Self.eyeMaterialW > 0 ? sampleEyeMaterial(lu, tvRaw) : 1
          // #97 clamp: matMul (≤1.15) at legal op≥~0.87 pushes a>1 and the Soft-Light
          // lerp extrapolates past the blend target — mirrors drawLips' aL clamp.
          let a = min(1, mm * op * hf * vgrad * matMul * underFade)
          if a <= 0 { continue }
          var fR = cSoftLight(bR, ppr, a), fG = cSoftLight(bG, ppg, a), fB = cSoftLight(bB, ppb, a)
          if shimmer > 0 && !suppressShimmer {
            // Realistic shimmer (2.6): scattered flakes anchored to lid-relative cells
            // (so they stick to the lid, not the screen), a sparse subset twinkling over
            // time, denser toward the lash, brightest in a catch-light band that slides
            // with head yaw. Screen-added (soft rolloff) so a flake never blows to a flat
            // white sticker. density = mm*vgrad (the Android mirror folds it into ma).
            let ref = skinRef()
            let lit = smoothstep(0.30 * ref, 0.75 * ref, y) // skin-relative lit floor
            if lit > 0 {
              let sheen = smoothstep(0.45, 0.80, y) * Self.shimmerSheenW
              let lx = ox * rca + oy * rsa   // lid-local x (roll-aligned; ox/oy hoisted above)
              let ly = -ox * rsa + oy * rca  // lid-local y
              let cellX = Int(floor(lx / Self.shimmerCell))
              let cellY = Int(floor(ly / Self.shimmerCell))
              let isFlake = smoothstep(Self.shimmerThr, Self.shimmerThr + Self.shimmerThrW, hash01(cellX, cellY, 0))
              var sparkle: Float = 0
              if isFlake > 0 {
                let phase = hash01(cellX, cellY, 1) * 6.2831853
                let tw = 0.5 + 0.5 * sin(Float(frameCounter) * Self.shimmerSpeed + phase)
                let u = Float(xx) / Float(max(1, bb.w - 1))
                var bc: Float = 0.5
                if snap.hasPose { bc += min(0.35, max(-0.35, snap.headYaw * Self.shimmerBandK)) }
                let band = Self.shimmerBandFloor +
                  (1 - Self.shimmerBandFloor) * (1 - smoothstep(0, Self.shimmerBandW, abs(u - bc)))
                sparkle = isFlake * tw * band * Self.shimmerFlakeW
              }
              // No lightThin — flakes ARE highlights. Slight tint toward the pigment.
              // *underFade: no sparkle in the under-eye strip either.
              let g = shimmer * (mm * vgrad) * lit * (sheen + sparkle) * underFade
              // Duochrome (2.5): per-cell hue variation (rotate RGB toward the next channel)
              // so flakes read multi-tonal, not one flat hue. shimmerDuo=0 off.
              let duo = hash01(cellX, cellY, 2) * Self.shimmerDuo
              let tR = ppr + (ppg - ppr) * duo
              let tG = ppg + (ppb - ppg) * duo
              let tB = ppb + (ppr - ppb) * duo
              let glR = g * (0.85 + 0.15 * tR)
              let glG = g * (0.85 + 0.15 * tG)
              let glB = g * (0.85 + 0.15 * tB)
              fR = cScreenAdd(fR, glR); fG = cScreenAdd(fG, glG); fB = cScreenAdd(fB, glB)
            }
          }
          px[p] = to8(fB)
          px[p + 1] = to8(fG)
          px[p + 2] = to8(fR)
        }
      }
    }
    // 2.5 inner-corner highlight: a small champagne dab at each tear-duct corner.
    if Self.innerCornerW > 0 { drawInnerCornerLight(px, rowBytes, w, h, snap, color, op) }
  }

  /// Inner-corner (tear-duct) highlight (2.5): a small soft champagne dab at each inner eye
  /// corner, screen-added so it brightens like real highlighter. Tinted from the crease
  /// pigment lightened toward white; hidden on blink. innerCornerW=0 disables.
  private func drawInnerCornerLight(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                                    _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float) {
    let (pr, pg, pb) = rgb(color)
    let hr = pr + (1 - pr) * Self.innerCornerTint
    let hg = pg + (1 - pg) * Self.innerCornerTint
    let hb = pb + (1 - pb) * Self.innerCornerTint
    innerCornerOne(px, rowBytes, w, h, snap, Self.innerCorner0, Self.ear0, snap.blinkRight, hr, hg, hb, op * eyeVisibleGate(snap, Self.ear0, Self.ear1))
    innerCornerOne(px, rowBytes, w, h, snap, Self.innerCorner1, Self.ear1, snap.blinkLeft, hr, hg, hb, op * eyeVisibleGate(snap, Self.ear1, Self.ear0))
  }

  private func innerCornerOne(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                              _ snap: FaceLandmarks.Snapshot, _ idx: Int, _ ear: [Int], _ blink: Float,
                              _ hr: Float, _ hg: Float, _ hb: Float, _ op: Float) {
    let gate = eyeOpenGate(snap, ear, blink) * op * Self.innerCornerW
    if gate <= 0 { return }
    let cpt = pt(snap, idx)
    let r = faceScale(0.040, 0.020) // #44 face-width basis (was eye-sized on far faces)
    if r < 1 { return }
    guard let bb = bbox([CGPoint(x: cpt.x - CGFloat(r), y: cpt.y - CGFloat(r)),
                         CGPoint(x: cpt.x + CGFloat(r), y: cpt.y + CGFloat(r))], pad: 0, w, h) else { return }
    let cx = Float(cpt.x), cy = Float(cpt.y)
    for yy in 0..<bb.h {
      let py = bb.y0 + yy
      for xx in 0..<bb.w {
        let dx = Float(bb.x0 + xx) - cx, dy = Float(py) - cy
        let nd = (dx * dx + dy * dy).squareRoot() / r
        if nd >= 1 { continue }
        let t = smoothstep(1, 0, nd), g = t * t * gate
        if g <= 0 { continue }
        let p = py * rowBytes + (bb.x0 + xx) * 4
        let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
        px[p] = to8(cScreenAdd(bB, g * hb))
        px[p + 1] = to8(cScreenAdd(bG, g * hg))
        px[p + 2] = to8(cScreenAdd(bR, g * hr))
      }
    }
  }

  /// Fuller, darker brows — Multiply toward the brow color, gated to the darker
  /// (hair) pixels inside the brow polygon so the skin between hairs is spared.
  private func drawBrows(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                         _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float) {
    // D.5 mesh path (see drawBrowsMesh); legacy 10-pt polygon = kill-switch.
    if Self.meshMakeup, let mesh = makeupMesh, mesh.feature(MakeupMesh.featureBrowL) != nil,
       let tex = browTex {
      drawBrowsMesh(px, rowBytes, w, h, snap, mesh, tex, color, op)
      return
    }
    let (pr, pg, pb) = rgb(color)
    for (ri, region) in [Self.leftBrow, Self.rightBrow].enumerated() {
      let pts = region.map { pt(snap, $0) }
      let feather = Int(faceScale(0.016, 0.008)) + 2 // #44 face-width basis
      guard let bb = bbox(pts, pad: CGFloat(feather) + 2, w, h), let md = maskData else { continue }
      rasterMask({ ctx in ctx.addPath(self.path(snap, region)); ctx.fillPath() }, feather: feather, bb, slot: Self.slotBrowL + ri)
      let p85 = maskP85(px, rowBytes, bb) // #45 region-local lightThin threshold
      for yy in 0..<bb.h {
        let py = bb.y0 + yy
        for xx in 0..<bb.w {
          let m = Float(md[py * maskRowBytes + bb.x0 + xx]) / 255
          if m <= 0 { continue }
          let p = py * rowBytes + (bb.x0 + xx) * 4
          let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
          let y = lum(bR, bG, bB)
          let ref = skinRef()
          let hairGate = 1 - smoothstep(0.50 * ref, 0.80 * ref, y) // darken hairs, not skin gaps
          // lightThin (2.4): let brow-bone catch-lights read through so the Multiply
          // doesn't sticker at grazing light.
          let a = m * op * hairGate * lightThin(y, p85)
          if a <= 0 { continue }
          px[p] = to8(cMultiply(bB, pb, a))      // Multiply toward brow color
          px[p + 1] = to8(cMultiply(bG, pg, a))
          px[p + 2] = to8(cMultiply(bR, pr, a))
        }
      }
    }
  }

  private func drawBlush(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                         _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float) {
    // D.4 mesh path (see drawBlushMesh); legacy rotated ellipse = kill-switch.
    if Self.meshMakeup, let mesh = makeupMesh, mesh.feature(MakeupMesh.featureBlushL) != nil,
       let tex = blushTex {
      drawBlushMesh(px, rowBytes, w, h, snap, mesh, tex, color, op)
      return
    }
    let (pr, pg, pb) = rgb(color)
    let baseR = faceScale(0.15, 0.075) // #44 face-width basis (was a quarter-face disc on far faces)
    // Face roll axis — the blush ellipse follows the cheekbone and tilts with head.
    let fl = pt(snap, 234), frp = pt(snap, 454)
    let faceAngle = Float(atan2(frp.y - fl.y, frp.x - fl.x))
    let ca = cosf(faceAngle), sa = sinf(faceAngle)
    for region in [Self.leftCheek, Self.rightCheek] {
      let pts = region.map { pt(snap, $0) }
      let cx = pts.map { $0.x }.reduce(0, +) / CGFloat(pts.count)
      let cy = pts.map { $0.y }.reduce(0, +) / CGFloat(pts.count)
      let fcx = Float(cx), fcy = Float(cy)
      // Curvature-aware (2.11.3): oriented ellipse fitted from the cheek-landmark
      // spread along/perp to the face axis, mixed with the legacy circle by
      // blushEllipseMix (0 = exact circle). Hugs the apple, not a flat disc.
      var maxU: Float = 0, maxV: Float = 0
      for q in pts {
        let ox = Float(q.x) - fcx, oy = Float(q.y) - fcy
        let u = abs(ox * ca + oy * sa), v = abs(-ox * sa + oy * ca)
        if u > maxU { maxU = u }; if v > maxV { maxV = v }
      }
      let rx = max(1, baseR * (1 - Self.blushEllipseMix) + maxU * Self.blushEllipsePad * Self.blushEllipseMix)
      let ry = max(1, baseR * (1 - Self.blushEllipseMix) + maxV * Self.blushEllipsePad * Self.blushEllipseMix)
      let rmax = CGFloat(max(rx, ry))
      guard let bb = bbox([CGPoint(x: cx - rmax, y: cy - rmax), CGPoint(x: cx + rmax, y: cy + rmax)],
                          pad: 0, w, h) else { continue }
      // #45 region-local lightThin threshold: the blush ellipse is procedural (no mask
      // to reuse), so run a cheap first pass over its pixels — 32-bin luma histogram
      // → approximate P85 — before painting. MIRROR of Android.
      for i in 0..<regionHist.count { regionHist[i] = 0 }
      var total = 0
      for yy in 0..<bb.h {
        let py = bb.y0 + yy
        for xx in 0..<bb.w {
          let ox = Float(bb.x0 + xx) - fcx, oy = Float(py) - fcy
          let dxr = ox * ca + oy * sa, dyr = -ox * sa + oy * ca
          let ndx = dxr / rx, ndy = dyr / ry
          if ndx * ndx + ndy * ndy >= 1 { continue }
          let p = py * rowBytes + (bb.x0 + xx) * 4
          let y = lum(Float(px[p + 2]) / 255, Float(px[p + 1]) / 255, Float(px[p]) / 255)
          var bin = Int(y * Float(Self.regionHistBins - 1))
          if bin < 0 { bin = 0 } else if bin >= Self.regionHistBins { bin = Self.regionHistBins - 1 }
          regionHist[bin] += 1; total += 1
        }
      }
      let p85 = total > 0 ? percentile(regionHist, total, 0.85) : -1
      for yy in 0..<bb.h {
        let py = bb.y0 + yy
        for xx in 0..<bb.w {
          let ox = Float(bb.x0 + xx) - fcx, oy = Float(py) - fcy
          let dxr = ox * ca + oy * sa, dyr = -ox * sa + oy * ca
          let nd = ((dxr / rx) * (dxr / rx) + (dyr / ry) * (dyr / ry)).squareRoot()
          if nd >= 1 { continue }
          // Gaussian-like falloff: concentrated at the apple, very soft edges
          // (squaring the ramp removes the visible ring).
          let t = smoothstep(1, 0, nd)
          let aMask = t * t // 1 at apple → 0 at edge
          let p = py * rowBytes + (bb.x0 + xx) * 4
          let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
          let y = lum(bR, bG, bB)
          let hf = (1 - smoothstep(0.85, 1, y)) * lightThin(y, p85) // thin over catch-lights
          let a = aMask * op * hf
          if a <= 0 { continue }
          px[p] = to8(cSoftLight(bB, pb, a))
          px[p + 1] = to8(cSoftLight(bG, pg, a))
          px[p + 2] = to8(cSoftLight(bR, pr, a))
        }
      }
    }
  }

  // MARK: - eyeliner (procedural upper lash-line stroke + optional wing)

  private func centroidOf(_ snap: FaceLandmarks.Snapshot, _ idx: [Int]) -> CGPoint {
    var sx: CGFloat = 0, sy: CGFloat = 0
    for id in idx { let q = pt(snap, id); sx += q.x; sy += q.y }
    return CGPoint(x: sx / CGFloat(idx.count), y: sy / CGFloat(idx.count))
  }

  private func drawEyeliner(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                            _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float) {
    // D.3 SDF stroke (vector, not texture — research verdict); legacy polygon
    // fill = kill-switch via meshMakeup.
    if Self.meshMakeup {
      eyelinerOneSdf(px, rowBytes, w, h, snap, color, op * eyeVisibleGate(snap, Self.ear0, Self.ear1), Self.lashUp0, Self.eyeRing0, Self.ear0, snap.blinkRight)
      eyelinerOneSdf(px, rowBytes, w, h, snap, color, op * eyeVisibleGate(snap, Self.ear1, Self.ear0), Self.lashUp1, Self.eyeRing1, Self.ear1, snap.blinkLeft)
      return
    }
    eyelinerOne(px, rowBytes, w, h, snap, color, op * eyeVisibleGate(snap, Self.ear0, Self.ear1), Self.lashUp0, Self.eyeRing0, Self.ear0, snap.blinkRight, Self.slotLiner0)
    eyelinerOne(px, rowBytes, w, h, snap, color, op * eyeVisibleGate(snap, Self.ear1, Self.ear0), Self.lashUp1, Self.eyeRing1, Self.ear1, snap.blinkLeft, Self.slotLiner1)
  }

  /// D.3 SDF eyeliner — see the Android `eyelinerOneSdf` doc comment (parity:
  /// `linerBandAlpha` / `linerWidthProfile`). Catmull-Rom-densified centerline
  /// along the upper lash ring, rendered as an anti-aliased signed-distance band
  /// with per-vertex half-width. Multiply composite; BGRA buffer; always
  /// full-res. MIRROR Android.
  private func eyelinerOneSdf(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                              _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float,
                              _ lash: [Int], _ eyeRing: [Int], _ ear: [Int], _ blink: Float) {
    let open = eyeOpenGate(snap, ear, blink) // 1 open → 0 closed
    let gate = open * op
    if gate <= 0.01 { return }
    let pts = lash.map { pt(snap, $0) } // inner → outer
    let n = pts.count
    if n < 3 { return }
    let c = centroidOf(snap, eyeRing)
    let eyeW = Float(hypot(pts[n - 1].x - pts[0].x, pts[n - 1].y - pts[0].y))
    if eyeW < 6 { return }
    let tight = eyelinerStyle == "tightline"
    let baseThick = eyeW * (tight ? 0.05 : 0.11) * (Self.thickFloor + (1 - Self.thickFloor) * open)
    let waterOff = tight ? eyeW * 0.018 : 0
    let m = eyelinerStyle == "wing" ? n + 1 : n
    // E.4: reused SDF scratch fields (sdfCx/sdfCy/sdfHw) — zero per-frame alloc.
    for i in 0..<n {
      let t = Float(i) / Float(n - 1)
      let thick = baseThick * (0.30 + 0.70 * t) // linerWidthProfile
      var nx = Float(pts[i].x - c.x), ny = Float(pts[i].y - c.y)
      let len = max(0.001, (nx * nx + ny * ny).squareRoot()); nx /= len; ny /= len
      let bx = Float(pts[i].x) - nx * waterOff, by = Float(pts[i].y) - ny * waterOff
      sdfCx[i] = bx + nx * thick * 0.5
      sdfCy[i] = by + ny * thick * 0.5
      sdfHw[i] = max(0.5, thick * 0.5)
    }
    if m > n {
      // Wing tip continues the lash tangent up-and-out; width tapers to a point.
      var tx = Float(pts[n - 1].x - pts[n - 2].x), ty = Float(pts[n - 1].y - pts[n - 2].y)
      let tl = max(0.001, (tx * tx + ty * ty).squareRoot()); tx /= tl; ty /= tl
      var nx = Float(pts[n - 1].x - c.x), ny = Float(pts[n - 1].y - c.y)
      let nl = max(0.001, (nx * nx + ny * ny).squareRoot()); nx /= nl; ny /= nl
      let wingLen = eyeW * 0.18
      sdfCx[n] = sdfCx[n - 1] + tx * wingLen * 0.8 + nx * wingLen * 0.6
      sdfCy[n] = sdfCy[n - 1] + ty * wingLen * 0.8 + ny * wingLen * 0.6
      sdfHw[n] = max(0.5, sdfHw[n - 1] * 0.25)
    }
    // Catmull-Rom densify (open polyline, endpoints clamped), 4 samples/segment.
    let dn = (m - 1) * 4 + 1
    var k = 0
    for i in 0..<(m - 1) {
      let p0x = sdfCx[max(0, i - 1)], p0y = sdfCy[max(0, i - 1)]
      let p1x = sdfCx[i], p1y = sdfCy[i]
      let p2x = sdfCx[i + 1], p2y = sdfCy[i + 1]
      let p3x = sdfCx[min(m - 1, i + 2)], p3y = sdfCy[min(m - 1, i + 2)]
      let steps = i == m - 2 ? 5 : 4 // final segment includes t=1 once
      for s in 0..<steps {
        let t = Float(s) / 4
        let t2 = t * t, t3 = t2 * t
        sdfX[k] = 0.5 * (2 * p1x + (-p0x + p2x) * t +
          (2 * p0x - 5 * p1x + 4 * p2x - p3x) * t2 + (-p0x + 3 * p1x - 3 * p2x + p3x) * t3)
        sdfY[k] = 0.5 * (2 * p1y + (-p0y + p2y) * t +
          (2 * p0y - 5 * p1y + 4 * p2y - p3y) * t2 + (-p0y + 3 * p1y - 3 * p2y + p3y) * t3)
        sdfW[k] = sdfHw[i] + (sdfHw[i + 1] - sdfHw[i]) * t
        k += 1
      }
    }
    let aa: Float = 0.75
    var maxHw: Float = 0
    var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
    var minY = Float.greatestFiniteMagnitude, maxYv = -Float.greatestFiniteMagnitude
    for i in 0..<dn {
      if sdfW[i] > maxHw { maxHw = sdfW[i] }
      if sdfX[i] < minX { minX = sdfX[i] }
      if sdfX[i] > maxX { maxX = sdfX[i] }
      if sdfY[i] < minY { minY = sdfY[i] }
      if sdfY[i] > maxYv { maxYv = sdfY[i] }
    }
    let pad = maxHw + aa + 1
    let bx0 = max(0, Int((minX - pad).rounded(.down))), bx1 = min(w - 1, Int((maxX + pad).rounded(.up)))
    let by0 = max(0, Int((minY - pad).rounded(.down))), by1 = min(h - 1, Int((maxYv + pad).rounded(.up)))
    if bx0 > bx1 || by0 > by1 { return }
    let (tr, tg, tb) = rgb(color)
    var py = by0
    while py <= by1 {
      let cyp = Float(py) + 0.5
      let prow = py * rowBytes
      var pxi = bx0
      while pxi <= bx1 {
        let cxp = Float(pxi) + 0.5
        var best = Float.greatestFiniteMagnitude
        var bestHw: Float = 0
        for i in 0..<(dn - 1) {
          let ax = sdfX[i], ay = sdfY[i]
          let vx = sdfX[i + 1] - ax, vy = sdfY[i + 1] - ay
          let wx = cxp - ax, wy = cyp - ay
          let vv = vx * vx + vy * vy
          let tSeg = vv > 1e-6 ? min(1, max(0, (wx * vx + wy * vy) / vv)) : 0
          let ex = wx - vx * tSeg, ey = wy - vy * tSeg
          let d2 = ex * ex + ey * ey
          if d2 < best {
            best = d2
            bestHw = sdfW[i] + (sdfW[i + 1] - sdfW[i]) * tSeg
          }
        }
        let dist = best.squareRoot()
        let alpha = (1 - smoothstep(bestHw - aa, bestHw + aa, dist)) * gate
        if alpha > 0.003 {
          let p = prow + pxi * 4
          px[p] = to8(cMultiply(Float(px[p]) / 255, tb, alpha))
          px[p + 1] = to8(cMultiply(Float(px[p + 1]) / 255, tg, alpha))
          px[p + 2] = to8(cMultiply(Float(px[p + 2]) / 255, tr, alpha))
        }
        pxi += 1
      }
      py += 1
    }
  }

  /// Builds a thin, tapered sliver above the upper lash line (thin at the inner
  /// corner, thicker toward the outer corner) and fills it. The outward normal is
  /// taken from the eye centroid so the stroke sits on the lid, not the eyeball.
  /// `wing` adds an up-and-out flick at the outer corner. Faded out on blink (EAR).
  private func eyelinerOne(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                           _ snap: FaceLandmarks.Snapshot, _ color: UIColor, _ op: Float,
                           _ lash: [Int], _ eyeRing: [Int], _ ear: [Int], _ blink: Float, _ slot: Int) {
    let open = eyeOpenGate(snap, ear, blink) // 1 open → 0 closed
    let gate = open * op // hide on blink
    if gate <= 0 { return }
    let pts = lash.map { pt(snap, $0) } // inner → outer
    let n = pts.count
    if n < 3 { return }
    let c = centroidOf(snap, eyeRing)
    let eyeW = Float(hypot(pts[n - 1].x - pts[0].x, pts[n - 1].y - pts[0].y))
    if eyeW < 6 { return }
    // Taper thickness as the lid closes (2.11.4) — thins, not just fades. Fully open = unchanged.
    // Tightline (2.5): a thinner stroke nudged toward the eye so it hugs the lash root /
    // waterline instead of sitting up on the lid.
    let tight = eyelinerStyle == "tightline"
    let baseThick = CGFloat(eyeW * (tight ? 0.05 : 0.11) * (Self.thickFloor + (1 - Self.thickFloor) * open))
    let waterOff = CGFloat(tight ? eyeW * 0.018 : 0)
    let basePts: [CGPoint] = !tight ? pts : pts.map { p in
      var nx = p.x - c.x, ny = p.y - c.y
      let len = max(0.001, hypot(nx, ny)); nx /= len; ny /= len
      return CGPoint(x: p.x - nx * waterOff, y: p.y - ny * waterOff) // toward centroid (into waterline)
    }
    var top = [CGPoint](); top.reserveCapacity(n)
    for i in 0..<n {
      let t = Float(i) / Float(n - 1)
      let thick = baseThick * CGFloat(0.30 + 0.70 * t) // taper thin→thick
      var nx = basePts[i].x - c.x, ny = basePts[i].y - c.y
      let len = max(0.001, hypot(nx, ny)); nx /= len; ny /= len
      top.append(CGPoint(x: basePts[i].x + nx * thick, y: basePts[i].y + ny * thick))
    }
    var poly = [CGPoint]()
    poly.append(contentsOf: basePts) // bottom: lash line inner→outer
    if eyelinerStyle == "wing" {
      let outer = pts[n - 1], prev = pts[n - 2]
      var tx = outer.x - prev.x, ty = outer.y - prev.y
      let tl = max(0.001, hypot(tx, ty)); tx /= tl; ty /= tl
      var nx = outer.x - c.x, ny = outer.y - c.y
      let nl = max(0.001, hypot(nx, ny)); nx /= nl; ny /= nl
      let wingLen = CGFloat(eyeW * 0.18)
      poly.append(CGPoint(x: outer.x + tx * wingLen * 0.8 + nx * wingLen * 0.6,
                          y: outer.y + ty * wingLen * 0.8 + ny * wingLen * 0.6))
    }
    poly.append(contentsOf: top.reversed()) // top: outer→inner
    let feather = Int(faceScale(0.006, 0.003)) + 1 // #44 face-width basis
    guard let bb = bbox(poly, pad: CGFloat(feather) + 2, w, h), let md = maskData else { return }
    rasterMask({ ctx in
      let p = CGMutablePath()
      p.move(to: poly[0])
      for i in 1..<poly.count { p.addLine(to: poly[i]) }
      p.closeSubpath()
      ctx.addPath(p); ctx.fillPath()
    }, feather: feather, bb, slot: slot)
    let p85 = maskP85(px, rowBytes, bb) // #45 region-local lightThin threshold
    let (pr, pg, pb) = rgb(color)
    for yy in 0..<bb.h {
      let py = bb.y0 + yy
      for xx in 0..<bb.w {
        let m = Float(md[py * maskRowBytes + bb.x0 + xx]) / 255
        if m <= 0 { continue }
        let p = py * rowBytes + (bb.x0 + xx) * 4
        let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
        // lightThin (2.4): let a lid catch-light read through the liner stroke.
        let a = m * gate * lightThin(lum(bR, bG, bB), p85)
        if a <= 0 { continue }
        px[p] = to8(cMultiply(bB, pb, a))      // Multiply toward liner color
        px[p + 1] = to8(cMultiply(bG, pg, a))
        px[p + 2] = to8(cMultiply(bR, pr, a))
      }
    }
  }

  // MARK: - sculpt (dodge/burn contour + highlight)

  private func mid(_ a: CGPoint, _ b: CGPoint, _ t: CGFloat) -> CGPoint {
    CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
  }

  /// Soft oriented-ellipse brush. `burn` darkens toward a cool gray (contour);
  /// otherwise dodges toward a warm white (highlight). Gaussian-ish falloff,
  /// gated to mid/bright skin so hair/nostrils/lashes are spared.
  private func softBrush(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                         _ cx: Float, _ cy: Float, _ rx: Float, _ ry: Float,
                         _ angle: Float, _ cap: Float, _ burn: Bool) {
    if cap <= 0 || rx < 1 || ry < 1 { return }
    let rmax = CGFloat(max(rx, ry))
    guard let bb = bbox([CGPoint(x: CGFloat(cx) - rmax, y: CGFloat(cy) - rmax),
                         CGPoint(x: CGFloat(cx) + rmax, y: CGFloat(cy) + rmax)], pad: 0, w, h) else { return }
    let ca = cosf(angle), sa = sinf(angle)
    for yy in 0..<bb.h {
      let py = bb.y0 + yy
      for xx in 0..<bb.w {
        let ox = Float(bb.x0 + xx) - cx, oy = Float(py) - cy
        let dxr = ox * ca + oy * sa, dyr = -ox * sa + oy * ca
        let ndx = dxr / rx, ndy = dyr / ry
        let nd = (ndx * ndx + ndy * ndy).squareRoot()
        if nd >= 1 { continue }
        let t = smoothstep(1, 0, nd)
        let aMask = t * t
        let p = py * rowBytes + (bb.x0 + xx) * 4
        let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
        let y = lum(bR, bG, bB)
        let ref = skinRef()
        let skinish = smoothstep(0.18 * ref, 0.51 * ref, y)
        var a = aMask * cap * skinish
        if a <= 0 { continue }
        if burn {
          // Shadow-aware burn (AO proxy, 2.11.1): full burn in natural hollows
          // (darker skin), eased on lit cheekbones → sculpts instead of smearing.
          let ao = Self.aoFloor + (1 - Self.aoFloor) * (1 - smoothstep(ref * 0.85, ref * 1.15, y))
          a *= ao
          // Cool shadow: darken R/G a touch more than B.
          let nr = bR * (1 - a * 0.95), ng = bG * (1 - a * 0.88), nb = bB * (1 - a * 0.80)
          px[p] = to8(nb); px[p + 1] = to8(ng); px[p + 2] = to8(nr)
        } else {
          a *= (1 - smoothstep(0.85, 0.95, y)) // skip true speculars (y≥0.95) — 2.11.2
          let nr = bR + (1 - bR) * a * 0.9, ng = bG + (1 - bG) * a * 0.8, nb = bB + (1 - bB) * a * 0.6
          px[p] = to8(nb); px[p + 1] = to8(ng); px[p + 2] = to8(nr)
        }
      }
    }
  }

  /// Burn under the cheekbones (side→mouth-corner) and along the nose sides.
  /// Anchors derive from reliable landmarks (face sides 234/454, mouth corners
  /// 61/291, nose 6/4); opacity is intentionally low + very soft.
  /// R2 authored-UV face sculpt — see the Android `drawSculptMesh` doc comment.
  /// Contour = Multiply toward a warm neutral (tone-fair proportional darkening);
  /// highlight = screen-add. BGRA buffer. MIRROR Android.
  private func drawSculptMesh(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                              _ snap: FaceLandmarks.Snapshot, _ mesh: MakeupMesh, _ tex: MakeupTexture,
                              _ featureId: Int, _ amt: Float) {
    guard let subset = mesh.feature(featureId) else { return }
    MeshRaster.project(snap.xy, w, h, into: &meshXy)
    let darken = featureId == MakeupMesh.featureContour
    let lowFx = meshLowFx
    // Sculpt layers are the softest of all — they take the coarse block mode
    // with the other soft layers (largest painted coverage in the set).
    let st = softStep
    MeshRaster.rasterize(screenXy: meshXy, uv: mesh.uv, tris: mesh.tris, subset: subset, w: w, h: h, step: st) { x, y, u, v in
      let t = lowFx ? MeshRaster.nearestFetchRgba(tex, u, v) : MeshRaster.bilinearFetchRgba(tex, u, v)
      let cov = Float(t.a) / 255
      if cov > 0.004 {
        let density = Float(t.r) / 255
        let aC = cov * density * amt * 0.8
        let gH = cov * density * amt * 0.30
        if (darken && aC > 0.002) || (!darken && gH > 0.002) {
          let yEnd = min(y + st, h)
          let xEnd = min(x + st, w)
          var byi = y
          while byi < yEnd {
            var bxi = x
            while bxi < xEnd {
              let p = byi * rowBytes + bxi * 4
              let bb0 = Float(px[p]) / 255, gg0 = Float(px[p + 1]) / 255, rr0 = Float(px[p + 2]) / 255
              if darken {
                px[p] = self.to8(self.cMultiply(bb0, Self.contourB, aC))
                px[p + 1] = self.to8(self.cMultiply(gg0, Self.contourG, aC))
                px[p + 2] = self.to8(self.cMultiply(rr0, Self.contourR, aC))
              } else {
                px[p] = self.to8(self.cScreenAdd(bb0, gH))
                px[p + 1] = self.to8(self.cScreenAdd(gg0, gH))
                px[p + 2] = self.to8(self.cScreenAdd(rr0, gH))
              }
              bxi += 1
            }
            byi += 1
          }
        }
      }
    }
  }

  private func drawContour(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                           _ snap: FaceLandmarks.Snapshot, _ amt: Float) {
    // R2 mesh path: authored contour texture; legacy dodge/burn = kill-switch.
    if Self.meshMakeup, let mesh = makeupMesh, mesh.feature(MakeupMesh.featureContour) != nil,
       let tex = contourTex {
      drawSculptMesh(px, rowBytes, w, h, snap, mesh, tex, MakeupMesh.featureContour, amt)
      return
    }
    let L = pt(snap, 234), R = pt(snap, 454)
    let faceW = Float(hypot(R.x - L.x, R.y - L.y))
    if faceW < 8 { return }
    let mouthL = pt(snap, 61), mouthR = pt(snap, 291)
    let noseTop = pt(snap, 6), noseTip = pt(snap, 4)
    let noseAngle = Float(atan2(noseTip.y - noseTop.y, noseTip.x - noseTop.x))
    let capCheek = amt * 0.20, capNose = amt * 0.14
    // Cheek hollows: elongated ellipse from the face side toward the mouth corner.
    let chL = mid(L, mouthL, 0.45), chR = mid(R, mouthR, 0.45)
    let chAngL = Float(atan2(mouthL.y - L.y, mouthL.x - L.x))
    let chAngR = Float(atan2(mouthR.y - R.y, mouthR.x - R.x))
    softBrush(px, rowBytes, w, h, Float(chL.x), Float(chL.y), faceW * 0.20, faceW * 0.055, chAngL, capCheek, true)
    softBrush(px, rowBytes, w, h, Float(chR.x), Float(chR.y), faceW * 0.20, faceW * 0.055, chAngR, capCheek, true)
    // Nose sides: two thin vertical ellipses offset laterally from the bridge.
    let nMid = mid(noseTop, noseTip, 0.5)
    let perpX = -sinf(noseAngle), perpY = cosf(noseAngle)
    let off = faceW * 0.038
    softBrush(px, rowBytes, w, h, Float(nMid.x) - perpX * off, Float(nMid.y) - perpY * off,
              faceW * 0.022, faceW * 0.08, noseAngle, capNose, true)
    softBrush(px, rowBytes, w, h, Float(nMid.x) + perpX * off, Float(nMid.y) + perpY * off,
              faceW * 0.022, faceW * 0.08, noseAngle, capNose, true)
  }

  /// Dodge the high points: nose bridge, cheekbone tops, cupid's bow, chin and
  /// the glabella/brow-bone center. Warm-white, soft, low opacity.
  private func drawHighlight(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                             _ snap: FaceLandmarks.Snapshot, _ amt: Float) {
    // R2 mesh path: authored highlight texture; legacy bands = kill-switch.
    if Self.meshMakeup, let mesh = makeupMesh, mesh.feature(MakeupMesh.featureHighlight) != nil,
       let tex = highlightTex {
      drawSculptMesh(px, rowBytes, w, h, snap, mesh, tex, MakeupMesh.featureHighlight, amt)
      return
    }
    let L = pt(snap, 234), R = pt(snap, 454)
    let faceW = Float(hypot(R.x - L.x, R.y - L.y))
    if faceW < 8 { return }
    let faceAngle = Float(atan2(R.y - L.y, R.x - L.x))
    let noseTop = pt(snap, 6), noseTip = pt(snap, 4)
    let noseAngle = Float(atan2(noseTip.y - noseTop.y, noseTip.x - noseTop.x))
    let philtrum = pt(snap, 164), chin = pt(snap, 152), glabella = pt(snap, 151), forehead = pt(snap, 10)
    // Nose bridge.
    let nMid = mid(noseTop, noseTip, 0.45)
    softBrush(px, rowBytes, w, h, Float(nMid.x), Float(nMid.y), faceW * 0.026, faceW * 0.10, noseAngle, amt * 0.28, false)
    // #43 the 'raise up the face' offsets are rotated into the face frame — a raw
    // buffer-y lift (cy - faceW*0.02) points sideways on portrait (rotation 90/270)
    // buffers, where buffer-up isn't face-up. Local (0,-k) rotated by the 234↔454
    // faceAngle = (k·sin, -k·cos). MIRROR of Android.
    let ca = cosf(faceAngle), sa = sinf(faceAngle)
    let raise = faceW * 0.02
    let rox = raise * sa, roy = -raise * ca
    // Cheekbone tops (cheek centroid, raised toward the eye).
    let clc = centroidOf(snap, Self.leftCheek), crc = centroidOf(snap, Self.rightCheek)
    softBrush(px, rowBytes, w, h, Float(clc.x) + rox, Float(clc.y) + roy, faceW * 0.10, faceW * 0.05, faceAngle, amt * 0.22, false)
    softBrush(px, rowBytes, w, h, Float(crc.x) + rox, Float(crc.y) + roy, faceW * 0.10, faceW * 0.05, faceAngle, amt * 0.22, false)
    // Cupid's bow (above the upper lip).
    softBrush(px, rowBytes, w, h, Float(philtrum.x), Float(philtrum.y), faceW * 0.045, faceW * 0.025, faceAngle, amt * 0.20, false)
    // Chin (raised up the face, same rotated offset).
    softBrush(px, rowBytes, w, h, Float(chin.x) + rox, Float(chin.y) + roy, faceW * 0.05, faceW * 0.035, faceAngle, amt * 0.16, false)
    // Glabella / brow-bone center (subtle).
    let fc = mid(glabella, forehead, 0.5)
    softBrush(px, rowBytes, w, h, Float(fc.x), Float(fc.y), faceW * 0.07, faceW * 0.06, faceAngle, amt * 0.14, false)
  }

  // MARK: - selective brightening (teeth / sclera / under-eye)

  /// Whitens teeth inside the inner-lip opening: desaturate (kills yellow) + lift,
  /// gated to bright low-saturation pixels so gums/tongue/lips are spared.
  private func drawTeethWhiten(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                              _ snap: FaceLandmarks.Snapshot, _ amt: Float) {
    // Gate on mouth-openness (jawOpen blendshape): teeth are only visible when the mouth
    // is open, so fade whitening out on a closed mouth (avoids whitening the pressed-lip
    // seam). No blendshapes → keep prior behavior (bright+sat gate copes).
    let amtJaw = amt * (snap.hasBlend
      ? smoothstep(Self.jawTeethLo, Self.jawTeethHi, snap.jawOpen)
      : smoothstep(Self.jawTeethGeoLo, Self.jawTeethGeoHi, jawOpenGeo(snap)))
    if amtJaw <= 0 { return }
    let pts = Self.innerLips.map { pt(snap, $0) }
    let feather = Int(fw * 0.004) + 2
    guard let bb = bbox(pts, pad: CGFloat(feather) + 2, w, h), let md = maskData else { return }
    rasterMask({ ctx in ctx.addPath(self.path(snap, Self.innerLips)); ctx.fillPath() }, feather: feather, bb, slot: Self.slotTeeth)
    // 2.6 tone-even (re-scoped to Phase-3 tone work): measure the teeth luma percentile band so
    // each tooth can be normalized onto a canonical bright-even target (de-shadows uneven teeth
    // regardless of lighting). Per-region CDF→remap; teethEvenW=0 disables.
    var pLo: Float = 0, pHi: Float = 1, doEven = false
    if Self.teethEvenW > 0 {
      var hist = [Int](repeating: 0, count: Self.teethBins); var total = 0
      for yy in 0..<bb.h {
        let py = bb.y0 + yy
        for xx in 0..<bb.w {
          if md[py * maskRowBytes + bb.x0 + xx] == 0 { continue }
          let p = py * rowBytes + (bb.x0 + xx) * 4
          let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
          let y = lum(bR, bG, bB)
          if smoothstep(0.25, 0.5, y) <= 0 { continue }            // same bright gate as apply
          let mx = max(bR, max(bG, bB)), mn = min(bR, min(bG, bB))
          let sat = mx > 1e-3 ? (mx - mn) / mx : 0
          if 1 - smoothstep(0.35, 0.6, sat) <= 0 { continue }      // same sat gate as apply
          var bin = Int(y * Float(Self.teethBins - 1))
          if bin < 0 { bin = 0 } else if bin >= Self.teethBins { bin = Self.teethBins - 1 }
          hist[bin] += 1; total += 1
        }
      }
      if total >= Self.teethMinPix {
        pLo = percentile(hist, total, 0.2); pHi = percentile(hist, total, 0.8)
        if pHi - pLo > 0.02 { doEven = true }
      }
    }
    for yy in 0..<bb.h {
      let py = bb.y0 + yy
      for xx in 0..<bb.w {
        let m = Float(md[py * maskRowBytes + bb.x0 + xx]) / 255
        if m <= 0 { continue }
        let p = py * rowBytes + (bb.x0 + xx) * 4
        let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
        let y = lum(bR, bG, bB)
        let bright = smoothstep(0.25, 0.5, y) // teeth are light; skip dark mouth
        if bright <= 0 { continue }
        let mx = max(bR, max(bG, bB)), mn = min(bR, min(bG, bB))
        let sat = mx > 1e-3 ? (mx - mn) / mx : 0
        let satGate = 1 - smoothstep(0.35, 0.6, sat) // skip red gums/tongue
        let a = m * amtJaw * bright * satGate
        if a <= 0 { continue }
        // Hue-aware (2.11.5): target the yellow cast (B below the R/G average)
        // instead of graying every hue, so teeth read whiter (not grayer).
        // Neutral teeth (yellow≈0) get only the brighten lift.
        let rg = (bR + bG) * 0.5
        let yellowGate = smoothstep(Self.yellowLo, Self.yellowHi, max(0, rg - bB))
        var nR = bR
        var nG = bG
        var nB = bB + (rg - bB) * Self.deYellow * yellowGate // lift blue toward neutral → de-yellow
        nR += (1 - nR) * Self.whitenLift; nG += (1 - nG) * Self.whitenLift; nB += (1 - nB) * Self.whitenLift
        if doEven {
          // 2.6 tone-even: normalize this tooth's luma onto the canonical bright band.
          let s = toneEvenScale(y, pLo, pHi, Self.teethTargetLo, Self.teethTargetHi, Self.teethEvenW)
          nR *= s; nG *= s; nB *= s
        }
        px[p] = to8(bB + (nB - bB) * a)
        px[p + 1] = to8(bG + (nG - bG) * a)
        px[p + 2] = to8(bR + (nR - bR) * a)
      }
    }
  }

  /// Brightens + de-reddens the eye whites (sclera): inside the eye opening but
  /// outside the iris, gated to bright pixels + EAR (hides on blink).
  private func drawEyeBrighten(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                              _ snap: FaceLandmarks.Snapshot, _ amt: Float) {
    brightenOneSclera(px, rowBytes, w, h, snap, amt * eyeVisibleGate(snap, Self.ear0, Self.ear1), Self.iris0Center, Self.iris0Ring, Self.eyeRing0, Self.ear0, snap.blinkRight, Self.slotSclera0)
    brightenOneSclera(px, rowBytes, w, h, snap, amt * eyeVisibleGate(snap, Self.ear1, Self.ear0), Self.iris1Center, Self.iris1Ring, Self.eyeRing1, Self.ear1, snap.blinkLeft, Self.slotSclera1)
  }

  private func brightenOneSclera(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                                 _ snap: FaceLandmarks.Snapshot, _ amt: Float,
                                 _ center: Int, _ ring: [Int], _ eyeRing: [Int], _ ear: [Int], _ blink: Float, _ slot: Int) {
    let gate = eyeOpenGate(snap, ear, blink)
    if gate <= 0 { return }
    let cpt = pt(snap, center)
    var rr: CGFloat = 0
    for id in ring { let e = pt(snap, id); rr += hypot(e.x - cpt.x, e.y - cpt.y) }
    rr /= CGFloat(ring.count)
    if rr < 2 { return }
    let R = Float(rr)
    guard let bb = bbox(eyeRing.map { pt(snap, $0) }, pad: 2, w, h), let md = maskData else { return }
    rasterMask({ ctx in ctx.addPath(self.path(snap, eyeRing)); ctx.fillPath() }, feather: Int(R * 0.10), bb, slot: slot)
    let cx = Float(cpt.x), cy = Float(cpt.y)
    for yy in 0..<bb.h {
      let py = bb.y0 + yy
      for xx in 0..<bb.w {
        let eyeA = Float(md[py * maskRowBytes + bb.x0 + xx]) / 255
        if eyeA <= 0 { continue }
        let dx = Float(bb.x0 + xx) - cx, dy = Float(py) - cy
        let d = (dx * dx + dy * dy).squareRoot()
        let scleraM = smoothstep(R * Self.scleraRampStart, R * Self.scleraRampEnd, d) // 0 in iris → 1 outside
        if scleraM <= 0 { continue }
        let p = py * rowBytes + (bb.x0 + xx) * 4
        let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
        let y = lum(bR, bG, bB)
        let bright = smoothstep(0.35, 0.6, y) // sclera is bright; skip lashes
        let a = eyeA * amt * gate * scleraM * bright
        if a <= 0 { continue }
        let avgGB = (bG + bB) * 0.5
        var nR = bR - max(0, bR - avgGB) * Self.scleraDebloodshot // de-bloodshot
        var nG = bG, nB = bB
        nR += (1 - nR) * Self.scleraLift; nG += (1 - nG) * Self.scleraLift; nB += (1 - nB) * Self.scleraLift
        px[p] = to8(bB + (nB - bB) * a)
        px[p + 1] = to8(bG + (nG - bG) * a)
        px[p + 2] = to8(bR + (nR - bR) * a)
      }
    }
  }

  /// Lifts the tear-trough: a heavily-feathered ellipse below each eye, gated to
  /// mid/bright skin, brightens (warm-biased) to reduce the under-eye shadow.
  private func drawUnderEye(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                           _ snap: FaceLandmarks.Snapshot, _ amt: Float) {
    underEyeOne(px, rowBytes, w, h, snap, amt, Self.eyeRing0)
    underEyeOne(px, rowBytes, w, h, snap, amt, Self.eyeRing1)
  }

  private func underEyeOne(_ px: UnsafeMutablePointer<UInt8>, _ rowBytes: Int, _ w: Int, _ h: Int,
                           _ snap: FaceLandmarks.Snapshot, _ amt: Float, _ eyeRing: [Int]) {
    let pts = eyeRing.map { pt(snap, $0) }
    var cxs: Float = 0, cys: Float = 0
    for q in pts { cxs += Float(q.x); cys += Float(q.y) }
    let cx = cxs / Float(pts.count), cy = cys / Float(pts.count)
    // #43 face-frame placement: the old buffer-space drop (ucy = maxY + ew*0.30, axis-
    // aligned ellipse) painted BESIDE the eye on portrait (rotation 90/270) buffers,
    // where buffer-down isn't face-down. Rotate into the face frame instead — 234↔454
    // roll axis (same ca/sa pattern as drawBlush), eye extents measured in that frame,
    // ellipse evaluated in rotated (dxr,dyr) coords. MIRROR of Android.
    let fl = pt(snap, 234), frp = pt(snap, 454)
    let faceAngle = Float(atan2(frp.y - fl.y, frp.x - fl.x))
    let ca = cosf(faceAngle), sa = sinf(faceAngle)
    var uMin = Float.greatestFiniteMagnitude, uMax = -Float.greatestFiniteMagnitude
    var vMin = Float.greatestFiniteMagnitude, vMax = -Float.greatestFiniteMagnitude
    for q in pts {
      let ox = Float(q.x) - cx, oy = Float(q.y) - cy
      let u = ox * ca + oy * sa, v = -ox * sa + oy * ca
      uMin = min(uMin, u); uMax = max(uMax, u)
      vMin = min(vMin, v); vMax = max(vMax, v)
    }
    let ew = uMax - uMin // eye width along the face axis (not the buffer x extent)
    if ew < 4 { return }
    // Down-the-face offset from the eye CENTROID: half the lid height reaches the lower
    // lid (the old maxY anchor), then the legacy ew*0.30 drop. '+v = down' is
    // disambiguated toward chin landmark 152 — if the rotated offset points away from
    // the chin, flip it — so a flipped/mirrored axis can't place the patch above the eye.
    var off = (vMax - vMin) * 0.5 + ew * 0.30
    let chin = pt(snap, 152)
    let chinV = -(Float(chin.x) - cx) * sa + (Float(chin.y) - cy) * ca
    if chinV < 0 { off = -off }
    let ucx = cx - sa * off // rotated (0, off): x = cx - sin·off, y = cy + cos·off
    let ucy = cy + ca * off
    let rx = ew * 0.55, ry = ew * 0.38
    let rmax = CGFloat(max(rx, ry))
    guard let bb = bbox([CGPoint(x: CGFloat(ucx) - rmax, y: CGFloat(ucy) - rmax),
                         CGPoint(x: CGFloat(ucx) + rmax, y: CGFloat(ucy) + rmax)], pad: 0, w, h) else { return }
    for yy in 0..<bb.h {
      let py = bb.y0 + yy
      for xx in 0..<bb.w {
        let ox = Float(bb.x0 + xx) - ucx, oy = Float(py) - ucy
        let dxr = ox * ca + oy * sa, dyr = -ox * sa + oy * ca
        let dx = dxr / rx
        let dy = dyr / ry
        let nd = (dx * dx + dy * dy).squareRoot()
        if nd >= 1 { continue }
        let t = smoothstep(1, 0, nd)
        let aMask = t * t // heavy feather toward the edge
        let p = py * rowBytes + (bb.x0 + xx) * 4
        let bB = Float(px[p]) / 255, bG = Float(px[p + 1]) / 255, bR = Float(px[p + 2]) / 255
        let y = lum(bR, bG, bB)
        let skinish = smoothstep(0.22 * skinRef(), 0.59 * skinRef(), y) // skip very dark (nostril/hair)
        let a = aMask * amt * skinish * 0.7
        if a <= 0 { continue }
        let nR = bR + (1 - bR) * 0.12
        let nG = bG + (1 - bG) * 0.10
        let nB = bB + (1 - bB) * 0.07 // less blue lift = warmer
        px[p] = to8(bB + (nB - bB) * a)
        px[p + 1] = to8(bG + (nG - bG) * a)
        px[p + 2] = to8(bR + (nR - bR) * a)
      }
    }
  }

  // MARK: - accessories (transparent PNGs; SRC_OVER is correct)

  // Head-spanning accessories (crown / flowerCrown / partyHat / catEars / bunnyEars / halo)
  // are sized off headWidth() — the temple pair 127↔356 × headWidthK — with each item's
  // widthScale = its target fraction of head width DIVIDED BY that PNG's alpha-fill
  // fraction (so transparent padding no longer makes items read small). Glasses /
  // sunglasses / mustache keep raw faceW = dist(234,454) (mesh-scaled — unchanged).
  // 1.08 → 1.22 after the 2026-07-05 device test: the June retune assumed the temple pair
  // is ~30% wider than the cheek pair 234↔454, but both sit on the SAME face-oval
  // silhouette ring (|127↔356| ≈ |234↔454|), so every head item rendered ~15% small and —
  // because vertical offsets are topFrac·imgH ∝ width — visibly LOW on the head. 1.22
  // restores the intended skull+hair width over the mesh silhouette. DEVICE-TUNABLE live
  // via the diagnostics debug channel ("headWidthK"); locked accessor like the other
  // cross-thread flags (the Android mirror HEAD_W_K is @Volatile).
  private static let headWidthLock = NSLock()
  private static var _headWidthK: CGFloat = 1.22
  static var headWidthK: CGFloat {
    get { headWidthLock.lock(); defer { headWidthLock.unlock() }; return _headWidthK }
    set { headWidthLock.lock(); defer { headWidthLock.unlock() }; _headWidthK = newValue }
  }

  /// #98 Immutable snapshot of the nine accessory enable/image pairs, taken once at the
  /// top of `draw`. Each pair collapses to its CGImage (nil = off or art not yet loaded),
  /// so the anyAccessory gate and the composite always see the same set. MIRROR of
  /// Android AccessorySnap.
  private struct AccessorySnap {
    let glasses: CGImage?, crown: CGImage?, catEars: CGImage?
    let sunglasses: CGImage?, flowerCrown: CGImage?, partyHat: CGImage?
    let bunnyEars: CGImage?, mustache: CGImage?, halo: CGImage?
    var any: Bool {
      glasses != nil || crown != nil || catEars != nil ||
        sunglasses != nil || flowerCrown != nil || partyHat != nil ||
        bunnyEars != nil || mustache != nil || halo != nil
    }
  }

  // #34/#54 (vs Android): the iOS composite draws with a CGContext wrapped DIRECTLY
  // around the frame's pixel base — no full-frame copy in/out and no persistent
  // accessory scratch to bound or lazily allocate. Android's union-bbox copy passes
  // and lazy bitmap/canvas/argb scratch have no analog here.
  private func drawAccessories(_ base: UnsafeMutableRawPointer, _ rowBytes: Int, _ w: Int, _ h: Int,
                               _ snap: FaceLandmarks.Snapshot, _ acc: AccessorySnap, _ cf: Float) {
    let bitmapInfo = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    guard let ctx = CGContext(data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: rowBytes,
                              space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: bitmapInfo) else { return }
    ctx.translateBy(x: 0, y: CGFloat(h))
    ctx.scaleBy(x: 1, y: -1)
    // #47/R5 Fade accessories by the same confidence/head-pose cf as the makeup layers,
    // so they ease out on track loss / at the extreme-pose gate instead of popping at
    // the shared cf<=0 early-return. The 1.5× headroom keeps them FULLY opaque until
    // cf < 2/3 (2026-07-05 device fix: a linear cf fade made accessories visibly ghost
    // on every routine detection miss during head motion — physical objects shouldn't
    // breathe with tracker confidence; now they only fade over the last stretch of a
    // real track loss). MIRROR of Android accPaint alpha.
    ctx.setAlpha(min(1, CGFloat(cf) * 1.5))
    if let img = acc.glasses { drawGlasses(ctx, snap, img) }
    if let img = acc.crown { drawCrown(ctx, snap, img) }
    if let img = acc.catEars { drawCatEars(ctx, snap, img) }
    if let img = acc.sunglasses { drawSunglasses(ctx, snap, img) }
    if let img = acc.flowerCrown { drawFlowerCrown(ctx, snap, img) }
    if let img = acc.partyHat { drawPartyHat(ctx, snap, img) }
    if let img = acc.bunnyEars { drawBunnyEars(ctx, snap, img) }
    if let img = acc.mustache { drawMustache(ctx, snap, img) }
    if let img = acc.halo { drawHalo(ctx, snap, img) }
  }

  private func path(_ snap: FaceLandmarks.Snapshot, _ idx: [Int]) -> CGPath {
    let p = CGMutablePath(); addRing(p, snap, idx); return p
  }

  private func faceWidthAngle(_ left: CGPoint, _ right: CGPoint) -> (CGFloat, CGFloat) {
    let dx = right.x - left.x, dy = right.y - left.y
    return (hypot(dx, dy), atan2(dy, dx))
  }

  /// True head width in px from the temple pair (127 ↔ 356), scaled by [headWidthK] for the
  /// skull/hair beyond the mesh. Width basis for head-spanning accessories. MIRROR of Android.
  private func headWidth(_ snap: FaceLandmarks.Snapshot) -> CGFloat {
    let l = pt(snap, 127), r = pt(snap, 356)
    return hypot(r.x - l.x, r.y - l.y) * Self.headWidthK
  }

  /// #46 Head-axis anchor for the ear accessories: project the forehead landmark (`top`,
  /// pt 10) onto the head axis through the cheek midpoint, so the anchor stays on the
  /// roll-rotated axis instead of mixing roll-invariant x with rotated y (which slid the
  /// ears ~0.25·faceW sideways at ~25° roll). At zero roll this is exactly the old
  /// ((left.x+right.x)/2, top.y). MIRROR of Android headTopAnchor.
  private func headTopAnchor(_ left: CGPoint, _ right: CGPoint, _ top: CGPoint) -> CGPoint {
    let midX = (left.x + right.x) / 2
    let midY = (left.y + right.y) / 2
    let dx = right.x - left.x
    let dy = right.y - left.y
    let len = hypot(dx, dy)
    if len < 1e-3 { return CGPoint(x: midX, y: top.y) }
    let px = -dy / len // unit perpendicular of (right − left) = the head axis
    let py = dx / len
    let t = (top.x - midX) * px + (top.y - midY) * py
    return CGPoint(x: midX + px * t, y: midY + py * t)
  }

  private func drawAccessory(_ ctx: CGContext, _ img: CGImage, anchor: CGPoint,
                             faceW: CGFloat, angle: CGFloat, widthScale: CGFloat, topFrac: CGFloat) {
    guard img.width > 0 else { return }
    let imgW = faceW * widthScale
    let imgH = imgW * CGFloat(img.height) / CGFloat(img.width)
    ctx.saveGState()
    ctx.translateBy(x: anchor.x, y: anchor.y)
    ctx.rotate(by: angle)
    let rect = CGRect(x: -imgW / 2, y: -imgH * topFrac, width: imgW, height: imgH)
    // The accessory context is globally flipped (scaleBy 1,-1) to match top-left
    // landmark space; `ctx.draw(image:)` honors that flip and would render the PNG
    // upside down. Re-flip within the rect so the image draws upright (same bounds).
    ctx.translateBy(x: rect.minX, y: rect.maxY)
    ctx.scaleBy(x: 1, y: -1)
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: rect.width, height: rect.height))
    ctx.restoreGState()
  }

  private func drawGlasses(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let left = pt(snap, 234), right = pt(snap, 454), nose = pt(snap, 6)
    let (fwid, ang) = faceWidthAngle(left, right)
    drawAccessory(ctx, img, anchor: nose, faceW: fwid, angle: ang, widthScale: 1.1, topFrac: 0.35)
  }

  private func drawCrown(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let forehead = pt(snap, 10)
    let (_, ang) = faceWidthAngle(pt(snap, 234), pt(snap, 454)) // roll axis only
    // widthScale 1.04 ≈ 1.00 head-width / 0.96 PNG fill.
    drawAccessory(ctx, img, anchor: forehead, faceW: headWidth(snap), angle: ang, widthScale: 1.04, topFrac: 1.0)
  }

  private func drawCatEars(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let left = pt(snap, 234), right = pt(snap, 454), top = pt(snap, 10)
    let (_, ang) = faceWidthAngle(left, right) // roll axis only
    let center = headTopAnchor(left, right, top) // #46 stays on the head axis under roll
    // widthScale 1.08 ≈ 1.05 head-width / 0.97 PNG fill.
    drawAccessory(ctx, img, anchor: center, faceW: headWidth(snap), angle: ang, widthScale: 1.08, topFrac: 0.85)
  }

  // Sunglasses share the glasses placement (nose-bridge anchor).
  private func drawSunglasses(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let left = pt(snap, 234), right = pt(snap, 454), nose = pt(snap, 6)
    let (fwid, ang) = faceWidthAngle(left, right)
    drawAccessory(ctx, img, anchor: nose, faceW: fwid, angle: ang, widthScale: 1.1, topFrac: 0.35)
  }

  // Flower crown sits on the hairline like the crown.
  private func drawFlowerCrown(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let forehead = pt(snap, 10)
    let (_, ang) = faceWidthAngle(pt(snap, 234), pt(snap, 454)) // roll axis only
    // widthScale 1.04 ≈ 1.00 head-width / 0.96 PNG fill.
    drawAccessory(ctx, img, anchor: forehead, faceW: headWidth(snap), angle: ang, widthScale: 1.04, topFrac: 1.0)
  }

  // Party hat perches above the forehead (tall PNG, narrower than the face).
  private func drawPartyHat(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let forehead = pt(snap, 10)
    let (_, ang) = faceWidthAngle(pt(snap, 234), pt(snap, 454)) // roll axis only
    // widthScale 0.92 ≈ 0.60 head-width / 0.65 PNG fill — party_hat art fills only ~65% of its
    // canvas, so the division restores the intended on-head width (it was the most undersized).
    // Long-term: re-canvas party_hat.png tighter (~96% fill), then set this back to ~0.60.
    drawAccessory(ctx, img, anchor: forehead, faceW: headWidth(snap), angle: ang, widthScale: 0.92, topFrac: 1.0)
  }

  // Bunny ears share the cat-ears placement (top-of-head center anchor).
  private func drawBunnyEars(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let left = pt(snap, 234), right = pt(snap, 454), top = pt(snap, 10)
    let (_, ang) = faceWidthAngle(left, right) // roll axis only
    let center = headTopAnchor(left, right, top) // #46 stays on the head axis under roll
    // widthScale 1.02 ≈ 1.00 head-width / 0.98 PNG fill.
    drawAccessory(ctx, img, anchor: center, faceW: headWidth(snap), angle: ang, widthScale: 1.02, topFrac: 0.85)
  }

  // Mustache anchors at the philtrum (landmark 164) just below the nose.
  private func drawMustache(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let left = pt(snap, 234), right = pt(snap, 454), philtrum = pt(snap, 164)
    let (fwid, ang) = faceWidthAngle(left, right)
    drawAccessory(ctx, img, anchor: philtrum, faceW: fwid, angle: ang, widthScale: 0.62, topFrac: 0.30)
  }

  // Halo floats above the head: large topFrac lifts it off the forehead anchor.
  private func drawHalo(_ ctx: CGContext, _ snap: FaceLandmarks.Snapshot, _ img: CGImage) {
    let forehead = pt(snap, 10)
    let (_, ang) = faceWidthAngle(pt(snap, 234), pt(snap, 454)) // roll axis only
    // widthScale 1.06 ≈ 0.95 head-width / 0.90 PNG fill. topFrac 4.0 floats it above the head.
    drawAccessory(ctx, img, anchor: forehead, faceW: headWidth(snap), angle: ang, widthScale: 1.06, topFrac: 4.0)
  }

  // #10 Catmull-Rom contour smoothing — MIRROR of Android CONTOUR_SMOOTH/CONTOUR_SEG. Densifies
  // the sparse landmark polygons (lips/eyes/eyeshadow/brows) into smooth curves so close-up makeup
  // edges aren't faceted. contourSeg = points emitted per landmark edge.
  private static let contourSmooth = true
  // 4 → 6 (2026-07-05 round-2, MIRROR Android): 4 segments/edge still read faceted
  // on lip/shadow edges at selfie distance.
  private static let contourSeg = 6

  // 2.1 Linear-light composites. When true, Soft-Light / Multiply / screen / setLum(Color)
  // composite in linear light (sRGB↔linear via s2l/l2s, Rec.709 luma) instead of on gamma-
  // encoded bytes — physically correct mid-tones, the biggest makeup-realism lever. NOW ON
  // (v0.6 quality pass) — the composite math is parity-locked (parity_color_math.dart tests both
  // modes), so the only on-device follow-up is OPACITY CALIBRATION (translucent eyeshadow/blush
  // may want a small opacity bump in the Dart presets; the luminance-preserving Color-blend
  // products lips/eye-colour are ~unchanged). MIRROR of Android LINEAR_BLEND — keep transfer
  // constants + Rec.709 weights identical. Flip back to false to A/B the legacy gamma composite.
  private static let linearBlend = true

  // Mask-stability EMA (1.1) — MIRROR of the Android FaceEffects companion; keep tunables
  // in sync. Each polygon-mask call-site gets a stable "slot" so its rasterized alpha can
  // be temporally smoothed against the previous frame, killing the sub-pixel edge "crawl"
  // that survives landmark smoothing on a near-still face. MOTION-GATED: any perceptible
  // inter-frame movement forces the new mask through unchanged, so it never ghosts on motion.
  // A.3 (makeup rework): runtime flag (`maskEma` on the debug channel); also forced
  // off per-frame via `trackingSync` while the tracker runs frame-exact sync
  // landmarks. MIRROR Android MASK_EMA.
  static var maskEMA = true

  // B.3 diagnostics flag (`makeupDebugGrid` on the debug channel): render the
  // canonical-UV debug grid warped by the live mesh instead of trusting the
  // makeup shapes blind. The plugin lazy-loads mesh_data.bin + debug_grid.png
  // when this flips on. MIRROR of Android MAKEUP_DEBUG_GRID.
  static var makeupDebugGrid = false

  // D mesh-makeup master switch (`meshMakeup` debug flag): ON = canonical-UV
  // textured rendering per feature (falls back per-feature to the legacy
  // procedural path while mesh/texture assets are missing); OFF = the legacy
  // renderer wholesale — the rollout kill-switch (R2). MIRROR Android MESH_MAKEUP.
  static var meshMakeup = true


  // Blush alpha gain over the authored (soft-peaked) density — probe-tuned;
  // expectation locked in mesh_strength_probe_test.dart. MIRROR Android.
  private static let blushGain: Float = 1.75

  // R2 contour pigment: warm neutral (#8B7060) — Multiply darkens the skin
  // proportionally, so depth reads tone-fair on every base. MIRROR Android.
  private static let contourR: Float = 0.545
  private static let contourG: Float = 0.439
  private static let contourB: Float = 0.376
  private static let maskEmaAlpha: Float = 0.3   // still-face weight on the NEW mask (lower = smoother)
  private static let maskMoveLo: Float = 0.003   // region motion (frac of faceW) where smoothing eases off
  // 0.018 → 0.012 (2026-07-05 round-2, MIRROR Android): reach full passthrough at
  // moderate head motion — the EMA'd mask added ~half a frame of trail on top of
  // landmark staleness in the mid band.
  private static let maskMoveHi: Float = 0.012   // motion where it's full passthrough (alpha = 1)
  private static let slotIris0 = 1
  private static let slotIris1 = 2
  private static let slotShadowL = 3
  private static let slotShadowR = 4
  private static let slotBrowL = 5
  private static let slotBrowR = 6
  private static let slotLiner0 = 7
  private static let slotLiner1 = 8
  private static let slotTeeth = 9
  private static let slotSclera0 = 10
  private static let slotSclera1 = 11
  private static let maskSlots = 12

  // Eyeshadow shimmer (2.6) tunables — MIRROR of the Android FaceEffects companion;
  // keep both files in sync. Flakes are anchored to lid-relative cells so they stick
  // to the lid; a sparse subset twinkle over time, denser toward the lash, brightest
  // in a catch-light band that slides with head yaw.
  private static let shimmerCell: Float = 2        // flake cell size (px) in lid space
  private static let shimmerThr: Float = 0.86      // hash > THR → flake (~14% of cells)
  private static let shimmerThrW: Float = 0.06     // soft flake edge width
  private static let shimmerSpeed: Float = 0.18    // sin rad/frame (~1.2 s/cycle @30fps)
  private static let shimmerBandK: Float = 0.006   // yaw(deg)→band-center shift; sign = drawLips lkx
  private static let shimmerBandW: Float = 0.45    // catch-light band half-width in u
  private static let shimmerBandFloor: Float = 0.45 // off-band flakes still faintly twinkle
  private static let shimmerSheenW: Float = 0.22   // continuous satin weight
  private static let shimmerFlakeW: Float = 0.85   // flake (sparkle) weight

  // 2.7 / 2.11 polish tunables — MIRROR of the Android FaceEffects companion. Each
  // default is a near-no-op so the shipped look isn't regressed.
  private static let irisSatCap: Float = 1.6        // 2.7 max iris chroma boost (1.0 = off)
  private static let aoFloor: Float = 0.65          // 2.11.1 burn on lit skin (1.0 = flat burn)
  private static let blushEllipseMix: Float = 0.5   // 2.11.3 circle→fitted ellipse (0 = exact circle)
  private static let blushEllipsePad: Float = 1.35  // 2.11.3 landmark-extent → blush footprint
  private static let thickFloor: Float = 0.35       // 2.11.4 min eyeliner thickness as lid closes
  private static let deYellow: Float = 0.6          // 2.11.5 blue-deficit correction strength
  // Retouch strengths. MIRROR Android + `parity_color_math.dart`, which pins them.
  private static let whitenLift: Float = 0.18       // teeth brighten (was 0.10)
  /// Sclera lift toward white (was 0.18 — invisible after the gates multiply out).
  private static let scleraLift: Float = 0.30
  /// Pulls red toward the green/blue average. This is what makes an eye read as CLEAR
  /// rather than merely bright, so it carries more of the effect than the lift does.
  private static let scleraDebloodshot: Float = 0.55
  /// Sclera ramp in multiples of the iris radius. The iris edge must stay untouched —
  /// brightening it is the "glowing alien eyes" failure — but ending at 1.15 spent most
  /// of the visible sclera fading in, so it ends at 1.05 now.
  private static let scleraRampStart: Float = 0.95
  private static let scleraRampEnd: Float = 1.05
  private static let yellowLo: Float = 0.02         // 2.11.5 yellow-cast gate ramp lo
  private static let yellowHi: Float = 0.12         // 2.11.5 yellow-cast gate ramp hi

  // jawOpen blendshape gate for teeth-whiten (0 = mouth closed → 1 = open). MIRROR Android.
  private static let jawTeethLo: Float = 0.06       // jawOpen where teeth-whiten fades in
  private static let jawTeethHi: Float = 0.22       // jawOpen where teeth-whiten reaches full
  // Geometric mouth-openness thresholds for `jawOpenGeo` (inner-lip gap / face height),
  // used when no jawOpen blendshape is available. A closed mouth measures ~0.005 (device
  // log, HONOR BRP-NX1 2026-09-11: 0.0022-0.0058 closed and talking). MIRROR Android.
  private static let jawTeethGeoLo: Float = 0.014
  private static let jawTeethGeoHi: Float = 0.035
  // `eyeVisibleGate` thresholds on the two eyes' width ratio: ≈1.0 frontal on both eyes,
  // falling as the head turns and the far eye foreshortens. MIRROR Android.
  private static let eyeVisLo: Float = 0.40
  private static let eyeVisHi: Float = 0.70


  // 2.5 eyeshadow extras (MIRROR Android).
  private static let shimmerDuo: Float = 0.4        // duochrome per-flake hue rotation (0 = monochrome)
  private static let innerCornerW: Float = 0.5      // inner-corner highlight opacity (0 disables)
  private static let innerCornerTint: Float = 0.75  // champagne = crease pigment lightened toward white
  private static let innerCorner0 = 133             // inner (tear-duct) corner, eye 0
  private static let innerCorner1 = 362             // inner (tear-duct) corner, eye 1

  // 2.3 box-UV eyeshadow material (procedural bootstrap; 0 disables). MIRROR Android.
  private static let eyeMaterialW: Float = 0.22     // material density modulation depth
  private static let eyeMaterialFreq: Float = 6     // noise cells across the lid (UV → lattice)

  // 2.6 teeth tone-evening (per-region CDF → canonical band; 0 disables). MIRROR Android.
  private static let teethEvenW: Float = 0.30       // evening strength (blend toward canonical band)
  private static let teethTargetLo: Float = 0.55    // canonical 20th-pct tooth luma
  private static let teethTargetHi: Float = 0.92    // canonical 80th-pct tooth luma
  private static let teethBins = 32                 // luma histogram bins
  private static let teethMinPix = 24               // min teeth pixels before evening engages

  // #45 region-local lightThin: luma histogram bins for the per-region P85 (maskP85 /
  // the drawBlush ellipse pre-pass). MIRROR Android.
  private static let regionHistBins = 32

  // Landmark index groups (mirror the Android FaceEffects).
  // Reliable mid-face skin landmarks (cheeks/nose/forehead) for the per-face
  // skin-luminance reference — avoids eyes/brows/lips/nostrils/hairline.
  private static let skinSample = [50, 280, 101, 330, 205, 425, 36, 266, 4, 195, 5, 1, 197, 151, 9, 8]
  private static let outerLips = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
  private static let innerLips = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
  // Eyeshadow lid regions (above each eye). The first creaseArcN entries are the
  // upper (crease / brow-side) arc; the remainder is the infraorbital return row.
  // The crease arc anchors the tv=0 stop of the crease→lash ramp (#8b).
  private static let leftEyeshadow = [226, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25]
  private static let rightEyeshadow = [463, 414, 286, 258, 257, 259, 260, 467, 446, 255, 339, 254, 253, 252, 256, 341]
  private static let creaseArcN = 9
  private static let leftCheek = [116, 111, 117, 118, 119, 120, 121, 126, 142]
  private static let rightCheek = [345, 340, 346, 347, 348, 349, 350, 355, 371]
  // Eyebrow polygons (lower edge then upper edge → closed ring). Validate on
  // device; the hair-gate keeps an imperfect polygon from painting skin.
  private static let rightBrow = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70]
  private static let leftBrow = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300]
  // Upper lash line per eye, ordered inner→outer (top arc of each eye ring). The
  // eyeliner sliver is built above these; validate on device (EAR-gate is safe).
  private static let lashUp0 = [133, 173, 157, 158, 159, 160, 161, 246, 33]
  private static let lashUp1 = [362, 398, 384, 385, 386, 387, 388, 466, 263]
  private static let iris0Center = 468
  private static let iris0Ring = [469, 470, 471, 472]
  private static let iris1Center = 473
  private static let iris1Ring = [474, 475, 476, 477]
  private static let eyeRing0 = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
  private static let eyeRing1 = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
  private static let ear0 = [33, 160, 158, 133, 153, 144]
  private static let ear1 = [362, 385, 387, 263, 373, 380]
}

// MARK: - GPU makeup request (geometry + gating only; all pixel work happens in MakeupGpu)

extension FaceEffects {

  /// Resolves everything the GPU makeup stage needs for this frame. This is the same gating / geometry
  /// the CPU `draw*` functions computed (confidence + head-pose fade, blink / visibility gates, liner
  /// centre line, under-eye ellipse, iris radius, ...), minus every per-pixel loop. nil = nothing to draw.
  func makeupRequest(snapshot snap: FaceLandmarks.Snapshot, w: Int, h: Int, lowFx: Bool, ageMs: Float = 0) -> MakeupGpu.Request? {
    // Advance the shimmer clock first (before any early return) like draw() does.
    frameCounter = (frameCounter &+ 1) % 100000
    gpuAdvancedFrame = true
    let plan = gpuPlan()
    guard plan.any, snap.count >= 478 else { return nil }
    fw = CGFloat(w); fh = CGFloat(h)
    do { let l = pt(snap, 234), r = pt(snap, 454); faceWpx = Float(hypot(r.x - l.x, r.y - l.y)) }

    var cf = snap.confidence
    if snap.hasPose {
      cf *= (1 - smoothstep(50, 75, abs(snap.headYaw))) * (1 - smoothstep(40, 65, abs(snap.headPitch)))
    }
    // Fast head motion: the landmarks trail the face, so face-anchored makeup would land beside it. Fade it
    // smoothly (head points only, low-passed, instant-ish attack on release) — same idea as the lipstick gate.
    var motionGate: Float = 1
    if let v = snap.velocity, v.count >= 2 * 478 {
      let faceWn = abs(snap.xy[2 * 454] - snap.xy[2 * 234])
      if faceWn > 1e-4 {
        var sp: Float = 0
        for a in [1, 10, 234, 454] { sp += (v[2 * a] * v[2 * a] + v[2 * a + 1] * v[2 * a + 1]).squareRoot() }
        mkSpeedSmoothed += ((sp / 4) / faceWn - mkSpeedSmoothed) * 0.15
        let drift = mkSpeedSmoothed * max(ageMs, 16) / 1000
        motionGate = (1 - smoothstep(0.6, 1.4, drift)) * (1 - smoothstep(4.5, 8.0, mkSpeedSmoothed)) // same as the lipstick gate: only a real head shake fades
      }
    }
    mkGateSmoothed += (motionGate - mkGateSmoothed) * (motionGate > mkGateSmoothed ? 0.35 : 0.6)
    cf *= mkGateSmoothed
    if cf <= 0.004 { return nil }

    var req = MakeupGpu.Request(snapshot: snap, mesh: makeupMesh, lowFx: lowFx || meshLowFx)
    req.frame = Float(frameCounter)

    if plan.contour { req.contourTex = contourTex; req.contourAmt = Float(contour) * cf }
    if plan.highlight { req.highlightTex = highlightTex; req.highlightAmt = Float(highlight) * cf }

    if plan.shadow, let c = eyeshadow {
      let t1 = rgb(gradedTint(c))
      var t2 = (t1.0 * 0.65, t1.1 * 0.65, t1.2 * 0.65)
      if let c2 = eyeshadowColor2 { t2 = rgb(gradedTint(c2)) }
      req.shadowTex = eyeshadowTex
      req.shadowOp = Float(eyeshadowOpacity) * cf
      req.t1 = t1; req.t2 = t2
      req.shimmerW = (eyeshadowShimmer > 0 && !suppressShimmer) ? Float(eyeshadowShimmer) : 0
      req.yawShift = snap.hasPose ? min(1, max(-1, snap.headYaw / 45)) * 0.06 : 0
    }
    if plan.brows, let c = brows {
      req.browTex = browTex; req.browOp = Float(browOpacity) * cf; req.browTint = rgb(gradedTint(c))
    }
    if plan.blush, let c = blush {
      req.blushTex = blushTex; req.blushOp = Float(blushOpacity) * cf; req.blushTint = rgb(gradedTint(c))
    }
    if plan.liner, let c = eyeliner {
      let op = Float(eyelinerOpacity) * cf
      req.linerTint = rgb(gradedTint(c))
      if let l = linerGeometry(snap, op * eyeVisibleGate(snap, Self.ear0, Self.ear1), Self.lashUp0, Self.eyeRing0, Self.ear0, snap.blinkRight) {
        req.liners.append(l)
      }
      if let l = linerGeometry(snap, op * eyeVisibleGate(snap, Self.ear1, Self.ear0), Self.lashUp1, Self.eyeRing1, Self.ear1, snap.blinkLeft) {
        req.liners.append(l)
      }
    }

    // Eyes: iris colour + sclera brightening share the (soft-edged) eye-opening polygon.
    if plan.eyeColor || plan.sclera {
      let irisOp = plan.eyeColor ? Float(eyeColorOpacity) * cf : 0
      let scAmt = plan.sclera ? Float(eyeBrightening) * cf : 0
      if plan.eyeColor, let c = eyeColor { req.eyeColorTint = rgb(gradedTint(c)) }
      var rSum: Float = 0
      for i in 0..<2 {
        let center = i == 0 ? Self.iris0Center : Self.iris1Center
        let irisRing = i == 0 ? Self.iris0Ring : Self.iris1Ring
        let eyeRing = i == 0 ? Self.eyeRing0 : Self.eyeRing1
        let ear = i == 0 ? Self.ear0 : Self.ear1
        let other = i == 0 ? Self.ear1 : Self.ear0
        let blink = i == 0 ? snap.blinkRight : snap.blinkLeft
        let cpt = pt(snap, center)
        var rr: CGFloat = 0
        for id in irisRing { let e = pt(snap, id); rr += hypot(e.x - cpt.x, e.y - cpt.y) }
        rr /= CGFloat(irisRing.count)
        if rr < 2 { continue }
        let vis = eyeVisibleGate(snap, ear, other)
        let open = eyeOpenGate(snap, ear, blink)
        var ring = (Self.contourSmooth ? smoothRing(eyeRing.map { pt(snap, $0) }) : eyeRing.map { pt(snap, $0) })
          .flatMap { [Float($0.x), Float($0.y)] }
        if ring.count < 6 { ring = [] }
        req.eyes.append(MakeupGpu.Eye(cx: Float(cpt.x), cy: Float(cpt.y), r: Float(rr),
                                      irisGate: irisOp * open * vis, scleraAmt: scAmt * vis * open, ring: ring))
        rSum += Float(rr)
      }
      let avgR = req.eyes.isEmpty ? 8 : rSum / Float(req.eyes.count)
      req.eyeSigma = max(1.0, avgR * 0.075 + 0.3, Float(w) * 0.0015)
    }

    // Teeth: only while the mouth is open (jawOpen blendshape, or the lip-gap geometry fallback).
    if plan.teeth {
      let amt = Float(teethWhitening) * cf * (snap.hasBlend
        ? smoothstep(Self.jawTeethLo, Self.jawTeethHi, snap.jawOpen)
        : smoothstep(Self.jawTeethGeoLo, Self.jawTeethGeoHi, jawOpenGeo(snap)))
      if amt > 0 {
        let raw = Self.innerLips.map { pt(snap, $0) }
        let ring = Self.contourSmooth ? smoothRing(raw) : raw
        req.teethAmt = amt
        req.teethRing = ring.flatMap { [Float($0.x), Float($0.y)] }
        req.eyeSigma = max(req.eyeSigma, Float(w) * 0.0022)
      }
    }

    if plan.underEye {
      req.underEyeAmt = Float(underEyeBrightening) * cf
      let fl = pt(snap, 234), frp = pt(snap, 454)
      let faceAngle = Float(atan2(frp.y - fl.y, frp.x - fl.x))
      req.underEyeCa = cosf(faceAngle); req.underEyeSa = sinf(faceAngle)
      for ring in [Self.eyeRing0, Self.eyeRing1] {
        if let e = underEyeEllipse(snap, ring, req.underEyeCa, req.underEyeSa) { req.underEyes.append(e) }
      }
      if req.underEyes.isEmpty { req.underEyeAmt = 0 }
    }
    return req
  }

  /// Under-eye patch placement — same maths as `underEyeOne` (face-frame offset, chin-disambiguated).
  private func underEyeEllipse(_ snap: FaceLandmarks.Snapshot, _ eyeRing: [Int],
                               _ ca: Float, _ sa: Float) -> (Float, Float, Float, Float)? {
    let pts = eyeRing.map { pt(snap, $0) }
    var cxs: Float = 0, cys: Float = 0
    for q in pts { cxs += Float(q.x); cys += Float(q.y) }
    let cx = cxs / Float(pts.count), cy = cys / Float(pts.count)
    var uMin = Float.greatestFiniteMagnitude, uMax = -Float.greatestFiniteMagnitude
    var vMin = Float.greatestFiniteMagnitude, vMax = -Float.greatestFiniteMagnitude
    for q in pts {
      let ox = Float(q.x) - cx, oy = Float(q.y) - cy
      let u = ox * ca + oy * sa, v = -ox * sa + oy * ca
      uMin = min(uMin, u); uMax = max(uMax, u)
      vMin = min(vMin, v); vMax = max(vMax, v)
    }
    let ew = uMax - uMin
    if ew < 4 { return nil }
    var off = (vMax - vMin) * 0.5 + ew * 0.30
    let chin = pt(snap, 152)
    let chinV = -(Float(chin.x) - cx) * sa + (Float(chin.y) - cy) * ca
    if chinV < 0 { off = -off }
    return (cx - sa * off, cy + ca * off, ew * 0.55, ew * 0.38)
  }

  /// Eyeliner centre line + per-sample half width — same construction as `eyelinerOneSdf`.
  private func linerGeometry(_ snap: FaceLandmarks.Snapshot, _ op: Float, _ lash: [Int], _ eyeRing: [Int],
                             _ ear: [Int], _ blink: Float) -> MakeupGpu.Liner? {
    let open = eyeOpenGate(snap, ear, blink)
    let gate = open * op
    if gate <= 0.01 { return nil }
    let pts = lash.map { pt(snap, $0) }
    let n = pts.count
    if n < 3 { return nil }
    let c = centroidOf(snap, eyeRing)
    let eyeW = Float(hypot(pts[n - 1].x - pts[0].x, pts[n - 1].y - pts[0].y))
    if eyeW < 6 { return nil }
    let tight = eyelinerStyle == "tightline"
    let baseThick = eyeW * (tight ? 0.05 : 0.11) * (Self.thickFloor + (1 - Self.thickFloor) * open)
    let waterOff = tight ? eyeW * 0.018 : 0
    let m = eyelinerStyle == "wing" ? n + 1 : n
    var cxs = [Float](repeating: 0, count: m), cys = [Float](repeating: 0, count: m)
    var hws = [Float](repeating: 0, count: m)
    for i in 0..<n {
      let t = Float(i) / Float(n - 1)
      let thick = baseThick * (0.30 + 0.70 * t)
      var nx = Float(pts[i].x - c.x), ny = Float(pts[i].y - c.y)
      let len = max(0.001, (nx * nx + ny * ny).squareRoot()); nx /= len; ny /= len
      let bx = Float(pts[i].x) - nx * waterOff, by = Float(pts[i].y) - ny * waterOff
      cxs[i] = bx + nx * thick * 0.5
      cys[i] = by + ny * thick * 0.5
      hws[i] = max(0.5, thick * 0.5)
    }
    if m > n {
      var tx = Float(pts[n - 1].x - pts[n - 2].x), ty = Float(pts[n - 1].y - pts[n - 2].y)
      let tl = max(0.001, (tx * tx + ty * ty).squareRoot()); tx /= tl; ty /= tl
      var nx = Float(pts[n - 1].x - c.x), ny = Float(pts[n - 1].y - c.y)
      let nl = max(0.001, (nx * nx + ny * ny).squareRoot()); nx /= nl; ny /= nl
      let wingLen = eyeW * 0.18
      cxs[n] = cxs[n - 1] + tx * wingLen * 0.8 + nx * wingLen * 0.6
      cys[n] = cys[n - 1] + ty * wingLen * 0.8 + ny * wingLen * 0.6
      hws[n] = max(0.5, hws[n - 1] * 0.25)
    }
    // Catmull-Rom densify (open polyline, endpoints clamped), 4 samples / segment.
    var ox = [Float](), oy = [Float](), ow = [Float]()
    for i in 0..<(m - 1) {
      let p0x = cxs[max(0, i - 1)], p0y = cys[max(0, i - 1)]
      let p1x = cxs[i], p1y = cys[i]
      let p2x = cxs[i + 1], p2y = cys[i + 1]
      let p3x = cxs[min(m - 1, i + 2)], p3y = cys[min(m - 1, i + 2)]
      let steps = i == m - 2 ? 5 : 4
      for s in 0..<steps {
        let t = Float(s) / 4
        let t2 = t * t, t3 = t2 * t
        ox.append(0.5 * (2 * p1x + (-p0x + p2x) * t + (2 * p0x - 5 * p1x + 4 * p2x - p3x) * t2 + (-p0x + 3 * p1x - 3 * p2x + p3x) * t3))
        oy.append(0.5 * (2 * p1y + (-p0y + p2y) * t + (2 * p0y - 5 * p1y + 4 * p2y - p3y) * t2 + (-p0y + 3 * p1y - 3 * p2y + p3y) * t3))
        ow.append(hws[i] + (hws[i + 1] - hws[i]) * t)
      }
    }
    return MakeupGpu.Liner(x: ox, y: oy, hw: ow, gate: gate)
  }
}
