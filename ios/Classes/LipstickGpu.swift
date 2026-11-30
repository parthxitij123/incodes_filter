import CoreImage
import CoreGraphics
import CoreVideo
import Foundation
import Metal

/// Lipstick on the GPU — the iOS counterpart of the lip block in Android's `GlMakeup`.
///
/// WHY. The old iOS lipstick was painted by the CPU: the graded frame was rendered to a
/// BGRA buffer, locked, and then every lip pixel was recoloured in a Swift loop, twice
/// (a statistics pass and a transfer pass), plus a second SDF pass for the liner. That
/// forces a GPU→CPU sync on every frame and is what made it feel laggy next to Android,
/// where the pixels never leave the GPU.
///
/// HOW. The only CPU work left is the part that genuinely needs the landmarks: the lip
/// mesh is rasterized into a small, bbox-sized RGBA8 *coverage* mask (a few thousand
/// pixels, no colour maths) —
///   R = coverage × pigment density   (what the lipstick alpha is built from)
///   G = coverage                     (gloss + region statistics weight)
///   B = lip-liner band alpha         (thin deepened line on the vermilion border)
/// Everything that touches colour then runs inside the CoreImage graph, on the GPU, in
/// the same pass as the rest of the grade:
///   1. two tiny `CIAreaAverage` reductions give the lip region's mean colour, mean luma
///      and luma variance (these were the CPU "pass 1");
///   2. one colour kernel does the luminance-preserving chroma transfer, hue-preserving
///      headroom clip, matte compression, real-highlight gloss, the smooth teeth guard
///      and the liner.
/// Nothing is read back, and no extra render pass is needed.
///
/// The maths is the same as the Android shader (`uLipOp` block in `GlMakeup`), evaluated in
/// sRGB like Android; only the screen-add gloss and the liner multiply are composited in
/// linear light (what the old iOS code did with `linearBlend`).
final class LipstickGpu {

  /// Per-frame inputs, all resolved on the capture thread by `FaceEffects.lipstickRequest`.
  struct Request {
    let snapshot: FaceLandmarks.Snapshot
    let mesh: MakeupMesh
    let texture: MakeupTexture
    /// Pigment, sRGB 0..1, already graded through the active LUT.
    let tint: (Float, Float, Float)
    /// Opacity, already faded by tracking confidence / head pose.
    let opacity: Float
    let finish: String   // "matte" | "satin"
    let style: String    // "full" | "ombre" | "blurred"
    /// Degrade level >= 3: nearest texture fetch, no gloss, no liner.
    let lowFx: Bool
  }

  // Texture-retention cap on the transfer alpha: >= 25% of the original pixel always
  // survives (parity-locked with Android LIP_ALPHA_CAP).
  private static let alphaCap: Float = 0.75
  // Liner: opacity (x lipstick opacity) and shade (x pigment).
  private static let linerOpacity: Float = 0.45
  private static let linerShade: Float = 0.55

  private static let outerLips = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409,
                                  270, 269, 267, 0, 37, 39, 40, 185]

  private var statsAKernel: CIColorKernel?
  private var statsBKernel: CIColorKernel?
  private var lipKernel: CIColorKernel?
  private var compiled = false

  private var xy = [Float](repeating: 0, count: 2 * MakeupMesh.landmarks)
  private var mask = [UInt8]()
  private var ringX = [Float](repeating: 0, count: 64)
  private var ringY = [Float](repeating: 0, count: 64)

  /// Compile the kernels. Safe to call early (e.g. when lipstick is first enabled) so the
  /// one-time compile doesn't land on a visible frame.
  private let warmLock = NSLock()
  func warm() {
    if compiled { return }
    warmLock.lock(); defer { warmLock.unlock() } // serialises the background pre-warm with the capture thread
    if compiled { return }
    let h = LutVideoProcessor.ciklHelpers
    statsAKernel = CIColorKernel(source: h + Self.statsASource)
    statsBKernel = CIColorKernel(source: h + Self.statsBSource)
    lipKernel = CIColorKernel(source: h + Self.lipSource)
    if statsAKernel == nil || statsBKernel == nil || lipKernel == nil {
      utdLog("[UtdVideoFx] lipstick GPU kernels failed to compile → lipstick disabled")
    }
    compiled = true // set only after the kernels exist, so a racing reader never sees half-built state
  }

  /// Returns `img` with the lipstick composited, or `img` unchanged if there is nothing
  /// to draw (no lips in frame, sub-visible region, kernel failure).
  func apply(_ img: CIImage, _ r: Request, w: Int, h: Int, frameRect: CGRect) -> CIImage {
    warm()
    guard let statsA = statsAKernel, let statsB = statsBKernel, let lip = lipKernel,
          let lipsSubset = r.mesh.feature(MakeupMesh.featureLips) else { return img }
    let snap = r.snapshot
    MeshRaster.project(snap.xy, w, h, into: &xy)

    // ---- bbox of the lip triangles (+ room for the liner) -------------------------
    var minX = Float.greatestFiniteMagnitude, minY = Float.greatestFiniteMagnitude
    var maxX = -Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
    for t in lipsSubset {
      for k in 0..<3 {
        let i = Int(r.mesh.tris[3 * Int(t) + k])
        let x = xy[2 * i], y = xy[2 * i + 1]
        if x < minX { minX = x }; if x > maxX { maxX = x }
        if y < minY { minY = y }; if y > maxY { maxY = y }
      }
    }
    let faceW = hypot((snap.xy[2 * 454] - snap.xy[2 * 234]) * Float(w),
                      (snap.xy[2 * 454 + 1] - snap.xy[2 * 234 + 1]) * Float(h))
    // Geometry sanity: real lips span ~0.3-0.5 of the face width and ~0.1-0.4 of it in height (mouth open). A mesh
    // that is FAR larger (>0.8 face widths / >0.55 face heights) came from corrupt / over-extrapolated landmarks (fast motion, face re-acquire);
    // painting it would tint the whole face, so draw nothing for that frame.
    if faceW > 1 && ((maxX - minX) > 0.9 * faceW || (maxY - minY) > 0.65 * faceW) {
      utdLog("[LipDbg] geometry sanity rejected: bboxW=\(maxX - minX) bboxH=\(maxY - minY) faceW=\(faceW)")
      return img
    }
    let halfW = max(0.75, (faceW > 0 ? faceW * 0.012 : Float(w) * 0.006) * 0.5)
    let pad: Int = Int(halfW.rounded(.up)) + 4
    let loX: Int = Int(minX.rounded(.down)) - pad
    let hiX: Int = Int(maxX.rounded(.up)) + pad
    let loY: Int = Int(minY.rounded(.down)) - pad
    let hiY: Int = Int(maxY.rounded(.up)) + pad
    let x0: Int = max(0, loX), x1: Int = min(w - 1, hiX)
    let y0: Int = max(0, loY), y1: Int = min(h - 1, hiY)
    if x0 > x1 || y0 > y1 { return img }
    let bw = x1 - x0 + 1, bh = y1 - y0 + 1
    if bw < 4 || bh < 4 { return img }

    // ---- coverage mask -------------------------------------------------------------
    // Android parity: the mesh is rasterized ON THE GPU (see LipMaskMetal) from this frame's landmarks.
    // The CPU rasterizer below is only the fallback when Metal is unavailable.
    let linerOn = r.style != "blurred" && !r.lowFx
    // CI is y-up, landmarks/bitmaps y-down: the bbox's bottom edge sits at h - (y0 + bh).
    let ciRect = CGRect(x: x0, y: h - y0 - bh, width: bw, height: bh)
    var maskImgOpt: CIImage?
    if let gpu = LipMaskMetal.shared {
      let ring = linerOn ? densifiedRing(snap, w, h) : []
      maskImgOpt = gpu.render(xy: xy, mesh: r.mesh, subset: lipsSubset, tex: r.texture,
                              ring: ring, halfW: halfW, x0: x0, y0: y0, bw: bw, bh: bh,
                              ciMinY: Int(ciRect.minY))
    }
    if maskImgOpt == nil {
      maskImgOpt = cpuMaskImage(r, lipsSubset, snap, w, h, x0, y0, bw, bh, halfW, linerOn, ciRect)
    }
    guard let maskImg = maskImgOpt else { return img }

    // ---- CoreImage graph -----------------------------------------------------------
    let region = img.cropped(to: ciRect)

    guard let aImg = statsA.apply(extent: ciRect, arguments: [region, maskImg]),
          let bImg = statsB.apply(extent: ciRect, arguments: [region, maskImg]),
          let aAvg = Self.average(aImg, ciRect), let bAvg = Self.average(bImg, ciRect)
    else { return img }

    let finishGloss: Float = r.lowFx ? 0 : (r.finish == "matte" ? 0 : 0.35)
    let matteK: Float = r.finish == "matte" ? 0.7 : 1
    var yawShift: Float = 0
    if snap.hasPose { yawShift = 0.35 * min(1, max(-1, snap.headYaw / 45)) }
    let (tr, tg, tb) = r.tint
    let args: [Any] = [
      region, maskImg, aAvg, bAvg,
      CIVector(x: CGFloat(tr), y: CGFloat(tg), z: CGFloat(tb)),
      r.opacity, matteK, finishGloss, yawShift,
      linerOn ? r.opacity * Self.linerOpacity : 0,
      CIVector(x: CGFloat(tr * Self.linerShade), y: CGFloat(tg * Self.linerShade),
               z: CGFloat(tb * Self.linerShade)),
    ]
    guard let lips = lip.apply(extent: ciRect, arguments: args) else { return img }
    return lips.composited(over: img).cropped(to: frameRect)
  }

  /// CPU fallback for the lip mask (no Metal): the previous per-frame rasterizer.
  private func cpuMaskImage(_ r: Request, _ lipsSubset: [UInt16], _ snap: FaceLandmarks.Snapshot,
                            _ w: Int, _ h: Int, _ x0: Int, _ y0: Int, _ bw: Int, _ bh: Int,
                            _ halfW: Float, _ linerOn: Bool, _ ciRect: CGRect) -> CIImage? {
    let n = bw * bh * 4
    if mask.count < n { mask = [UInt8](repeating: 0, count: n) }
    mask.withUnsafeMutableBufferPointer { m in
      for i in 0..<n { m[i] = 0 }
    }
    var covSum: Float = 0
    let tex = r.texture
    let lowFx = r.lowFx
    mask.withUnsafeMutableBufferPointer { m in
      MeshRaster.rasterize(screenXy: xy, uv: r.mesh.uv, tris: r.mesh.tris, subset: lipsSubset,
                           w: w, h: h) { x, y, u, v in
        if x < x0 || x > x0 + bw - 1 || y < y0 || y > y0 + bh - 1 { return }
        let t = lowFx ? MeshRaster.nearestFetchRgba(tex, u, v) : MeshRaster.bilinearFetchRgba(tex, u, v)
        if t.a <= 1 { return }
        let o = ((y - y0) * bw + (x - x0)) * 4
        m[o] = UInt8(min(255, t.a * t.r / 255))
        m[o + 1] = UInt8(t.a)
        covSum += Float(t.a) / 255
      }
    }
    if covSum < 4 { return nil }
    if linerOn { rasterLiner(snap, w, h, x0, y0, bw, bh, halfW) }
    mask.withUnsafeMutableBufferPointer { m in
      var o = 3
      while o < n { m[o] = 255; o += 4 }
    }
    let maskData = mask.withUnsafeBufferPointer { Data(buffer: UnsafeBufferPointer(rebasing: $0[0..<n])) }
    return CIImage(bitmapData: maskData, bytesPerRow: bw * 4,
                   size: CGSize(width: bw, height: bh), format: .RGBA8, colorSpace: nil)
      .transformed(by: CGAffineTransform(translationX: CGFloat(x0), y: ciRect.minY))
  }

  /// The OUTER_LIPS ring, Catmull-Rom densified (3 points per control point), as interleaved x,y in
  /// frame pixels. Same curve `rasterLiner` strokes on the CPU; the Metal path draws it as ribbons.
  private func densifiedRing(_ snap: FaceLandmarks.Snapshot, _ w: Int, _ h: Int) -> [Float] {
    let src = Self.outerLips
    let cnt = src.count
    let fw = Float(w), fh = Float(h)
    var out = [Float](); out.reserveCapacity(cnt * 3 * 2)
    for i in 0..<cnt {
      let i0 = src[(i - 1 + cnt) % cnt], i1 = src[i]
      let i2 = src[(i + 1) % cnt], i3 = src[(i + 2) % cnt]
      let p0x = snap.xy[2 * i0] * fw, p0y = snap.xy[2 * i0 + 1] * fh
      let p1x = snap.xy[2 * i1] * fw, p1y = snap.xy[2 * i1 + 1] * fh
      let p2x = snap.xy[2 * i2] * fw, p2y = snap.xy[2 * i2 + 1] * fh
      let p3x = snap.xy[2 * i3] * fw, p3y = snap.xy[2 * i3 + 1] * fh
      for s in 0..<3 {
        let t = Float(s) / 3
        let t2 = t * t, t3 = t2 * t
        out.append(0.5 * (2 * p1x + (-p0x + p2x) * t + (2 * p0x - 5 * p1x + 4 * p2x - p3x) * t2 + (-p0x + 3 * p1x - 3 * p2x + p3x) * t3))
        out.append(0.5 * (2 * p1y + (-p0y + p2y) * t + (2 * p0y - 5 * p1y + 4 * p2y - p3y) * t2 + (-p0y + 3 * p1y - 3 * p2y + p3y) * t3))
      }
    }
    return out
  }

  /// 1x1 mean of `image` over `rect`, made infinite so any kernel can sample it anywhere.
  private static func average(_ image: CIImage, _ rect: CGRect) -> CIImage? {
    guard let f = CIFilter(name: "CIAreaAverage") else { return nil }
    f.setValue(image, forKey: kCIInputImageKey)
    f.setValue(CIVector(cgRect: rect), forKey: kCIInputExtentKey)
    return f.outputImage?.clampedToExtent()
  }

  /// Liner: an SDF stroke along the densified OUTER_LIPS ring, MAX-blended into the mask's
  /// B channel (overlaps can't double-apply). Ring points are Catmull-Rom interpolated
  /// straight from the snapshot. Writes into `mask`, bbox-local.
  private func rasterLiner(_ snap: FaceLandmarks.Snapshot, _ w: Int, _ h: Int,
                           _ x0: Int, _ y0: Int, _ bw: Int, _ bh: Int, _ halfW: Float) {
    let src = Self.outerLips
    let cnt = src.count
    let dn = cnt * 3
    let fw = Float(w), fh = Float(h)
    var k = 0
    for i in 0..<cnt {
      let i0 = src[(i - 1 + cnt) % cnt], i1 = src[i]
      let i2 = src[(i + 1) % cnt], i3 = src[(i + 2) % cnt]
      let p0x = snap.xy[2 * i0] * fw, p0y = snap.xy[2 * i0 + 1] * fh
      let p1x = snap.xy[2 * i1] * fw, p1y = snap.xy[2 * i1 + 1] * fh
      let p2x = snap.xy[2 * i2] * fw, p2y = snap.xy[2 * i2 + 1] * fh
      let p3x = snap.xy[2 * i3] * fw, p3y = snap.xy[2 * i3 + 1] * fh
      for s in 0..<3 {
        let t = Float(s) / 3
        let t2 = t * t, t3 = t2 * t
        ringX[k] = 0.5 * (2 * p1x + (-p0x + p2x) * t +
          (2 * p0x - 5 * p1x + 4 * p2x - p3x) * t2 + (-p0x + 3 * p1x - 3 * p2x + p3x) * t3)
        ringY[k] = 0.5 * (2 * p1y + (-p0y + p2y) * t +
          (2 * p0y - 5 * p1y + 4 * p2y - p3y) * t2 + (-p0y + 3 * p1y - 3 * p2y + p3y) * t3)
        k += 1
      }
    }
    let aa: Float = 0.75
    let reach = halfW + aa + 1
    mask.withUnsafeMutableBufferPointer { m in
      for i in 0..<dn {
        let ax = ringX[i], ay = ringY[i]
        let bx = ringX[(i + 1) % dn], by = ringY[(i + 1) % dn]
        let sx0 = max(x0, Int((min(ax, bx) - reach).rounded(.down)))
        let sx1 = min(x0 + bw - 1, Int((max(ax, bx) + reach).rounded(.up)))
        let sy0 = max(y0, Int((min(ay, by) - reach).rounded(.down)))
        let sy1 = min(y0 + bh - 1, Int((max(ay, by) + reach).rounded(.up)))
        if sx0 > sx1 || sy0 > sy1 { continue }
        let vx = bx - ax, vy = by - ay
        let vv = vx * vx + vy * vy
        var py = sy0
        while py <= sy1 {
          let cy = Float(py) + 0.5
          var px = sx0
          while px <= sx1 {
            let cx = Float(px) + 0.5
            let wx = cx - ax, wy = cy - ay
            let ts = vv > 1e-6 ? min(1, max(0, (wx * vx + wy * vy) / vv)) : 0
            let ex = wx - vx * ts, ey = wy - vy * ts
            let dist = (ex * ex + ey * ey).squareRoot()
            let e = min(1, max(0, (dist - (halfW - aa)) / (2 * aa)))
            let a8 = UInt8(max(0, min(255, Int((1 - e * e * (3 - 2 * e)) * 255))))
            let o = ((py - y0) * bw + (px - x0)) * 4 + 2
            if a8 > m[o] { m[o] = a8 }
            px += 1
          }
          py += 1
        }
      }
    }
  }

  // MARK: - kernels (legacy CIKL, same dialect as the grade kernels)

  /// Mean of (sRGB colour x coverage): feeds the region mean colour mu.
  private static let statsASource = """
  kernel vec4 lipStatsA(__sample s, __sample m){
    return vec4(lin2srgb(s.rgb) * m.g, 1.0);
  }
  """

  /// Mean of (luma x cov, luma^2 x cov, cov): region luma mean/variance for the gloss band.
  private static let statsBSource = """
  kernel vec4 lipStatsB(__sample s, __sample m){
    float y = dot(lin2srgb(s.rgb), vec3(0.30, 0.59, 0.11));
    return vec4(y * m.g, y * y * m.g, m.g, 1.0);
  }
  """

  private static let lipSource = """
  float lipHeadroom(float n, float o){
    float d = n - o;
    float k = 1.0;
    if (n > 1.0 && d > 0.0) k = (1.0 - o) / d;
    if (n < 0.0 && d < 0.0) k = -o / d;
    return k;
  }
  float lipRatio(float n, float o){ return o > 0.001 ? n / o : 1.0; }

  kernel vec4 lipstick(__sample s, __sample m, __sample sa, __sample sb,
                       vec3 tint, float op, float matteK, float glossK, float yawShift,
                       float linerOp, vec3 linerTint){
    vec3 res = s.rgb;                        // working-LINEAR
    float cov = m.g;
    if (cov > 0.004) {
      vec3 o = lin2srgb(s.rgb);              // sRGB, like Android
      float covAvg = max(sb.b, 0.0001);
      vec3 mu = sa.rgb / covAvg;
      float muY = sb.r / covAvg;
      float sigma = sqrt(max(sb.g / covAvg - muY * muY, 0.0));
      // Gloss band: P70 / P95 of the lip's own luma (normal approximation), slid by yaw.
      float t1 = muY + max(1.645 * sigma, 0.06);
      float t0 = muY + 0.52 * sigma;
      t0 = t0 + (t1 - t0) * yawShift;

      float alpha = min(m.r * op, 0.75);
      // Luminance-preserving chroma transfer: carry each pixel's deviation from the mean.
      vec3 n = alpha * (tint + (o - mu)) + (1.0 - alpha) * o;
      // Hue-preserving headroom clip: scale the WHOLE delta, don't clamp one channel.
      float k = min(min(lipHeadroom(n.r, o.r), lipHeadroom(n.g, o.g)), lipHeadroom(n.b, o.b));
      k = clamp(k, 0.0, 1.0);
      n = o + (n - o) * k;
      if (matteK < 1.0) {
        float anchor = alpha * dot(tint, vec3(0.30, 0.59, 0.11)) + (1.0 - alpha) * muY;
        n += vec3((matteK - 1.0) * (dot(n, vec3(0.30, 0.59, 0.11)) - anchor));
      }
      if (glossK > 0.0) {
        float yo = dot(o, vec3(0.30, 0.59, 0.11));
        float g = smoothstep(t0, t1, yo) * glossK * cov * op;
        if (g > 0.002) {
          vec3 nl = srgb2lin(n);
          n = lin2srgb(nl + g * (vec3(1.0) - nl));   // screen-add in linear light
        }
      }
      // Teeth guard: a styled result far DARKER than the pixel was may be a tooth showing
      // through the feathered edge — but only if the pixel LOOKS like a tooth (bright and
      // near-neutral). Darkening alone also describes every deep shade on lighter lips, so
      // an unweighted guard cancels the lipstick across the whole lip and leaves only a
      // thin outline on the soft edge. MIRROR Android GlMakeup (toothLike).
      float minRatio = min(min(lipRatio(n.r, o.r), lipRatio(n.g, o.g)), lipRatio(n.b, o.b));
      minRatio = min(minRatio, 1.0);
      float oMax = max(o.r, max(o.g, o.b));
      float oSat = oMax > 0.001 ? (oMax - min(o.r, min(o.g, o.b))) / oMax : 0.0;
      float toothLike = smoothstep(0.40, 0.55, dot(o, vec3(0.30, 0.59, 0.11)))
                      * (1.0 - smoothstep(0.12, 0.25, oSat));
      n = o + (n - o) * mix(1.0, smoothstep(0.5, 0.65, minRatio), toothLike);
      res = srgb2lin(n);
    }
    if (linerOp > 0.0 && m.b > 0.003) {
      float a = m.b * linerOp;
      res = res + (res * srgb2lin(linerTint) - res) * a;   // multiply toward deepened pigment
    }
    return vec4(res, s.a);
  }
  """
}


/// GPU lip-mask rasterizer — the iOS counterpart of Android `GlMakeup`'s mesh pass.
///
/// Like Android, the face-mesh triangles are rasterized ON THE GPU from the current frame's landmarks and
/// the lip texture is sampled per pixel at the interpolated canonical UV. Mask layout (same as before):
///   R = coverage x pigment density, G = coverage, B = lip-liner band (SDF ribbons, max-blended), A = 1.
/// The mask lands in an IOSurface-backed BGRA pixel buffer that CoreImage reads directly (no CPU copy), and
/// the shared command queue is ALSO handed to the CIContext, so this pass is ordered before the CI render
/// without any CPU wait.
final class LipMaskMetal {
  static let shared: LipMaskMetal? = LipMaskMetal()

  let device: MTLDevice
  let queue: MTLCommandQueue
  private let lipPSO: MTLRenderPipelineState
  private let linerPSO: MTLRenderPipelineState
  private let sampler: MTLSamplerState
  private var cvCache: CVMetalTextureCache

  private var uploaded: [(src: MakeupTexture, mtl: MTLTexture)] = []
  private struct Slot { let pb: CVPixelBuffer; let cvTex: CVMetalTexture; let mtl: MTLTexture; let w: Int; let h: Int }
  private var ring: [Slot?] = [nil, nil, nil]
  private var ringIdx = 0

  private static let source = """
  #include <metal_stdlib>
  using namespace metal;
  struct LipV { float2 pos; float2 uv; };
  struct LipOut { float4 position [[position]]; float2 uv; };
  vertex LipOut lipVS(uint vid [[vertex_id]], const device LipV* v [[buffer(0)]], constant float4& view [[buffer(1)]]) {
    LipOut o;
    float2 p = v[vid].pos;
    o.position = float4((p.x - view.x) / view.z * 2.0 - 1.0, 1.0 - (p.y - view.y) / view.w * 2.0, 0.0, 1.0);
    o.uv = v[vid].uv;
    return o;
  }
  fragment float4 lipFS(LipOut in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]]) {
    float4 t = tex.sample(s, in.uv);
    if (t.a <= 0.004) { discard_fragment(); }
    return float4(t.a * t.r, t.a, 0.0, 1.0);
  }
  struct LnV { float2 pos; float2 a; float2 b; };
  struct LnOut { float4 position [[position]]; float2 pix; float2 a [[flat]]; float2 b [[flat]]; };
  vertex LnOut lnVS(uint vid [[vertex_id]], const device LnV* v [[buffer(0)]], constant float4& view [[buffer(1)]]) {
    LnOut o;
    float2 p = v[vid].pos;
    o.position = float4((p.x - view.x) / view.z * 2.0 - 1.0, 1.0 - (p.y - view.y) / view.w * 2.0, 0.0, 1.0);
    o.pix = p; o.a = v[vid].a; o.b = v[vid].b;
    return o;
  }
  fragment float4 lnFS(LnOut in [[stage_in]], constant float2& prm [[buffer(0)]]) {
    float2 ab = in.b - in.a;
    float vv = dot(ab, ab);
    float2 w = in.pix - in.a;
    float ts = vv > 1e-6 ? clamp(dot(w, ab) / vv, 0.0, 1.0) : 0.0;
    float d = length(w - ab * ts);
    float e = clamp((d - (prm.x - prm.y)) / (2.0 * prm.y), 0.0, 1.0);
    return float4(0.0, 0.0, 1.0 - e * e * (3.0 - 2.0 * e), 0.0);
  }
  """

  private init?() {
    guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue(),
          let lib = try? dev.makeLibrary(source: Self.source, options: nil) else { return nil }
    var cache: CVMetalTextureCache?
    guard CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache) == kCVReturnSuccess,
          let c = cache else { return nil }

    let d1 = MTLRenderPipelineDescriptor()
    d1.vertexFunction = lib.makeFunction(name: "lipVS")
    d1.fragmentFunction = lib.makeFunction(name: "lipFS")
    d1.colorAttachments[0].pixelFormat = .bgra8Unorm
    let d2 = MTLRenderPipelineDescriptor()
    d2.vertexFunction = lib.makeFunction(name: "lnVS")
    d2.fragmentFunction = lib.makeFunction(name: "lnFS")
    let ca = d2.colorAttachments[0]!
    ca.pixelFormat = .bgra8Unorm
    ca.writeMask = .blue
    ca.isBlendingEnabled = true
    ca.rgbBlendOperation = .max        // overlapping ribbons can't double-apply (Android has no MAX in GLES2)
    ca.alphaBlendOperation = .max
    ca.sourceRGBBlendFactor = .one; ca.destinationRGBBlendFactor = .one
    ca.sourceAlphaBlendFactor = .one; ca.destinationAlphaBlendFactor = .one
    guard let p1 = try? dev.makeRenderPipelineState(descriptor: d1),
          let p2 = try? dev.makeRenderPipelineState(descriptor: d2) else { return nil }
    let sd = MTLSamplerDescriptor()
    sd.minFilter = .linear; sd.magFilter = .linear
    sd.sAddressMode = .clampToEdge; sd.tAddressMode = .clampToEdge
    guard let smp = dev.makeSamplerState(descriptor: sd) else { return nil }
    device = dev; queue = q; lipPSO = p1; linerPSO = p2; sampler = smp; cvCache = c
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
    if uploaded.count >= 8 { uploaded.removeAll() }
    uploaded.append((t, m))
    return m
  }

  private func slot(_ bw: Int, _ bh: Int) -> Slot? {
    ringIdx = (ringIdx + 1) % ring.count
    if let s = ring[ringIdx], s.w >= bw, s.h >= bh { return s }
    let cw = (bw + 63) & ~63, ch = (bh + 63) & ~63
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                  kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()]
    guard CVPixelBufferCreate(kCFAllocatorDefault, cw, ch, kCVPixelFormatType_32BGRA,
                              attrs as CFDictionary, &pb) == kCVReturnSuccess, let buf = pb else { return nil }
    var cvT: CVMetalTexture?
    guard CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cvCache, buf, nil, .bgra8Unorm,
                                                    cw, ch, 0, &cvT) == kCVReturnSuccess,
          let cv = cvT, let mtl = CVMetalTextureGetTexture(cv) else { return nil }
    let s = Slot(pb: buf, cvTex: cv, mtl: mtl, w: cw, h: ch)
    ring[ringIdx] = s
    return s
  }

  /// Rasterizes the lip triangles (+ optional liner ribbons) into the mask and returns it as a CIImage placed at
  /// the bbox position. `xy` = landmarks projected to frame pixels (y-down).
  func render(xy: [Float], mesh: MakeupMesh, subset: [UInt16], tex: MakeupTexture, ring pts: [Float],
              halfW: Float, x0: Int, y0: Int, bw: Int, bh: Int, ciMinY: Int) -> CIImage? {
    guard let lipTex = gpuTexture(tex), let slot = slot(bw, bh) else { return nil }
    let tw = Float(tex.width), th = Float(tex.height)

    // Fold-over cull, same rule as MeshRaster.rasterize: triangles whose screen winding disagrees with their UV
    // winding (a turned face folding over itself) must not be drawn.
    var parity: Float = 0
    let total = mesh.tris.count / 3
    for t in 0..<total {
      let i0 = Int(mesh.tris[3 * t]), i1 = Int(mesh.tris[3 * t + 1]), i2 = Int(mesh.tris[3 * t + 2])
      parity += MeshRaster.edgeFn(xy[2 * i0], xy[2 * i0 + 1], xy[2 * i1], xy[2 * i1 + 1], xy[2 * i2], xy[2 * i2 + 1])
        * MeshRaster.edgeFn(mesh.uv[2 * i0], mesh.uv[2 * i0 + 1], mesh.uv[2 * i1], mesh.uv[2 * i1 + 1],
                            mesh.uv[2 * i2], mesh.uv[2 * i2 + 1])
    }
    var verts = [Float](); verts.reserveCapacity(subset.count * 12)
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
        // CPU path addresses texel i at u*(tw-1); Metal's normalized coords put texel i's centre at (i+.5)/tw.
        verts.append((mesh.uv[2 * v] * (tw - 1) + 0.5) / tw)
        verts.append((mesh.uv[2 * v + 1] * (th - 1) + 0.5) / th)
      }
    }
    if verts.isEmpty { return nil }

    // Liner ribbons: one quad per segment of the densified outer-lip ring.
    var lv = [Float]()
    let aa: Float = 0.75
    let reach = halfW + aa + 1
    let np = pts.count / 2
    if np >= 2 {
      lv.reserveCapacity(np * 36)
      for i in 0..<np {
        let ax = pts[2 * i], ay = pts[2 * i + 1]
        let j = (i + 1) % np
        let bx = pts[2 * j], by = pts[2 * j + 1]
        let lx = min(ax, bx) - reach, hx = max(ax, bx) + reach
        let ly = min(ay, by) - reach, hy = max(ay, by) + reach
        for c in [(lx, ly), (hx, ly), (lx, hy), (hx, ly), (hx, hy), (lx, hy)] {
          lv += [c.0, c.1, ax, ay, bx, by]
        }
      }
    }

    guard let cb = queue.makeCommandBuffer(),
          let vbuf = device.makeBuffer(bytes: verts, length: verts.count * 4, options: .storageModeShared)
    else { return nil }
    let rp = MTLRenderPassDescriptor()
    rp.colorAttachments[0].texture = slot.mtl
    rp.colorAttachments[0].loadAction = .clear
    rp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
    rp.colorAttachments[0].storeAction = .store
    guard let enc = cb.makeRenderCommandEncoder(descriptor: rp) else { return nil }
    enc.setViewport(MTLViewport(originX: 0, originY: 0, width: Double(bw), height: Double(bh), znear: 0, zfar: 1))
    enc.setScissorRect(MTLScissorRect(x: 0, y: 0, width: bw, height: bh))
    var view = SIMD4<Float>(Float(x0), Float(y0), Float(bw), Float(bh))
    enc.setRenderPipelineState(lipPSO)
    enc.setVertexBuffer(vbuf, offset: 0, index: 0)
    enc.setVertexBytes(&view, length: MemoryLayout<SIMD4<Float>>.size, index: 1)
    enc.setFragmentTexture(lipTex, index: 0)
    enc.setFragmentSamplerState(sampler, index: 0)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: verts.count / 4)
    if !lv.isEmpty, let lbuf = device.makeBuffer(bytes: lv, length: lv.count * 4, options: .storageModeShared) {
      var prm = SIMD2<Float>(halfW, aa)
      enc.setRenderPipelineState(linerPSO)
      enc.setVertexBuffer(lbuf, offset: 0, index: 0)
      enc.setVertexBytes(&view, length: MemoryLayout<SIMD4<Float>>.size, index: 1)
      enc.setFragmentBytes(&prm, length: MemoryLayout<SIMD2<Float>>.size, index: 0)
      enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: lv.count / 6)
    }
    enc.endEncoding()
    cb.commit()

    // Rows are top-first in the pixel buffer; the bbox was drawn into its top-left bw x bh corner, which in CI's
    // y-up space is the strip [slot.h - bh, slot.h). Crop it, then move it onto the bbox position.
    let raw = CIImage(cvPixelBuffer: slot.pb, options: [.colorSpace: NSNull()])
    let cropY = slot.h - bh
    return raw.cropped(to: CGRect(x: 0, y: cropY, width: bw, height: bh))
      .transformed(by: CGAffineTransform(translationX: CGFloat(x0), y: CGFloat(ciMinY - cropY)))
  }
}
