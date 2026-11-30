import Foundation

/// CPU scanline rasterizer for the canonical-UV makeup mesh (B.3, makeup rework).
///
/// Authored from the Dart spec in test/parity/parity_makeup_math.dart — that
/// file IS the contract (edge function, top-left fill rule, winding
/// normalization, barycentric UVs, clamp-to-edge bilinear); keep this and
/// `MeshRaster.kt` bit-comparable with it.
///
/// Coverage is 1-bit (no edge AA) BY DESIGN: authored feature textures carry
/// their feathered alpha inside UV space, so triangle boundaries only surface
/// at the outer silhouette of a subset — where the authored alpha is already
/// ~0. The top-left rule makes shared mesh edges WATERTIGHT (each boundary
/// pixel owned by exactly one triangle) — critical because makeup blends are
/// not idempotent (double-blend = double pigment; gap = hole).
enum MeshRaster {

  /// Projects the first 468 normalized landmarks of `snapXy` to pixel space.
  /// `out` must be sized 2·468. Iris points 468–477 are not part of the mesh.
  static func project(_ snapXy: [Float], _ w: Int, _ h: Int, into out: inout [Float]) {
    let fw = Float(w)
    let fh = Float(h)
    var i = 0
    let n = 2 * MakeupMesh.landmarks
    while i < n {
      out[i] = snapXy[i] * fw
      out[i + 1] = snapXy[i + 1] * fh
      i += 2
    }
  }

  /// Signed double-area of (a, b, p) — MIRROR Dart `edgeFn`.
  @inline(__always)
  static func edgeFn(_ ax: Float, _ ay: Float, _ bx: Float, _ by: Float, _ px: Float, _ py: Float) -> Float {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
  }

  /// Top-left fill rule for a positively-wound triangle (y-down) — MIRROR Dart
  /// `isTopLeftEdge`: top = horizontal with b.x > a.x; left = b.y < a.y.
  @inline(__always)
  static func isTopLeftEdge(_ ax: Float, _ ay: Float, _ bx: Float, _ by: Float) -> Bool {
    (ay == by && bx > ax) || (by < ay)
  }

  /// Rasterizes the triangles of `subset` (triangle indices into `tris`; nil =
  /// the whole list), invoking `plot(px, py, u, v)` for every covered pixel
  /// center inside the w×h frame. Degenerate triangles (|2·area| < 1e-6) are
  /// skipped; negative winding is normalized by swapping two vertices (UVs
  /// travel with their vertices) — MIRROR Dart `rasterizeTriangle`.
  ///
  /// FOLD-OVER CULL — MIRROR Dart `meshFoldParity`/`isFoldedTriangle`: a
  /// triangle whose projected winding disagrees with its canonical-UV winding
  /// relative to the frame-global parity (the sign of Σ projArea·uvArea over
  /// the whole base list) has folded past the silhouette (far cheek/eye at
  /// 35–50° yaw, BEFORE the global confidence fade starts) — rasterizing it
  /// would stack non-idempotent Multiply/SoftLight pigment on its neighbors.
  /// The parity term makes the cull mirror-safe and tolerant of mixed authored
  /// winding.
  ///
  /// `step` > 1 = coarse mode for soft layers under load (E.2): one coverage/UV
  /// decision per step×step block at the block CENTER; the plot closure fills
  /// its block (blending per pixel against each pixel's own base — coarse only
  /// in texture/coverage, never in composite). The block lattice is anchored at
  /// the FRAME origin (minX/minY snapped down to a step multiple) so adjacent
  /// triangles agree about block boundaries — a per-triangle phase double-
  /// blends and holes along shared edges. step = 1 is the parity mode.
  static func rasterize(
    screenXy: [Float], uv: [Float], tris: [UInt16], subset: [UInt16]?,
    w: Int, h: Int, step: Int = 1, plot: (Int, Int, Float, Float) -> Void
  ) {
    // Fold parity prepass over the WHOLE base list (not just the subset): the
    // full-face sum stays majority-correct even when one feature's subset is
    // largely folded. ~852 triangles × 2 edgeFn — noise next to the pixel loop.
    var parity: Float = 0
    let total = tris.count / 3
    for t in 0..<total {
      let i0 = Int(tris[3 * t]), i1 = Int(tris[3 * t + 1]), i2 = Int(tris[3 * t + 2])
      let proj = edgeFn(screenXy[2 * i0], screenXy[2 * i0 + 1],
                        screenXy[2 * i1], screenXy[2 * i1 + 1],
                        screenXy[2 * i2], screenXy[2 * i2 + 1])
      let tex = edgeFn(uv[2 * i0], uv[2 * i0 + 1],
                       uv[2 * i1], uv[2 * i1 + 1],
                       uv[2 * i2], uv[2 * i2 + 1])
      parity += proj * tex
    }
    let nTri = subset?.count ?? tris.count / 3
    for s in 0..<nTri {
      let t = subset != nil ? Int(subset![s]) : s
      let i0 = Int(tris[3 * t])
      let i1 = Int(tris[3 * t + 1])
      let i2 = Int(tris[3 * t + 2])
      let ax = screenXy[2 * i0], ay = screenXy[2 * i0 + 1]
      let au = uv[2 * i0], av = uv[2 * i0 + 1]
      var bx = screenXy[2 * i1], by = screenXy[2 * i1 + 1]
      var bu = uv[2 * i1], bv = uv[2 * i1 + 1]
      var cx = screenXy[2 * i2], cy = screenXy[2 * i2 + 1]
      var cu = uv[2 * i2], cv = uv[2 * i2 + 1]
      var area2 = edgeFn(ax, ay, bx, by, cx, cy)
      // Fold-over cull on the RAW (pre-normalization) winding — MIRROR Dart.
      let uvArea2 = edgeFn(au, av, bu, bv, cu, cv)
      if parity != 0 && area2 * uvArea2 * parity < 0 { continue }
      if area2 < 0 {
        // Swap b/c to make the winding positive; UVs travel along.
        var tf = bx; bx = cx; cx = tf
        tf = by; by = cy; cy = tf
        tf = bu; bu = cu; cu = tf
        tf = bv; bv = cv; cv = tf
        area2 = -area2
      }
      if area2 < 1e-6 { continue }
      let inv = 1 / area2
      let tl0 = isTopLeftEdge(bx, by, cx, cy)
      let tl1 = isTopLeftEdge(cx, cy, ax, ay)
      let tl2 = isTopLeftEdge(ax, ay, bx, by)
      var minX = Int(min(ax, bx, cx).rounded(.down))
      var maxX = Int(max(ax, bx, cx).rounded(.up))
      var minY = Int(min(ay, by, cy).rounded(.down))
      var maxY = Int(max(ay, by, cy).rounded(.up))
      if minX < 0 { minX = 0 }
      if minY < 0 { minY = 0 }
      if maxX > w - 1 { maxX = w - 1 }
      if maxY > h - 1 { maxY = h - 1 }
      if minX > maxX || minY > maxY { continue }
      if step > 1 {
        // Frame-origin block lattice (see doc comment) — never per-triangle phase.
        minX = (minX / step) * step
        minY = (minY / step) * step
      }
      var py = minY
      while py <= maxY {
        let cyp = Float(py) + Float(step) * 0.5
        var px = minX
        while px <= maxX {
          let cxp = Float(px) + Float(step) * 0.5
          let w0 = edgeFn(bx, by, cx, cy, cxp, cyp)
          let w1 = edgeFn(cx, cy, ax, ay, cxp, cyp)
          let w2 = edgeFn(ax, ay, bx, by, cxp, cyp)
          let ok = (w0 > 0 || (w0 == 0 && tl0)) &&
            (w1 > 0 || (w1 == 0 && tl1)) &&
            (w2 > 0 || (w2 == 0 && tl2))
          if ok {
            let u = (w0 * au + w1 * bu + w2 * cu) * inv
            let v = (w0 * av + w1 * bv + w2 * cv) * inv
            plot(px, py, u, v)
          }
          px += step
        }
        py += step
      }
    }
  }

  /// Nearest-texel RGBA fetch (E.3 degrade L3 mode — skips the 4-tap filter).
  static func nearestFetchRgba(_ tex: MakeupTexture, _ u: Float, _ v: Float)
    -> (r: Int, g: Int, b: Int, a: Int) {
    let tw = tex.width
    let th = tex.height
    var xi = Int(u * Float(tw - 1) + 0.5)
    if xi < 0 { xi = 0 } else if xi > tw - 1 { xi = tw - 1 }
    var yi = Int(v * Float(th - 1) + 0.5)
    if yi < 0 { yi = 0 } else if yi > th - 1 { yi = th - 1 }
    let o = (yi * tw + xi) * 4
    let p = tex.rgba
    return (Int(p[o]), Int(p[o + 1]), Int(p[o + 2]), Int(p[o + 3]))
  }

  /// Clamp-to-edge bilinear RGBA fetch at canonical UV (u, v) — the Dart
  /// `bilinearFetch` contract applied per channel (`fx = u·(tw−1)`, v=0 = top
  /// row). Returns straight-alpha channels 0–255.
  static func bilinearFetchRgba(_ tex: MakeupTexture, _ u: Float, _ v: Float)
    -> (r: Int, g: Int, b: Int, a: Int) {
    let tw = tex.width
    let th = tex.height
    var fx = u * Float(tw - 1)
    var fy = v * Float(th - 1)
    if fx < 0 { fx = 0 }
    if fx > Float(tw - 1) { fx = Float(tw - 1) }
    if fy < 0 { fy = 0 }
    if fy > Float(th - 1) { fy = Float(th - 1) }
    let x0 = Int(fx)
    let y0 = Int(fy)
    let x1 = x0 + 1 < tw ? x0 + 1 : tw - 1
    let y1 = y0 + 1 < th ? y0 + 1 : th - 1
    let tx = fx - Float(x0)
    let ty = fy - Float(y0)
    let p = tex.rgba
    let o00 = (y0 * tw + x0) * 4, o10 = (y0 * tw + x1) * 4
    let o01 = (y1 * tw + x0) * 4, o11 = (y1 * tw + x1) * 4
    func ch(_ off: Int) -> Int {
      let v00 = Float(p[o00 + off]), v10 = Float(p[o10 + off])
      let v01 = Float(p[o01 + off]), v11 = Float(p[o11 + off])
      let top = v00 + (v10 - v00) * tx
      let bot = v01 + (v11 - v01) * tx
      let r = Int(top + (bot - top) * ty + 0.5)
      return r < 0 ? 0 : (r > 255 ? 255 : r)
    }
    return (ch(0), ch(1), ch(2), ch(3))
  }
}
