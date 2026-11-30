package com.incodes.tingle_live_filter.filter

import kotlin.math.ceil
import kotlin.math.floor

/**
 * CPU scanline rasterizer for the canonical-UV makeup mesh (B.3, makeup rework).
 *
 * Authored from the Dart spec in test/parity/parity_makeup_math.dart — that
 * file IS the contract (edge function, top-left fill rule, winding
 * normalization, barycentric UVs, clamp-to-edge bilinear); keep this and
 * `MeshRaster.swift` bit-comparable with it.
 *
 * Coverage is 1-bit (no edge AA) BY DESIGN: authored feature textures carry
 * their feathered alpha inside UV space, so triangle boundaries only surface at
 * the outer silhouette of a subset — where the authored alpha is already ~0.
 * The top-left rule makes shared mesh edges WATERTIGHT (each boundary pixel
 * owned by exactly one triangle) — critical because makeup blends are not
 * idempotent (double-blend = double pigment; gap = hole).
 */
object MeshRaster {

    /** Projects the first 468 normalized landmarks of [snapXy] to pixel space
     *  (pixel centers at +0.5 are handled by the rasterizer, not here). [out]
     *  must be sized 2·468. Iris points 468–477 are not part of the mesh. */
    fun project(snapXy: FloatArray, w: Int, h: Int, out: FloatArray) {
        var i = 0
        val n = 2 * MakeupMesh.LANDMARKS
        while (i < n) {
            out[i] = snapXy[i] * w
            out[i + 1] = snapXy[i + 1] * h
            i += 2
        }
    }

    /** Signed double-area of (a, b, p) — MIRROR Dart `edgeFn`. (Public so the
     *  public inline [rasterize] can call it; pure math, module-internal AAR.) */
    fun edgeFn(ax: Float, ay: Float, bx: Float, by: Float, px: Float, py: Float): Float =
        (bx - ax) * (py - ay) - (by - ay) * (px - ax)

    /** Top-left fill rule for a positively-wound triangle (y-down) — MIRROR
     *  Dart `isTopLeftEdge`: top = horizontal with b.x > a.x; left = b.y < a.y. */
    fun isTopLeftEdge(ax: Float, ay: Float, bx: Float, by: Float): Boolean =
        (ay == by && bx > ax) || (by < ay)

    /**
     * Rasterizes the triangles of [subset] (triangle indices into [tris]; null =
     * the whole list) with screen vertices from [screenXy] and canonical UVs
     * from [uv], invoking [plot](px, py, u, v) for every covered pixel center
     * inside the w×h frame. Degenerate triangles (|2·area| < 1e-6) are skipped;
     * negative winding is normalized by swapping two vertices (UVs travel with
     * their vertices) — MIRROR Dart `rasterizeTriangle`.
     */
    /** [step] > 1 = coarse mode for soft layers under load (E.2): samples one
     *  coverage/UV decision per step×step block at the block CENTER; the plot
     *  lambda is responsible for filling its block (per-pixel blending against
     *  each pixel's own base — coarse only in texture/coverage, not in blend).
     *  The block lattice is anchored at the FRAME origin (minX/minY snapped
     *  down to a step multiple) so adjacent triangles agree about block
     *  boundaries — a per-triangle phase double-blends and holes along shared
     *  edges. step = 1 is the parity-locked mode.
     *
     *  FOLD-OVER CULL — MIRROR Dart `meshFoldParity`/`isFoldedTriangle`: a
     *  triangle whose projected winding disagrees with its canonical-UV
     *  winding relative to the frame-global parity (sign of Σ projArea·uvArea
     *  over the whole base list) has folded past the silhouette (far
     *  cheek/eye at 35–50° yaw, BEFORE the global confidence fade starts) —
     *  rasterizing it would stack non-idempotent Multiply/SoftLight pigment
     *  on its neighbors. The parity term makes the cull mirror-safe and
     *  tolerant of mixed authored winding. */
    inline fun rasterize(
        screenXy: FloatArray,
        uv: FloatArray,
        tris: ShortArray,
        subset: ShortArray?,
        w: Int,
        h: Int,
        step: Int = 1,
        plot: (px: Int, py: Int, u: Float, v: Float) -> Unit,
    ) {
        // Fold parity prepass over the WHOLE base list (not just the subset):
        // the full-face sum stays majority-correct even when one feature's
        // subset is largely folded. ~852 tris × 2 edgeFn — noise vs the pixels.
        var parity = 0f
        for (t in 0 until tris.size / 3) {
            val i0 = tris[3 * t].toInt()
            val i1 = tris[3 * t + 1].toInt()
            val i2 = tris[3 * t + 2].toInt()
            val proj = edgeFn(
                screenXy[2 * i0], screenXy[2 * i0 + 1],
                screenXy[2 * i1], screenXy[2 * i1 + 1],
                screenXy[2 * i2], screenXy[2 * i2 + 1],
            )
            val tex = edgeFn(
                uv[2 * i0], uv[2 * i0 + 1],
                uv[2 * i1], uv[2 * i1 + 1],
                uv[2 * i2], uv[2 * i2 + 1],
            )
            parity += proj * tex
        }
        val nTri = subset?.size ?: (tris.size / 3)
        for (s in 0 until nTri) {
            val t = subset?.get(s)?.toInt() ?: s
            val i0 = tris[3 * t].toInt()
            val i1 = tris[3 * t + 1].toInt()
            val i2 = tris[3 * t + 2].toInt()
            val ax = screenXy[2 * i0]; val ay = screenXy[2 * i0 + 1]
            val au = uv[2 * i0]; val av = uv[2 * i0 + 1]
            var bx = screenXy[2 * i1]; var by = screenXy[2 * i1 + 1]
            var bu = uv[2 * i1]; var bv = uv[2 * i1 + 1]
            var cx = screenXy[2 * i2]; var cy = screenXy[2 * i2 + 1]
            var cu = uv[2 * i2]; var cv = uv[2 * i2 + 1]
            var area2 = edgeFn(ax, ay, bx, by, cx, cy)
            // Fold-over cull on the RAW (pre-normalization) winding — MIRROR Dart.
            val uvArea2 = edgeFn(au, av, bu, bv, cu, cv)
            if (parity != 0f && area2 * uvArea2 * parity < 0f) continue
            if (area2 < 0f) {
                // Swap b/c to make the winding positive; UVs travel along.
                var tf = bx; bx = cx; cx = tf
                tf = by; by = cy; cy = tf
                tf = bu; bu = cu; cu = tf
                tf = bv; bv = cv; cv = tf
                area2 = -area2
            }
            if (area2 < 1e-6f) continue
            val inv = 1f / area2
            val tl0 = isTopLeftEdge(bx, by, cx, cy)
            val tl1 = isTopLeftEdge(cx, cy, ax, ay)
            val tl2 = isTopLeftEdge(ax, ay, bx, by)
            var minX = floor(minOf(ax, bx, cx)).toInt()
            var maxX = ceil(maxOf(ax, bx, cx)).toInt()
            var minY = floor(minOf(ay, by, cy)).toInt()
            var maxY = ceil(maxOf(ay, by, cy)).toInt()
            if (minX < 0) minX = 0
            if (minY < 0) minY = 0
            if (maxX > w - 1) maxX = w - 1
            if (maxY > h - 1) maxY = h - 1
            if (minX > maxX || minY > maxY) continue
            if (step > 1) {
                // Frame-origin block lattice (see doc) — never per-triangle phase.
                minX = (minX / step) * step
                minY = (minY / step) * step
            }
            var py = minY
            while (py <= maxY) {
                val cyp = py + step * 0.5f
                var px = minX
                while (px <= maxX) {
                    val cxp = px + step * 0.5f
                    val w0 = edgeFn(bx, by, cx, cy, cxp, cyp)
                    val w1 = edgeFn(cx, cy, ax, ay, cxp, cyp)
                    val w2 = edgeFn(ax, ay, bx, by, cxp, cyp)
                    val ok = (w0 > 0f || (w0 == 0f && tl0)) &&
                        (w1 > 0f || (w1 == 0f && tl1)) &&
                        (w2 > 0f || (w2 == 0f && tl2))
                    if (ok) {
                        val u = (w0 * au + w1 * bu + w2 * cu) * inv
                        val v = (w0 * av + w1 * bv + w2 * cv) * inv
                        plot(px, py, u, v)
                    }
                    px += step
                }
                py += step
            }
        }
    }

    /** Nearest-texel ARGB fetch (E.3 degrade L3 mode — skips the 4-tap filter). */
    fun nearestFetchArgb(tex: MakeupTexture, u: Float, v: Float): Int {
        val tw = tex.width
        val th = tex.height
        var xi = (u * (tw - 1) + 0.5f).toInt()
        if (xi < 0) xi = 0 else if (xi > tw - 1) xi = tw - 1
        var yi = (v * (th - 1) + 0.5f).toInt()
        if (yi < 0) yi = 0 else if (yi > th - 1) yi = th - 1
        return tex.argb[yi * tw + xi]
    }

    /**
     * Clamp-to-edge bilinear ARGB fetch at canonical UV (u, v) — the Dart
     * `bilinearFetch` contract applied per channel (`fx = u·(tw−1)`, v=0 = top
     * row). Returns packed ARGB.
     */
    fun bilinearFetchArgb(tex: MakeupTexture, u: Float, v: Float): Int {
        val tw = tex.width
        val th = tex.height
        var fx = u * (tw - 1)
        var fy = v * (th - 1)
        if (fx < 0f) fx = 0f
        if (fx > tw - 1f) fx = tw - 1f
        if (fy < 0f) fy = 0f
        if (fy > th - 1f) fy = th - 1f
        val x0 = fx.toInt()
        val y0 = fy.toInt()
        val x1 = if (x0 + 1 < tw) x0 + 1 else tw - 1
        val y1 = if (y0 + 1 < th) y0 + 1 else th - 1
        val tx = fx - x0
        val ty = fy - y0
        val p = tex.argb
        val c00 = p[y0 * tw + x0]; val c10 = p[y0 * tw + x1]
        val c01 = p[y1 * tw + x0]; val c11 = p[y1 * tw + x1]
        var out = 0
        var shift = 0
        while (shift <= 24) {
            val v00 = (c00 ushr shift) and 0xFF
            val v10 = (c10 ushr shift) and 0xFF
            val v01 = (c01 ushr shift) and 0xFF
            val v11 = (c11 ushr shift) and 0xFF
            val top = v00 + (v10 - v00) * tx
            val bot = v01 + (v11 - v01) * tx
            var r = (top + (bot - top) * ty + 0.5f).toInt()
            if (r < 0) r = 0 else if (r > 255) r = 255
            out = out or (r shl shift)
            shift += 8
        }
        return out
    }

    /**
     * Bilinear fetch of ALPHA and RED only, packed as `(a shl 24) or (r shl 16)`.
     *
     * The sculpt layers (contour, highlight) read exactly two channels of their density
     * maps — alpha for coverage, red for density — yet [bilinearFetchArgb] interpolates and
     * clamps all four on every pixel it touches, and the caller then tests coverage only
     * afterwards. Measured on device (HONOR BRP-NX1, 2026-09-11) those two layers cost
     * 12-34 ms of a 60 ms overlay, and roughly half the pixels they rasterize have zero
     * coverage — each paying a full four-channel filter to produce nothing.
     *
     * So: filter alpha, and return immediately when it rounds to zero. Only a pixel that
     * will actually be painted pays for red. Bit-identical to [bilinearFetchArgb] on the
     * two channels it returns — same taps, same weights, same rounding.
     */
    fun bilinearFetchAR(tex: MakeupTexture, u: Float, v: Float): Int {
        val tw = tex.width
        val th = tex.height
        var fx = u * (tw - 1)
        var fy = v * (th - 1)
        if (fx < 0f) fx = 0f
        if (fx > tw - 1f) fx = tw - 1f
        if (fy < 0f) fy = 0f
        if (fy > th - 1f) fy = th - 1f
        val x0 = fx.toInt()
        val y0 = fy.toInt()
        val x1 = if (x0 + 1 < tw) x0 + 1 else tw - 1
        val y1 = if (y0 + 1 < th) y0 + 1 else th - 1
        val tx = fx - x0
        val ty = fy - y0
        val p = tex.argb
        val c00 = p[y0 * tw + x0]; val c10 = p[y0 * tw + x1]
        val c01 = p[y1 * tw + x0]; val c11 = p[y1 * tw + x1]
        val a00 = (c00 ushr 24) and 0xFF; val a10 = (c10 ushr 24) and 0xFF
        val a01 = (c01 ushr 24) and 0xFF; val a11 = (c11 ushr 24) and 0xFF
        val aTop = a00 + (a10 - a00) * tx
        val aBot = a01 + (a11 - a01) * tx
        var a = (aTop + (aBot - aTop) * ty + 0.5f).toInt()
        if (a <= 0) return 0
        if (a > 255) a = 255
        val r00 = (c00 ushr 16) and 0xFF; val r10 = (c10 ushr 16) and 0xFF
        val r01 = (c01 ushr 16) and 0xFF; val r11 = (c11 ushr 16) and 0xFF
        val rTop = r00 + (r10 - r00) * tx
        val rBot = r01 + (r11 - r01) * tx
        var r = (rTop + (rBot - rTop) * ty + 0.5f).toInt()
        if (r < 0) r = 0 else if (r > 255) r = 255
        return (a shl 24) or (r shl 16)
    }
}
