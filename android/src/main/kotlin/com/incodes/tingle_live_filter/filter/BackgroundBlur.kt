package com.incodes.tingle_live_filter.filter

import com.incodes.tingle_live_filter.filter.SelfieSegmenter.MaskSnapshot
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * CPU background composite: blur / dim / replace the background, keeping the
 * person sharp via the selfie-segmentation mask. Stays on the existing
 * CPU/IntArray path — RenderScript `ScriptIntrinsicBlur` is deprecated
 * (API 31+) and `RenderEffect` is view-only, so neither fits a raw pixel array.
 *
 * The blur is a box-average downscale → box-blur (separable, two passes whose
 * radii track iOS's CIGaussianBlur sigma = amount·14 via the n-box Gaussian
 * approximation) → bilinear-on-upscale approach: cheap and good enough for a
 * background. The mask (at the segmenter's downscaled resolution, person = 1)
 * is spatially feathered (F.4), joint-bilaterally upsampled against the frame
 * luma (F.2), and the blur itself is mask-normalized (F.3) so person colors
 * never bleed into the background ring. The blurred sample can be substituted
 * by a virtual background image (F.7) and dimmed/desaturated on top (F.6).
 * An empty/unavailable mask follows [noPersonBlurAll] (F.5): blur/dim/replace
 * EVERYTHING (privacy fails closed, default) or leave the frame sharp
 * (legacy). Output is written back into the same [rgb] buffer (0xRRGGBB).
 */
class BackgroundBlur {

    /** Blur strength, `0..1` → full-res Gaussian sigma amount·14 (MIRROR iOS
     *  CIGaussianBlur inputRadius), realized as downscale-space box radii. */
    @Volatile var amount = 0f

    /** (F.5) No-person policy: true = Dart NoPersonPolicy.blurAll (an empty or
     *  unavailable mask means "everything is background" — the whole frame is
     *  blurred/dimmed/replaced; privacy fails CLOSED), false = legacy sharp
     *  skip. MIRROR iOS LutVideoProcessor.noPersonBlurAll. */
    @Volatile var noPersonBlurAll = true

    /** (F.6) Background dim strength `0..1` (0 = off): desaturate toward luma
     *  then darken — rides the same mask composite, with or without blur/image,
     *  and applies ON TOP of the composited background sample. */
    @Volatile var dim = 0f

    /** (F.7) Decoded virtual-background source (VIEW-space upright ARGB pixels;
     *  alpha ignored). Immutable once built. */
    class BgImage(val argb: IntArray, val width: Int, val height: Int)

    /** (F.7) Published by the plugin's decode worker; null = no image (or the
     *  decode failed → blur/sharp per policy, video never breaks). */
    @Volatile var bgImage: BgImage? = null

    private var small = IntArray(0)
    private var tmp = IntArray(0)
    private var sw = 0
    private var sh = 0

    // (§62) Precomputed bilinear-upscale x taps (small-space), rebuilt only when
    // the frame width / downscale dims change — no per-pixel float math in x.
    private var upX0 = IntArray(0)
    private var upX1 = IntArray(0)
    private var upAx = FloatArray(0)
    private var upW = 0
    private var upDw = 0

    // (§32) maskHasPerson cache, keyed on snapshot identity (MaskSnapshot is
    // immutable and replaced per segmenter result; apply() runs on the capture
    // thread only, so plain fields are safe).
    private var personMaskRef: MaskSnapshot? = null
    private var personMaskHas = false

    fun isActive(mask: MaskSnapshot?): Boolean =
        hasEffect() && (mask != null || noPersonBlurAll)

    /** True when any background effect is configured (blur, dim or image) —
     *  the processor's frame gate (F.6/F.7 run without blur). */
    fun hasEffect(): Boolean = amount > 0f || dim > 0f || bgImage != null

    /**
     * @param rgb  full-frame packed 0xRRGGBB, modified in place
     * @param mask person mask (person = 1) at its own resolution, or null when
     *             the segmenter has no snapshot yet (F.5 policy applies)
     * @param frameRotation frame → display rotation (deg CW) for placing the
     *             background image upright in view space (F.7)
     */
    fun apply(rgb: IntArray, w: Int, h: Int, mask: MaskSnapshot?, frameRotation: Int = 0) {
        if (w <= 0 || h <= 0) return
        val amt = amount
        val dm = dim.coerceIn(0f, 1f)
        val img = prepareBgImage(rgb.size, w, h, frameRotation) // F.7 (null = none)
        if (amt <= 0f && dm <= 0f && img == null) return
        // (F.5) Fail-CLOSED policy: no snapshot at all (segmenter warming up, or its
        // init permanently failed) → the WHOLE frame is background. MIRROR iOS
        // fullBackgroundFallback.
        if (mask == null) {
            if (noPersonBlurAll) fullBackground(rgb, w, h, img, amt, dm)
            return
        }
        // (§32) MIRROR iOS SelfieSegmenter.maskHasPerson: no person in the mask
        // (≤1% person pixels) → sharp frame — but only under NoPersonPolicy.sharp
        // now. Under blurAll (F.5) the composite below runs on the (empty) soft
        // mask: everything is background, and the EMA'd feather keeps the
        // transition pop-free as the person leaves/re-enters.
        if (!noPersonBlurAll && !maskHasPerson(mask)) return
        // Downscale by 4 for the blur (background detail is irrelevant).
        val scale = 4
        val dw = (w + scale - 1) / scale
        val dh = (h + scale - 1) / scale

        val mw = mask.width
        val mh = mask.height
        val soft0 = if (mask.person.size == mw * mh) mask.person else null
        val m = mask.mask
        // (WS3.1) The snapshot's rotationDegrees is AUTHORITATIVE: MediaPipe's
        // image_segmenter_graph sizes the output mask from the PRE-rotation input
        // (ImagePropertiesCalculator → kOutputSizeTag) with no counter-rotation node,
        // so a rotated detection returns UPRIGHT content stretched into the input's
        // unswapped dims. The old dims-swap fallback therefore always chose rot=0 on
        // non-square frames and sampled the mask sideways — on device the person got
        // background-blurred while a displaced band stayed sharp. Normalized (u,v)
        // sampling is dims-agnostic, so trusting the recorded rotation is correct for
        // BOTH conventions (upright-swapped dims or upright-stretched input dims).
        val rot = if (mask.rotationDegrees == 90 || mask.rotationDegrees == 270)
            mask.rotationDegrees else 0

        // (F.4) Spatial feather at mask resolution, scaling with blur strength —
        // featherPx = clamp(FEATHER_BASE_PX + FEATHER_SPAN_PX·amount, base, max),
        // realized as a separable 3/5-tap tent (iOS realizes the SAME featherPx as
        // its mask CIGaussianBlur radius). The [5,230] renorm band below therefore
        // now applies to the FEATHERED mask.
        val soft = if (soft0 != null) featherMask(soft0, mw, mh, amt) else null

        // Blur machinery only when it can contribute: a background image substitutes
        // for the blurred sample (F.7 — blur amount then doesn't matter), and a
        // below-perceptible sigma has no radii (== the old sharp early-out, except
        // dim/image can still composite).
        val radii = if (img == null && amt > 0f) boxRadii(amt, scale) else null
        if (radii == null && img == null && dm <= 0f) return
        val blurOn = radii != null
        var normReady = false
        if (radii != null) {
            ensure(dw, dh)
            ensureUpscale(w, dw, scale)
            normReady = fillAndBlurSmall(rgb, w, h, dw, dh, scale, radii, soft, mw, mh, rot)
        }
        val small = this.small

        // Composite: out = mix(background(blur/image/dim), sharp, personSoft), feathered
        // on the (WS3.1) EMA'd + (F.4) feathered soft person mask so the boundary is a
        // smooth, temporally stable feather instead of a hard blocky cutout.
        // Falls back to the raw category mask (hard select) if the soft mask is absent.
        if (soft != null) {
            // (device-lag fix) The bilinear soft-mask sample is separable per rotation:
            // one frame axis drives the mask x taps and the other the mask y taps, so
            // both tap sets are precomputed once per (w,h,mw,mh,rot) and the hot loop
            // does 4 fetches + 3 lerps — no per-pixel uprightU/V calls or float setup.
            ensureMaskTaps(w, h, mw, mh, rot)
            // (F.2) Frame luma at mask resolution (point-sampled at each mask texel's
            // frame center, BEFORE any in-place writes below) — the joint-bilateral
            // reweight compares tap luma against the destination pixel's luma.
            buildMaskLuma(rgb, w, h, mw, mh, rot)
            val ml = maskLuma
            val jw = JOINT_W
            val tA0 = mtA0; val tA1 = mtA1; val tAw = mtAw
            val tB0 = mtB0; val tB1 = mtB1; val tBw = mtBw
            var i = 0
            for (y in 0 until h) {
                // (§62) Bilinear upscale y taps: small texel centers sit at (j+0.5)·scale.
                var row0 = 0; var row1 = 0; var ay = 0f
                if (blurOn) {
                    val fy = ((y + 0.5f) / scale - 0.5f).coerceIn(0f, (dh - 1).toFloat())
                    val by0 = fy.toInt()
                    row0 = by0 * dw
                    row1 = (if (by0 + 1 < dh) by0 + 1 else by0) * dw
                    ay = fy - by0
                }
                val b0 = tB0[y]; val b1 = tB1[y]; val bw = tBw[y]
                for (x in 0 until w) {
                    val a0 = tA0[x]; val a1 = tA1[x]; val aw = tAw[x]
                    val m00 = (soft[b0 + a0].toInt() and 0xFF).toFloat()
                    val m10 = (soft[b0 + a1].toInt() and 0xFF).toFloat()
                    val m01 = (soft[b1 + a0].toInt() and 0xFF).toFloat()
                    val m11 = (soft[b1 + a1].toInt() and 0xFF).toFloat()
                    val top = m00 + (m10 - m00) * aw
                    val bot = m01 + (m11 - m01) * aw
                    var pw = top + (bot - top) * bw // 0..255 person weight
                    // Solid-person threshold 230 (was 250): with the 0.7 attack EMA a
                    // fresh person region reaches full sharpness in 2 seg results
                    // (1−0.3² = 0.91 → 232 ≥ 230) instead of ~7. The feather alpha below
                    // renormalizes over the [5, 230] band so the blend is CONTINUOUS at
                    // both cutoffs (the old pw/255 left an 8% step at the solid edge).
                    if (pw >= 230f) { i++; continue }       // solid person → sharp
                    if (pw > 5f) {
                        // (F.2) Joint-bilateral reweight of the SAME 4 taps, only inside
                        // the feather band (outside it the taps are locally flat, so a
                        // convex reweight can't change the value): each bilinear weight
                        // gets ×exp(-|Δluma01|·JOINT_UPSAMPLE_LUMA_K) against the FRAME
                        // luma (LUT'd per byte delta), so hair edges snap to the real
                        // image edge instead of blooming across it. Weight-sum collapse
                        // → keep the plain bilinear pw. MIRROR iOS jointUpsample kernel.
                        val c = rgb[i]
                        val lp = (((c ushr 16) and 0xFF) * 77 + ((c ushr 8) and 0xFF) * 150 + (c and 0xFF) * 29) shr 8
                        val w00 = (1f - aw) * (1f - bw) * jw[abs((ml[b0 + a0].toInt() and 0xFF) - lp)]
                        val w10 = aw * (1f - bw) * jw[abs((ml[b0 + a1].toInt() and 0xFF) - lp)]
                        val w01 = (1f - aw) * bw * jw[abs((ml[b1 + a0].toInt() and 0xFF) - lp)]
                        val w11 = aw * bw * jw[abs((ml[b1 + a1].toInt() and 0xFF) - lp)]
                        val ws = w00 + w10 + w01 + w11
                        if (ws > 1e-4f) pw = (m00 * w00 + m10 * w10 + m01 * w01 + m11 * w11) / ws
                        if (pw >= 230f) { i++; continue }
                    }
                    // Background sample: image (F.7) > mask-normalized blur (F.3) >
                    // plain blur > sharp source (dim-only mode).
                    val bgS: Int = if (img != null) {
                        img[i]
                    } else if (blurOn) {
                        if (normReady) {
                            val invB = bilerpF(smallInv, row0, row1, upX0[x], upX1[x], upAx[x], ay)
                            if (invB >= NORM_BLUR_INV_MIN) {
                                // (F.3) blurred_premul / blurred_(1−mask): background-only
                                // blur, no person-color halo. Clamp — the quantized premul
                                // can overshoot a hair near small divisors.
                                val p = bilerp(smallPre, row0, row1, upX0[x], upX1[x], upAx[x], ay)
                                val inv = 1f / invB
                                val nr = (((p ushr 16) and 0xFF) * inv + 0.5f).toInt().coerceAtMost(255)
                                val ng = (((p ushr 8) and 0xFF) * inv + 0.5f).toInt().coerceAtMost(255)
                                val nb = ((p and 0xFF) * inv + 0.5f).toInt().coerceAtMost(255)
                                (nr shl 16) or (ng shl 8) or nb
                            } else {
                                // divide guard → plain blurred sample (current behavior)
                                bilerp(small, row0, row1, upX0[x], upX1[x], upAx[x], ay)
                            }
                        } else {
                            bilerp(small, row0, row1, upX0[x], upX1[x], upAx[x], ay)
                        }
                    } else {
                        rgb[i]
                    }
                    // (F.6) Dim applies ON TOP of the composited background sample.
                    val bgD = if (dm > 0f) dimBg(bgS, dm) else bgS
                    if (pw <= 5f) {                          // solid background
                        rgb[i] = bgD
                    } else {                                 // feathered edge
                        val a = (pw - 5f) * (1f / 225f)
                        val s = rgb[i]
                        val sr = (s ushr 16) and 0xFF; val sg = (s ushr 8) and 0xFF; val sb = s and 0xFF
                        val br = (bgD ushr 16) and 0xFF; val bg = (bgD ushr 8) and 0xFF; val bb = bgD and 0xFF
                        val r = (br + (sr - br) * a).toInt()
                        val g = (bg + (sg - bg) * a).toInt()
                        val b = (bb + (sb - bb) * a).toInt()
                        rgb[i] = (r shl 16) or (g shl 8) or b
                    }
                    i++
                }
            }
        } else {
            // Fallback: raw category mask, hard person/background select (soft mask absent).
            var i = 0
            for (y in 0 until h) {
                val yn = (y + 0.5f) / h
                var row0 = 0; var row1 = 0; var ay = 0f
                if (blurOn) {
                    val fy = ((y + 0.5f) / scale - 0.5f).coerceIn(0f, (dh - 1).toFloat())
                    val by0 = fy.toInt()
                    row0 = by0 * dw
                    row1 = (if (by0 + 1 < dh) by0 + 1 else by0) * dw
                    ay = fy - by0
                }
                for (x in 0 until w) {
                    val xn = (x + 0.5f) / w
                    val u = SelfieSegmenter.uprightU(xn, yn, rot)
                    val v = SelfieSegmenter.uprightV(xn, yn, rot)
                    val mx = (u * mw).toInt().coerceIn(0, mw - 1)
                    val my = (v * mh).toInt().coerceIn(0, mh - 1)
                    // Person = any non-zero category (0 = background; SelfieSegmenter
                    // normalizes the binary model's inverted mask at extraction).
                    val person = m[(my * mw + mx).coerceIn(0, m.size - 1)].toInt() != 0
                    if (person) { i++; continue }
                    val bgS = if (img != null) img[i]
                    else if (blurOn) bilerp(small, row0, row1, upX0[x], upX1[x], upAx[x], ay)
                    else rgb[i]
                    rgb[i] = if (dm > 0f) dimBg(bgS, dm) else bgS
                    i++
                }
            }
        }
    }

    // (device-lag fix) Precomputed soft-mask bilinear taps. A-side is indexed by frame x,
    // B-side by frame y; each side carries LINEAR-index contributions into the mask
    // (mask-x taps are plain column indices, mask-y taps are pre-multiplied by mw), so a
    // sample is soft[b + a]. Which mask axis each side drives depends on the rotation
    // (uprightU/V): rot 0/180 → x drives mask-x; rot 90/270 → x drives mask-y.
    private var mtA0 = IntArray(0)
    private var mtA1 = IntArray(0)
    private var mtAw = FloatArray(0)
    private var mtB0 = IntArray(0)
    private var mtB1 = IntArray(0)
    private var mtBw = FloatArray(0)
    private var mtW = 0; private var mtH = 0; private var mtMw = 0; private var mtMh = 0; private var mtRot = -1

    private fun ensureMaskTaps(w: Int, h: Int, mw: Int, mh: Int, rot: Int) {
        if (mtW == w && mtH == h && mtMw == mw && mtMh == mh && mtRot == rot) return
        if (mtA0.size != w) { mtA0 = IntArray(w); mtA1 = IntArray(w); mtAw = FloatArray(w) }
        if (mtB0.size != h) { mtB0 = IntArray(h); mtB1 = IntArray(h); mtBw = FloatArray(h) }
        // Frame x drives: u for rot 0/180 (mask-x), v for rot 90/270 (mask-y).
        for (x in 0 until w) {
            val xn = (x + 0.5f) / w
            when (rot) {
                90 -> fillTapY(mtA0, mtA1, mtAw, x, xn, mw, mh)         // v = xn
                270 -> fillTapY(mtA0, mtA1, mtAw, x, 1f - xn, mw, mh)   // v = 1-xn
                180 -> fillTapX(mtA0, mtA1, mtAw, x, 1f - xn, mw)       // u = 1-xn
                else -> fillTapX(mtA0, mtA1, mtAw, x, xn, mw)           // u = xn
            }
        }
        // Frame y drives: v for rot 0/180 (mask-y), u for rot 90/270 (mask-x).
        for (y in 0 until h) {
            val yn = (y + 0.5f) / h
            when (rot) {
                90 -> fillTapX(mtB0, mtB1, mtBw, y, 1f - yn, mw)        // u = 1-yn
                270 -> fillTapX(mtB0, mtB1, mtBw, y, yn, mw)            // u = yn
                180 -> fillTapY(mtB0, mtB1, mtBw, y, 1f - yn, mw, mh)   // v = 1-yn
                else -> fillTapY(mtB0, mtB1, mtBw, y, yn, mw, mh)       // v = yn
            }
        }
        mtW = w; mtH = h; mtMw = mw; mtMh = mh; mtRot = rot
    }

    /** Mask-x taps for normalized coordinate [c]: plain column indices (edge-clamped,
     *  texel centers at (i+0.5)/mw — the standard bilinear half-texel convention). */
    private fun fillTapX(t0: IntArray, t1: IntArray, tw: FloatArray, i: Int, c: Float, mw: Int) {
        val f = (c * mw - 0.5f).coerceIn(0f, (mw - 1).toFloat())
        val x0 = f.toInt()
        t0[i] = x0
        t1[i] = if (x0 + 1 < mw) x0 + 1 else x0
        tw[i] = f - x0
    }

    /** Mask-y taps for normalized coordinate [c]: row indices pre-multiplied by [mw]. */
    private fun fillTapY(t0: IntArray, t1: IntArray, tw: FloatArray, i: Int, c: Float, mw: Int, mh: Int) {
        val f = (c * mh - 0.5f).coerceIn(0f, (mh - 1).toFloat())
        val y0 = f.toInt()
        t0[i] = y0 * mw
        t1[i] = (if (y0 + 1 < mh) y0 + 1 else y0) * mw
        tw[i] = f - y0
    }

    /** (§32) MIRROR iOS SelfieSegmenter.maskHasPerson: true when >1% of category
     *  pixels are person (any non-zero byte — the person index is 1 on some builds
     *  but 255 on others, and a 255 byte is -1 after toInt(), so != 0 catches both).
     *  Counted once per snapshot; see the cache-field comment for thread safety. */
    private fun maskHasPerson(mask: MaskSnapshot): Boolean {
        if (mask === personMaskRef) return personMaskHas
        var personCount = 0
        for (b in mask.mask) if (b.toInt() != 0) personCount++
        personMaskHas = personCount * 100 > mask.width * mask.height
        personMaskRef = mask
        return personMaskHas
    }

    /** (§31) The two n-box radii approximating iOS's CIGaussianBlur sigma =
     *  amount·14 in downscale space (ideal box width wIdeal = sqrt(12σ²/n + 1),
     *  split across an odd lower/upper width pair — variance-optimal), or null
     *  when both are 0 (below-perceptible sigma → no blur, converging to NO blur
     *  as amount → 0 exactly like before). */
    private fun boxRadii(amt: Float, scale: Int): IntArray? {
        val sigma = amt.coerceAtMost(1f) * 14f / scale
        val sig12 = 12f * sigma * sigma
        var wl = sqrt(sig12 / 2f + 1f).toInt()
        if (wl % 2 == 0) wl--
        // mLo = how many of the 2 passes use the lower width (variance-optimal split).
        val mLo = ((sig12 - 2f * wl * wl - 8f * wl - 6f) / (-4f * wl - 4f) + 0.5f)
            .toInt().coerceIn(0, 2)
        val r1 = ((if (mLo >= 1) wl else wl + 2) - 1) / 2
        val r2 = ((if (mLo >= 2) wl else wl + 2) - 1) / 2
        return if (r1 <= 0 && r2 <= 0) null else intArrayOf(r1, r2)
    }

    // (F.3) Mask-normalized blur planes (downscale space, capture thread only):
    // the image premultiplied by (1 − person) and (1 − person) itself, blurred
    // with the SAME passes as [small] so the composite divide is well-defined.
    private var smallPre = IntArray(0)
    private var smallInv = FloatArray(0)
    private var tmpF = FloatArray(0)

    private fun ensureNorm(n: Int) {
        if (smallPre.size != n) { smallPre = IntArray(n); smallInv = FloatArray(n); tmpF = FloatArray(n) }
    }

    /** (§62) Box-average downscale into [small] (a real scale×scale mean,
     *  edge-clamped, rounded — a point sample aliased background detail against
     *  the 4px grid), plus (F.3) the premultiplied/inverse-mask planes when a
     *  [soft] mask is present, then the two n-box passes on each. Returns true
     *  when the normalized-blur planes are ready. */
    private fun fillAndBlurSmall(
        rgb: IntArray, w: Int, h: Int, dw: Int, dh: Int, scale: Int,
        radii: IntArray, soft: ByteArray?, mw: Int, mh: Int, rot: Int,
    ): Boolean {
        val small = this.small
        val doNorm = soft != null && mw > 0 && mh > 0
        if (doNorm) ensureNorm(dw * dh)
        val sArr = soft ?: EMPTY_BYTES
        val pre = smallPre
        val inv = smallInv
        var di = 0
        for (y in 0 until dh) {
            val sy0 = y * scale
            val sy1 = if (sy0 + scale < h) sy0 + scale else h
            val yn = (sy0 + (sy1 - sy0) * 0.5f) / h // small texel center (frame-normalized)
            for (x in 0 until dw) {
                val sx0 = x * scale
                val sx1 = if (sx0 + scale < w) sx0 + scale else w
                var ar = 0; var ag = 0; var ab = 0; var cnt = 0
                for (sy in sy0 until sy1) {
                    val row = sy * w
                    for (sx in sx0 until sx1) {
                        val c = rgb[row + sx]
                        ar += (c ushr 16) and 0xFF; ag += (c ushr 8) and 0xFF; ab += c and 0xFF
                        cnt++
                    }
                }
                val hc = cnt shr 1
                val r = (ar + hc) / cnt; val g = (ag + hc) / cnt; val b = (ab + hc) / cnt
                small[di] = (r shl 16) or (g shl 8) or b
                if (doNorm) {
                    // (F.3) Premultiply by (1 − person) at fill time; a point sample of
                    // the feathered soft mask at the texel center is enough at quarter
                    // res (the mask is smooth after EMA + feather).
                    val xn = (sx0 + (sx1 - sx0) * 0.5f) / w
                    val u = SelfieSegmenter.uprightU(xn, yn, rot)
                    val v = SelfieSegmenter.uprightV(xn, yn, rot)
                    val mx = (u * mw).toInt().coerceIn(0, mw - 1)
                    val my = (v * mh).toInt().coerceIn(0, mh - 1)
                    val im = 1f - (sArr[my * mw + mx].toInt() and 0xFF) * (1f / 255f)
                    inv[di] = im
                    pre[di] = ((r * im + 0.5f).toInt() shl 16) or
                        ((g * im + 0.5f).toInt() shl 8) or (b * im + 0.5f).toInt()
                }
                di++
            }
        }
        // Two box-blur passes on each plane (radii derived from sigma; a zero
        // radius is an identity pass and is skipped) — identical passes keep
        // blurred premul and blurred (1−mask) aligned for the divide.
        val r1 = radii[0]; val r2 = radii[1]
        if (r1 > 0) {
            boxBlur(small, tmp, dw, dh, r1)
            if (doNorm) { boxBlur(pre, tmp, dw, dh, r1); boxBlurF(inv, tmpF, dw, dh, r1) }
        }
        if (r2 > 0) {
            boxBlur(small, tmp, dw, dh, r2)
            if (doNorm) { boxBlur(pre, tmp, dw, dh, r2); boxBlurF(inv, tmpF, dw, dh, r2) }
        }
        return doNorm
    }

    // (F.4) Feather scratch (mask resolution, capture thread only). The snapshot's
    // own soft mask is NEVER mutated (it is shared with the diagnostics visualizer).
    private var featherA = ByteArray(0)
    private var featherB = ByteArray(0)

    /** (F.4) Separable tent feather of the soft mask at mask resolution.
     *  featherPx = clamp(FEATHER_BASE_PX + FEATHER_SPAN_PX·blurAmount,
     *  FEATHER_BASE_PX, FEATHER_MAX_PX) — the SAME formula iOS feeds its mask
     *  CIGaussianBlur radius (MIRROR); Android realizes it as a 3-tap [1,2,1]/4
     *  tent, or 5-tap [1,2,3,2,1]/9 once featherPx ≥ FEATHER_TAP5_PX. */
    private fun featherMask(soft: ByteArray, mw: Int, mh: Int, blurAmount: Float): ByteArray {
        if (mw <= 2 || mh <= 2) return soft
        val n = mw * mh
        val fpx = (FEATHER_BASE_PX + FEATHER_SPAN_PX * blurAmount)
            .coerceIn(FEATHER_BASE_PX, FEATHER_MAX_PX)
        val five = fpx >= FEATHER_TAP5_PX
        if (featherA.size != n) { featherA = ByteArray(n); featherB = ByteArray(n) }
        val a = featherA
        val out = featherB
        // Horizontal pass soft → a, vertical pass a → out (indices edge-clamped,
        // divisions rounded).
        for (y in 0 until mh) {
            val row = y * mw
            for (x in 0 until mw) {
                val c = soft[row + x].toInt() and 0xFF
                val l1 = soft[row + (if (x > 0) x - 1 else 0)].toInt() and 0xFF
                val r1 = soft[row + (if (x + 1 < mw) x + 1 else mw - 1)].toInt() and 0xFF
                a[row + x] = if (five) {
                    val l2 = soft[row + (if (x > 1) x - 2 else 0)].toInt() and 0xFF
                    val r2 = soft[row + (if (x + 2 < mw) x + 2 else mw - 1)].toInt() and 0xFF
                    ((l2 + 2 * l1 + 3 * c + 2 * r1 + r2 + 4) / 9).toByte()
                } else {
                    ((l1 + 2 * c + r1 + 2) shr 2).toByte()
                }
            }
        }
        for (x in 0 until mw) {
            for (y in 0 until mh) {
                val c = a[y * mw + x].toInt() and 0xFF
                val u1 = a[(if (y > 0) y - 1 else 0) * mw + x].toInt() and 0xFF
                val d1 = a[(if (y + 1 < mh) y + 1 else mh - 1) * mw + x].toInt() and 0xFF
                out[y * mw + x] = if (five) {
                    val u2 = a[(if (y > 1) y - 2 else 0) * mw + x].toInt() and 0xFF
                    val d2 = a[(if (y + 2 < mh) y + 2 else mh - 1) * mw + x].toInt() and 0xFF
                    ((u2 + 2 * u1 + 3 * c + 2 * d1 + d2 + 4) / 9).toByte()
                } else {
                    ((u1 + 2 * c + d1 + 2) shr 2).toByte()
                }
            }
        }
        return out
    }

    // (F.2) Frame luma at mask resolution (capture thread only; rebuilt per frame).
    private var maskLuma = ByteArray(0)

    /** (F.2) Point-sample the FRAME's Rec.601 byte luma at each mask texel's frame
     *  center (inverse of the uprightU/V rotation mapping) — the joint-bilateral
     *  tap luma source. Must run BEFORE the composite writes into [rgb]. */
    private fun buildMaskLuma(rgb: IntArray, w: Int, h: Int, mw: Int, mh: Int, rot: Int) {
        val n = mw * mh
        if (maskLuma.size != n) maskLuma = ByteArray(n)
        var di = 0
        for (my in 0 until mh) {
            val v = (my + 0.5f) / mh
            for (mx in 0 until mw) {
                val u = (mx + 0.5f) / mw
                // Inverse of uprightU/V: upright (u,v) → frame-normalized (xn,yn).
                val xn: Float; val yn: Float
                when (rot) {
                    90 -> { xn = v; yn = 1f - u }
                    270 -> { xn = 1f - v; yn = u }
                    180 -> { xn = 1f - u; yn = 1f - v }
                    else -> { xn = u; yn = v }
                }
                val fx = (xn * w).toInt().coerceIn(0, w - 1)
                val fy = (yn * h).toInt().coerceIn(0, h - 1)
                val c = rgb[fy * w + fx]
                maskLuma[di++] =
                    (((((c ushr 16) and 0xFF) * 77 + ((c ushr 8) and 0xFF) * 150 + (c and 0xFF) * 29) shr 8)).toByte()
            }
        }
    }

    /** (F.3) Bilinear sample of a single-channel float plane at the shared taps. */
    private fun bilerpF(fm: FloatArray, row0: Int, row1: Int, x0: Int, x1: Int, ax: Float, ay: Float): Float {
        val t = fm[row0 + x0] + (fm[row0 + x1] - fm[row0 + x0]) * ax
        val b = fm[row1 + x0] + (fm[row1 + x1] - fm[row1 + x0]) * ax
        return t + (b - t) * ay
    }

    /** (F.3) Separable box blur over a single-channel float plane — same radii/
     *  passes as the packed-int [boxBlur] so the premul/inverse planes stay aligned. */
    private fun boxBlurF(buf: FloatArray, scratch: FloatArray, w: Int, h: Int, r: Int) {
        val div = 1f / (2 * r + 1)
        for (y in 0 until h) {
            val row = y * w
            var s = 0f
            for (k in -r..r) s += buf[row + k.coerceIn(0, w - 1)]
            for (x in 0 until w) {
                scratch[row + x] = s * div
                s += buf[row + (x + r + 1).coerceIn(0, w - 1)] - buf[row + (x - r).coerceIn(0, w - 1)]
            }
        }
        for (x in 0 until w) {
            var s = 0f
            for (k in -r..r) s += scratch[k.coerceIn(0, h - 1) * w + x]
            for (y in 0 until h) {
                buf[y * w + x] = s * div
                s += scratch[(y + r + 1).coerceIn(0, h - 1) * w + x] - scratch[(y - r).coerceIn(0, h - 1) * w + x]
            }
        }
    }

    /** (F.6) Background dim (portrait-relight-lite), sRGB bytes:
     *  out = lerp(c, luma, DIM_DESAT·amount) · (1 − DIM_DARKEN·amount) —
     *  desaturate toward Rec.601 luma, then darken. MIRROR iOS bgDim kernel. */
    private fun dimBg(c: Int, dm: Float): Int {
        val r = (c ushr 16) and 0xFF
        val g = (c ushr 8) and 0xFF
        val b = c and 0xFF
        val yl = r * 0.299f + g * 0.587f + b * 0.114f
        val ds = DIM_DESAT * dm
        val dk = 1f - DIM_DARKEN * dm
        val rr = ((r + (yl - r) * ds) * dk + 0.5f).toInt()
        val gg = ((g + (yl - g) * ds) * dk + 0.5f).toInt()
        val bb = ((b + (yl - b) * ds) * dk + 0.5f).toInt()
        return (rr shl 16) or (gg shl 8) or bb
    }

    // (F.7) Sensor-space cover-fit cache (capture thread only): rebuilt only when
    // the source / frame dims / rotation change, then the composite reads it at
    // the frame index directly (zero per-pixel mapping cost).
    private var bgSensor = IntArray(0)
    private var bgSenW = 0
    private var bgSenH = 0
    private var bgSenRot = -1
    private var bgSrcRef: BgImage? = null

    /** (F.7) The background image resampled into SENSOR space at [w]×[h]:
     *  cover-fit (center-crop) in VIEW space — the user-facing orientation, i.e.
     *  the frame rotated [frameRot]° CW, the SAME rotation convention the mask
     *  inverse-mapping uses — then inverse-rotated back. Bilinear, one-time cost
     *  per (source, dims, rotation) change. Null = no image configured. */
    private fun prepareBgImage(rgbSize: Int, w: Int, h: Int, frameRot: Int): IntArray? {
        val src = bgImage
        if (src == null) { bgSrcRef = null; return null }
        if (src.width <= 0 || src.height <= 0 || rgbSize < w * h) return null
        val rot = ((frameRot % 360) + 360) % 360
        if (src === bgSrcRef && bgSenW == w && bgSenH == h && bgSenRot == rot) return bgSensor
        val n = w * h
        if (bgSensor.size != n) bgSensor = IntArray(n)
        val swap = rot == 90 || rot == 270
        val vw = if (swap) h else w
        val vh = if (swap) w else h
        // Cover-fit: scale to fill the view, center-crop the excess (source space).
        val cover = maxOf(vw.toFloat() / src.width, vh.toFloat() / src.height)
        val cropW = vw / cover
        val cropH = vh / cover
        val ox = (src.width - cropW) * 0.5f
        val oy = (src.height - cropH) * 0.5f
        val sp = src.argb
        val sw = src.width
        val sh = src.height
        var i = 0
        for (y in 0 until h) {
            val yn = (y + 0.5f) / h
            for (x in 0 until w) {
                val xn = (x + 0.5f) / w
                // Sensor → view: the displayed image is the frame rotated rot° CW.
                val u: Float; val v: Float
                when (rot) {
                    90 -> { u = 1f - yn; v = xn }
                    180 -> { u = 1f - xn; v = 1f - yn }
                    270 -> { u = yn; v = 1f - xn }
                    else -> { u = xn; v = yn }
                }
                // View → source (cover crop), bilinear (half-texel convention).
                val fx = (ox + u * cropW - 0.5f).coerceIn(0f, (sw - 1).toFloat())
                val fy = (oy + v * cropH - 0.5f).coerceIn(0f, (sh - 1).toFloat())
                val x0 = fx.toInt(); val x1 = if (x0 + 1 < sw) x0 + 1 else x0
                val y0 = fy.toInt(); val y1 = if (y0 + 1 < sh) y0 + 1 else y0
                val ax = fx - x0; val ay = fy - y0
                val c00 = sp[y0 * sw + x0]; val c10 = sp[y0 * sw + x1]
                val c01 = sp[y1 * sw + x0]; val c11 = sp[y1 * sw + x1]
                val rT = ((c00 ushr 16) and 0xFF) + (((c10 ushr 16) and 0xFF) - ((c00 ushr 16) and 0xFF)) * ax
                val gT = ((c00 ushr 8) and 0xFF) + (((c10 ushr 8) and 0xFF) - ((c00 ushr 8) and 0xFF)) * ax
                val bT = (c00 and 0xFF) + ((c10 and 0xFF) - (c00 and 0xFF)) * ax
                val rB = ((c01 ushr 16) and 0xFF) + (((c11 ushr 16) and 0xFF) - ((c01 ushr 16) and 0xFF)) * ax
                val gB = ((c01 ushr 8) and 0xFF) + (((c11 ushr 8) and 0xFF) - ((c01 ushr 8) and 0xFF)) * ax
                val bB = (c01 and 0xFF) + ((c11 and 0xFF) - (c01 and 0xFF)) * ax
                val r = (rT + (rB - rT) * ay + 0.5f).toInt()
                val g = (gT + (gB - gT) * ay + 0.5f).toInt()
                val b = (bT + (bB - bT) * ay + 0.5f).toInt()
                bgSensor[i] = (r shl 16) or (g shl 8) or b
                i++
            }
        }
        bgSrcRef = src; bgSenW = w; bgSenH = h; bgSenRot = rot
        return bgSensor
    }

    /** (F.5) blurAll with NO mask snapshot: the whole frame is background —
     *  substitute the image, else blur, and dim on top. MIRROR iOS
     *  fullBackgroundFallback. */
    private fun fullBackground(rgb: IntArray, w: Int, h: Int, img: IntArray?, amt: Float, dm: Float) {
        val n = w * h
        if (img != null) {
            if (dm > 0f) {
                var i = 0
                while (i < n) { rgb[i] = dimBg(img[i], dm); i++ }
            } else {
                System.arraycopy(img, 0, rgb, 0, n)
            }
            return
        }
        val scale = 4
        val radii = if (amt > 0f) boxRadii(amt, scale) else null
        if (radii != null) {
            val dw = (w + scale - 1) / scale
            val dh = (h + scale - 1) / scale
            ensure(dw, dh)
            ensureUpscale(w, dw, scale)
            fillAndBlurSmall(rgb, w, h, dw, dh, scale, radii, null, 0, 0, 0)
            val small = this.small
            var i = 0
            for (y in 0 until h) {
                val fy = ((y + 0.5f) / scale - 0.5f).coerceIn(0f, (dh - 1).toFloat())
                val by0 = fy.toInt()
                val row0 = by0 * dw
                val row1 = (if (by0 + 1 < dh) by0 + 1 else by0) * dw
                val ay = fy - by0
                for (x in 0 until w) {
                    val b = bilerp(small, row0, row1, upX0[x], upX1[x], upAx[x], ay)
                    rgb[i] = if (dm > 0f) dimBg(b, dm) else b
                    i++
                }
            }
        } else if (dm > 0f) {
            var i = 0
            while (i < n) { rgb[i] = dimBg(rgb[i], dm); i++ }
        }
    }

    /** (§62) Bilinear sample of the small (blurred) image at precomputed x taps /
     *  row offsets, rounded per channel (§63 — truncation would bias dark). */
    private fun bilerp(sm: IntArray, row0: Int, row1: Int, x0: Int, x1: Int, ax: Float, ay: Float): Int {
        val c00 = sm[row0 + x0]; val c10 = sm[row0 + x1]
        val c01 = sm[row1 + x0]; val c11 = sm[row1 + x1]
        val rT = ((c00 ushr 16) and 0xFF) + (((c10 ushr 16) and 0xFF) - ((c00 ushr 16) and 0xFF)) * ax
        val gT = ((c00 ushr 8) and 0xFF) + (((c10 ushr 8) and 0xFF) - ((c00 ushr 8) and 0xFF)) * ax
        val bT = (c00 and 0xFF) + ((c10 and 0xFF) - (c00 and 0xFF)) * ax
        val rB = ((c01 ushr 16) and 0xFF) + (((c11 ushr 16) and 0xFF) - ((c01 ushr 16) and 0xFF)) * ax
        val gB = ((c01 ushr 8) and 0xFF) + (((c11 ushr 8) and 0xFF) - ((c01 ushr 8) and 0xFF)) * ax
        val bB = (c01 and 0xFF) + ((c11 and 0xFF) - (c01 and 0xFF)) * ax
        val r = (rT + (rB - rT) * ay + 0.5f).toInt()
        val g = (gT + (gB - gT) * ay + 0.5f).toInt()
        val b = (bT + (bB - bT) * ay + 0.5f).toInt()
        return (r shl 16) or (g shl 8) or b
    }

    private fun ensure(dw: Int, dh: Int) {
        if (sw == dw && sh == dh) return
        small = IntArray(dw * dh)
        tmp = IntArray(dw * dh)
        sw = dw; sh = dh
    }

    /** (§62) Precompute the bilinear-upscale x taps once per (w, dw) change: frame
     *  pixel centers land at ((x+0.5)/scale − 0.5) in small-space, edge-clamped. */
    private fun ensureUpscale(w: Int, dw: Int, scale: Int) {
        if (upW == w && upDw == dw) return
        upX0 = IntArray(w); upX1 = IntArray(w); upAx = FloatArray(w)
        for (x in 0 until w) {
            val fx = ((x + 0.5f) / scale - 0.5f).coerceIn(0f, (dw - 1).toFloat())
            val x0 = fx.toInt()
            upX0[x] = x0
            upX1[x] = if (x0 + 1 < dw) x0 + 1 else x0
            upAx[x] = fx - x0
        }
        upW = w; upDw = dw
    }

    /** Separable box blur (horizontal then vertical) over packed 0xRRGGBB.
     *  (§63) Divisions round (+div/2): the four consecutive floor divisions across
     *  the two passes biased the blurred background ~2 LSB darker than the sharp
     *  person, tinting the feathered boundary. */
    private fun boxBlur(buf: IntArray, scratch: IntArray, w: Int, h: Int, r: Int) {
        val div = 2 * r + 1
        val half = div shr 1
        // Horizontal
        for (y in 0 until h) {
            val row = y * w
            var sr = 0; var sg = 0; var sb = 0
            for (k in -r..r) {
                val c = buf[row + k.coerceIn(0, w - 1)]
                sr += (c ushr 16) and 0xFF; sg += (c ushr 8) and 0xFF; sb += c and 0xFF
            }
            for (x in 0 until w) {
                scratch[row + x] = (((sr + half) / div) shl 16) or (((sg + half) / div) shl 8) or ((sb + half) / div)
                val outX = (x - r).coerceIn(0, w - 1)
                val inX = (x + r + 1).coerceIn(0, w - 1)
                val cOut = buf[row + outX]; val cIn = buf[row + inX]
                sr += ((cIn ushr 16) and 0xFF) - ((cOut ushr 16) and 0xFF)
                sg += ((cIn ushr 8) and 0xFF) - ((cOut ushr 8) and 0xFF)
                sb += (cIn and 0xFF) - (cOut and 0xFF)
            }
        }
        // Vertical
        for (x in 0 until w) {
            var sr = 0; var sg = 0; var sb = 0
            for (k in -r..r) {
                val c = scratch[k.coerceIn(0, h - 1) * w + x]
                sr += (c ushr 16) and 0xFF; sg += (c ushr 8) and 0xFF; sb += c and 0xFF
            }
            for (y in 0 until h) {
                buf[y * w + x] = (((sr + half) / div) shl 16) or (((sg + half) / div) shl 8) or ((sb + half) / div)
                val outY = (y - r).coerceIn(0, h - 1)
                val inY = (y + r + 1).coerceIn(0, h - 1)
                val cOut = scratch[outY * w + x]; val cIn = scratch[inY * w + x]
                sr += ((cIn ushr 16) and 0xFF) - ((cOut ushr 16) and 0xFF)
                sg += ((cIn ushr 8) and 0xFF) - ((cOut ushr 8) and 0xFF)
                sb += (cIn and 0xFF) - (cOut and 0xFF)
            }
        }
    }

    companion object {
        // (F.2) Joint-bilateral mask upsample: each of the 4 existing bilinear taps
        // gets ×exp(-|Δluma|·K) on 0..1 Rec.601 luma against the FRAME luma, so the
        // mask edge snaps to the real image edge. MIRROR iOS
        // LutVideoProcessor.jointUpsampleLumaK.
        const val JOINT_UPSAMPLE_LUMA_K = 6f

        // (F.3) Normalized-blur divide guard: below this the blurred (1 − mask) is
        // ~all-person and the quotient is meaningless → plain blurred sample.
        // MIRROR iOS LutVideoProcessor.normBlurInvMin.
        const val NORM_BLUR_INV_MIN = 1f / 255f

        // (F.4) Mask feather radius (px at MASK resolution), scaling with blur:
        // featherPx = clamp(BASE + SPAN·amount, BASE, MAX). MIRROR iOS
        // LutVideoProcessor.featherBasePx/featherSpanPx/featherMaxPx.
        const val FEATHER_BASE_PX = 1.5f
        const val FEATHER_SPAN_PX = 2.5f
        const val FEATHER_MAX_PX = 4f
        // Android-only realization knob: the separable tent widens 3 → 5 taps here
        // (iOS runs a true Gaussian at featherPx instead).
        const val FEATHER_TAP5_PX = 2.75f

        // (F.6) Background dim: desaturate toward luma by DIM_DESAT·amount, then
        // darken by (1 − DIM_DARKEN·amount). MIRROR iOS bgDim kernel arguments
        // (LutVideoProcessor.bgDimDesat/bgDimDarken).
        const val DIM_DESAT = 0.5f
        const val DIM_DARKEN = 0.6f

        // (F.2) exp LUT per |Δluma| byte: exp(-(d/255)·K) — kills the per-tap exp.
        private val JOINT_W = FloatArray(256) { d -> exp(-(d / 255f) * JOINT_UPSAMPLE_LUMA_K) }

        private val EMPTY_BYTES = ByteArray(0)
    }
}
