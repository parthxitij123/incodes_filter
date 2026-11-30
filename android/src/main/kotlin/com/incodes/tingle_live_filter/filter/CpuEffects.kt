package com.incodes.tingle_live_filter.filter

import android.graphics.Bitmap
import org.webrtc.JavaI420Buffer
import org.webrtc.VideoFrame

/**
 * Pure-CPU implementation of the color effect chain — no OpenGL / EGL.
 *
 * Runs entirely over I420 pixels on the CPU. Every WebRTC frame yields an I420
 * buffer via `toI420()` (texture OR software capture), so this works on every device
 * and is immune to the EGL-context / OES fragility of a texture-only GL  path.
 *
 * This is the REFERENCE implementation of the grade: [GlGrade] mirrors it in GLSL and
 * the iOS `LutVideoProcessor` mirrors it in Core Image kernels. The three are pinned
 * to each other by `test/parity/native_constants_parity_test.dart`; change a constant
 * here and that test names the other two.
 *
 * The pipeline is exposed as discrete stages so [EffectsVideoProcessor] can splice
 * the landmark/segmentation post-pass (background blur + face overlays) in between
 * the color grade and the I420 re-encode, reusing the decoded RGB:
 *
 *   decodeToRgb → [gradeRgb] → (background blur) → (face overlays) → encodeI420
 *
 * Scratch buffers are reused across frames (capture thread only — frames are
 * serialized; the landmark/mask snapshots the post-pass reads are published
 * cross-thread by their providers). LUT PNGs are decoded once into 64³ cubes.
 */
class CpuEffects {

    @Volatile var smoothing = 0f
    @Volatile var whitening = 0f
    @Volatile var skinAmount = 0f
    // 3.3 skin-tone shift, signed -1..1: warm(+)/cool(-) the skin via a hue rotation gated
    // by the YCbCr skin weight (luminance-preserving). 0 = off.
    @Volatile var skinToneShift = 0f
    // 3.2 multiclass face-skin region gate (default off): when on, the skin gate is restricted
    // to the real face-skin class OUTSIDE the face box (box floors the interior). Set per frame.
    @Volatile var segSkinEnabled = false
    private var segMask: ByteArray? = null
    private var segMaskW = 0
    private var segMaskH = 0
    private var segMaskRot = 0 // (WS3.1) rotation the seg detection ran with (90/270 or 0)
    private var frameW = 0
    private var frameH = 0

    // Adaptive skin-mask center in YCbCr chroma space. Sampled per frame from
    // reliable mid-face landmarks ([updateSkinChroma]) so the skin gate tracks the
    // ACTUAL skin tone instead of a fixed warm window that under-masked darker /
    // cooler skin. Touched only on the capture thread (sampling runs before the
    // grade), so no synchronization needed. [skinAdaptive] false → legacy window.
    private var skinCb = 0.425f
    private var skinCr = 0.415f
    private var skinAdaptive = false
    // Per-face luma band (3.1): 20th/80th-percentile luminance of the sampled skin
    // landmarks, EMA-smoothed. Adds a luma-gated FLOOR to [skinWeight] so dark skin in
    // low light (where the tight chroma gate under-covers) is still masked as skin.
    // skinYHi<=skinYLo or non-adaptive → the floor is inert (chroma gate unchanged).
    private var skinYLo = 0f
    private var skinYHi = 0f

    // Detected face width in pixels (set per frame before the grade) — scales the
    // edge-preserving low-pass radius so skin smoothing covers the same facial
    // scale regardless of distance/resolution (fixed px radii under-smooth close-ups
    // and over-smooth far faces). Capture thread only; 0 → legacy fixed radii.
    var faceWidthPx = 0f

    // Face bounding box in pixels (set per frame before the grade). The bilateral
    // low-pass (1d) is cropped to this box (+[FACE_CROP_MARGIN]) instead of running
    // over the whole frame and discarding non-skin -- 3-10x less work, byte-identical
    // FACE-skin output (only skin OUTSIDE the box, e.g. neck/hands, stops smoothing).
    // Capture thread only; [faceBoxHalfW] == 0 -> whole-frame fallback. Clarity reads
    // the low-pass globally, so it forces a whole-frame pass regardless.
    private var faceBoxCx = 0f
    private var faceBoxCy = 0f
    private var faceBoxHalfW = 0f
    private var faceBoxHalfH = 0f

    // (G.b) Quarter-res facial-feature exclusion mask (255 = exclude): lips + brows
    // rasterized from the makeup mesh by EffectsVideoProcessor per frame while smoothing
    // is active. The chroma+luma skin gates alone don't protect lip edges / brow hairs at
    // high smoothing, so [gradeRgb]'s smoothing weight is multiplied by (1 − excl/255)
    // sampled at (px/4, py/4) — unconditional when data is available (product on or off,
    // smoothing must not eat facial structure). null → today's behavior. MIRROR iOS
    // exclusionBlend. Set on the capture thread before [gradeRgb].
    @Volatile var smoothExclMask: ByteArray? = null
    @Volatile var smoothExclW = 0
    @Volatile var smoothExclH = 0

    // LUT blend strength (1 = full grade). Honored in [gradeRgb].
    @Volatile var filterIntensity = 1f

    // Frequency-separation skin smoothing: how much pore texture to re-add
    // (0 = plastic, 1 = full texture); and signed local-contrast clarity
    // (-1 soft/dreamy .. +1 punchy). Honored in [gradeRgb].
    @Volatile var textureDetail = 0.5f
    @Volatile var clarity = 0f

    // Color-post tail (the "TikTok look"), applied in [post] after the grade +
    // face overlays: soft glow/bloom, animated film grain, vignette.
    @Volatile var glow = 0f
    @Volatile var grain = 0f
    @Volatile var vignette = 0f

    // Adaptive-degradation gates (3.1), set per frame by EffectsVideoProcessor before
    // the grade/post. Capture thread only. Defaults = full quality (no regression).
    @Volatile var suppressBloomGrain = false  // L2: skip bloom + grain (vignette kept)
    @Volatile var smoothingRingCap = 3        // L2: clamp bilateral rings (3.4); 1..3
    private var frameCounter = 0

    // 64×64×64 RGB cubes (each entry 0xRRGGBB), built from the square-LUT PNGs.
    @Volatile private var lut: IntArray? = null
    @Volatile private var skinLut: IntArray? = null
    @Volatile private var bgLut: IntArray? = null

    // Reused scratch (capture thread only).
    private var rgb = IntArray(0)     // YUV → RGB
    private var pre = IntArray(0)     // after smoothing
    private var outRgb = IntArray(0)  // after color effects
    private var bufW = 0
    private var bufH = 0

    // Downsampled scratch for the glow/bloom pass (highlight-biased + blurred).
    private var bloomDown = FloatArray(0)
    private var bloomTmp = FloatArray(0)
    private var bloomDw = 0
    private var bloomDh = 0

    // sRGB <-> linear-light tables for the bloom pass (2.4): bloom is an additive
    // light op, so its blur + screen-blend must run in LINEAR, not gamma sRGB
    // (sRGB bloom over-saturates / clips highlights and darkens blur halos). Built
    // once; the round trip is byte-exact so flat regions don't tint when glow=0
    // (also gated by an all-zero-bloom skip below). The rest of the grade stays sRGB.
    private val srgbToLinear = FloatArray(256) { i ->
        val c = i / 255f
        if (c <= 0.04045f) c / 12.92f
        else Math.pow(((c + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()
    }
    // linear [0,1] quantized to 4096 buckets -> sRGB byte. 4097 entries so a rounded
    // index (lin*4096+0.5).toInt() can legally reach 4096 at lin=1.
    private val linearToSrgb = IntArray(4097) { i ->
        val lin = i / 4096f
        val s = if (lin <= 0.0031308f) lin * 12.92f
        else 1.055f * Math.pow(lin.toDouble(), 1.0 / 2.4).toFloat() - 0.055f
        (s * 255f + 0.5f).toInt().coerceIn(0, 255)
    }

    // Per-frame scaled bilateral sample offsets (24 taps = 3 rings × 8 dirs),
    // recomputed from [faceWidthPx] each [lowpass] call.
    private val offX = IntArray(24)
    private val offY = IntArray(24)

    private val expW = FloatArray(256) { Math.exp(-it / 255.0 * 8.0).toFloat() }

    fun setLutBitmap(bmp: Bitmap?) {
        lut = bmp?.let { buildCube(it) }
        bmp?.recycle()
    }

    fun setSkinBitmaps(skin: Bitmap?, bg: Bitmap?) {
        skinLut = skin?.let { buildCube(it) }
        bgLut = bg?.let { buildCube(it) }
        skin?.recycle(); bg?.recycle()
    }

    fun dispose() {
        lut = null; skinLut = null; bgLut = null
        synchronized(i420Pool) { i420Pool.clear(); i420PoolW = 0; i420PoolH = 0 }
        // (Review fix) One last onFrame can still be in flight when dispose lands
        // (removeProcessor's monitor is released before sink.onFrame runs — see
        // the EffectsVideoProcessor dispose #1 comment). The flag stops
        // bandExecutor from RECREATING the executor after this shutdown, and the
        // banded call sites fall back inline on RejectedExecutionException.
        disposed = true
        bandThread?.shutdown(); bandThread = null
    }

    // ---- Row-banded hot loops (5.2 sub-win; byte-identical) --------------------
    // gradeRgb's pixel loop and the bilateral lowpass are per-pixel/per-row
    // independent over read-only per-frame state, so splitting the rows between
    // the capture thread and ONE worker halves the dominant pass on the >=4-core
    // big.LITTLE mid devices the ladder currently punishes — with byte-identical
    // output (no operator change, no A/B gate needed; the full NEON/libyuv
    // question stays behind the §9 go/no-go). ROW_BAND (debug key `rowBand`)
    // reverts to single-thread live.
    private var bandThread: java.util.concurrent.ExecutorService? = null

    @Volatile private var disposed = false

    private fun bandExecutor(): java.util.concurrent.ExecutorService? {
        if (disposed || !ROW_BAND || Runtime.getRuntime().availableProcessors() < 4) return null
        var e = bandThread
        if (e == null || e.isShutdown) {
            e = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
                Thread(r, "utd-fx-band").apply { isDaemon = true }
            }
            bandThread = e
        }
        return e
    }

    /** Whether any pure-color effect (smoothing/skin/LUT/whitening/clarity) is active. */
    fun hasColorEffect(): Boolean {
        val doSkin = skinLut != null && bgLut != null && skinAmount > 0f
        return lut != null || doSkin || smoothing > 0f || whitening > 0f || clarity != 0f ||
            skinToneShift != 0f
    }

    /** Whether any color-post effect (glow/grain/vignette) is active. Applied in
     *  [post] over the fully-composed frame (after the grade + face overlays). */
    fun hasPostEffect(): Boolean = glow > 0f || grain > 0f || vignette > 0f

    /** Decodes [src] (I420) into the reused RGB buffer; returns it, or null if the
     *  frame dimensions are invalid. */
    /**
     * The same `rgb` buffer [decodeToRgb] fills, sized and returned without
     * decoding anything — for the hybrid path, where the GPU writes the graded
     * pixels into it directly and the CPU tail then works on them as usual.
     */
    fun rgbBuffer(w: Int, h: Int): IntArray {
        ensure(w, h)
        return rgb
    }

    fun decodeToRgb(src: VideoFrame.I420Buffer): IntArray? {
        val w = src.width
        val h = src.height
        if (w <= 0 || h <= 0) return null
        ensure(w, h)
        // Read the planes as heap arrays, not as direct ByteBuffers. At 1280x720 this
        // loop makes 2.7 million component reads; as native `.get(i)` calls that
        // measured 136.4 ms of a 251.6 ms frame on an HONOR BRP-NX1 — the single
        // largest cost on the CPU path, and it is format conversion, not an effect.
        // (The same frame spent 0.6 ms on the face sculpting it was there to do.)
        // [cacheI420Planes] is already called once per frame by the processor; this
        // is defensive in case a caller reaches decodeToRgb another way.
        if (planeStrideY != src.strideY || planeY.isEmpty()) cacheI420Planes(src)
        val py = planeY; val pu = planeU; val pv = planeV
        val sy = planeStrideY; val su = planeStrideU; val sv = planeStrideV
        val rgb = this.rgb
        var i = 0
        for (y in 0 until h) {
            val yr = y * sy
            val chromaRow = y shr 1
            val ur = chromaRow * su
            val vr = chromaRow * sv
            for (x in 0 until w) {
                val yy = py[yr + x].toInt() and 0xFF
                val cx = x shr 1
                val uu = pu[ur + cx].toInt() and 0xFF
                val vv = pv[vr + cx].toInt() and 0xFF
                rgb[i++] = yuvToRgb(yy, uu, vv)
            }
        }
        return rgb
    }

    /** Applies smoothing → skin-tone → LUT → whitening over the decoded RGB and
     *  returns the buffer holding the graded result. Call only when
     *  [hasColorEffect] is true. */
    fun gradeRgb(w: Int, h: Int): IntArray {
        val lutC = lut
        val skinC = skinLut
        val bgC = bgLut
        val doSkin = skinC != null && bgC != null && skinAmount > 0f
        val sm = smoothing.coerceIn(0f, 1f)
        val doSmooth = sm > 0f // degrade never deletes smoothing — L3+ coarsens via smoothingRingCap
        val cl = clarity.coerceIn(-1f, 1f)
        val doClarity = cl != 0f
        val needLowpass = doSmooth || doClarity
        // Detail surrenders as the slider rises — see [DETAIL_CRUSH]. At smoothing 0
        // this is exactly the user's setting, so nothing changes for anyone who is
        // not asking for smoothing.
        val td = textureDetail.coerceIn(0f, 1f) * (1f - sm)
        // (#67) Clamp like the neighboring params — iOS clamps (k = min(max(wh,0),1)*0.6),
        // and an out-of-range initial state (applied verbatim at attach) must not
        // over-whiten on Android only.
        val wh = whitening.coerceIn(0f, 1f)
        val fi = filterIntensity.coerceIn(0f, 1f)
        val hsh = skinToneShift.coerceIn(-1f, 1f) // 3.3 skin-tone (hue) shift

        // Edge-preserving low-pass (only when smoothing or clarity need it). Crop the
        // bilateral to the face box (+margin) when ONLY skin-gated smoothing consumes
        // it (1d): face-skin output is byte-identical, but we skip bilateral-ing the
        // whole frame. Clarity reads the low-pass globally, so it forces a full pass.
        val lp = if (needLowpass) {
            var rx0 = 0; var ry0 = 0; var rx1 = w; var ry1 = h
            if (doSmooth && !doClarity && faceBoxHalfW > 0f) {
                val mx = faceBoxHalfW * FACE_CROP_MARGIN; val my = faceBoxHalfH * FACE_CROP_MARGIN
                val cx0 = (faceBoxCx - mx).toInt().coerceIn(0, w)
                val cx1 = (faceBoxCx + mx).toInt().coerceIn(0, w)
                val cy0 = (faceBoxCy - my).toInt().coerceIn(0, h)
                val cy1 = (faceBoxCy + my).toInt().coerceIn(0, h)
                if (cx1 > cx0 && cy1 > cy0) { rx0 = cx0; rx1 = cx1; ry0 = cy0; ry1 = cy1 }
            }
            // (#12) fullRings when clarity consumes the low-pass: clarity's local-contrast
            // band must not collapse to 1 ring just because the smoothing slider is low/zero.
            lowpass(rgb, this.pre, w, h, rx0, ry0, rx1, ry1, fullRings = doClarity); this.pre
        } else rgb
        val outRgb = this.outRgb
        val sa = skinAmount
        frameW = w; frameH = h // 3.2: map pixel→seg-mask coords in skinWeight
        // (G.b) facial-feature exclusion snapshot (immutable locals for the banded loop).
        val excl: ByteArray? = if (doSmooth) smoothExclMask else null
        val exW = smoothExclW
        val exH = smoothExclH
        val doExcl = excl != null && exW > 0 && exH > 0
        val n = w * h
        // Row-banded split (byte-identical): every read below is per-frame
        // read-only and every write hits outRgb[i] only, so the capture thread
        // and the band worker each own a disjoint row range.
        fun gradeBand(iStart: Int, iEnd: Int) {
        val needPx = segSkinEnabled || doExcl // 3.2 region gate / (G.b) exclusion both need pixel coords
        var i = iStart
        while (i < iEnd) {
            val py0 = if (needPx) i / w else 0 // pixel coords (cheap; only when consumed)
            val px0 = if (needPx) i - py0 * w else 0
            val oc = rgb[i]
            val orr = (oc ushr 16) and 0xFF
            val ogg = (oc ushr 8) and 0xFF
            val obb = oc and 0xFF
            var r: Int
            var g: Int
            var b: Int
            if (needLowpass) {
                val lc = lp[i]
                val lr = ((lc ushr 16) and 0xFF).toFloat()
                val lg = ((lc ushr 8) and 0xFF).toFloat()
                val lb = (lc and 0xFF).toFloat()
                var rf = orr.toFloat(); var gf = ogg.toFloat(); var bf = obb.toFloat()
                // Frequency separation, skin-gated: smoothed = lowpass + (orig-lowpass)*td,
                // blended toward the original by the smoothing amount × soft skin weight
                // (feathers the mask edge so smoothing fades out, no hard boundary).
                if (doSmooth) {
                    var s = sm * skinWeight(px0, py0, orr, ogg, obb)
                    // (G.b) facial-feature exclusion: zero smoothing on lips/brows (mesh-
                    // rasterized quarter-res mask) so their structure survives high smoothing.
                    if (doExcl && excl != null) {
                        val qx = (px0 shr 2).coerceAtMost(exW - 1)
                        val qy = (py0 shr 2).coerceAtMost(exH - 1)
                        s *= 1f - ((excl[qy * exW + qx].toInt() and 0xFF) / 255f)
                    }
                    // Blemish-strength mask (3.5): bias smoothing toward blotchy areas (high local
                    // high-freq vs the edge-preserving low-pass) and SPARE flat/clear skin + fine
                    // pores (floor) so the result reads as retouched, not plastic. BLEMISH_FLOOR=1
                    // disables. MIRROR of the iOS skinSmoothBlend kernel.
                    if (s > 0f && BLEMISH_FLOOR < 1f) {
                        val hf = (Math.abs(orr - lr) + Math.abs(ogg - lg) + Math.abs(obb - lb)) / (3f * 255f)
                        s *= BLEMISH_FLOOR + (1f - BLEMISH_FLOOR) * smoothstep(BLEMISH_LO, BLEMISH_HI, hf)
                    }
                    if (s > 0f) {
                        rf += (lr + (orr - lr) * td - rf) * s
                        gf += (lg + (ogg - lg) * td - gf) * s
                        bf += (lb + (obb - lb) * td - bf) * s
                    }
                }
                // Clarity = signed local contrast (unsharp on the original high-freq).
                if (doClarity) {
                    rf += (orr - lr) * cl
                    gf += (ogg - lg) * cl
                    bf += (obb - lb) * cl
                }
                r = clamp(Math.round(rf)); g = clamp(Math.round(gf)); b = clamp(Math.round(bf))
            } else {
                r = orr; g = ogg; b = obb
            }

            if (doSkin) {
                val sc = sampleCube(skinC!!, r, g, b); val bc = sampleCube(bgC!!, r, g, b)
                // Feathered blend between the background-tone and skin-tone LUTs by
                // the soft skin weight (was a hard skinMask branch).
                val sw = skinWeight(px0, py0, r, g, b)
                val gr = ((bc ushr 16) and 0xFF) + ((((sc ushr 16) and 0xFF) - ((bc ushr 16) and 0xFF)) * sw)
                val gg = ((bc ushr 8) and 0xFF) + ((((sc ushr 8) and 0xFF) - ((bc ushr 8) and 0xFF)) * sw)
                val gb = (bc and 0xFF) + (((sc and 0xFF) - (bc and 0xFF)) * sw)
                // (#11) Math.round, not .toInt() truncation, at EVERY blend stage below —
                // matches the smoothing stage above and the iOS float kernels (rounded once
                // at byte output); truncation stacked up to ~4 LSB of systematic darkening.
                r = Math.round(r + (gr - r) * sa)
                g = Math.round(g + (gg - g) * sa)
                b = Math.round(b + (gb - b) * sa)
            }

            // 3.3 skin-tone shift: warm/cool the skin via a small hue rotation, gated by the
            // skin weight (computed on this pre-LUT, skin-chroma color). Luminance-preserving
            // (HSV value unchanged). hsh=0 → no-op. MIRROR of the iOS skinShiftBlend kernel.
            if (hsh != 0f) {
                val sw = skinWeight(px0, py0, r, g, b)
                if (sw > 0f) {
                    val shifted = hueShift(r, g, b, SKIN_SHIFT_DEG * hsh / 360f)
                    val srr = (shifted ushr 16) and 0xFF
                    val sgg = (shifted ushr 8) and 0xFF
                    val sbb = shifted and 0xFF
                    r = Math.round(r + (srr - r) * sw) // (#11) round, not truncate
                    g = Math.round(g + (sgg - g) * sw)
                    b = Math.round(b + (sbb - b) * sw)
                }
            }

            if (lutC != null) {
                val p = sampleCube(lutC, r, g, b)
                val pr = (p ushr 16) and 0xFF
                val pg = (p ushr 8) and 0xFF
                val pb = p and 0xFF
                if (fi >= 0.999f) {
                    r = pr; g = pg; b = pb
                } else {
                    // Blend the graded color over the original by filterIntensity.
                    r = Math.round(r + (pr - r) * fi) // (#11) round, not truncate
                    g = Math.round(g + (pg - g) * fi)
                    b = Math.round(b + (pb - b) * fi)
                }
            }

            if (wh > 0f) {
                // Luminance lift, not a per-channel push toward white. The SAME value on
                // all three channels leaves every channel difference intact — and those
                // differences ARE the skin's colour. The old per-channel form shrank them:
                // a lit skin tone (200,150,140) came out (233,213,209) at full strength,
                // its red-green distance cut from 50 to 20. That 60% chroma loss is what
                // "washes the whole image out" and reads as a dated filter (reported
                // 2026-09-06). Headroom falls off QUADRATICALLY, so a lit forehead barely
                // moves while shadows and midtones lift hard — brightening the face
                // instead of blowing out the highlights on it. MIRROR iOS `whiten`.
                val lum = (r * 77 + g * 150 + b * 29) shr 8
                val head = (255 - lum) / 255f
                val add = Math.round(255f * WHITEN_COEFF * wh * head * head)
                r += add
                g += add
                b += add
            }

            outRgb[i] = (clamp(r) shl 16) or (clamp(g) shl 8) or clamp(b)
            i++
        }
        }
        val exec = bandExecutor()
        if (exec != null && h >= 128) {
            val mid = (h / 2) * w
            try {
                val fut = exec.submit { gradeBand(0, mid) }
                gradeBand(mid, n)
                fut.get()
            } catch (_: java.util.concurrent.RejectedExecutionException) {
                // dispose() shut the executor between bandExecutor() and submit
                // (late in-flight frame) — run the band inline instead.
                gradeBand(0, mid)
                gradeBand(mid, n)
            }
        } else {
            gradeBand(0, n)
        }
        return outRgb
    }

    /** Color-post tail applied over the fully-composed frame (after grade + face
     *  overlays): soft glow/bloom → animated film grain → vignette. Mutates [buf]
     *  in place. Call only when [hasPostEffect] is true. */
    fun post(buf: IntArray, w: Int, h: Int) {
        frameCounter++
        val gl = if (suppressBloomGrain) 0f else glow.coerceIn(0f, 1f)
        val gr = if (suppressBloomGrain) 0f else grain.coerceIn(0f, 1f)
        val vg = vignette.coerceIn(0f, 1f)
        // Split the tail: `post` measured 39.1 ms with a preset applied and it is two
        // unrelated things — a downsampled bloom and a full-res grain/vignette pass.
        // Which one to attack is not guessable from the total.
        val tBloom = System.nanoTime()
        if (gl > 0f) bloom(buf, w, h, gl)
        postBloomMs = (System.nanoTime() - tBloom) / 1e6
        val tGv = System.nanoTime()
        // (#66) Grain + vignette fused into ONE read-modify-write pass (halves the
        // tail's memory traffic when both are on); the vignette's static radial falloff
        // comes from a cached per-resolution field instead of per-pixel sqrt+smoothstep.
        if (gr > 0f || vg > 0f) applyGrainVignette(buf, w, h, gr, vg, frameCounter)
        postGrainVigMs = (System.nanoTime() - tGv) / 1e6
    }

    /** Last frame's split of [post], milliseconds. Bring-up instrumentation. */
    @Volatile var postBloomMs = 0.0
        private set
    @Volatile var postGrainVigMs = 0.0
        private set

    /** 4.2 — render a single packed-0xRRGGBB test frame through the SAME color grade + post
     *  the live pipeline runs ([gradeRgb] → bloom → vignette), with NO face data (skin uses the
     *  fixed YCbCr fallback window) and NO grain (RNG, non-deterministic). For OFFLINE
     *  CPU-vs-GPU pixel-parity measurement only (4.2) — never on the hot path. Mirrors the iOS
     *  `renderTestFrame` operator set (smoothing → skin-tone → skin-shift → LUT×fi → whitening
     *  → bloom → vignette). Input alpha is ignored; output is opaque 0xRRGGBB in a FRESH array.
     *
     *  THREADING: reuses the capture-thread grade scratch ([rgb]/[pre]/[outRgb]), so it must NOT
     *  run concurrently with live grading. The harness contract is to call it with the effect
     *  DISABLED (EffectsVideoProcessor.enabled=false → onFrame is a passthrough that never touches
     *  this scratch) — effect *state* (smoothing/LUT/…) is still applied here regardless of enabled. */
    fun renderTestFrame(
        argb: IntArray,
        w: Int,
        h: Int,
        overlay: ((IntArray, Int, Int) -> Unit)? = null,
    ): IntArray {
        if (w <= 0 || h <= 0 || argb.size < w * h) return IntArray(0)
        ensure(w, h)
        val n = w * h
        System.arraycopy(argb, 0, rgb, 0, n)
        // Deterministic + full quality: no landmarks / seg / face-box crop, no degrade shedding.
        clearSkinChroma(); faceWidthPx = 0f; clearFaceBox(); setSegSkinMask(null, 0, 0)
        suppressBloomGrain = false; smoothingRingCap = 3; smoothExclMask = null
        val graded = if (hasColorEffect()) gradeRgb(w, h) else rgb
        val out = graded.copyOf(n) // gradeRgb returns reused scratch; copy before bloom mutates it
        // (4.2 face path) optional makeup overlay between grade and post — the live
        // canonical order (grade → makeup → post). null → byte-identical to before.
        overlay?.invoke(out, w, h)
        if (glow > 0f) bloom(out, w, h, glow.coerceIn(0f, 1f))
        // (#66) grainAmt=0 → vignette-only through the fused pass (grain stays excluded
        // here: the harness needs a deterministic frame).
        if (vignette > 0f) applyGrainVignette(out, w, h, 0f, vignette.coerceIn(0f, 1f), 0)
        return out
    }

    /** Orton-style bloom in LINEAR light (2.4): bright-pass + blur at 1/4 res, screen-
     *  blended back. The bright-pass *selection* (which pixels glow) stays on sRGB luma
     *  to preserve the artistic knee; the color that is blurred and screen-added is
     *  LINEAR (correct additive light — no sRGB over-saturation / dark halos), then
     *  converted back to sRGB. The rest of the grade pipeline stays sRGB. */
    private fun bloom(buf: IntArray, w: Int, h: Int, amount: Float) {
        val s = 4
        val dw = (w + s - 1) / s
        val dh = (h + s - 1) / s
        if (bloomDw != dw || bloomDh != dh) {
            bloomDown = FloatArray(dw * dh * 3)
            bloomTmp = FloatArray(dw * dh * 3)
            bloomDw = dw; bloomDh = dh
        }
        val down = bloomDown; val tmp = bloomTmp
        val s2l = srgbToLinear; val l2s = linearToSrgb
        // Highlight-biased downsample. `hw` is a *selection weight* (which pixels glow)
        // computed on sRGB luma — unchanged — but the stored color is LINEAR.
        // (R2) Amount-adaptive bright-pass knee: `thresh = 0.72 - 0.30*amount`. Indoor
        // selfie skin sits at luma 0.5-0.65, so the fixed 0.72 knee made the glow slider
        // a near-no-op on typical faces; glow≈0.3 reproduces the legacy look, glow=1
        // pulls midtones >=0.42 into the diffusion. MIRROR iOS (same formula).
        val thresh = 0.72f - 0.30f * amount
        var di = 0
        for (dy in 0 until dh) {
            // (#65) Average a 2×2 stride-2 subset of each 4×4 block instead of a single
            // point sample, so a 1-3px specular (catchlight, jewelry) contributes
            // fractional, temporally stable energy rather than popping the whole
            // block's glow on/off as it crosses the 4px grid.
            val sy0 = (dy * s).coerceAtMost(h - 1)
            val sy1 = (sy0 + 2).coerceAtMost(h - 1)
            val row0 = sy0 * w
            val row1 = sy1 * w
            for (dx in 0 until dw) {
                val sx0 = (dx * s).coerceAtMost(w - 1)
                val sx1 = (sx0 + 2).coerceAtMost(w - 1)
                val c00 = buf[row0 + sx0]; val c01 = buf[row0 + sx1]
                val c10 = buf[row1 + sx0]; val c11 = buf[row1 + sx1]
                val rb = (((c00 ushr 16) and 0xFF) + ((c01 ushr 16) and 0xFF) +
                    ((c10 ushr 16) and 0xFF) + ((c11 ushr 16) and 0xFF) + 2) shr 2
                val gb = (((c00 ushr 8) and 0xFF) + ((c01 ushr 8) and 0xFF) +
                    ((c10 ushr 8) and 0xFF) + ((c11 ushr 8) and 0xFF) + 2) shr 2
                val bb = ((c00 and 0xFF) + (c01 and 0xFF) +
                    (c10 and 0xFF) + (c11 and 0xFF) + 2) shr 2
                val lum = (0.299f * rb + 0.587f * gb + 0.114f * bb) / 255f
                val hw = if (lum > thresh) (lum - thresh) / (1f - thresh) else 0f
                down[di] = s2l[rb] * hw; down[di + 1] = s2l[gb] * hw; down[di + 2] = s2l[bb] * hw
                di += 3
            }
        }
        // Separable box blur (radius in low-res px ⇒ wide soft glow at full res) —
        // now averaging LINEAR light (also fixes the gamma-blur dark-halo artifact).
        val rad = 3
        boxBlurH(down, tmp, dw, dh, rad)
        boxBlurV(tmp, down, dw, dh, rad)
        // Screen-blend the (nearest-upsampled) blurred highlights back in LINEAR, then
        // convert to an sRGB byte via the LUT (rounded index ⇒ byte-exact round trip).
        for (y in 0 until h) {
            val row = y * w
            val dyb = (y / s) * dw
            for (x in 0 until w) {
                val dIdx = (dyb + x / s) * 3
                val d0 = down[dIdx]; val d1 = down[dIdx + 1]; val d2 = down[dIdx + 2]
                // No glow here ⇒ leave the pixel byte-identical (skip the round trip).
                if (d0 <= 0f && d1 <= 0f && d2 <= 0f) continue
                val brL = d0 * amount; val bgL = d1 * amount; val bbL = d2 * amount
                val c = buf[row + x]
                val baseRL = s2l[(c ushr 16) and 0xFF]
                val baseGL = s2l[(c ushr 8) and 0xFF]
                val baseBL = s2l[c and 0xFF]
                val nr = 1f - (1f - baseRL) * (1f - brL)
                val ng = 1f - (1f - baseGL) * (1f - bgL)
                val nb = 1f - (1f - baseBL) * (1f - bbL)
                val ir = l2s[(nr.coerceIn(0f, 1f) * 4096f + 0.5f).toInt()]
                val ig = l2s[(ng.coerceIn(0f, 1f) * 4096f + 0.5f).toInt()]
                val ib = l2s[(nb.coerceIn(0f, 1f) * 4096f + 0.5f).toInt()]
                buf[row + x] = (ir shl 16) or (ig shl 8) or ib
            }
        }
    }

    private fun boxBlurH(src: FloatArray, dst: FloatArray, w: Int, h: Int, rad: Int) {
        for (y in 0 until h) {
            val row = y * w * 3
            for (x in 0 until w) {
                var sr = 0f; var sg = 0f; var sb = 0f; var cnt = 0
                var k = -rad
                while (k <= rad) {
                    val xx = x + k
                    if (xx in 0 until w) {
                        val i = row + xx * 3; sr += src[i]; sg += src[i + 1]; sb += src[i + 2]; cnt++
                    }
                    k++
                }
                val o = row + x * 3; dst[o] = sr / cnt; dst[o + 1] = sg / cnt; dst[o + 2] = sb / cnt
            }
        }
    }

    private fun boxBlurV(src: FloatArray, dst: FloatArray, w: Int, h: Int, rad: Int) {
        for (x in 0 until w) {
            for (y in 0 until h) {
                var sr = 0f; var sg = 0f; var sb = 0f; var cnt = 0
                var k = -rad
                while (k <= rad) {
                    val yy = y + k
                    if (yy in 0 until h) {
                        val i = (yy * w + x) * 3; sr += src[i]; sg += src[i + 1]; sb += src[i + 2]; cnt++
                    }
                    k++
                }
                val o = (y * w + x) * 3; dst[o] = sr / cnt; dst[o + 1] = sg / cnt; dst[o + 2] = sb / cnt
            }
        }
    }

    // (#66) Cached vignette radial falloff — the amount-INDEPENDENT per-pixel
    // smoothstep01(0.55, 1, dist/halfDiag), rebuilt only when (w,h) changes. The field
    // is static per resolution, so caching it removes the per-pixel sqrt+smoothstep
    // (~27M sqrt/s at 720p30) the capture thread paid every vignette frame. Values are
    // computed with the exact formula the old applyVignette used (byte-identical output).
    private var vigField = FloatArray(0)
    private var vigW = 0
    private var vigH = 0

    private fun ensureVignetteField(w: Int, h: Int): FloatArray {
        if (vigW == w && vigH == h) return vigField
        val f = FloatArray(w * h)
        val cx = w * 0.5f; val cy = h * 0.5f
        val maxD = Math.sqrt((cx * cx + cy * cy).toDouble()).toFloat()
        var i = 0
        for (y in 0 until h) {
            val dy = y - cy
            for (x in 0 until w) {
                val dx = x - cx
                val nd = Math.sqrt((dx * dx + dy * dy).toDouble()).toFloat() / maxD
                f[i++] = smoothstep01(0.55f, 1.0f, nd)
            }
        }
        vigField = f; vigW = w; vigH = h
        return f
    }

    /** (#66) Fused film grain + vignette: one read-modify-write pass over [buf] instead
     *  of two full-frame passes (either amount may be 0 → that term is skipped).
     *  Grain is animated monochrome (same delta per channel ⇒ tonal, not chroma) with:
     *   - (R6) a midtone luma response `resp = 0.25 + 0.75*(1 - |2*y01 - 1|)` — real film
     *     grain peaks in midtones and fades in deep shadows/highlights (flat ±amp reads
     *     as sensor noise), delta = f * (amount*26) * resp;
     *   - (R6) 2px grain cells (hash on (x shr 1, y shr 1)) when min(w,h) >= 540 — grain
     *     has 2-3px structure at 720p+; 1px cells below that so small frames don't chunk.
     *  Vignette is the gentle radial corner darkening (focus the face), falloff from the
     *  cached per-resolution field. MIRROR iOS post tail (same formulas). */
    private fun applyGrainVignette(
        buf: IntArray, w: Int, h: Int, grainAmt: Float, vigAmt: Float, frame: Int,
    ) {
        val doGrain = grainAmt > 0f
        val amp = grainAmt * 26f
        val cellShift = if (minOf(w, h) >= GRAIN_CELL_MIN_DIM) 1 else 0 // (R6) 2px cells at 540p+
        val vf = if (vigAmt > 0f) ensureVignetteField(w, h) else null
        var i = 0
        for (y in 0 until h) {
            val yc = y shr cellShift
            for (x in 0 until w) {
                val c = buf[i]
                var r = (c ushr 16) and 0xFF
                var g = (c ushr 8) and 0xFF
                var b = c and 0xFF
                if (doGrain) {
                    var n = ((x shr cellShift) * 1973 + yc * 9277 + frame * 26699) and 0x7fffffff
                    n = (n xor (n shr 13)) * 1274126177
                    val f = ((n and 0xFFFF) / 32768f) - 1f // [-1, 1)
                    // (R6) Midtone response: peaks at mid gray (×1), floors at ×0.25.
                    val y01 = (0.299f * r + 0.587f * g + 0.114f * b) / 255f
                    val resp = 0.25f + 0.75f * (1f - Math.abs(2f * y01 - 1f))
                    val d = (f * amp * resp).toInt()
                    // Clamp between the stages so the fused pass stays byte-identical
                    // to the old grain-then-vignette two-pass order.
                    r = clamp(r + d); g = clamp(g + d); b = clamp(b + d)
                }
                if (vf != null) {
                    val v = 1f - vigAmt * vf[i]
                    r = (r * v).toInt(); g = (g * v).toInt(); b = (b * v).toInt()
                }
                buf[i] = (clamp(r) shl 16) or (clamp(g) shl 8) or clamp(b)
                i++
            }
        }
    }

    private fun smoothstep01(e0: Float, e1: Float, x: Float): Float {
        val t = ((x - e0) / (e1 - e0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun clampF(v: Float): Int {
        val i = (v * 255f + 0.5f).toInt()
        return if (i < 0) 0 else if (i > 255) 255 else i
    }

    // ---- Pooled I420 output planes (5.2 sub-win; decision-free) ---------------
    // JavaI420Buffer.allocate() carved a fresh ~1.4MB native allocation per frame
    // (30/s at 720p) on exactly the devices the ladder protects. The planes are
    // pooled direct ByteBuffers wrapped per frame; the wrap release callback
    // returns them once WebRTC's refcount hits zero (the encoder/prevOutBuffer
    // release discipline is unchanged — release() semantics match an allocated
    // buffer's). When every pooled set is still in flight we fall back to a
    // fresh set rather than ever blocking the capture thread; sets that outlive
    // a dims change or the cap are simply dropped to GC.
    private class I420Planes(w: Int, h: Int) {
        val strideY = w
        val strideC = (w + 1) / 2
        val y: java.nio.ByteBuffer = java.nio.ByteBuffer.allocateDirect(strideY * h)
        val u: java.nio.ByteBuffer = java.nio.ByteBuffer.allocateDirect(strideC * ((h + 1) / 2))
        val v: java.nio.ByteBuffer = java.nio.ByteBuffer.allocateDirect(strideC * ((h + 1) / 2))
    }

    private val i420Pool = ArrayDeque<I420Planes>()
    private var i420PoolW = 0
    private var i420PoolH = 0

    /** Encodes a packed-0xRRGGBB [src] buffer back into a (pooled) I420 frame. */
    fun encodeI420(src: IntArray, w: Int, h: Int): VideoFrame.Buffer {
        val planes: I420Planes
        synchronized(i420Pool) {
            if (i420PoolW != w || i420PoolH != h) {
                i420Pool.clear(); i420PoolW = w; i420PoolH = h
            }
            planes = i420Pool.removeFirstOrNull() ?: I420Planes(w, h)
        }
        val out = JavaI420Buffer.wrap(
            w, h,
            planes.y, planes.strideY,
            planes.u, planes.strideC,
            planes.v, planes.strideC,
        ) {
            synchronized(i420Pool) {
                if (i420PoolW == w && i420PoolH == h && i420Pool.size < I420_POOL_CAP) {
                    i420Pool.addLast(planes)
                }
            }
        }
        val oy = out.dataY; val ou = out.dataU; val ov = out.dataV
        val osy = out.strideY; val osu = out.strideU; val osv = out.strideV

        // Fill heap arrays and hand each plane over in ONE bulk put — the mirror of
        // [cacheI420Planes] on the way in. Per-element `.put(i, b)` on a direct
        // ByteBuffer measured 87.6 ms of a 251.6 ms frame at 1280x720, for a format
        // conversion that produces no effect at all.
        val ySize = osy * h
        val cwA = (w + 1) / 2
        val chA = (h + 1) / 2
        val uSize = osu * chA
        val vSize = osv * chA
        if (encY.size < ySize) encY = ByteArray(ySize)
        if (encU.size < uSize) encU = ByteArray(uSize)
        if (encV.size < vSize) encV = ByteArray(vSize)

        var i = 0
        for (y in 0 until h) {
            val yr = y * osy
            for (x in 0 until w) {
                val c = src[i++]
                encY[yr + x] = rgb2y((c ushr 16) and 0xFF, (c ushr 8) and 0xFF, c and 0xFF)
            }
        }
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        for (cy in 0 until ch) {
            val y0 = cy * 2
            val ur = cy * osu
            val vr = cy * osv
            for (cx in 0 until cw) {
                val x0 = cx * 2
                var sr = 0; var sg = 0; var sb = 0; var cnt = 0
                var dyy = 0
                while (dyy < 2) {
                    val py = y0 + dyy
                    if (py < h) {
                        var dxx = 0
                        while (dxx < 2) {
                            val pxx = x0 + dxx
                            if (pxx < w) {
                                val c = src[py * w + pxx]
                                sr += (c ushr 16) and 0xFF
                                sg += (c ushr 8) and 0xFF
                                sb += c and 0xFF
                                cnt++
                            }
                            dxx++
                        }
                    }
                    dyy++
                }
                val ar = sr / cnt; val ag = sg / cnt; val ab = sb / cnt
                encU[ur + cx] = rgb2u(ar, ag, ab)
                encV[vr + cx] = rgb2v(ar, ag, ab)
            }
        }
        // duplicate() so the buffers' own positions stay where JavaI420Buffer.wrap
        // expects them — the encoder reads these next.
        oy.duplicate().apply { position(0); put(encY, 0, ySize) }
        ou.duplicate().apply { position(0); put(encU, 0, uSize) }
        ov.duplicate().apply { position(0); put(encV, 0, vSize) }
        return out
    }

    private fun ensure(w: Int, h: Int) {
        if (bufW == w && bufH == h) return
        rgb = IntArray(w * h)
        pre = IntArray(w * h)
        outRgb = IntArray(w * h)
        bufW = w
        bufH = h
    }

    /** Decodes a square LUT PNG (8×8 tiles) into a 64³ cube. Tolerant of non-512 sizes. */
    private fun buildCube(bmp: Bitmap): IntArray {
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        val tileW = w / 8
        val tileH = h / 8
        val cube = IntArray(64 * 64 * 64)
        for (b in 0 until 64) {
            val baseX = (b % 8) * tileW
            val baseY = (b / 8) * tileH
            for (g in 0 until 64) {
                val sy = baseY + g * tileH / 64
                val row = sy * w
                val cb = b * 4096 + g * 64
                for (r in 0 until 64) {
                    val sx = baseX + r * tileW / 64
                    cube[cb + r] = px[row + sx] and 0xFFFFFF
                }
            }
        }
        return cube
    }

    /** Per-channel trilinear blend of the 8 cube corners (2.10). */
    private fun tri(
        v000: Float, v100: Float, v010: Float, v110: Float,
        v001: Float, v101: Float, v011: Float, v111: Float,
        dr: Float, dg: Float, db: Float,
    ): Float {
        val c00 = v000 + (v100 - v000) * dr; val c10 = v010 + (v110 - v010) * dr
        val c01 = v001 + (v101 - v001) * dr; val c11 = v011 + (v111 - v011) * dr
        val c0 = c00 + (c10 - c00) * dg; val c1 = c01 + (c11 - c01) * dg
        return c0 + (c1 - c0) * db
    }

    /** Trilinear 64³-cube sample → packed 0xRRGGBB, replacing the nearest-neighbor
     *  `cube[(b>>2)*4096+(g>>2)*64+(r>>2)]` (2.10): kills banding in smooth gradients
     *  and matches iOS `CIColorCube`. Grid spans input 0..255 at grid·255/63 (the
     *  square-LUT / CIColorCube convention), so this also corrects the old `floor(i/4)`
     *  sampling drift. [r],[g],[b] are 0..255; coerce guarantees indices stay in range. */
    private fun sampleCube(cube: IntArray, r: Int, g: Int, b: Int): Int {
        if (TETRA_LUT) return sampleCubeTetra(cube, r, g, b)
        val fr = (r * (63f / 255f)).coerceIn(0f, 63f)
        val fg = (g * (63f / 255f)).coerceIn(0f, 63f)
        val fb = (b * (63f / 255f)).coerceIn(0f, 63f)
        val r0 = fr.toInt(); val g0 = fg.toInt(); val b0 = fb.toInt()
        val dr = fr - r0; val dg = fg - g0; val db = fb - b0
        val r1 = if (r0 < 63) r0 + 1 else 63
        val g1 = if (g0 < 63) g0 + 1 else 63
        val b1 = if (b0 < 63) b0 + 1 else 63
        val o0 = b0 * 4096; val o1 = b1 * 4096
        val gg0 = g0 * 64; val gg1 = g1 * 64
        val c000 = cube[o0 + gg0 + r0]; val c100 = cube[o0 + gg0 + r1]
        val c010 = cube[o0 + gg1 + r0]; val c110 = cube[o0 + gg1 + r1]
        val c001 = cube[o1 + gg0 + r0]; val c101 = cube[o1 + gg0 + r1]
        val c011 = cube[o1 + gg1 + r0]; val c111 = cube[o1 + gg1 + r1]
        val pr = tri(
            ((c000 ushr 16) and 0xFF).toFloat(), ((c100 ushr 16) and 0xFF).toFloat(),
            ((c010 ushr 16) and 0xFF).toFloat(), ((c110 ushr 16) and 0xFF).toFloat(),
            ((c001 ushr 16) and 0xFF).toFloat(), ((c101 ushr 16) and 0xFF).toFloat(),
            ((c011 ushr 16) and 0xFF).toFloat(), ((c111 ushr 16) and 0xFF).toFloat(),
            dr, dg, db,
        )
        val pg = tri(
            ((c000 ushr 8) and 0xFF).toFloat(), ((c100 ushr 8) and 0xFF).toFloat(),
            ((c010 ushr 8) and 0xFF).toFloat(), ((c110 ushr 8) and 0xFF).toFloat(),
            ((c001 ushr 8) and 0xFF).toFloat(), ((c101 ushr 8) and 0xFF).toFloat(),
            ((c011 ushr 8) and 0xFF).toFloat(), ((c111 ushr 8) and 0xFF).toFloat(),
            dr, dg, db,
        )
        val pb = tri(
            (c000 and 0xFF).toFloat(), (c100 and 0xFF).toFloat(),
            (c010 and 0xFF).toFloat(), (c110 and 0xFF).toFloat(),
            (c001 and 0xFF).toFloat(), (c101 and 0xFF).toFloat(),
            (c011 and 0xFF).toFloat(), (c111 and 0xFF).toFloat(),
            dr, dg, db,
        )
        return (clamp(Math.round(pr)) shl 16) or (clamp(Math.round(pg)) shl 8) or clamp(Math.round(pb))
    }

    /** Batch E: grade ONE product tint through the active LUT (+filterIntensity
     *  lerp). Makeup composites AFTER gradeRgb, so the LUT never touches product
     *  pigment — saturated red lips over a noir/teal-orange grade read pasted-on
     *  instead of part of the look. Grading the tint (not the drawn pixels) costs
     *  a handful of cube samples per frame and keeps the luminance-preserving
     *  transfer math untouched. Whitening/color-post are deliberately left out:
     *  scalar nudges vs the LUT's stylization, and post runs over the composed
     *  frame anyway. Capture-thread only, like every other grade entry point. */
    fun gradeTint(argb: Int): Int {
        val lutC = lut ?: return argb
        val fi = filterIntensity.coerceIn(0f, 1f)
        if (fi <= 0f) return argb
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        val p = sampleCube(lutC, r, g, b)
        val gr = Math.round(r + (((p ushr 16) and 0xFF) - r) * fi)
        val gg = Math.round(g + (((p ushr 8) and 0xFF) - g) * fi)
        val gb = Math.round(b + ((p and 0xFF) - b) * fi)
        return (argb and 0xFF000000.toInt()) or (clamp(gr) shl 16) or (clamp(gg) shl 8) or clamp(gb)
    }

    /** Tetrahedral 64³-cube sample — MIRROR Dart `sampleCubeTetrahedral`
     *  (parity_color_math.dart; the OCIO/ACES 6-case formulation). 4 fetches
     *  instead of trilinear's 8 (cheaper on this CPU path) and no diagonal
     *  desaturation on smooth gradients. GATED behind [TETRA_LUT] (default OFF):
     *  iOS stays on CIColorCube trilinear, so flipping the flag is a deliberate,
     *  renderTestFrame-measured parity trade — same protocol as every other
     *  operator toggle. Exact at grid nodes and on the neutral gray diagonal
     *  (dr==dg==db), so the "neutral LUT is identity" contract is unchanged. */
    private fun sampleCubeTetra(cube: IntArray, r: Int, g: Int, b: Int): Int {
        val fr = (r * (63f / 255f)).coerceIn(0f, 63f)
        val fg = (g * (63f / 255f)).coerceIn(0f, 63f)
        val fb = (b * (63f / 255f)).coerceIn(0f, 63f)
        val r0 = fr.toInt(); val g0 = fg.toInt(); val b0 = fb.toInt()
        val dr = fr - r0; val dg = fg - g0; val db = fb - b0
        val r1 = if (r0 < 63) r0 + 1 else 63
        val g1 = if (g0 < 63) g0 + 1 else 63
        val b1 = if (b0 < 63) b0 + 1 else 63
        val c000 = cube[b0 * 4096 + g0 * 64 + r0]
        val c111 = cube[b1 * 4096 + g1 * 64 + r1]
        val cA: Int; val cB: Int
        val w0: Float; val wA: Float; val wB: Float; val w1: Float
        if (dr >= dg) {
            if (dg >= db) { // r ≥ g ≥ b
                cA = cube[b0 * 4096 + g0 * 64 + r1]; cB = cube[b0 * 4096 + g1 * 64 + r1]
                w0 = 1f - dr; wA = dr - dg; wB = dg - db; w1 = db
            } else if (dr >= db) { // r ≥ b ≥ g
                cA = cube[b0 * 4096 + g0 * 64 + r1]; cB = cube[b1 * 4096 + g0 * 64 + r1]
                w0 = 1f - dr; wA = dr - db; wB = db - dg; w1 = dg
            } else { // b ≥ r ≥ g
                cA = cube[b1 * 4096 + g0 * 64 + r0]; cB = cube[b1 * 4096 + g0 * 64 + r1]
                w0 = 1f - db; wA = db - dr; wB = dr - dg; w1 = dg
            }
        } else {
            if (db >= dg) { // b ≥ g ≥ r
                cA = cube[b1 * 4096 + g0 * 64 + r0]; cB = cube[b1 * 4096 + g1 * 64 + r0]
                w0 = 1f - db; wA = db - dg; wB = dg - dr; w1 = dr
            } else if (db >= dr) { // g ≥ b ≥ r
                cA = cube[b0 * 4096 + g1 * 64 + r0]; cB = cube[b1 * 4096 + g1 * 64 + r0]
                w0 = 1f - dg; wA = dg - db; wB = db - dr; w1 = dr
            } else { // g ≥ r ≥ b
                cA = cube[b0 * 4096 + g1 * 64 + r0]; cB = cube[b0 * 4096 + g1 * 64 + r1]
                w0 = 1f - dg; wA = dg - dr; wB = dr - db; w1 = db
            }
        }
        val pr = ((c000 ushr 16) and 0xFF) * w0 + ((cA ushr 16) and 0xFF) * wA +
            ((cB ushr 16) and 0xFF) * wB + ((c111 ushr 16) and 0xFF) * w1
        val pg = ((c000 ushr 8) and 0xFF) * w0 + ((cA ushr 8) and 0xFF) * wA +
            ((cB ushr 8) and 0xFF) * wB + ((c111 ushr 8) and 0xFF) * w1
        val pb = (c000 and 0xFF) * w0 + (cA and 0xFF) * wA +
            (cB and 0xFF) * wB + (c111 and 0xFF) * w1
        return (clamp(Math.round(pr)) shl 16) or (clamp(Math.round(pg)) shl 8) or clamp(Math.round(pb))
    }

    /** Edge-preserving low-pass: luminance-weighted bilateral over three rings of
     *  8 neighbours, written as a PURE average into [dst] (no blend — the freq-sep
     *  recombine + amount blend happens in [gradeRgb]). The luminance weight keeps
     *  real edges (lip line, lashes) sharp; only same-tone neighbours average, so it
     *  smooths blotches/pores, not structure.
     *
     *  Ring radii scale with [faceWidthPx] so smoothing covers the same facial scale
     *  at any distance/resolution (fixed px radii under-smooth close-ups and
     *  over-smooth far faces). The factors reproduce the legacy 2/5/9 px at a typical
     *  ~180px face; tap count is unchanged (constant cost).
     *
     *  Only the rectangle [[x0],[x1]) x [[y0],[y1]) is bilateral-filtered (the face-crop,
     *  1d); pixels outside it are copied straight from [src] so [dst] is fully defined
     *  for any later read. Pass the full frame to low-pass everything. Neighbour taps
     *  still read [src] (clamped), so the in-rect output is byte-identical to a full pass. */
    private fun lowpass(
        src: IntArray, dst: IntArray, w: Int, h: Int, x0: Int, y0: Int, x1: Int, y1: Int,
        fullRings: Boolean = false,
    ) {
        // Define dst everywhere = src, then overwrite only the cropped rect below. A
        // whole-frame memcpy is cheap next to the per-pixel bilateral it replaces.
        if (x0 > 0 || y0 > 0 || x1 < w || y1 < h) System.arraycopy(src, 0, dst, 0, w * h)
        val fwpx = faceWidthPx
        val r1: Int; val r2: Int; val r3: Int
        if (fwpx > 1f) {
            r1 = (fwpx * 0.012f).toInt().coerceIn(1, 24)
            r2 = (fwpx * 0.028f).toInt().coerceIn(2, 32)
            r3 = (fwpx * 0.050f).toInt().coerceIn(3, 40)
        } else {
            r1 = 2; r2 = 5; r3 = 9 // no face → legacy fixed radii
        }
        for (d in 0 until 8) {
            offX[d] = DIRX[d] * r1; offY[d] = DIRY[d] * r1
            offX[8 + d] = DIRX[d] * r2; offY[8 + d] = DIRY[d] * r2
            offX[16 + d] = DIRX[d] * r3; offY[16 + d] = DIRY[d] * r3
        }
        // Adaptive ring count (3.4): drop the lightly-weighted outer rings at low
        // smoothing (24→16→8 taps), clamped further by the degrade cap. The outer
        // rings (weights 0.6/0.35) contribute little when smoothing is gentle.
        // (#12) [fullRings] (clarity active) forces all 3 rings — clarity's low-pass
        // band is independent of the smoothing slider (only the degrade cap still
        // applies). Mirror the same guard in the iOS skinLowpass kernel.
        val sm = smoothing.coerceIn(0f, 1f)
        val smRings =
            if (fullRings) 3
            else if (sm < RING_DROP3_BELOW) 1 else if (sm < RING_DROP2_BELOW) 2 else 3
        val rings = minOf(smRings, smoothingRingCap.coerceIn(1, 3))
        val taps = rings * 8
        // Row-banded split (byte-identical): taps read [src] only, writes hit
        // disjoint [dst] rows. offX/offY are set up above and read-only below.
        fun lowpassRows(yA: Int, yB: Int) {
        for (y in yA until yB) {
            val row = y * w
            for (x in x0 until x1) {
                val idx = row + x
                val c = src[idx]
                val cr = (c ushr 16) and 0xFF
                val cg = (c ushr 8) and 0xFF
                val cb = c and 0xFF
                val lum = 0.299f * cr + 0.587f * cg + 0.114f * cb
                var sumR = cr.toFloat(); var sumG = cg.toFloat(); var sumB = cb.toFloat()
                var wsum = 1f
                var k = 0
                while (k < taps) {
                    var nx = x + offX[k]; if (nx < 0) nx = 0 else if (nx >= w) nx = w - 1
                    var ny = y + offY[k]; if (ny < 0) ny = 0 else if (ny >= h) ny = h - 1
                    val s = src[ny * w + nx]
                    val sr = (s ushr 16) and 0xFF
                    val sg = (s ushr 8) and 0xFF
                    val sb = s and 0xFF
                    val slum = 0.299f * sr + 0.587f * sg + 0.114f * sb
                    var d = (slum - lum).toInt(); if (d < 0) d = -d; if (d > 255) d = 255
                    val ringW = if (k < 8) 1f else if (k < 16) 0.6f else 0.35f
                    val wgt = expW[d] * ringW
                    sumR += sr * wgt; sumG += sg * wgt; sumB += sb * wgt; wsum += wgt
                    k++
                }
                dst[idx] = (clamp((sumR / wsum).toInt()) shl 16) or
                    (clamp((sumG / wsum).toInt()) shl 8) or clamp((sumB / wsum).toInt())
            }
        }
        }
        val exec = bandExecutor()
        if (exec != null && y1 - y0 >= 64) {
            val mid = (y0 + y1) / 2
            try {
                val fut = exec.submit { lowpassRows(y0, mid) }
                lowpassRows(mid, y1)
                fut.get()
            } catch (_: java.util.concurrent.RejectedExecutionException) {
                // dispose() raced the late in-flight frame — run inline.
                lowpassRows(y0, mid)
                lowpassRows(mid, y1)
            }
        } else {
            lowpassRows(y0, y1)
        }
    }

    /** Soft skin-membership weight (0..1) in YCbCr chroma space. Adaptive: when a
     *  per-face chroma sample is available ([updateSkinChroma]) the gate is centered
     *  on the measured skin tone and feathered at the edge; otherwise it falls back
     *  to the legacy fixed warm window as a hard 0/1. */
    private fun skinWeight(px: Int, py: Int, r: Int, g: Int, b: Int): Float {
        val rf = r / 255f; val gf = g / 255f; val bf = b / 255f
        val yl = 0.299f * rf + 0.587f * gf + 0.114f * bf
        val cb = (bf - yl) * 0.564f + 0.5f
        val cr = (rf - yl) * 0.713f + 0.5f
        var w0: Float
        if (!skinAdaptive) {
            // No face sampled yet (3.4 unify): a FEATHERED fixed window matching the iOS fixed
            // fallback exactly (same center/half-widths as the legacy hard 0/1 box, just softened)
            // — kills the hard skin edge on no-face frames + removes the cross-platform divergence.
            val dcbF = (cb - SKIN_CB_FIXED) / SKIN_TOL_CB_FIXED
            val dcrF = (cr - SKIN_CR_FIXED) / SKIN_TOL_CR_FIXED
            w0 = 1f - smoothstep(0.72f, 1f, Math.sqrt((dcbF * dcbF + dcrF * dcrF).toDouble()).toFloat())
        } else {
            val dcb = (cb - skinCb) / SKIN_TOL_CB
            val dcr = (cr - skinCr) / SKIN_TOL_CR
            val d = Math.sqrt((dcb * dcb + dcr * dcr).toDouble()).toFloat()
            val wChroma = 1f - smoothstep(0.72f, 1f, d) // 1 at the sampled tone, feathered to 0
            // 3.1 per-face luma gate: floor coverage for pixels inside the face's own luma band
            // (sampled skin-landmark percentiles) that are at least loosely chroma-plausible —
            // recovers dark-skin coverage the tight chroma gate misses in low light. max() so it
            // only ever ADDS coverage (never reduces; LUMA_GATE_FLOOR=0 disables). MIRROR of iOS.
            w0 = if (LUMA_GATE_FLOOR <= 0f || skinYHi <= skinYLo) {
                wChroma
            } else {
                val lumaBand = smoothstep(skinYLo - LUMA_BAND_MARGIN, skinYLo, yl) *
                    (1f - smoothstep(skinYHi, skinYHi + LUMA_BAND_MARGIN, yl))
                val wLoose = 1f - smoothstep(LUMA_LOOSE_LO, LUMA_LOOSE_HI, d)
                maxOf(wChroma, LUMA_GATE_FLOOR * lumaBand * wLoose)
            }
            // Darkness guard: beard/brow/lash/nostril pixels are near-neutral in chroma, so
            // they sit INSIDE the sampled skin window and the chroma test called them skin —
            // the smoother then flattened a beard into a brown patch (device report
            // 2026-09-11). Anchored to a FRACTION of the face's own 20th-percentile luma so
            // it scales with the lighting. Applied to the final weight so neither the chroma
            // path nor the luma floor can smuggle a dark pixel through. MIRROR GLSL + iOS.
            if (skinYHi > skinYLo) {
                w0 *= smoothstep(SKIN_DARK_LO * skinYLo, SKIN_DARK_HI * skinYLo, yl)
            }
        }
        // 3.2 multiclass face-skin region gate (default off): restrict skin OUTSIDE the face box
        // to the real face-skin class, but FLOOR the face interior (box) to 1 so a weak/stale seg
        // mask can never gate a (darker) face off. No face box → no restriction. MIRROR of iOS.
        if (segSkinEnabled && faceBoxHalfW > 0f) {
            val insideBox = Math.abs(px - faceBoxCx) <= faceBoxHalfW && Math.abs(py - faceBoxCy) <= faceBoxHalfH
            var region = if (insideBox) 1f else 0f
            val mask = segMask
            if (region < 1f && mask != null && segMaskW > 0 && segMaskH > 0 && frameW > 0 && frameH > 0) {
                // (WS3.1) Rotation-aware sampling: the recorded rotation is authoritative —
                // MediaPipe returns the mask content in upright space even when its dims
                // match the unrotated input (stretched), so normalized (u,v) sampling with
                // the inverse map is correct for both conventions. MIRROR BackgroundBlur.
                val rot = if (segMaskRot == 90 || segMaskRot == 270) segMaskRot else 0
                val u = SelfieSegmenter.uprightU((px + 0.5f) / frameW, (py + 0.5f) / frameH, rot)
                val v = SelfieSegmenter.uprightV((px + 0.5f) / frameW, (py + 0.5f) / frameH, rot)
                val mx = (u * segMaskW).toInt().coerceIn(0, segMaskW - 1)
                val my = (v * segMaskH).toInt().coerceIn(0, segMaskH - 1)
                if ((mask[my * segMaskW + mx].toInt() and 0xFF) == FACE_SKIN_CLASS) region = 1f
            }
            w0 *= region
        }
        return w0
    }

    /** Hue-rotate a packed-byte color by [dh] turns (fraction of the wheel), preserving HSV
     *  value + saturation (so luminance is ~unchanged). 3.3 skin-tone shift. MIRROR of the iOS
     *  skinShiftBlend HSV math + the [hueShift01] parity contract. */
    private fun hueShift(r: Int, g: Int, b: Int, dh: Float): Int {
        val rf = r / 255f; val gf = g / 255f; val bf = b / 255f
        val mx = maxOf(rf, gf, bf); val mn = minOf(rf, gf, bf); val dd = mx - mn
        val v = mx
        val s = if (mx <= 1e-6f) 0f else dd / mx
        var h = 0f
        if (dd > 1e-6f) {
            h = when (mx) {
                rf -> ((gf - bf) / dd) % 6f
                gf -> (bf - rf) / dd + 2f
                else -> (rf - gf) / dd + 4f
            } / 6f
        }
        h += dh; h %= 1f; if (h < 0f) h += 1f // wrap to [0,1)
        val hh = h * 6f
        val c = v * s
        val x = c * (1f - Math.abs((hh % 2f) - 1f))
        val m = v - c
        var rr = 0f; var gg = 0f; var bb = 0f
        when (hh.toInt()) {
            0 -> { rr = c; gg = x }
            1 -> { rr = x; gg = c }
            2 -> { gg = c; bb = x }
            3 -> { gg = x; bb = c }
            4 -> { rr = x; bb = c }
            else -> { rr = c; bb = x }
        }
        return (clamp(Math.round((rr + m) * 255f)) shl 16) or
            (clamp(Math.round((gg + m) * 255f)) shl 8) or clamp(Math.round((bb + m) * 255f))
    }

    private fun smoothstep(e0: Float, e1: Float, x: Float): Float {
        if (e0 == e1) return if (x < e0) 0f else 1f
        val t = ((x - e0) / (e1 - e0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    /** True when a skin mask is actually consumed (skin-gated smoothing or the
     *  dual-LUT skin-tone blend) — so the caller only samples chroma when needed. */
    fun needsSkinMask(): Boolean =
        smoothing > 0f || (skinLut != null && bgLut != null && skinAmount > 0f) || skinToneShift != 0f

    /** Samples skin chroma from reliable mid-face landmarks in [rgb] (the decoded,
     *  pre-grade frame) and EMAs it into the adaptive skin-mask center. [xy] is the
     *  normalized interleaved landmark snapshot. Call on the capture thread before
     *  [gradeRgb]. Implausible samples (deep shadow / blown highlight) are dropped;
     *  needs ≥3 valid points to update. */
    fun updateSkinChroma(rgb: IntArray, w: Int, h: Int, xy: FloatArray) =
        updateSkinChromaAt(w, h, xy) { px, py -> rgb[py * w + px] }

    /** [updateSkinChroma] read straight off the I420 planes, for the GL fast path, which
     *  never decodes the whole frame. Sampling the ~30 landmark points costs O(1) instead
     *  of the O(w*h) decode, and the result is byte-identical to sampling [decodeToRgb]'s
     *  output at the same points — the same [yuvToRgb] transfer, the same pixels.
     *
     *  WHY it is not simply skipped there. Without it [skinAdaptive] never turns on, and
     *  the skin gate silently falls back to the fixed warm window — under-covering darker
     *  and cooler skin. That is an effect quietly getting worse on the fast path, which is
     *  exactly what the fast path is not allowed to do. */
    fun updateSkinChromaI420(src: VideoFrame.I420Buffer, xy: FloatArray) {
        val w = src.width
        val h = src.height
        if (w <= 0 || h <= 0) return
        updateSkinChromaAt(w, h, xy) { px, py -> i420Pixel(src, px, py) }
    }

    /** [updateSkinChroma] read off the GPU-built detector input ([GlDetectInput]) — the GL
     *  path's frame when no I420 readback ran. Lower resolution than the frame, which is
     *  irrelevant to a mean over ~30 skin points; the GPU's YUV->RGB transfer can differ
     *  from [yuvToRgb] by a code value or two, likewise far below the EMA's tolerance. */
    fun updateSkinChromaFrom(src: GlDetectInput, xy: FloatArray) {
        val w = src.width
        val h = src.height
        if (w <= 0 || h <= 0) return
        updateSkinChromaAt(w, h, xy) { px, py -> src.pixel(px, py) }
    }

    // --- I420 plane cache -------------------------------------------------------
    // [dataY]/[dataU]/[dataV] are DIRECT ByteBuffers over native memory, and every
    // `.get(i)` on one is a bounds-checked native read. [i420Pixel] does three of
    // them, so the detector downscale — 384x216 = 83k pixels — was a quarter of a
    // million native reads per frame. Measured on an HONOR BRP-NX1: 222.0 ms of a
    // 233.3 ms frame, against 3.5 ms for the shader grade and 19.4 ms for the whole
    // face mesh. The pixels were never the cost; reaching them one at a time was.
    //
    // [cacheI420Planes] pulls each plane across in ONE bulk copy; [i420PixelCached]
    // then reads plain ByteArrays with identical indexing, so the detector input
    // stays byte-for-byte what it was.
    private var planeY = ByteArray(0)
    private var planeU = ByteArray(0)
    private var planeV = ByteArray(0)
    /** Staging for [encodeI420] — the write-side mirror of the plane cache. */
    private var encY = ByteArray(0)
    private var encU = ByteArray(0)
    private var encV = ByteArray(0)

    private var planeStrideY = 0
    private var planeStrideU = 0
    private var planeStrideV = 0

    /** Copy [src]'s three planes into heap arrays. Call once per frame, before any
     *  [i420PixelCached]. */
    fun cacheI420Planes(src: VideoFrame.I420Buffer) {
        planeY = copyPlane(src.dataY, planeY)
        planeU = copyPlane(src.dataU, planeU)
        planeV = copyPlane(src.dataV, planeV)
        planeStrideY = src.strideY
        planeStrideU = src.strideU
        planeStrideV = src.strideV
    }

    private fun copyPlane(buf: java.nio.ByteBuffer, reuse: ByteArray): ByteArray {
        // duplicate() so the source buffer's own position is never disturbed — the
        // same buffers are handed to the encoder further down the frame.
        val d = buf.duplicate()
        val n = d.remaining()
        val arr = if (reuse.size >= n) reuse else ByteArray(n)
        d.get(arr, 0, n)
        return arr
    }

    /** [i420Pixel] against the arrays [cacheI420Planes] filled. Same arithmetic,
     *  same indexing, no native read per component. */
    fun i420PixelCached(x: Int, y: Int): Int {
        val yy = planeY[y * planeStrideY + x].toInt() and 0xFF
        val cx = x shr 1
        val cy = y shr 1
        val uu = planeU[cy * planeStrideU + cx].toInt() and 0xFF
        val vv = planeV[cy * planeStrideV + cx].toInt() and 0xFF
        return yuvToRgb(yy, uu, vv)
    }

    /** One RGB pixel out of an I420 buffer — the exact transfer [decodeToRgb] applies to
     *  the whole frame, for the callers that need a handful of pixels rather than all of
     *  them (skin-chroma sampling, the detector downscale). */
    fun i420Pixel(src: VideoFrame.I420Buffer, x: Int, y: Int): Int {
        val yy = src.dataY.get(y * src.strideY + x).toInt() and 0xFF
        val cx = x shr 1
        val cy = y shr 1
        val uu = src.dataU.get(cy * src.strideU + cx).toInt() and 0xFF
        val vv = src.dataV.get(cy * src.strideV + cx).toInt() and 0xFF
        return yuvToRgb(yy, uu, vv)
    }

    private inline fun updateSkinChromaAt(
        w: Int,
        h: Int,
        xy: FloatArray,
        pixel: (Int, Int) -> Int,
    ) {
        var sumCb = 0f; var sumCr = 0f; var cnt = 0
        val lumas = FloatArray(SKIN_SAMPLE.size); var lc = 0
        for (idx in SKIN_SAMPLE) {
            val li = 2 * idx
            if (li + 1 >= xy.size) continue
            val px = (xy[li] * w).toInt(); val py = (xy[li + 1] * h).toInt()
            if (px < 0 || px >= w || py < 0 || py >= h) continue
            val c = pixel(px, py)
            val rf = ((c ushr 16) and 0xFF) / 255f
            val gf = ((c ushr 8) and 0xFF) / 255f
            val bf = (c and 0xFF) / 255f
            val yl = 0.299f * rf + 0.587f * gf + 0.114f * bf
            // Luma band (3.1): include darker pixels than the chroma gate accepts so a
            // very dark face's own luma range is captured (the whole point of the gate).
            if (yl > 0.03f && yl < 0.995f) lumas[lc++] = yl
            if (yl < 0.10f || yl > 0.97f) continue // chroma: skip deep shadow / blown highlight
            sumCb += (bf - yl) * 0.564f + 0.5f
            sumCr += (rf - yl) * 0.713f + 0.5f
            cnt++
        }
        // Per-face luma percentiles → EMA band (3.1). Tied to skinAdaptive's init/EMA cadence.
        if (lc >= 3) {
            java.util.Arrays.sort(lumas, 0, lc)
            val lo = lumas[(0.2f * (lc - 1)).toInt()]
            val hi = lumas[(0.8f * (lc - 1)).toInt()]
            if (!skinAdaptive) { skinYLo = lo; skinYHi = hi }
            else { skinYLo += (lo - skinYLo) * 0.1f; skinYHi += (hi - skinYHi) * 0.1f }
        }
        if (cnt < 3) return
        val mcb = sumCb / cnt; val mcr = sumCr / cnt
        if (!skinAdaptive) { skinCb = mcb; skinCr = mcr; skinAdaptive = true }
        else { skinCb += (mcb - skinCb) * 0.1f; skinCr += (mcr - skinCr) * 0.1f }
    }

    /** Drop the adaptive sample (call on face loss) → next [gradeRgb] uses the
     *  legacy fixed window until a face is sampled again. */
    fun clearSkinChroma() { skinAdaptive = false }

    // ---- Read-only views of the per-frame grade inputs, for [GlGrade] to mirror. ----
    // The GL grade is a second implementation of the SAME transfer, so it must read the
    // same state rather than keep its own copy of it; these are what `skinWeight` and the
    // bilateral crop actually consume. Capture thread only, like their writers.
    val skinAdaptiveSampled: Boolean get() = skinAdaptive
    val skinCenterCb: Float get() = skinCb
    val skinCenterCr: Float get() = skinCr
    val skinBandLo: Float get() = skinYLo
    val skinBandHi: Float get() = skinYHi
    val faceBoxCenterX: Float get() = faceBoxCx
    val faceBoxCenterY: Float get() = faceBoxCy
    val faceBoxHalfWidth: Float get() = faceBoxHalfW
    val faceBoxHalfHeight: Float get() = faceBoxHalfH

    /** Set the multiclass face-skin category mask (3.2) that refines the skin region; null
     *  clears it. [w]×[h] is the mask (detection) resolution. Capture thread, before [gradeRgb]. */
    fun setSegSkinMask(mask: ByteArray?, w: Int, h: Int, rot: Int = 0) {
        segMask = mask; segMaskW = w; segMaskH = h; segMaskRot = rot
    }

    /** Set the per-frame face bounding box (pixels) that crops the bilateral
     *  low-pass (1d). Capture thread only; call before [gradeRgb]. */
    fun setFaceBox(cx: Float, cy: Float, halfW: Float, halfH: Float) {
        faceBoxCx = cx; faceBoxCy = cy; faceBoxHalfW = halfW; faceBoxHalfH = halfH
    }

    /** Drop the face box (call on face loss) -> next [gradeRgb] low-passes the whole frame. */
    fun clearFaceBox() { faceBoxHalfW = 0f; faceBoxHalfH = 0f }

    private fun yuvToRgb(y: Int, u: Int, v: Int): Int {
        val c = y - 16; val d = u - 128; val e = v - 128
        val r = clamp((298 * c + 409 * e + 128) shr 8)
        val g = clamp((298 * c - 100 * d - 208 * e + 128) shr 8)
        val b = clamp((298 * c + 516 * d + 128) shr 8)
        return (r shl 16) or (g shl 8) or b
    }

    private fun rgb2y(r: Int, g: Int, b: Int): Byte =
        (clamp(((66 * r + 129 * g + 25 * b + 128) shr 8) + 16)).toByte()

    private fun rgb2u(r: Int, g: Int, b: Int): Byte =
        (clamp(((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128)).toByte()

    private fun rgb2v(r: Int, g: Int, b: Int): Byte =
        (clamp(((112 * r - 94 * g - 18 * b + 128) shr 8) + 128)).toByte()

    private fun clamp(v: Int): Int = if (v < 0) 0 else if (v > 255) 255 else v

    companion object {
        // Tetrahedral LUT sampling (default OFF, runtime-settable via the debug
        // channel `tetraLut`): 4 fetches vs trilinear's 8 AND less diagonal
        // desaturation on gradients — but iOS CIColorCube is trilinear, so the
        // flip is a measured (renderTestFrame A/B) parity trade, not a default.
        @Volatile var TETRA_LUT = false
        // Row-banded grade/lowpass (byte-identical two-thread split; see
        // bandExecutor). Debug key `rowBand` reverts live.
        @Volatile var ROW_BAND = true
        // Max pooled I420 plane-sets kept for reuse (frames in flight are
        // encoder + prevOutBuffer ≤ 3; extras drop to GC).
        private const val I420_POOL_CAP = 4
        // Adaptive bilateral ring thresholds (3.4): below these smoothing amounts the
        // outer ring(s) are dropped (24→16→8 taps) — they're lightly weighted anyway.
        private const val RING_DROP3_BELOW = 0.25f // sm < 0.25 → 1 ring (8 taps)
        private const val RING_DROP2_BELOW = 0.55f // sm < 0.55 → 2 rings (16 taps)
        // Face-crop margin for the bilateral low-pass (1d): the per-frame face bbox is
        // expanded by this factor on each half-extent so the crop covers the face +
        // hairline/jaw feather (the bilateral reads a few neighbour px beyond too).
        private const val FACE_CROP_MARGIN = 1.4f
        // Adaptive skin-mask half-widths (YCbCr chroma) around the sampled center.
        private const val SKIN_TOL_CB = 0.085f
        private const val SKIN_TOL_CR = 0.075f
        // Fixed (no-face) fallback window — center + half-widths == the iOS fixed window (3.4),
        // i.e. the legacy hard box midpoint (cr 0.33..0.50, cb 0.33..0.52) now feathered.
        private const val SKIN_CB_FIXED = 0.425f
        private const val SKIN_CR_FIXED = 0.415f
        private const val SKIN_TOL_CB_FIXED = 0.095f
        private const val SKIN_TOL_CR_FIXED = 0.085f
        // 3.1 per-face luma gate (MIRROR iOS): floor coverage for in-luma-band, loosely-
        // chroma-plausible pixels so dark skin isn't under-covered. 0 disables. Needs
        // on-device fairness validation across tones (plan §6); conservative by default.
        private const val LUMA_GATE_FLOOR = 0.6f    // floored skin weight for in-band pixels
        private const val LUMA_BAND_MARGIN = 0.12f  // feather beyond the p20/p80 band
        private const val LUMA_LOOSE_LO = 1.2f      // loose chroma distance where the floor starts fading
        private const val LUMA_LOOSE_HI = 1.9f      // loose chroma distance where the floor is fully off
        // Darkness guard band, as fractions of the face's own 20th-percentile luma: fully
        // skin at or above SKIN_DARK_HI of it, not skin at or below SKIN_DARK_LO. Beard,
        // brows, lashes and nostrils are near-neutral in chroma and so pass the chroma test
        // as skin; only their DARKNESS separates them. Expressed as fractions, not absolute
        // luma, so the guard scales with the lighting instead of vanishing in a dim room.
        // 0.85 leaves the shadowed side of a face alone; 0.55 sits well above any beard.
        // MIRROR GLSL (GlGrade SKIN_DARK_*) + iOS.
        private const val SKIN_DARK_LO = 0.55f
        private const val SKIN_DARK_HI = 0.85f
        // 3.5 blemish-strength mask (MIRROR iOS): scales skin smoothing by local high-freq so
        // blotches smooth fully and flat/clear skin + pores are spared. 1.0 disables.
        // Smoothing kept on flat/clear skin (1 = uniform). Was 0.5 — clear skin took
        // HALF the blur, so hiding one blemish wiped the pores off the whole face
        // ("the general blur erases the face's detail to hide a spot", 2026-09-06).
        // A blotch still smooths fully; flat skin keeps its texture.
        /**
         * How much of the smoothing slider reaches FLAT skin (blotchy areas always
         * get all of it). This is a bias, not a gate — and at 0.22 it was a gate.
         *
         * Measured on an HONOR BRP-NX1 with the slider at 100, the ladder at level 0
         * and nothing else shed: the roughness of a 64x64 centre patch (mean absolute
         * difference between adjacent pixels) went 3.26 -> 2.93, a 10% reduction. The
         * arithmetic says exactly that: 0.22 floor x (1 - 0.5 detail) = 11%. The
         * owner's report from the start — "the smoothing does nothing" — was this,
         * on every device and both render paths, not a performance shed.
         *
         * At 0.85 the same slider reaches ~64%, which is the visible effect the
         * control has always claimed. Re-measure with the roughness probe after any
         * change here; do not re-tune it by eye.
         */
        private const val BLEMISH_FLOOR = 0.90f

        /**
         * How much of the kept high-frequency band [textureDetail] surrenders at full
         * smoothing. Detail at 0.5 means half the pore texture is added back, which
         * on its own caps smoothing at 50% however high the slider goes; crushing it
         * with the slider is what makes 100 mean 100. MIRROR GlGrade DETAIL_CRUSH.
         */
        private const val DETAIL_CRUSH = 0.35f
        private const val BLEMISH_LO = 0.02f        // high-freq mag (0..1) where extra smoothing starts
        private const val BLEMISH_HI = 0.12f        // high-freq mag where smoothing is full
        // 3.3 skin-tone shift: max hue rotation (degrees) at |skinToneShift|=1. MIRROR iOS.
        // 4.1 whitening ceiling: max luminance lift at wh=1 on a black pixel.
        // MIRROR iOS `k` + parity `whitenCoeff`.
        private const val WHITEN_COEFF = 0.6f
        private const val SKIN_SHIFT_DEG = 12f
        // 3.2 multiclass selfie category index for face-skin (0 bg,1 hair,2 body-skin,3 face-skin,
        // 4 clothes,5 others). MIRROR iOS.
        private const val FACE_SKIN_CLASS = 3
        // (R6) Grain cell size switch: 2px cells (hash on x>>1,y>>1) when min(w,h) >= this,
        // 1px below. MIRROR iOS + the parity contract (grainCellShift).
        private const val GRAIN_CELL_MIN_DIM = 540
        // Reliable mid-face skin landmarks (cheeks / nose / forehead) for the
        // adaptive chroma sample — chosen to avoid eyes, brows, lips, nostrils and
        // the hairline. The per-point luminance filter + many-point mean + EMA make
        // an occasional bad sample harmless.
        private val SKIN_SAMPLE = intArrayOf(
            50, 280, 101, 330, 205, 425, 36, 266, 4, 195, 5, 1, 197, 151, 9, 8,
        )

        // 8 sample directions (4 axis + 4 diagonal) per low-pass ring; the per-ring
        // radii are scaled by faceWidthPx each frame (see [lowpass]).
        private val DIRX = intArrayOf(1, -1, 0, 0, 1, -1, 1, -1)
        private val DIRY = intArrayOf(0, 0, 1, -1, 1, 1, -1, -1)
    }
}
