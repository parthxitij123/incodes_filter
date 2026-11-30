package com.incodes.tingle_live_filter.filter

import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RectF
import android.graphics.Shader
import com.incodes.tingle_live_filter.filter.FaceLandmarks.FaceSnapshot
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Draws the FaceLandmarker-driven overlays (eye color, lipstick, eyeshadow,
 * blush, and PNG accessories) onto the graded RGB frame.
 *
 * **Realism model.** The makeup effects are *not* flat alpha fills (which wash
 * the original luminance toward one solid color and read as a sticker). Instead
 * each effect builds a feathered mask from the landmarks and composites with a
 * **luminance-preserving** blend that keeps the underlying texture/shading and
 * only swaps hue/chroma:
 *   * eye color — W3C "Color" blend (keep iris luminance → fibers, pupil and
 *     catch-light survive), masked to the iris, pupil carved out, catch-light
 *     protected, clipped to the eye opening and faded out on blink (EAR);
 *   * lipstick — "Color" recolor (re-shaded by the lip's own light/dark so the
 *     lip line shows) + an additive near-white gloss term, masked to the
 *     outer-minus-inner lip annulus so teeth aren't painted;
 *   * eyeshadow / blush — Soft-Light through heavily feathered masks so skin
 *     texture is preserved (translucent pigment, not paint).
 * All math runs per pixel over each region's small bounding box on the same
 * packed-`0xRRGGBB` [IntArray] the CPU color pipeline uses — no full-frame copy
 * unless an accessory is active (those still composite a transparent PNG with a
 * [Canvas], which a SRC_OVER draw handles correctly).
 *
 * Landmarks are temporally smoothed upstream (One Euro filter in [FaceLandmarks])
 * so the masks don't shimmer. MediaPipe already projects landmarks back into the
 * original (unrotated) input-image space, so [pt] is a plain normalized→pixel
 * scale (no rotation).
 */
class FaceEffects {

    @Volatile var eyeColor: Int? = null
    @Volatile var eyeColorOpacity = 0.5f
    @Volatile var lipstick: Int? = null
    @Volatile var lipstickOpacity = 0.6f
    @Volatile var eyeshadow: Int? = null
    @Volatile var eyeshadowOpacity = 0.45f
    @Volatile var eyeshadowColor2: Int? = null   // darker lash-line stop (2-tone gradient)
    // Batch E: LUT tint harmonizer, set once by the processor (CpuEffects.gradeTint).
    // null → identity (no LUT active or standalone use). Capture-thread reads only.
    @Volatile var tintGrader: ((Int) -> Int)? = null

    private fun gradedTint(c: Int): Int = tintGrader?.invoke(c) ?: c
    @Volatile var eyeshadowShimmer = 0f
    // Adaptive-degradation gate (3.1, L1): set per frame by EffectsVideoProcessor.
    @Volatile var suppressShimmer = false
    // A.3: set per frame by the processor — true while the tracker runs frame-exact
    // sync landmarks, which disables the mask-stability EMA (its residual mid-band
    // trail is pure harm once landmark staleness is zero).
    @Volatile var trackingSync = false
    @Volatile var blush: Int? = null
    @Volatile var blushOpacity = 0.4f
    @Volatile var brows: Int? = null
    @Volatile var browOpacity = 0.6f
    @Volatile var eyeliner: Int? = null
    @Volatile var eyelinerOpacity = 0.7f
    // Eyeliner style: "classic" (lash-line stroke) | "wing" (adds an outer flick).
    @Volatile var eyelinerStyle = "classic"
    // Dodge/burn sculpt (scalar intensities; fixed cool-gray / warm-white tints).
    @Volatile var contour = 0f
    @Volatile var highlight = 0f
    // Lip finish: "matte" | "satin" (specular sheen strength).
    @Volatile var lipFinish = "satin"
    // Lip style: "full" | "ombre" | "blurred".
    @Volatile var lipStyle = "full"

    // Selective brightening (landmark-masked retouch).
    @Volatile var teethWhitening = 0f
    @Volatile var eyeBrightening = 0f
    @Volatile var underEyeBrightening = 0f

    @Volatile var glasses = false
    @Volatile var crown = false
    @Volatile var catEars = false
    @Volatile var sunglasses = false

    /** The sunglasses as a 3D model ([GlAccessory3D]); null until the plugin has loaded it. */
    @Volatile var sunglassesModel: ObjModel? = null

    /** The 3D model can be drawn at all: cleared by the processor if its GL pass fails,
     *  which hands the sunglasses back to the sprite. */
    @Volatile var gogglesGlOk = true

    /** This frame goes down the GL path, where the 3D model is drawn. A frame that falls to
     *  the CPU or hybrid path draws the sprite instead, so the glasses never vanish. */
    @Volatile var glFrame = false

    private fun gogglesModelUsable(): Boolean = sunglassesModel != null && gogglesGlOk

    /** The crown as a 3D model, drawn by the same pass; same fallback rules as the sunglasses. */
    @Volatile var crownModel: ObjModel? = null
    @Volatile var crownGlOk = true
    private fun crownModelUsable(): Boolean = crownModel != null && crownGlOk
    fun crown3dOn(): Boolean = crown && crownModelUsable() && glFrame

    @Volatile var partyHatModel: ObjModel? = null
    @Volatile var partyHatGlOk = true
    private fun partyHatModelUsable(): Boolean = partyHatModel != null && partyHatGlOk
    fun partyHat3dOn(): Boolean = partyHat && partyHatModelUsable() && glFrame

    /** True when this frame's sunglasses are drawn by the 3D pass, not the sprite. */
    fun goggles3dOn(): Boolean = sunglasses && gogglesModelUsable() && glFrame
    @Volatile var flowerCrown = false
    @Volatile var partyHat = false
    @Volatile var bunnyEars = false
    @Volatile var mustache = false
    @Volatile var halo = false

    @Volatile var glassesBmp: Bitmap? = null
    @Volatile var crownBmp: Bitmap? = null
    @Volatile var catEarsBmp: Bitmap? = null
    @Volatile var sunglassesBmp: Bitmap? = null
    @Volatile var flowerCrownBmp: Bitmap? = null
    @Volatile var partyHatBmp: Bitmap? = null
    @Volatile var bunnyEarsBmp: Bitmap? = null
    @Volatile var mustacheBmp: Bitmap? = null
    @Volatile var haloBmp: Bitmap? = null

    // B.2 canonical-UV mesh renderer assets (makeup rework): the parsed mesh +
    // the debug-grid texture, published by the plugin (lazy, accessory pattern).
    @Volatile var makeupMesh: MakeupMesh? = null
    @Volatile var makeupDebugTex: MakeupTexture? = null
    // D.1 lip density textures (colorless: A = coverage, RGB = neutral density;
    // runtime tint keeps the hex+opacity API). One per lipStyle, lazy-loaded.
    @Volatile var lipTexFull: MakeupTexture? = null
    @Volatile var lipTexOmbre: MakeupTexture? = null
    @Volatile var lipTexBlurred: MakeupTexture? = null
    // D.2/D.4/D.5 feature textures: eyeshadow zones (R=lid/G=crease/B=outer-V,
    // A=coverage), blush density, brow footprint. Lazy-loaded like the lips.
    @Volatile var eyeshadowTex: MakeupTexture? = null
    @Volatile var blushTex: MakeupTexture? = null
    @Volatile var browTex: MakeupTexture? = null
    // R2 authored face-sculpt textures (contour shadow / highlight sheen).
    @Volatile var contourTex: MakeupTexture? = null
    @Volatile var highlightTex: MakeupTexture? = null
    // Projected screen coords for the 468 mesh landmarks (capture thread only).
    private val meshXy = FloatArray(2 * MakeupMesh.LANDMARKS)
    // Shared 32-bin coverage-weighted luma-histogram scratch (lips gloss
    // thresholds, brow hair-gate percentiles). Capture thread only.
    private val meshHist = FloatArray(32)
    // R2/E degrade levers (set per frame by the processor): softStep = block
    // size for the soft layers' texture/coverage decisions (1 full, 2 under
    // pressure/low tiers, 3 at the top level — blend stays per-pixel, so the
    // look NEVER disappears, it only gets coarser; shedding whole products at
    // L4 was the "blush and eyeshadow vanished" device report); meshLowFx =
    // nearest texture fetch + lip gloss/liner off (L3).
    @Volatile var softStep = 1
    @Volatile var meshLowFx = false
    // R2 shared SDF scratch (eyeliner centerline ≤41 samples + ≤10 knots;
    // lip-liner ring 60 samples) — zero per-frame allocation. Capture thread only.
    private val sdfCx = FloatArray(12)
    private val sdfCy = FloatArray(12)
    private val sdfHw = FloatArray(12)
    private val sdfX = FloatArray(64)
    private val sdfY = FloatArray(64)
    private val sdfW = FloatArray(64)
    // Lip-sample scratch (see sampleLipMu). Reused; the sampler allocates nothing.
    private val lipR = FloatArray(LIP_SAMPLE_MAX)
    private val lipG = FloatArray(LIP_SAMPLE_MAX)
    private val lipB = FloatArray(LIP_SAMPLE_MAX)
    private val lipY = FloatArray(LIP_SAMPLE_MAX)
    /** Strength the last [buildLinerCenterline] resolved (eye-open gate x opacity). */
    private var linerGate = 0f
    // Per-row active-segment scratch for the eyeliner SDF (see eyelinerOneSdf). Sized like
    // the sdf* arrays; reused every row so the cull allocates nothing.
    private val sdfSegLo = FloatArray(64)
    private val sdfSegHi = FloatArray(64)
    private val sdfActive = IntArray(64)

    private fun lipTexForStyle(): MakeupTexture? = when (lipStyle) {
        "ombre" -> lipTexOmbre
        "blurred" -> lipTexBlurred
        else -> lipTexFull
    }

    // Accessory frame-copy scratch (#54: allocated lazily by [ensureAccScratch] only while
    // an accessory is actually enabled; released the first frame none is).
    private var bitmap: Bitmap? = null
    private var accCanvas: Canvas? = null
    private var argb = IntArray(0)
    // #34 Union of this frame's rotation-padded accessory dest rects — the only sub-region
    // copied in/out of the scratch bitmap — plus the measure-pass flag for [drawAccessory].
    private val accUnion = RectF()
    private var accMeasuring = false
    // #47/R1 Cached accessory paint (no per-draw allocation); alpha carries the per-frame
    // confidence fade cf so accessories ease out with the makeup instead of popping.
    private val accPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    // Mask scratch (reused for every makeup region; cleared per-region bbox).
    private var maskBmp: Bitmap? = null
    private var maskCanvas: Canvas? = null
    private var maskPx = IntArray(0)
    private val clearPaint = Paint().apply { xfermode = PorterDuffXfermode(PorterDuff.Mode.CLEAR) }
    // #76 Per-frame allocation churn: one reusable mask Paint (every mutable property is
    // re-set — or explicitly cleared — per rasterMask call), immutable BlurMaskFilters
    // cached per rounded-px radius bucket, and one scratch Path rewound per region instead
    // of a fresh Path per pathOf/draw* call. Capture-thread only, like the mask scratch.
    private val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val blurCache = HashMap<Int, BlurMaskFilter>()
    private val scratchPath = Path()
    // Second reused scratch for boolean path ops (the eyeshadow eye-opening carve).
    private val scratchPath2 = Path()
    // #45 Region-local luma histogram scratch (32 bins) for the lightThin P85 threshold.
    private val regionHist = IntArray(REGION_HIST_BINS)

    // Mask-stability EMA state (1.1). Per slot: the previous frame's rasterized alpha
    // (bbox-relative, row-major) + the bbox it covered, so the new mask can be aligned to
    // it by absolute pixel and temporally blended. Reset on resize / first use.
    private val emaAlpha = arrayOfNulls<ByteArray>(MASK_SLOTS)
    private val emaX0 = IntArray(MASK_SLOTS)
    private val emaY0 = IntArray(MASK_SLOTS)
    private val emaW = IntArray(MASK_SLOTS)
    private val emaH = IntArray(MASK_SLOTS)
    private val emaValid = BooleanArray(MASK_SLOTS)
    // Face width (234↔454) in px, set per draw() — normalizes the per-region motion gate.
    private var faceWpx = 0f

    private var bw = 0
    private var bh = 0

    // Per-draw frame geometry for [pt].
    private var fw = 0f
    private var fh = 0f

    // Per-face skin-luminance reference (EMA, capture thread only). The brow
    // hair-gate and the contour/under-eye skin gates scale by this so they track
    // the actual skin lightness instead of fixed constants that over-darken /
    // under-apply on darker (or very light) skin. <0 until first sampled; the 0.68
    // fallback reproduces the legacy hardcoded thresholds (no regression).
    private var skinLumaEma = -1f

    // Lip occlusion gate state (see [lipOcclusionGate]): the lip-vs-skin chromaticity offset
    // learned while the lips are visible, and the smoothed 0..1 visibility it drives.
    private var lipBaseDr = 0f
    private var lipBaseDg = 0f
    private var lipBaseOk = false
    private var lipVis = 1f

    // Per-frame counter (capture thread only) driving the animated eyeshadow
    // shimmer twinkle. Incremented once per draw(); wrapped to keep the sin()
    // argument small. Mirrors the CpuEffects grain frame counter.
    private var frameCounter = 0

    fun hasActiveEffect(): Boolean =
        eyeColor != null || lipstick != null || eyeshadow != null || blush != null ||
            brows != null || eyeliner != null || contour > 0f || highlight > 0f ||
            teethWhitening > 0f || eyeBrightening > 0f || underEyeBrightening > 0f ||
            (glasses && glassesBmp != null) ||
            (crown && (crownBmp != null || crownModel != null)) ||
            (catEars && catEarsBmp != null) ||
            (sunglasses && (sunglassesBmp != null || sunglassesModel != null)) ||
            (flowerCrown && flowerCrownBmp != null) ||
            (partyHat && (partyHatBmp != null || partyHatModel != null)) || (bunnyEars && bunnyEarsBmp != null) ||
            (mustache && mustacheBmp != null) || (halo && haloBmp != null) ||
            MAKEUP_DEBUG_GRID // B.3: the grid must render with no product active

    /**
     * True when a bitmap accessory (or the debug grid) is on.
     *
     * [GlMakeup] draws products, not bitmaps — it has no accessory pass at all. So a
     * frame carrying one MUST go to the CPU path, and the fast path's gate has to ask
     * this rather than reading `doFace` as though it meant "makeup". It does not: it
     * means "something wants the face", and cat ears want the face.
     */
    fun hasAccessory(): Boolean =
        (glasses && glassesBmp != null) ||
            (crown && crownBmp != null && !crownModelUsable()) ||
            (catEars && catEarsBmp != null) ||
            (sunglasses && sunglassesBmp != null && !gogglesModelUsable()) ||
            (flowerCrown && flowerCrownBmp != null) ||
            (partyHat && partyHatBmp != null && !partyHatModelUsable()) || (bunnyEars && bunnyEarsBmp != null) ||
            (mustache && mustacheBmp != null) || (halo && haloBmp != null) ||
            MAKEUP_DEBUG_GRID

    /** (Bring-up) Per-effect EMA, milliseconds; see the timing block in [draw]. */
    private val effectMs = DoubleArray(9)

    private fun mark(slot: Int, t0: Long): Long {
        val now = System.nanoTime()
        effectMs[slot] += ((now - t0) / 1e6 - effectMs[slot]) * 0.1
        return now
    }

    /** One line naming which overlay owns the frame. */
    fun effectReport(): String =
        ("contour/hl %.1f shadow %.1f liner %.1f brows %.1f blush %.1f " +
            "lips %.1f lens %.1f teeth %.1f eyes %.1f")
            .format(
                        java.util.Locale.ROOT,
                effectMs[0], effectMs[1], effectMs[2], effectMs[3], effectMs[4],
                effectMs[5], effectMs[6], effectMs[7], effectMs[8],
            )

    /** Draws active overlays into [rgb] (packed 0xRRGGBB) using [snap]. */
    fun draw(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot) {
        // Advance the shimmer clock first — before any early return — so a momentary
        // track loss doesn't freeze the twinkle and make it stutter on re-acquire.
        frameCounter = (frameCounter + 1) % 100000
        if (snap.count < 478) return
        // #98 Snapshot the nine @Volatile accessory flag/bitmap pairs ONCE, up front — the
        // anyAccessory gate and drawAccessories both read this snapshot, never the fields,
        // so a setEffects landing mid-frame can't composite old and new accessories together.
        val acc = AccessorySnap(
            if (glasses) glassesBmp else null,
            if (crown && !crown3dOn()) crownBmp else null,
            if (catEars) catEarsBmp else null,
            if (sunglasses && !goggles3dOn()) sunglassesBmp else null,
            if (flowerCrown) flowerCrownBmp else null,
            if (partyHat && !partyHat3dOn()) partyHatBmp else null,
            if (bunnyEars) bunnyEarsBmp else null,
            if (mustache) mustacheBmp else null,
            if (halo) haloBmp else null,
        )
        ensure(w, h)
        fw = w.toFloat(); fh = h.toFloat()
        // Face width for the mask-EMA motion gate (1.1).
        run {
            val l = pt(snap, 234); val r = pt(snap, 454)
            faceWpx = hypot((r.x - l.x).toDouble(), (r.y - l.y).toDouble()).toFloat()
        }

        // Fade overlay strength by the track confidence so a momentary loss eases
        // the makeup out (the snapshot coasts on the last good landmarks), and by an
        // extreme-head-pose gate so makeup fades at big turn/nod angles where the
        // landmark masks smear (sign-robust — uses yaw/pitch magnitude only).
        var cf = snap.confidence
        if (snap.hasPose) {
            cf *= (1f - smoothstep(50f, 75f, abs(snap.headYaw))) *
                (1f - smoothstep(40f, 65f, abs(snap.headPitch)))
        }
        if (cf <= 0f) return
        // (Bring-up) The three geometric gates that replaced dead blendshape gates, so the
        // thresholds can be read off a real face instead of guessed at. Flip on from the
        // diagnostics screen, hold a closed mouth / turn your head, read logcat.
        if (MAKEUP_DEBUG_GATES && frameCounter % 15 == 0) {
            android.util.Log.i(
                "FaceEffects",
                "gates yaw=%.1f jawGeo=%.4f eyeVis0=%.2f eyeVis1=%.2f cf=%.2f".format(
                        java.util.Locale.ROOT,
                    snap.headYaw, jawOpenGeo(snap),
                    eyeVisibleGate(snap, EAR_0, EAR_1), eyeVisibleGate(snap, EAR_1, EAR_0), cf,
                ),
            )
        }

        // Sample the face's skin lightness so the luminance gates below adapt to it.
        updateSkinLuma(rgb, w, h, snap)

        // Sculpt first (base dodge/burn), then makeup layers composite over it.
        // Batch E: product tints are graded through the active LUT (gradedTint —
        // set by the processor to CpuEffects.gradeTint) so pigments harmonize
        // with the scene grade: makeup draws AFTER gradeRgb, so a stylized LUT
        // (noir, teal-orange) otherwise never touches product chroma and
        // saturated lips/shadow read pasted-on over the graded frame.
        // (Bring-up) Per-effect timing. The overlay total measured 60.6 ms with a full
        // look applied — 44% of the frame and the largest single cost left — but the
        // total says nothing about WHICH of eleven effects owns it, and porting the
        // wrong one to the GPU first would be a week spent on the cheap half.
        var t0 = System.nanoTime()
        if (contour > 0f) drawContour(rgb, w, h, snap, contour * cf)
        if (highlight > 0f) drawHighlight(rgb, w, h, snap, highlight * cf)
        t0 = mark(0, t0)
        eyeshadow?.let { drawEyeshadow(rgb, w, h, snap, gradedTint(it), eyeshadowOpacity * cf) }
        t0 = mark(1, t0)
        eyeliner?.let { drawEyeliner(rgb, w, h, snap, gradedTint(it), eyelinerOpacity * cf) }
        t0 = mark(2, t0)
        brows?.let { drawBrows(rgb, w, h, snap, gradedTint(it), browOpacity * cf) }
        t0 = mark(3, t0)
        blush?.let { drawBlush(rgb, w, h, snap, gradedTint(it), blushOpacity * cf) }
        t0 = mark(4, t0)
        lipstick?.let { drawLips(rgb, w, h, snap, gradedTint(it), lipstickOpacity * cf) }
        t0 = mark(5, t0)
        eyeColor?.let { drawEyeColor(rgb, w, h, snap, gradedTint(it), eyeColorOpacity * cf) }
        t0 = mark(6, t0)
        if (teethWhitening > 0f) drawTeethWhiten(rgb, w, h, snap, teethWhitening * cf)
        t0 = mark(7, t0)
        if (eyeBrightening > 0f) drawEyeBrighten(rgb, w, h, snap, eyeBrightening * cf)
        if (underEyeBrightening > 0f) drawUnderEye(rgb, w, h, snap, underEyeBrightening * cf)
        t0 = mark(8, t0)

        // B.3 debug grid: the UV checker warped by the live mesh — the on-device
        // shape-correctness check (diagnostics overlay; plain sRGB alpha-over).
        if (MAKEUP_DEBUG_GRID) drawDebugGrid(rgb, w, h, snap)

        if (acc.any) {
            drawAccessories(rgb, w, h, snap, acc, cf)
        } else if (bitmap != null) {
            releaseAccScratch() // #54 no accessory this frame — drop the ~2·w·h scratch
        }
    }

    /**
     * Mirrors the whole makeup state into [GlMakeup.Params] — the GPU path's single
     * source of truth, exactly as `pushGlParams` is for the colour grade.
     *
     * Not an optimisation target. A field left unfilled here is a product that works on
     * the CPU and silently does nothing on the GPU, which is the one failure mode a
     * fast path must never have: the two paths must differ in cost, never in result.
     *
     * Strengths leave here ALREADY multiplied by the confidence/pose fade, because that
     * fade is not a property of the product — it is a property of how much the tracker
     * can be trusted this frame, and the shader has no business knowing about it.
     *
     * Returns false when nothing would be drawn, so the caller can skip the passes
     * entirely and hand the graded frame straight on.
     */
    private var glLipLogCount = 0

    fun fillGlParams(
        out: GlMakeup.Params,
        w: Int,
        h: Int,
        snap: FaceSnapshot,
        /**
         * Colours read back from the GRADED frame at the points [glProbePoints] asked
         * for, in that exact order, or null when no probe ran.
         *
         * They must come from the graded frame, not the camera's. Every gate below is a
         * threshold the shader compares against a graded pixel; measuring the threshold
         * on the ungraded image compares two different pictures, and since the grade
         * lifts luma, every lip pixel then clears the gloss threshold and takes the full
         * screen-add. That is what put a solid white lower lip on the owner's face.
         */
        probe: IntArray?,
        probeCount: Int = 0,
    ): Boolean {
        if (snap.count < 478) return false
        fw = w.toFloat(); fh = h.toFloat()
        var cf = snap.confidence
        if (snap.hasPose) {
            cf *= (1f - smoothstep(50f, 75f, abs(snap.headYaw))) *
                (1f - smoothstep(40f, 65f, abs(snap.headPitch)))
        }
        if (cf <= 0f) return false

        // The skin reference drives eyeshadow's multiply-vs-soft-light choice. On the GPU
        // path there is no decoded frame to sample, so the EMA simply holds its last value
        // (or the 0.68 neutral) — it moves with the lighting, not with the frame, and a
        // lighting change that would flip the operator is far slower than the EMA anyway.
        val haveProbe = probe != null && probeCount >= PROBE_TOTAL
        if (haveProbe) {
            var sum = 0f; var n = 0
            for (i in 0 until SKIN_SAMPLE.size) {
                val y = lumOfPacked(probe!![PROBE_SKIN + i])
                if (y <= 0.04f || y >= 0.99f) continue
                sum += y; n++
            }
            if (n >= 3) {
                val m = sum / n
                skinLumaEma = if (skinLumaEma <= 0f) m else skinLumaEma * 0.85f + m * 0.15f
            }
        }
        out.skinRef = skinRef()

        out.contour = contour * cf
        out.highlight = highlight * cf
        out.contourTex = contourTex
        out.highlightTex = highlightTex

        val sh = eyeshadow
        out.shadowOp = if (sh != null) eyeshadowOpacity * cf else 0f
        out.shadow1 = if (sh != null) gradedTint(sh) else 0
        out.shadow2 = eyeshadowColor2?.let { gradedTint(it) } ?: 0
        out.shadowTex = eyeshadowTex

        val bl = blush
        out.blushOp = if (bl != null) blushOpacity * cf else 0f
        out.blushTint = if (bl != null) gradedTint(bl) else 0
        out.blushTex = blushTex

        val br = brows
        out.browOp = if (br != null) browOpacity * cf else 0f
        out.browTint = if (br != null) gradedTint(br) else 0
        out.browTex = browTex

        val li = eyeliner
        out.linerOp = if (li != null) eyelinerOpacity * cf else 0f
        out.linerTint = if (li != null) gradedTint(li) else 0

        val lp = lipstick
        out.lipOp = if (lp != null) lipstickOpacity * cf else 0f
        out.lipTint = if (lp != null) gradedTint(lp) else 0
        out.lipTex = lipTexForStyle()
        out.lipMatteK = if (lipFinish == "matte") 0.7f else 1f
        out.lipGlossK = if (lipFinish == "matte") 0f else 0.35f

        // Eyeliner is vector geometry, not a product map, so the GPU needs the stroke
        // itself. Built by the SAME function the CPU stroke uses, once per eye.
        out.linerCount0 = 0
        out.linerCount1 = 0
        if (out.linerOp > 0f) {
            val opL = out.linerOp
            out.linerCount0 = copyLiner(
                out.linerX0, out.linerY0, out.linerW0,
                buildLinerCenterline(snap, opL * eyeVisibleGate(snap, EAR_0, EAR_1),
                    LASH_UP_0, EYE_RING_0, EAR_0, snap.blinkRight),
            )
            out.linerGate0 = linerGate
            out.linerCount1 = copyLiner(
                out.linerX1, out.linerY1, out.linerW1,
                buildLinerCenterline(snap, opL * eyeVisibleGate(snap, EAR_1, EAR_0),
                    LASH_UP_1, EYE_RING_1, EAR_1, snap.blinkLeft),
            )
            out.linerGate1 = linerGate
        }

        // Aperture effects: everything that lives inside the eye opening or the mouth,
        // where the canonical mesh has no triangles by design. These are described to the
        // shader as plain geometry — two iris discs and two ellipses — with the gates
        // already resolved here, using the same helpers the CPU pass calls.
        fillIris(out, snap, 0, IRIS0_CENTER, IRIS0_RING, EAR_0, EAR_1, snap.blinkRight)
        fillIris(out, snap, 1, IRIS1_CENTER, IRIS1_RING, EAR_1, EAR_0, snap.blinkLeft)
        val ec = eyeColor
        out.eyeColorTint = if (ec != null) gradedTint(ec) else 0
        val ecOp = if (ec != null) eyeColorOpacity * cf else 0f
        out.eyeColorOp0 *= ecOp
        out.eyeColorOp1 *= ecOp
        out.scleraAmt0 *= eyeBrightening * cf
        out.scleraAmt1 *= eyeBrightening * cf

        out.teethAmt = teethWhitening * cf * (
            if (snap.hasBlend) smoothstep(JAW_TEETH_LO, JAW_TEETH_HI, snap.jawOpen)
            else smoothstep(JAW_TEETH_GEO_LO, JAW_TEETH_GEO_HI, jawOpenGeo(snap))
        )

        out.underEyeAmt = underEyeBrightening * cf
        if (out.underEyeAmt > 0f) {
            fillUnderEye(out, snap, 0, EYE_RING_0)
            fillUnderEye(out, snap, 1, EYE_RING_1)
        }

        // Post tail. Owned by CpuEffects (it is a colour effect, not a makeup one), so
        // the processor fills these after this call — see pushGlMakeupPost.

        // Region statistics the shader cannot measure for itself. Sampled from landmarks
        // rather than rasterized: a handful of points inside the region gives the same
        // mean and the same rough percentile split as a full histogram would, at a cost
        // that does not scale with how close the face is to the camera.
        if (haveProbe) {
            if (out.lipOp > 0f) {
                lipStatsFromProbe(out, probe!!)
                if (LIP_OCCLUSION_GATE) out.lipOp *= lipOcclusionGate(out, probe)
            }
            if (out.browOp > 0f) browBandFromProbe(out, probe!!)
        }
        // (Bring-up) The lipstick's three inputs, so a lip that comes out wrong on device can
        // be told apart: a wrong tint, a wrong measured lip colour, or a faded strength.
        if (FaceLandmarks.DEBUG_LATENCY && out.lipOp > 0f && ++glLipLogCount % 60 == 0) {
            android.util.Log.i(
                "FaceEffects",
                "lip tint=#%06x mu=(%.2f,%.2f,%.2f) op=%.2f cf=%.2f probe=%s finish=%s".format(
                    java.util.Locale.ROOT, out.lipTint and 0xFFFFFF,
                    out.lipMuR, out.lipMuG, out.lipMuB, out.lipOp, cf, haveProbe, lipFinish,
                ),
            )
        }

        // EVERY product the composite implements, not just the mesh ones. Leaving the
        // four aperture effects out of this line meant a session with only teeth
        // whitening — or only eye colour, or only eye brightening, or only under-eye —
        // drew nothing at all on the GPU path, while `hasActiveEffect` cheerfully told
        // the processor there was work to do. Nothing threw, nothing logged.
        return out.contour > 0f || out.highlight > 0f || out.shadowOp > 0f ||
            out.blushOp > 0f || out.browOp > 0f || out.linerOp > 0f || out.lipOp > 0f ||
            out.teethAmt > 0f || out.eyeColorOp0 > 0f || out.eyeColorOp1 > 0f ||
            out.scleraAmt0 > 0f || out.scleraAmt1 > 0f || out.underEyeAmt > 0f
    }

    /**
     * Iris disc for one eye, plus the two gates every effect inside that eye shares.
     *
     * The gates are stored on the strength fields rather than applied to a separate
     * uniform so the shader never has to know why an eye faded — only that it did.
     */
    private fun fillIris(
        out: GlMakeup.Params, snap: FaceSnapshot, slot: Int,
        center: Int, ring: IntArray, ear: IntArray, otherEar: IntArray, blink: Float,
    ) {
        val cpt = pt(snap, center)
        var r = 0f
        for (id in ring) {
            val e = pt(snap, id)
            r += hypot((e.x - cpt.x).toDouble(), (e.y - cpt.y).toDouble()).toFloat()
        }
        r /= ring.size
        val gate = eyeOpenGate(snap, ear, blink) * eyeVisibleGate(snap, ear, otherEar)
        val ok = r >= 2f && gate > 0f
        out.iris[3 * slot] = cpt.x
        out.iris[3 * slot + 1] = cpt.y
        out.iris[3 * slot + 2] = if (ok) r else 0f
        if (slot == 0) { out.eyeColorOp0 = gate; out.scleraAmt0 = gate }
        else { out.eyeColorOp1 = gate; out.scleraAmt1 = gate }
    }

    /**
     * The under-eye ellipse, in the FACE's frame rather than the image's.
     *
     * Built off the temple line so the patch stays under the eye when the head tilts, and
     * the "down" direction is disambiguated against the chin rather than assumed — a
     * mirrored camera would otherwise put the brightening on the eyelid.
     */
    private fun fillUnderEye(out: GlMakeup.Params, snap: FaceSnapshot, slot: Int, eyeRing: IntArray) {
        val c = centroidOf(snap, eyeRing)
        val l = pt(snap, 234); val rr = pt(snap, 454)
        val ang = Math.atan2((rr.y - l.y).toDouble(), (rr.x - l.x).toDouble())
        val ca = Math.cos(ang).toFloat(); val sa = Math.sin(ang).toFloat()
        var uMin = Float.MAX_VALUE; var uMax = -Float.MAX_VALUE
        var vMin = Float.MAX_VALUE; var vMax = -Float.MAX_VALUE
        for (id in eyeRing) {
            val p = pt(snap, id)
            val ox = p.x - c.x; val oy = p.y - c.y
            val u = ox * ca + oy * sa
            val v = -ox * sa + oy * ca
            if (u < uMin) uMin = u; if (u > uMax) uMax = u
            if (v < vMin) vMin = v; if (v > vMax) vMax = v
        }
        val ew = uMax - uMin
        val base = 6 * slot
        if (ew < 4f) { out.underEye[base + 2] = 0f; return }
        var off = (vMax - vMin) * 0.5f + ew * 0.30f
        val chin = pt(snap, 152)
        val chinV = -(chin.x - c.x) * sa + (chin.y - c.y) * ca
        if (chinV < 0f) off = -off
        out.underEye[base] = c.x - sa * off
        out.underEye[base + 1] = c.y + ca * off
        out.underEye[base + 2] = ew * 0.55f
        out.underEye[base + 3] = ew * 0.38f
        out.underEye[base + 4] = ca
        out.underEye[base + 5] = sa
    }

    /** Copies the just-built centreline out of the shared scratch. Returns [n]. */
    private fun copyLiner(x: FloatArray, y: FloatArray, hw: FloatArray, n: Int): Int {
        if (n <= 0) return 0
        System.arraycopy(sdfX, 0, x, 0, n)
        System.arraycopy(sdfY, 0, y, 0, n)
        System.arraycopy(sdfW, 0, hw, 0, n)
        return n
    }

    /**
     * Mean lip colour, and the luma window the gloss ramp keys off.
     *
     * The lipstick carries each pixel's deviation from this mean across to the new
     * pigment — that is what preserves the lip's own light and shade instead of flooding
     * it with flat colour — so the mean has to be the LIP's, not the face's.
     */
    /**
     * The points the GPU path needs read back, in a FIXED order the readers below index
     * into: skin reference, then the lip span, then brow hair, then the skin above it.
     *
     * Normalized landmark coordinates, y-down — [GlMakeup.probe] does the flip.
     * Returns how many it wrote.
     */
    fun glProbePoints(snap: FaceSnapshot, dst: FloatArray): Int {
        var n = 0
        val cap = dst.size / 2
        // Guarded, though the four tables below currently sum to 90 against a 96 budget.
        // They are edited independently of that budget, and one landmark too many would
        // throw from inside the GL block — which latches the whole session onto the CPU
        // path and leaks the frame's textures on the way out. A silent clamp is the wrong
        // failure too, so the count is returned short and the caller's PROBE_TOTAL check
        // rejects it.
        fun put(x: Float, y: Float) {
            if (n >= cap) return
            dst[2 * n] = x; dst[2 * n + 1] = y; n++
        }
        for (id in SKIN_SAMPLE) put(snap.xy[2 * id], snap.xy[2 * id + 1])
        var k = 0
        while (k < LIP_PAIRS.size) {
            val a0 = LIP_PAIRS[k]; val b0 = LIP_PAIRS[k + 1]; k += 2
            for (f in LIP_SPAN) {
                put(
                    snap.xy[2 * a0] + (snap.xy[2 * b0] - snap.xy[2 * a0]) * f,
                    snap.xy[2 * a0 + 1] + (snap.xy[2 * b0 + 1] - snap.xy[2 * a0 + 1]) * f,
                )
            }
        }
        for (id in BROW_HAIR_SAMPLE) put(snap.xy[2 * id], snap.xy[2 * id + 1])
        for (id in BROW_SKIN_SAMPLE) put(snap.xy[2 * id], snap.xy[2 * id + 1])
        return n
    }

    private fun lumOfPacked(c: Int): Float = lum(
        ((c ushr 16) and 0xFF) / 255f, ((c ushr 8) and 0xFF) / 255f, (c and 0xFF) / 255f,
    )

    /**
     * Lip mean and gloss band, from the probed GRADED pixels.
     *
     * TRIMMED. Lips are a thin band bordered by skin above and, on a bearded face, by
     * hair on every side; a landmark a pixel off lands on hair, and hair is far darker
     * than any lip. Dropping the darkest quarter removes those samples without needing to
     * know which ones they were — an untrimmed mean is dragged down, and the transfer
     * then subtracts too dark a mean from every lip pixel and drives the bright half of
     * the lower lip past white.
     */
    private fun lipStatsFromProbe(out: GlMakeup.Params, probe: IntArray) {
        var n = 0
        for (i in 0 until LIP_COUNT) {
            val c = probe[PROBE_LIP + i]
            lipR[n] = ((c ushr 16) and 0xFF) / 255f
            lipG[n] = ((c ushr 8) and 0xFF) / 255f
            lipB[n] = (c and 0xFF) / 255f
            lipY[n] = lum(lipR[n], lipG[n], lipB[n])
            n++
        }
        if (n < 6) return
        val idx = (0 until n).sortedBy { lipY[it] }
        val lo = n / 4
        var sr = 0f; var sg = 0f; var sb = 0f
        for (i in lo until n) { sr += lipR[idx[i]]; sg += lipG[idx[i]]; sb += lipB[idx[i]] }
        val m = (n - lo).toFloat()
        out.lipMuR = sr / m; out.lipMuG = sg / m; out.lipMuB = sb / m
        // Only the genuinely specular part of the lip should lift, so the band sits high
        // in the region's own range — the same 70th/95th percentiles the CPU takes over a
        // full histogram, read off the trimmed sample set.
        out.lipGlossT0 = lipY[idx[lo + ((n - lo) * 70) / 100]]
        out.lipGlossT1 = maxOf(
            lipY[idx[minOf(n - 1, lo + ((n - lo) * 95) / 100)]], out.lipGlossT0 + 0.03f,
        )
    }

    /**
     * 0..1 — how much of the lipstick to show, so it is not painted onto whatever covers the
     * lips (a palm, a finger, a mug). The landmark mesh cannot tell: with a hand over the
     * mouth it still fits a lip shape, onto the hand.
     *
     * The tell is colour. Lips are redder than the skin around them; skin-coloured cover is
     * not. So each frame takes the lip mean (already trimmed in [lipStatsFromProbe]) minus the
     * mean of the face-skin probes, in chromaticity (r, g) so lighting level cancels, and
     * compares it with the same offset learned while the lips were visible. A covered mouth
     * collapses that offset toward zero.
     *
     * Self-calibrating, because lips differ: nothing is hidden until an offset has been
     * learned, and a face whose lips are close to its own skin tone (offset below
     * [LIP_OCC_MIN_CONTRAST]) is never gated — colour cannot tell its lips from a hand, and
     * hiding its lipstick at random would be worse than the occlusion bleed.
     *
     * Hides fast, restores slower, so one noisy frame cannot flicker the lipstick.
     * GPU path only: it reads the probe, which the CPU path does not take.
     */
    private fun lipOcclusionGate(out: GlMakeup.Params, probe: IntArray): Float {
        var sr = 0f; var sg = 0f; var sb = 0f; var n = 0
        for (i in 0 until SKIN_SAMPLE.size) {
            val c = probe[PROBE_SKIN + i]
            val r = ((c ushr 16) and 0xFF) / 255f
            val g = ((c ushr 8) and 0xFF) / 255f
            val b = (c and 0xFF) / 255f
            val y = lum(r, g, b)
            if (y <= 0.04f || y >= 0.99f) continue
            sr += r; sg += g; sb += b; n++
        }
        val skinSum = sr + sg + sb
        val lipSum = out.lipMuR + out.lipMuG + out.lipMuB
        if (n < 3 || skinSum <= 0.05f || lipSum <= 0.05f) return lipVis // no reading: hold
        val dr = out.lipMuR / lipSum - sr / skinSum
        val dg = out.lipMuG / lipSum - sg / skinSum

        val target: Float
        if (!lipBaseOk) {
            if (hypot(dr, dg) >= LIP_OCC_MIN_CONTRAST) { lipBaseDr = dr; lipBaseDg = dg; lipBaseOk = true }
            target = 1f
        } else {
            val baseMag = hypot(lipBaseDr, lipBaseDg)
            if (baseMag < LIP_OCC_MIN_CONTRAST) {
                target = 1f
            } else {
                // How far the lip colour has moved from "my lips", as a fraction of how far
                // my lips sit from my skin: ~0 for lips, ~1 once it has fallen to skin.
                val moved = hypot(dr - lipBaseDr, dg - lipBaseDg) / baseMag
                if (moved < LIP_OCC_ADAPT) { // clearly lips: follow slow lighting drift
                    lipBaseDr += (dr - lipBaseDr) * LIP_OCC_DRIFT
                    lipBaseDg += (dg - lipBaseDg) * LIP_OCC_DRIFT
                }
                target = 1f - smoothstep(LIP_OCC_LO, LIP_OCC_HI, moved)
            }
        }
        lipVis += (target - lipVis) * (if (target < lipVis) LIP_OCC_HIDE else LIP_OCC_SHOW)
        if (FaceLandmarks.DEBUG_LATENCY && ++glLipLogCount % 30 == 0) {
            android.util.Log.i(
                "FaceEffects",
                "lipOcc vis=%.2f target=%.2f off=(%.3f,%.3f) base=(%.3f,%.3f)".format(
                    java.util.Locale.ROOT, lipVis, target, dr, dg, lipBaseDr, lipBaseDg,
                ),
            )
        }
        return lipVis
    }

    /**
     * The luma band separating brow hair from the skin under it, from the probe.
     *
     * Measured from the two populations the gate has to tell apart — points on the ridge
     * and points on the skin just above it — so a dark brow on pale skin and a pale brow
     * on dark skin both land.
     */
    private fun browBandFromProbe(out: GlMakeup.Params, probe: IntArray) {
        var hair = 0f; var hairN = 0
        var skin = 0f; var skinN = 0
        for (i in 0 until BROW_HAIR_SAMPLE.size) {
            hair += lumOfPacked(probe[PROBE_BROW_HAIR + i]); hairN++
        }
        for (i in 0 until BROW_SKIN_SAMPLE.size) {
            skin += lumOfPacked(probe[PROBE_BROW_SKIN + i]); skinN++
        }
        if (hairN < 2 || skinN < 2) return
        val hm = hair / hairN
        val sm = skin / skinN
        if (sm - hm < 0.02f) {
            // No separation to find — blonde or grey brows, flat light, a compressed
            // grade. Reset to the neutral band rather than keeping the previous frame's,
            // which in a reused Params object can be another face's entirely, or another
            // session's: a brow gate tuned to someone else either paints the skin above
            // the brow or paints nothing at all.
            out.browP40 = 0.25f
            out.browP70 = 0.45f
            out.browMultiply = true
            return
        }
        out.browP40 = hm + (sm - hm) * 0.35f
        out.browP70 = hm + (sm - hm) * 0.80f
        out.browMultiply = lum(
            ((out.browTint ushr 16) and 0xFF) / 255f,
            ((out.browTint ushr 8) and 0xFF) / 255f,
            (out.browTint and 0xFF) / 255f,
        ) < out.browP40
    }

    /** B.3 diagnostics: renders the debug-grid texture over the full aperture-free
     *  mesh with plain sRGB alpha-over — proves the landmark→UV→triangle mapping
     *  on device (grid lines must hug lip/eye/brow contours through smile, open
     *  mouth, blink and yaw) before any realism work sits on it. MIRROR iOS. */
    private fun drawDebugGrid(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot) {
        val mesh = makeupMesh ?: return
        val tex = makeupDebugTex ?: return
        MeshRaster.project(snap.xy, w, h, meshXy)
        MeshRaster.rasterize(meshXy, mesh.uv, mesh.tris, null, w, h) { px, py, u, v ->
            val c = MeshRaster.bilinearFetchArgb(tex, u, v)
            val a = (c ushr 24) and 0xFF
            if (a > 0) {
                val pi = py * w + px
                val b = rgb[pi]
                val br = (b shr 16) and 0xFF
                val bg = (b shr 8) and 0xFF
                val bb = b and 0xFF
                val nr = br + ((((c shr 16) and 0xFF) - br) * a) / 255
                val ng = bg + ((((c shr 8) and 0xFF) - bg) * a) / 255
                val nb = bb + (((c and 0xFF) - bb) * a) / 255
                rgb[pi] = (nr shl 16) or (ng shl 8) or nb
            }
        }
    }

    private fun ensure(w: Int, h: Int) {
        if (bw == w && bh == h && maskBmp != null) return
        maskBmp?.recycle()
        maskBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        maskCanvas = Canvas(maskBmp!!)
        releaseAccScratch() // #54 stale-size accessory scratch; re-grows lazily on next use
        bw = w; bh = h
        java.util.Arrays.fill(emaValid, false) // mask EMA history invalid after a resize
    }

    /** #54 Accessory frame-copy scratch, allocated lazily on the first frame an accessory is
     *  actually enabled — a makeup-only session never pays the ~2·w·h·4 bytes (~7.4MB at
     *  720p). Released by [releaseAccScratch] as soon as no accessory is enabled. */
    private fun ensureAccScratch(w: Int, h: Int) {
        val b = bitmap
        if (b != null && b.width == w && b.height == h) return
        b?.recycle()
        bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        accCanvas = Canvas(bitmap!!)
        argb = IntArray(w * h)
    }

    private fun releaseAccScratch() {
        bitmap?.recycle(); bitmap = null; accCanvas = null
        argb = IntArray(0)
    }

    /** Normalized landmark → buffer pixel (smoothed coords, plain scale). */
    private fun pt(snap: FaceSnapshot, idx: Int): PointF =
        PointF(snap.xy[2 * idx] * fw, snap.xy[2 * idx + 1] * fh)

    // ---- shared math ------------------------------------------------------

    private fun lum(r: Float, g: Float, b: Float): Float = 0.30f * r + 0.59f * g + 0.11f * b

    /** Mean luminance of the face's skin, EMA-smoothed. Sampled from reliable
     *  mid-face landmarks against the same (graded) buffer the gates read, so the
     *  skin-tone-relative gates below stay consistent. */
    private fun updateSkinLuma(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot) {
        var sum = 0f; var cnt = 0
        for (idx in SKIN_SAMPLE) {
            val li = 2 * idx
            if (li + 1 >= snap.xy.size) continue
            // #12 bilinear (2×2) sample at the sub-pixel landmark instead of one nearest pixel,
            // so a pore / specular fleck / sub-pixel edge can't make skinRef (which gates brows,
            // contour, blush, shimmer, under-eye) jump. Averaging four neighbours de-noises the
            // reference the 0.85 EMA then stabilizes further. MIRROR of iOS updateSkinLuma.
            val fx = snap.xy[li] * w - 0.5f; val fy = snap.xy[li + 1] * h - 0.5f
            if (fx < -1f || fx > w.toFloat() || fy < -1f || fy > h.toFloat()) continue
            val x0 = floor(fx).toInt(); val y0 = floor(fy).toInt()
            val tx = fx - x0; val ty = fy - y0
            val yTop = lumAt(rgb, w, h, x0, y0) + (lumAt(rgb, w, h, x0 + 1, y0) - lumAt(rgb, w, h, x0, y0)) * tx
            val yBot = lumAt(rgb, w, h, x0, y0 + 1) + (lumAt(rgb, w, h, x0 + 1, y0 + 1) - lumAt(rgb, w, h, x0, y0 + 1)) * tx
            val y = yTop + (yBot - yTop) * ty
            if (y < 0.04f || y > 0.99f) continue
            sum += y; cnt++
        }
        if (cnt < 3) return
        val m = sum / cnt
        skinLumaEma = if (skinLumaEma < 0f) m else skinLumaEma * 0.85f + m * 0.15f
    }

    /** Luma of the (clamped) pixel at [x],[y] — the bilinear corner fetch for [updateSkinLuma]. */
    private fun lumAt(rgb: IntArray, w: Int, h: Int, x: Int, y: Int): Float {
        val xx = x.coerceIn(0, w - 1); val yy = y.coerceIn(0, h - 1)
        val c = rgb[yy * w + xx]
        return lum(((c ushr 16) and 0xFF) / 255f, ((c ushr 8) and 0xFF) / 255f, (c and 0xFF) / 255f)
    }

    /** Skin-luminance reference for the relative gates; the 0.68 fallback makes the
     *  scaled thresholds match the original hardcoded constants. */
    private fun skinRef(): Float = if (skinLumaEma > 0f) skinLumaEma else 0.68f

    /** Light-aware opacity factor (1 → ~0.7): thins makeup over the face's own
     *  catch-lights (pixels brighter than the skin reference) so highlights read
     *  through the pigment instead of being painted flat (cheap relighting). On/below
     *  the skin tone it's 1, so flat-lit faces are unchanged.
     *  #45: the old [ref*1.05, ref*1.45] window with a 0.4 floor sat squarely in the
     *  DIFFUSE range on deeper skin (ref≈0.25 → band 0.26–0.36), so lighter-than-skin
     *  lips/lids (physiologically common) were thinned up to 60% — a systematic
     *  demographic bias. Now the floor is 0.7 (thin at most 30%) and the threshold is
     *  region-local when the caller measured one: max(ref*1.15, [regionP85]), where
     *  regionP85 is the region's approximate 85th-percentile luma (see [maskP85]), so
     *  only the region's own bright outliers — actual catch-lights — are thinned.
     *  Callers that pass no P85 (<0) keep the skin-relative floor. MIRROR of iOS. */
    private fun lightThin(y: Float, regionP85: Float = -1f): Float {
        val ref = skinRef()
        val lo = maxOf(ref * 1.15f, regionP85)
        return 1f - 0.3f * smoothstep(lo, lo + ref * 0.40f, y)
    }

    /** #44/R4 Face-relative geometry: radii/feathers/stroke widths that must track the
     *  FACE scale by [faceWpx] (the 234↔454 cheek width, set each [draw]) instead of the
     *  frame width. kFace = 2·kFrame keeps typical selfie framing (face ≈ half the frame
     *  wide) pixel-identical while small/distant faces stop getting quarter-face blush
     *  discs and eye-sized corner dabs. Falls back to the legacy fw basis if faceWpx is
     *  unset. Existing floors (maxOf / +constant) stay at every call site. MIRROR of iOS. */
    private fun faceScale(kFace: Float, kFrame: Float): Float =
        if (faceWpx > 0f) faceWpx * kFace else fw * kFrame

    private fun clamp01(v: Float): Float = if (v < 0f) 0f else if (v > 1f) 1f else v

    private fun to8(v: Float): Int {
        val i = (v * 255f + 0.5f).toInt()
        return if (i < 0) 0 else if (i > 255) 255 else i
    }

    /** Hermite smoothstep; supports e0>e1 (decreasing) for inside/outside ramps. */
    private fun smoothstep(e0: Float, e1: Float, x: Float): Float {
        if (e0 == e1) return if (x < e0) 0f else 1f
        val t = ((x - e0) / (e1 - e0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun softLight(a: Float, b: Float): Float =
        if (b < 0.5f) 2f * a * b + a * a * (1f - 2f * b)
        else sqrt(a) * (2f * b - 1f) + 2f * a * (1f - b)

    // ---- linear-light compositing (2.1) -----------------------------------
    // Makeup blends are physically a light interaction, but the buffer is sRGB
    // (gamma-encoded). Running Soft-Light/Multiply/screen/Color directly on the
    // encoded bytes darkens/dirties mid-tone composites. When [LINEAR_BLEND] is on
    // the composite operators decode to linear light (Rec.709 luma for the Color
    // blend), blend + alpha-lerp there, then re-encode. DEFAULT OFF: it shifts every
    // product and REQUIRES on-device re-tuning of the per-product opacities. MIRROR
    // of iOS — keep the transfer constants and Rec.709 weights identical.

    private fun lum709(r: Float, g: Float, b: Float): Float = 0.2126f * r + 0.7152f * g + 0.0722f * b

    /** Rec.601 (sRGB working space) or Rec.709 (linear working space) luma. */
    private fun lumOf(r: Float, g: Float, b: Float, linear: Boolean): Float =
        if (linear) lum709(r, g, b) else lum(r, g, b)

    /** sRGB(0..1) → linear-light, exact IEC 61966-2-1 transfer (table builder). */
    private fun s2lExact(v: Float): Float {
        val c = clamp01(v)
        return if (c <= 0.04045f) c / 12.92f
        else Math.pow(((c + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()
    }

    /** linear-light → sRGB(0..1), exact transfer (table builder). */
    private fun l2sExact(v: Float): Float {
        val c = clamp01(v)
        return if (c <= 0.0031308f) c * 12.92f
        else (1.055f * Math.pow(c.toDouble(), 1.0 / 2.4).toFloat() - 0.055f)
    }

    // 12-bit quantized sRGB↔linear tables — drop-in fast path for the exact transfer
    // (≤1 LSB after byte rounding; replaces per-pixel pow). Index = round(v·4096).
    // MIRROR of iOS — quantization convention must stay identical.
    private val s2lTab = FloatArray(4097) { i -> s2lExact(i / 4096f) }
    private val l2sTab = FloatArray(4097) { i -> l2sExact(i / 4096f) }

    private fun s2l(v: Float): Float = s2lTab[(clamp01(v) * 4096f + 0.5f).toInt()]
    private fun l2s(v: Float): Float = l2sTab[(clamp01(v) * 4096f + 0.5f).toInt()]

    /** Soft-Light pigment [p] over base [b] at coverage [a]; linear when [LINEAR_BLEND]. */
    private fun cSoftLight(b: Float, p: Float, a: Float): Float =
        if (LINEAR_BLEND) { val lb = s2l(b); l2s(lb + (softLight(lb, s2l(p)) - lb) * a) }
        else b + (softLight(b, p) - b) * a

    /** Multiply pigment [p] over base [b] at coverage [a]; linear when [LINEAR_BLEND]. */
    private fun cMultiply(b: Float, p: Float, a: Float): Float =
        if (LINEAR_BLEND) { val lb = s2l(b); l2s(lb + (lb * s2l(p) - lb) * a) }
        else b + (b * p - b) * a

    /** [cMultiply] with the product colour pre-converted into whatever space the blend
     *  actually works in — linear when [LINEAR_BLEND], sRGB otherwise. Same arithmetic and
     *  same result; it only lifts a per-pixel table lookup of a per-call constant out of
     *  the loop. Callers must hoist with the matching `if (LINEAR_BLEND) s2l(p) else p`. */
    private fun cMultiplyLin(b: Float, p: Float, a: Float): Float =
        if (LINEAR_BLEND) { val lb = s2l(b); l2s(lb + (lb * p - lb) * a) }
        else b + (b * p - b) * a

    /** Screen-add highlight amount [g] (0..1) onto [b]; linear when [LINEAR_BLEND]. */
    private fun cScreenAdd(b: Float, g: Float): Float =
        if (LINEAR_BLEND) { val lb = s2l(b); l2s(lb + g * (1f - lb)) }
        else b + g * (1f - b)

    /** Cheap integer hash → [0,1) for the eyeshadow flake field. Bit-identical to
     *  the iOS UInt32 mirror (Kotlin Int wraps silently; `ushr` is logical). */
    private fun hash01(cx: Int, cy: Int, salt: Int): Float {
        var n = (cx * 1973 + cy * 9277 + salt * 26699) and 0x7fffffff
        n = (n xor (n ushr 13)) * 1274126177
        n = n xor (n ushr 16)
        return ((n ushr 8) and 0xFFFF) / 65536f
    }

    /** Smoothstep-weighted bilinear value noise over the integer [hash01] lattice (salt 7).
     *  The continuous bilerp + the material multiplier are parity-locked; the lattice hash is
     *  the shared shimmer hash. MIRROR of iOS. */
    private fun valNoise(x: Float, y: Float): Float {
        val x0 = floor(x).toInt(); val y0 = floor(y).toInt()
        val fx = x - x0; val fy = y - y0
        val sx = fx * fx * (3f - 2f * fx); val sy = fy * fy * (3f - 2f * fy)
        val n00 = hash01(x0, y0, 7); val n10 = hash01(x0 + 1, y0, 7)
        val n01 = hash01(x0, y0 + 1, 7); val n11 = hash01(x0 + 1, y0 + 1, 7)
        val a = n00 + (n10 - n00) * sx; val b = n01 + (n11 - n01) * sx
        return a + (b - a) * sy
    }

    /** Box-UV procedural eyeshadow material (2.3 bootstrap): a subtle lid-anchored powder
     *  texture sampled in lid-local UV. Returns a pigment-density multiplier ~1.0. **Swap point:**
     *  replace this body with an authored canonical-UV texture fetch (sample a PNG at u,v) to get
     *  designer materials. MIRROR of iOS. */
    private fun sampleEyeMaterial(u: Float, v: Float): Float {
        // Two octaves (2026-07-05 round-2): the single-octave lattice read as smooth
        // blotches, not pressed powder. The second octave adds fine grain; offsets
        // decorrelate the lattices. Weights sum to 1 so the [0,1] range is preserved.
        // MIRROR of iOS byte-for-byte (shared hash lattice).
        val n = 0.65f * valNoise(u * EYE_MATERIAL_FREQ, v * EYE_MATERIAL_FREQ) +
            0.35f * valNoise(u * EYE_MATERIAL_FREQ * 2.7f + 11.3f, v * EYE_MATERIAL_FREQ * 2.7f + 7.1f)
        return (1f + EYE_MATERIAL_W * (n - 0.5f) * 2f).coerceAtLeast(0f)
    }

    /** Bin-center luma at cumulative [frac] of a luma histogram (2.6 tone-even percentile). */
    private fun percentile(hist: IntArray, total: Int, frac: Float): Float {
        val target = frac * total
        var cum = 0
        for (i in hist.indices) { cum += hist[i]; if (cum >= target) return (i + 0.5f) / hist.size }
        return 1f
    }

    /** Canonical-target remap of [y] from [pLo,pHi] → [tLo,tHi], clamped (2.6). MIRROR of iOS +
     *  the [toneEvenMap] parity contract. */
    private fun toneEvenMap(y: Float, pLo: Float, pHi: Float, tLo: Float, tHi: Float): Float {
        if (pHi - pLo < 1e-3f) return y
        val t = ((y - pLo) / (pHi - pLo)).coerceIn(0f, 1f)
        return tLo + t * (tHi - tLo)
    }

    /** Per-pixel luma scale toward the evened target, blended by [w] (2.6). MIRROR of iOS. */
    private fun toneEvenScale(y: Float, pLo: Float, pHi: Float, tLo: Float, tHi: Float, w: Float): Float {
        if (y < 1e-3f) return 1f
        val s = toneEvenMap(y, pLo, pHi, tLo, tHi) / y
        return 1f + (s - 1f) * w
    }

    /** W3C "Color" blend: set [c] to luminance [l], keeping its hue+saturation. */
    private fun setLum(c: FloatArray, l: Float, linear: Boolean = false) {
        val d = l - lumOf(c[0], c[1], c[2], linear)
        c[0] += d; c[1] += d; c[2] += d
        // ClipColor — pull back into [0,1] without changing hue/luminance.
        val cl = lumOf(c[0], c[1], c[2], linear)
        val n = minOf(c[0], c[1], c[2])
        val x = maxOf(c[0], c[1], c[2])
        if (n < 0f) {
            val den = cl - n
            if (den > 1e-6f) {
                c[0] = cl + (c[0] - cl) * cl / den
                c[1] = cl + (c[1] - cl) * cl / den
                c[2] = cl + (c[2] - cl) * cl / den
            }
        }
        if (x > 1f) {
            val den = x - cl
            if (den > 1e-6f) {
                val k = 1f - cl
                c[0] = cl + (c[0] - cl) * k / den
                c[1] = cl + (c[1] - cl) * k / den
                c[2] = cl + (c[2] - cl) * k / den
            }
        }
    }

    /** Iris saturation re-anchor (2.7): [setLum]'s ClipColor desaturates the iris on
     *  bright (catch-light) pixels and makes chroma depend on baseline luma. Restore
     *  chroma toward the target color's saturation by scaling the iso-luminance chroma
     *  vector `(c−y)` (hue-preserving). Only ever boosts (k≥1 ⇒ no regression where
     *  setLum kept saturation), bounded by [IRIS_SAT_CAP] and a [0,1] headroom guard
     *  so it never re-clips. MIRROR of iOS. */
    private fun reanchorSat(c: FloatArray, tr: Float, tg: Float, tb: Float, y: Float, linear: Boolean = false) {
        val tl = lumOf(tr, tg, tb, linear)
        val tcr = tr - tl; val tcg = tg - tl; val tcb = tb - tl
        val tChroma = sqrt(tcr * tcr + tcg * tcg + tcb * tcb)
        if (tChroma < 1e-4f) return // achromatic target → nothing to restore
        val cr = c[0] - y; val cg = c[1] - y; val cb = c[2] - y
        val cChroma = sqrt(cr * cr + cg * cg + cb * cb)
        if (cChroma < 1e-5f) return // fully gray (e.g. white catch-light) → leave it
        var k = tChroma / cChroma
        if (k < 1f) return // never reduce saturation
        k = minOf(k, IRIS_SAT_CAP)
        val cmax = maxOf(c[0], maxOf(c[1], c[2]))
        val cmin = minOf(c[0], minOf(c[1], c[2]))
        var kRoom = k
        if (cmax > y) kRoom = minOf(kRoom, (1f - y) / (cmax - y))
        if (cmin < y) kRoom = minOf(kRoom, y / (y - cmin))
        k = maxOf(1f, kRoom)
        c[0] = y + cr * k; c[1] = y + cg * k; c[2] = y + cb * k
    }

    // ---- masking ----------------------------------------------------------

    private class Bbox(val x0: Int, val y0: Int, val w: Int, val h: Int)

    /** Pixel bbox enclosing [pts] padded by [pad], clamped to the frame. */
    private fun bboxOf(pts: List<PointF>, pad: Float, w: Int, h: Int): Bbox? {
        var minx = Float.MAX_VALUE; var miny = Float.MAX_VALUE
        var maxx = -Float.MAX_VALUE; var maxy = -Float.MAX_VALUE
        for (p in pts) {
            if (p.x < minx) minx = p.x; if (p.x > maxx) maxx = p.x
            if (p.y < miny) miny = p.y; if (p.y > maxy) maxy = p.y
        }
        val x0 = (minx - pad).toInt().coerceIn(0, w - 1)
        val y0 = (miny - pad).toInt().coerceIn(0, h - 1)
        val x1 = (maxx + pad + 1f).toInt().coerceIn(1, w)
        val y1 = (maxy + pad + 1f).toInt().coerceIn(1, h)
        if (x1 <= x0 || y1 <= y0) return null
        return Bbox(x0, y0, x1 - x0, y1 - y0)
    }

    /** Rasterizes [path] (white, antialiased, optionally feathered + gradient)
     *  into the mask bitmap restricted to [bb], reading the alpha back into
     *  [maskPx] (row-major, [bb].w wide). */
    private fun rasterMask(path: Path, feather: Float, bb: Bbox, shader: Shader?, slot: Int = -1, strokeWidth: Float = 0f) {
        val bmp = maskBmp ?: return
        val cv = maskCanvas ?: return
        cv.drawRect(
            bb.x0.toFloat(), bb.y0.toFloat(),
            (bb.x0 + bb.w).toFloat(), (bb.y0 + bb.h).toFloat(), clearPaint,
        )
        // #76 reuse the cached paint — every mutable property is re-set (or cleared) per call.
        val paint = maskPaint
        if (strokeWidth > 0f) { paint.style = Paint.Style.STROKE; paint.strokeWidth = strokeWidth } // 2.4 lip-liner stroke
        else paint.style = Paint.Style.FILL
        paint.color = Color.WHITE
        paint.shader = shader
        paint.maskFilter = if (feather > 0f) blurFor(feather) else null
        cv.drawPath(path, paint)
        if (maskPx.size < bb.w * bb.h) maskPx = IntArray(bb.w * bb.h)
        bmp.getPixels(maskPx, 0, bb.w, bb.x0, bb.y0, bb.w, bb.h)
        if (slot >= 0) stabilizeMask(slot, bb)
    }

    /** Temporally smooths the just-rasterized [slot] mask (alpha in [maskPx], [bb]-relative)
     *  against the previous frame to kill still-face edge crawl (1.1). Motion-gated: when the
     *  region moves perceptibly the new mask passes through unchanged, so it never ghosts
     *  during motion. The blended alpha is stored back as the next frame's history. MIRROR
     *  of iOS [stabilizeMask]. */
    private fun stabilizeMask(slot: Int, bb: Bbox) {
        if (!MASK_EMA || trackingSync) return
        val n = bb.w * bb.h
        var alpha = 1f
        if (emaValid[slot] && faceWpx > 1f) {
            val pcx = emaX0[slot] + emaW[slot] * 0.5f
            val pcy = emaY0[slot] + emaH[slot] * 0.5f
            val ccx = bb.x0 + bb.w * 0.5f
            val ccy = bb.y0 + bb.h * 0.5f
            val move = hypot((ccx - pcx).toDouble(), (ccy - pcy).toDouble()).toFloat()
            val sizeChg = (abs(bb.w - emaW[slot]) + abs(bb.h - emaH[slot])).toFloat()
            val m = (move + sizeChg) / faceWpx
            alpha = MASK_EMA_ALPHA + (1f - MASK_EMA_ALPHA) * smoothstep(MASK_MOVE_LO, MASK_MOVE_HI, m)
        }
        val prev = emaAlpha[slot]
        if (alpha < 0.999f && prev != null) {
            val px0 = emaX0[slot]; val py0 = emaY0[slot]; val pw = emaW[slot]; val ph = emaH[slot]
            val ib = 1f - alpha
            var yy = 0
            while (yy < bb.h) {
                val ry = (bb.y0 + yy) - py0
                val mrow = yy * bb.w
                var xx = 0
                while (xx < bb.w) {
                    val cur = (maskPx[mrow + xx] ushr 24) and 0xFF
                    var pv = cur
                    if (ry in 0 until ph) {
                        val rx = (bb.x0 + xx) - px0
                        if (rx in 0 until pw) pv = prev[ry * pw + rx].toInt() and 0xFF
                    }
                    var a = (alpha * cur + ib * pv + 0.5f).toInt()
                    if (a < 0) a = 0 else if (a > 255) a = 255
                    maskPx[mrow + xx] = (maskPx[mrow + xx] and 0x00FFFFFF) or (a shl 24)
                    xx++
                }
                yy++
            }
        }
        // Store the (now blended) alpha as the previous frame for next time.
        var buf = prev
        if (buf == null || buf.size < n) { buf = ByteArray(n); emaAlpha[slot] = buf }
        var i = 0
        while (i < n) { buf[i] = ((maskPx[i] ushr 24) and 0xFF).toByte(); i++ }
        emaX0[slot] = bb.x0; emaY0[slot] = bb.y0; emaW[slot] = bb.w; emaH[slot] = bb.h
        emaValid[slot] = true
    }

    /** #76 BlurMaskFilter cache: the filters are immutable, so one instance per rounded-px
     *  radius bucket serves every region at that feather. Radii drift a fraction of a px
     *  frame-to-frame; the 1px bucket quantization is invisible under the blur itself. */
    private fun blurFor(feather: Float): BlurMaskFilter {
        val key = Math.round(feather).coerceAtLeast(1)
        return blurCache.getOrPut(key) { BlurMaskFilter(key.toFloat(), BlurMaskFilter.Blur.NORMAL) }
    }

    /** #45 Region-local brightness reference: approximate 85th-percentile luma of the
     *  just-rasterized region (pixels with mask alpha > 0 inside [bb]) via a cheap 32-bin
     *  histogram over [rgb]. Feeds [lightThin]'s threshold so the catch-light gate keys
     *  off the region's own tonal range instead of the mid-face skin EMA. Returns -1 when
     *  the region is empty (lightThin then keeps its skin-relative floor). MIRROR of iOS. */
    private fun maskP85(rgb: IntArray, w: Int, bb: Bbox): Float {
        val hist = regionHist
        java.util.Arrays.fill(hist, 0)
        var total = 0
        for (yy in 0 until bb.h) {
            val mrow = yy * bb.w
            val prow = (bb.y0 + yy) * w + bb.x0
            for (xx in 0 until bb.w) {
                if (((maskPx[mrow + xx] ushr 24) and 0xFF) == 0) continue
                val cc = rgb[prow + xx]
                val y = lum(
                    ((cc ushr 16) and 0xFF) / 255f,
                    ((cc ushr 8) and 0xFF) / 255f,
                    (cc and 0xFF) / 255f,
                )
                var bin = (y * (REGION_HIST_BINS - 1)).toInt()
                if (bin < 0) bin = 0 else if (bin >= REGION_HIST_BINS) bin = REGION_HIST_BINS - 1
                hist[bin]++; total++
            }
        }
        return if (total > 0) percentile(hist, total, 0.85f) else -1f
    }

    private fun pathOf(snap: FaceSnapshot, idx: IntArray): Path {
        val raw = idx.map { pt(snap, it) }
        val pts = if (CONTOUR_SMOOTH) smoothRing(raw) else raw
        // #76 rewind (not reallocate) the shared scratch path — it's consumed synchronously
        // by rasterMask before the next region builds. rewind() keeps the fill type, so
        // reset it: drawLips/drawEyeshadow set EVEN_ODD on this same instance.
        return scratchPath.apply {
            rewind()
            fillType = Path.FillType.WINDING
            pts.forEachIndexed { i, p -> if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y) }
            close()
        }
    }

    /** Closed-loop centripetal Catmull-Rom (α=0.5) densifier: emits [CONTOUR_SEG] interpolated
     *  points per edge so the sparse landmark polygons (lips / eyes / eyeshadow / brows) render as
     *  smooth organic curves instead of faceted straight chords (the BlurMaskFilter feather softens
     *  but never removes the polygonal silhouette at close range). Returns [pts] unchanged if it has
     *  fewer than 4 points. Runs in pixel space; both platforms feed identical pt()-scaled landmarks
     *  so the curves are identical. MIRROR of iOS smoothRing. */
    private fun smoothRing(pts: List<PointF>, seg: Int = CONTOUR_SEG): List<PointF> {
        val n = pts.size
        if (n < 4) return pts
        val out = ArrayList<PointF>(n * seg)
        var i = 0
        while (i < n) {
            val p0 = pts[(i - 1 + n) % n]; val p1 = pts[i]
            val p2 = pts[(i + 1) % n]; val p3 = pts[(i + 2) % n]
            val t0 = 0f
            val t1 = t0 + knot(p0, p1)
            val t2 = t1 + knot(p1, p2)
            val t3 = t2 + knot(p2, p3)
            if (t2 - t1 < 1e-4f) { out.add(p1); i++; continue } // coincident pair → keep the vertex
            var s = 0
            while (s < seg) {
                val t = t1 + (t2 - t1) * (s.toFloat() / seg)
                val a1 = bary(p0, p1, t0, t1, t); val a2 = bary(p1, p2, t1, t2, t); val a3 = bary(p2, p3, t2, t3, t)
                val b1 = bary(a1, a2, t0, t2, t); val b2 = bary(a2, a3, t1, t3, t)
                out.add(bary(b1, b2, t1, t2, t))
                s++
            }
            i++
        }
        return out
    }

    /** α=0.5 (centripetal) knot spacing = √|b−a|, floored so coincident points don't divide by ~0. */
    private fun knot(a: PointF, b: PointF): Float =
        sqrt(hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble()).toFloat()).coerceAtLeast(1e-3f)

    /** Linear interpolate a→b by the knot parameter t in [ta,tb] (returns b if the span ~0). */
    private fun bary(a: PointF, b: PointF, ta: Float, tb: Float, t: Float): PointF {
        val d = tb - ta
        if (d < 1e-6f) return b
        val wgt = (t - ta) / d
        return PointF(a.x + (b.x - a.x) * wgt, a.y + (b.y - a.y) * wgt)
    }

    // ---- effects ----------------------------------------------------------

    /** Coverage-weighted luma-histogram percentile → byte value (bin centers).
     *  Feeds the gloss thresholds (P70/P95 of the ORIGINAL lip pixels). */
    private fun histPercentileByte(hist: FloatArray, total: Float, q: Float): Float {
        val target = total * q
        var acc = 0f
        for (i in hist.indices) {
            acc += hist[i]
            if (acc >= target) return i * 8f + 4f
        }
        return 252f
    }

    /**
     * D.1 canonical-UV textured lips (parity contracts: `lipChromaTransferRgb`,
     * `matteCompress`, `glossAmount`, `teethGuardWeight` in
     * test/parity/parity_makeup_math.dart). Two watertight raster passes over the
     * lips triangle subset:
     *
     *  Pass 1 gathers the coverage-weighted mean μ(R,G,B) + a 32-bin luma
     *  histogram of the ORIGINAL pixels. Pass 2 applies, per pixel (sRGB bytes,
     *  per the source patents):
     *   - luminance-preserving chroma transfer `out = α·(tint + (p − μ)) + (1−α)·p`
     *     with α = coverage·density·op capped at [LIP_ALPHA_CAP] — the (p − μ)
     *     detail term carries the wearer's real lip texture through the recolor —
     *     hue-preserving clip: an out-of-range overshoot scales the WHOLE delta
     *     instead of clamping channels independently (Batch D);
     *   - matte finish: luma detail compressed toward the transferred anchor
     *     (k = 0.7; satin/gloss no-op);
     *   - gloss from the REAL highlights: H = smoothstep(P70, P95 of the original
     *     lip luma), screen-added × finish (matte 0 / satin 0.35) ×
     *     coverage; P70 slides with head yaw (moving key-light cue).
     *
     * The authored texture carries shape + feather (vermilion border) + density
     * (full/ombre/blurred styles), so no runtime polygon/feather math remains.
     * MIRROR of iOS drawLipsMesh.
     */
    private fun drawLipsMesh(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot,
        mesh: MakeupMesh, tex: MakeupTexture, color: Int, op: Float,
    ) {
        val subset = mesh.feature(MakeupMesh.FEATURE_LIPS) ?: return
        MeshRaster.project(snap.xy, w, h, meshXy)
        val lowFx = meshLowFx

        // Pass 1: μ + luma histogram of the base frame under the coverage mask.
        var sumW = 0f; var sumR = 0f; var sumG = 0f; var sumB = 0f
        java.util.Arrays.fill(meshHist, 0f)
        MeshRaster.rasterize(meshXy, mesh.uv, mesh.tris, subset, w, h) { px, py, u, v ->
            val t = if (lowFx) MeshRaster.nearestFetchArgb(tex, u, v)
            else MeshRaster.bilinearFetchArgb(tex, u, v)
            val cov = ((t ushr 24) and 0xFF) / 255f
            if (cov > 0.004f) {
                val c = rgb[py * w + px]
                val r = ((c ushr 16) and 0xFF).toFloat()
                val g = ((c ushr 8) and 0xFF).toFloat()
                val b = (c and 0xFF).toFloat()
                sumW += cov
                sumR += r * cov; sumG += g * cov; sumB += b * cov
                val y = 0.30f * r + 0.59f * g + 0.11f * b
                meshHist[(y.toInt() shr 3).coerceIn(0, 31)] += cov
            }
        }
        if (sumW < 4f) return // sub-visible region — nothing to anchor the transfer on
        val muR = sumR / sumW; val muG = sumG / sumW; val muB = sumB / sumW
        val muY = 0.30f * muR + 0.59f * muG + 0.11f * muB

        // Gloss thresholds from the region's own tonal range; P70 biased by yaw so
        // the highlight band slides as the head turns (the moving-light cue the old
        // sphere-dome gloss faked geometrically).
        var t0 = histPercentileByte(meshHist, sumW, 0.70f)
        val t1 = maxOf(histPercentileByte(meshHist, sumW, 0.95f), t0 + 8f)
        if (snap.hasPose) t0 += (t1 - t0) * 0.35f * (snap.headYaw / 45f).coerceIn(-1f, 1f)
        // E.3: gloss sheds at degrade L3 (meshLowFx) with the other fine effects.
        val glossK = if (lowFx) 0f else if (lipFinish == "matte") 0f else 0.35f
        val matteK = if (lipFinish == "matte") 0.7f else 1f
        val tintR = ((color ushr 16) and 0xFF).toFloat()
        val tintG = ((color ushr 8) and 0xFF).toFloat()
        val tintB = (color and 0xFF).toFloat()
        val tintY = 0.30f * tintR + 0.59f * tintG + 0.11f * tintB

        // Pass 2: transfer (watertight — each pixel exactly once).
        MeshRaster.rasterize(meshXy, mesh.uv, mesh.tris, subset, w, h) { px, py, u, v ->
            val t = if (lowFx) MeshRaster.nearestFetchArgb(tex, u, v)
            else MeshRaster.bilinearFetchArgb(tex, u, v)
            val cov = ((t ushr 24) and 0xFF) / 255f
            if (cov > 0.004f) {
                val density = ((t ushr 16) and 0xFF) / 255f // neutral gray (R==G==B)
                val alpha = (cov * density * op).coerceAtMost(LIP_ALPHA_CAP)
                val pi = py * w + px
                val c = rgb[pi]
                val orR = ((c ushr 16) and 0xFF).toFloat()
                val orG = ((c ushr 8) and 0xFF).toFloat()
                val orB = (c and 0xFF).toFloat()
                var nr = alpha * (tintR + (orR - muR)) + (1f - alpha) * orR
                var ng = alpha * (tintG + (orG - muG)) + (1f - alpha) * orG
                var nb = alpha * (tintB + (orB - muB)) + (1f - alpha) * orB
                // Batch D hue-preserving headroom clip (parity: lipChromaTransferRgb):
                // scale the WHOLE delta by the largest factor keeping every channel in
                // [0,255] — per-channel clamping rotates the hue of saturated pixels
                // (a red overshoot clips R while G/B keep moving → orange drift).
                var s = 1f
                var d = nr - orR
                if (nr > 255f && d > 0f) s = minOf(s, (255f - orR) / d)
                if (nr < 0f && d < 0f) s = minOf(s, -orR / d)
                d = ng - orG
                if (ng > 255f && d > 0f) s = minOf(s, (255f - orG) / d)
                if (ng < 0f && d < 0f) s = minOf(s, -orG / d)
                d = nb - orB
                if (nb > 255f && d > 0f) s = minOf(s, (255f - orB) / d)
                if (nb < 0f && d < 0f) s = minOf(s, -orB / d)
                if (s < 1f) {
                    if (s < 0f) s = 0f
                    nr = orR + (nr - orR) * s
                    ng = orG + (ng - orG) * s
                    nb = orB + (nb - orB) * s
                }
                if (matteK < 1f) {
                    // Anchor = the transferred mean's luma at this α (μ maps there).
                    val anchor = alpha * tintY + (1f - alpha) * muY
                    val y = 0.30f * nr + 0.59f * ng + 0.11f * nb
                    val dy = (matteK - 1f) * (y - anchor)
                    nr += dy; ng += dy; nb += dy
                }
                if (glossK > 0f) {
                    val yOrig = 0.30f * orR + 0.59f * orG + 0.11f * orB
                    val gAmt = smoothstep(t0, t1, yOrig) * glossK * cov * op
                    if (gAmt > 0.002f) {
                        nr = cScreenAdd(nr / 255f, gAmt) * 255f
                        ng = cScreenAdd(ng / 255f, gAmt) * 255f
                        nb = cScreenAdd(nb / 255f, gAmt) * 255f
                    }
                }
                // Batch D smooth teeth guard (parity: teethGuardWeight): the binary
                // half-crush skip popped frame-to-frame; now a weight on the WHOLE
                // styled delta (transfer + matte + gloss — the old binary guard also
                // judged the post-matte/gloss value, and a protected tooth pixel must
                // not keep the matte luma compression either). 0 at the old trip
                // point (worst channel ratio 0.5), full by 0.65; near-black channels
                // can't be "crushed", so they don't vote.
                var minRatio = 1f
                if (orR > 0.25f) minRatio = minOf(minRatio, nr / orR)
                if (orG > 0.25f) minRatio = minOf(minRatio, ng / orG)
                if (orB > 0.25f) minRatio = minOf(minRatio, nb / orB)
                // Only a tooth-LIKE pixel (bright, near-neutral) may veto the darkening —
                // otherwise every deep shade on lighter lips reads as "teeth" and only the
                // feathered edge keeps colour. MIRROR GlMakeup COMPOSITE_FRAGMENT.
                val oMax = maxOf(orR, orG, orB)
                val oSat = if (oMax > 0.25f) (oMax - minOf(orR, orG, orB)) / oMax else 0f
                val toothLike = smoothstep(0.40f, 0.55f, (0.30f * orR + 0.59f * orG + 0.11f * orB) / 255f) *
                    (1f - smoothstep(0.12f, 0.25f, oSat))
                val gw = 1f + (smoothstep(0.5f, 0.65f, minRatio) - 1f) * toothLike
                if (gw < 1f) {
                    nr = orR + (nr - orR) * gw
                    ng = orG + (ng - orG) * gw
                    nb = orB + (nb - orB) * gw
                }
                rgb[pi] = (to8(nr / 255f) shl 16) or (to8(ng / 255f) shl 8) or to8(nb / 255f)
            }
        }

        // R2: definition liner along the vermilion border (skipped for the soft
        // "blurred" stain; sheds with the other fine effects at degrade L3).
        if (lipStyle != "blurred" && !lowFx) lipLinerMesh(rgb, w, h, snap, color, op)
    }

    /** R2 lip liner on the mesh path (parity: `linerBandAlpha`): an anti-aliased
     *  SDF stroke along the Catmull-Rom-densified OUTER_LIPS ring. Segment
     *  neighborhoods overlap, so alpha is MAX-blended into the mask scratch
     *  first and composited once — Multiply toward a deepened lipstick (×0.55)
     *  at op×0.45, the legacy liner's pigment semantics with SDF edge quality.
     *  MIRROR iOS. */
    private fun lipLinerMesh(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float) {
        val src = OUTER_LIPS
        val n = src.size
        val dn = n * 3
        if (dn > sdfX.size) return
        // Closed-ring Catmull-Rom densify straight from the snapshot (no PointF churn).
        var k = 0
        for (i in 0 until n) {
            val i0 = src[(i - 1 + n) % n]; val i1 = src[i]
            val i2 = src[(i + 1) % n]; val i3 = src[(i + 2) % n]
            val p0x = snap.xy[2 * i0] * fw; val p0y = snap.xy[2 * i0 + 1] * fh
            val p1x = snap.xy[2 * i1] * fw; val p1y = snap.xy[2 * i1 + 1] * fh
            val p2x = snap.xy[2 * i2] * fw; val p2y = snap.xy[2 * i2 + 1] * fh
            val p3x = snap.xy[2 * i3] * fw; val p3y = snap.xy[2 * i3 + 1] * fh
            for (s in 0 until 3) {
                val t = s / 3f
                val t2 = t * t; val t3 = t2 * t
                sdfX[k] = 0.5f * (2f * p1x + (-p0x + p2x) * t +
                    (2f * p0x - 5f * p1x + 4f * p2x - p3x) * t2 + (-p0x + 3f * p1x - 3f * p2x + p3x) * t3)
                sdfY[k] = 0.5f * (2f * p1y + (-p0y + p2y) * t +
                    (2f * p0y - 5f * p1y + 4f * p2y - p3y) * t2 + (-p0y + 3f * p1y - 3f * p2y + p3y) * t3)
                k++
            }
        }
        val halfW = maxOf(0.75f, faceScale(0.012f, 0.006f) * 0.5f)
        val aa = 0.75f
        var minX = Float.MAX_VALUE; var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE; var maxYv = -Float.MAX_VALUE
        for (i in 0 until dn) {
            if (sdfX[i] < minX) minX = sdfX[i]
            if (sdfX[i] > maxX) maxX = sdfX[i]
            if (sdfY[i] < minY) minY = sdfY[i]
            if (sdfY[i] > maxYv) maxYv = sdfY[i]
        }
        val pad = halfW + aa + 1f
        val bx0 = maxOf(0, floor(minX - pad).toInt()); val bx1 = minOf(w - 1, ceil(maxX + pad).toInt())
        val by0 = maxOf(0, floor(minY - pad).toInt()); val by1 = minOf(h - 1, ceil(maxYv + pad).toInt())
        if (bx0 > bx1 || by0 > by1) return
        val bw2 = bx1 - bx0 + 1; val bh2 = by1 - by0 + 1
        if (maskPx.size < bw2 * bh2) maskPx = IntArray(bw2 * bh2)
        java.util.Arrays.fill(maskPx, 0, bw2 * bh2, 0)
        // Per-segment local raster, MAX-blend (overlaps can't double-apply).
        for (i in 0 until dn) {
            val ax = sdfX[i]; val ay = sdfY[i]
            val bx2 = sdfX[(i + 1) % dn]; val by2 = sdfY[(i + 1) % dn]
            val sx0 = maxOf(bx0, floor(minOf(ax, bx2) - pad).toInt())
            val sx1 = minOf(bx1, ceil(maxOf(ax, bx2) + pad).toInt())
            val sy0 = maxOf(by0, floor(minOf(ay, by2) - pad).toInt())
            val sy1 = minOf(by1, ceil(maxOf(ay, by2) + pad).toInt())
            val vx = bx2 - ax; val vy = by2 - ay
            val vv = vx * vx + vy * vy
            for (py in sy0..sy1) {
                val cyp = py + 0.5f
                val mrow = (py - by0) * bw2 - bx0
                for (px in sx0..sx1) {
                    val cxp = px + 0.5f
                    val wx = cxp - ax; val wy = cyp - ay
                    val tSeg = if (vv > 1e-6f) ((wx * vx + wy * vy) / vv).coerceIn(0f, 1f) else 0f
                    val ex = wx - vx * tSeg; val ey = wy - vy * tSeg
                    val dist = sqrt(ex * ex + ey * ey)
                    val a8 = ((1f - smoothstep(halfW - aa, halfW + aa, dist)) * 255f).toInt()
                    val mi = mrow + px
                    if (a8 > maskPx[mi]) maskPx[mi] = a8
                }
            }
        }
        // Composite once: Multiply toward the deepened lipstick.
        val lr = ((color ushr 16) and 0xFF) / 255f * 0.55f
        val lg = ((color ushr 8) and 0xFF) / 255f * 0.55f
        val lb = (color and 0xFF) / 255f * 0.55f
        val aOp = op * 0.45f
        for (py in by0..by1) {
            val mrow = (py - by0) * bw2
            val prow = py * w
            for (px in bx0..bx1) {
                val ma = maskPx[mrow + (px - bx0)]
                if (ma > 0) {
                    val a = ma / 255f * aOp
                    val pi = prow + px
                    val c = rgb[pi]
                    val rr = cMultiply(((c ushr 16) and 0xFF) / 255f, lr, a)
                    val gg = cMultiply(((c ushr 8) and 0xFF) / 255f, lg, a)
                    val bb = cMultiply((c and 0xFF) / 255f, lb, a)
                    rgb[pi] = (to8(rr) shl 16) or (to8(gg) shl 8) or to8(bb)
                }
            }
        }
    }

    /**
     * D.2 canonical-UV zoned eyeshadow (parity: `shadowUsesMultiply`,
     * `eyeshadowCreaseTint`). The authored texture encodes the zones (R=lid,
     * G=crease, B=outer-V; A=union coverage with the feather baked in); tint1
     * covers the lid, the crease gets the per-channel midpoint of the two
     * product tints (Batch D — restores the authored 3-step lid→crease→V
     * gradation with no catalog change), tint2 (or an auto-deepened tint1) the
     * outer-V. Operator per tint, decided once per draw: Multiply when the
     * pigment is darker than the wearer's skin ref, Soft-Light otherwise — all
     * applied zone-weighted so the transition can't band. Shimmer flakes are
     * anchored in canonical UV (rock-stable on the lid; twinkle only in time).
     * Blink robustness is structural: the lid triangles compress with the mesh.
     * (Duochrome/catch-light-band port from the legacy shimmer: follow-up.)
     * MIRROR iOS.
     */
    private fun drawEyeshadowMesh(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot,
        mesh: MakeupMesh, tex: MakeupTexture, color: Int, op: Float,
    ) {
        MeshRaster.project(snap.xy, w, h, meshXy)
        val t1r = ((color ushr 16) and 0xFF) / 255f
        val t1g = ((color ushr 8) and 0xFF) / 255f
        val t1b = (color and 0xFF) / 255f
        val c2 = eyeshadowColor2?.let { gradedTint(it) } // Batch E: harmonize with the LUT like tint1
        val t2r = if (c2 != null) ((c2 ushr 16) and 0xFF) / 255f else t1r * 0.65f
        val t2g = if (c2 != null) ((c2 ushr 8) and 0xFF) / 255f else t1g * 0.65f
        val t2b = if (c2 != null) (c2 and 0xFF) / 255f else t1b * 0.65f
        // Batch D crease tint (parity: eyeshadowCreaseTint): per-channel midpoint
        // of the two product tints; operator picked by the same skin-ref rule.
        val tcr = (t1r + t2r) * 0.5f
        val tcg = (t1g + t2g) * 0.5f
        val tcb = (t1b + t2b) * 0.5f
        val ref = skinRef()
        val mul1 = (0.30f * t1r + 0.59f * t1g + 0.11f * t1b) < ref
        val mulC = (0.30f * tcr + 0.59f * tcg + 0.11f * tcb) < ref
        val mul2 = (0.30f * t2r + 0.59f * t2g + 0.11f * t2b) < ref
        val shimmerOn = eyeshadowShimmer > 0f && !suppressShimmer
        val shimW = eyeshadowShimmer
        val lowFx = meshLowFx
        val st = softStep
        for (f in EYE_FEATURES) {
            val subset = mesh.feature(f) ?: continue
            // R2 yaw catch-light band center for this eye (canonical-u; slides with
            // yaw — the same moving-key-light cue a real pearl lid gives on a turn).
            val shift = if (snap.hasPose) (snap.headYaw / 45f).coerceIn(-1f, 1f) * 0.06f else 0f
            val uc = (if (f == MakeupMesh.FEATURE_EYE_L) 0.29f else 0.71f) + shift
            MeshRaster.rasterize(meshXy, mesh.uv, mesh.tris, subset, w, h, st) { px, py, u, v ->
                val t = if (lowFx) MeshRaster.nearestFetchArgb(tex, u, v)
                else MeshRaster.bilinearFetchArgb(tex, u, v)
                val cov = ((t ushr 24) and 0xFF) / 255f
                if (cov > 0.004f) {
                    val wLid = ((t ushr 16) and 0xFF) / 255f
                    val wCrease = ((t ushr 8) and 0xFF) / 255f
                    val wV = (t and 0xFF) / 255f
                    val zsum = wLid + wCrease + wV
                    if (zsum > 0.004f) {
                        // Batch D 3-zone split: lid / crease / outer-V each carry their
                        // own tint (crease = midpoint) instead of lid+crease on tint1.
                        val a = cov * minOf(1f, zsum) * op
                        val a1 = a * wLid / zsum
                        val aC = a * wCrease / zsum
                        val a2 = a * wV / zsum
                        // Shimmer terms once per block (flakes are UV-stable anyway).
                        var shim = 0f
                        var duoW = 0f
                        if (shimmerOn) {
                            val cu = (u * 1024f / SHIMMER_CELL).toInt()
                            val cvq = (v * 1024f / SHIMMER_CELL).toInt()
                            // Batch D (parity: shimmerPopulation): soft population edge —
                            // flakes fade in/out over [THR, THR+W] instead of the binary
                            // hash>THR pop (subpixel on/off sparkles scintillate as pixel
                            // centers resample cells under motion). MIRROR Dart/iOS.
                            val pop = smoothstep(SHIMMER_THR, SHIMMER_THR + SHIMMER_THR_W,
                                hash01(cu, cvq, 11))
                            if (pop > 0f) {
                                val tw = 0.5f + 0.5f *
                                    kotlin.math.sin(frameCounter * 0.35f + hash01(cu, cvq, 13) * 6.2832f)
                                val du = (u - uc) / 0.06f
                                val band = 1f + 0.8f * kotlin.math.exp((-du * du).toDouble()).toFloat()
                                shim = hash01(cu, cvq, 17) * tw * 0.5f * shimW * a * band * pop
                                // R2 duochrome: a hash-stable subset of flakes screens in a
                                // cool-shifted sparkle instead of neutral white.
                                val duo = hash01(cu, cvq, 19)
                                if (duo > 0.5f) duoW = (duo - 0.5f) * 2f * 0.4f
                            }
                        }
                        // Blend per pixel of the (possibly 2×2) block against its OWN base.
                        val yEnd = minOf(py + st, h)
                        val xEnd = minOf(px + st, w)
                        var byi = py
                        while (byi < yEnd) {
                            var bxi = px
                            while (bxi < xEnd) {
                                val pi = byi * w + bxi
                                val c = rgb[pi]
                                var rr = ((c ushr 16) and 0xFF) / 255f
                                var gg = ((c ushr 8) and 0xFF) / 255f
                                var bb = (c and 0xFF) / 255f
                                if (a1 > 0.002f) {
                                    rr = if (mul1) cMultiply(rr, t1r, a1) else cSoftLight(rr, t1r, a1)
                                    gg = if (mul1) cMultiply(gg, t1g, a1) else cSoftLight(gg, t1g, a1)
                                    bb = if (mul1) cMultiply(bb, t1b, a1) else cSoftLight(bb, t1b, a1)
                                }
                                if (aC > 0.002f) {
                                    rr = if (mulC) cMultiply(rr, tcr, aC) else cSoftLight(rr, tcr, aC)
                                    gg = if (mulC) cMultiply(gg, tcg, aC) else cSoftLight(gg, tcg, aC)
                                    bb = if (mulC) cMultiply(bb, tcb, aC) else cSoftLight(bb, tcb, aC)
                                }
                                if (a2 > 0.002f) {
                                    rr = if (mul2) cMultiply(rr, t2r, a2) else cSoftLight(rr, t2r, a2)
                                    gg = if (mul2) cMultiply(gg, t2g, a2) else cSoftLight(gg, t2g, a2)
                                    bb = if (mul2) cMultiply(bb, t2b, a2) else cSoftLight(bb, t2b, a2)
                                }
                                if (shim > 0.003f) {
                                    rr = cScreenAdd(rr, shim * (1f - duoW * 0.2f))
                                    gg = cScreenAdd(gg, shim * (1f - duoW * 0.6f))
                                    bb = cScreenAdd(bb, shim)
                                }
                                rgb[pi] = (to8(rr) shl 16) or (to8(gg) shl 8) or to8(bb)
                                bxi++
                            }
                            byi++
                        }
                    }
                }
            }
        }
    }

    /** D.4 canonical-UV blush: authored density texture × runtime tint via
     *  Multiply (the GPUPixel/Visage convention — never constant-alpha paint).
     *  Placement/falloff live in the texture; no runtime ellipse math. MIRROR iOS. */
    private fun drawBlushMesh(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot,
        mesh: MakeupMesh, tex: MakeupTexture, color: Int, op: Float,
    ) {
        MeshRaster.project(snap.xy, w, h, meshXy)
        val tr = ((color ushr 16) and 0xFF) / 255f
        val tg = ((color ushr 8) and 0xFF) / 255f
        val tb = (color and 0xFF) / 255f
        val lowFx = meshLowFx
        val st = softStep
        for (f in BLUSH_FEATURES) {
            val subset = mesh.feature(f) ?: continue
            MeshRaster.rasterize(meshXy, mesh.uv, mesh.tris, subset, w, h, st) { px, py, u, v ->
                val t = if (lowFx) MeshRaster.nearestFetchArgb(tex, u, v)
                else MeshRaster.bilinearFetchArgb(tex, u, v)
                val cov = ((t ushr 24) and 0xFF) / 255f
                if (cov > 0.004f) {
                    val density = ((t ushr 16) and 0xFF) / 255f
                    // BLUSH_GAIN: the authored falloff peaks soft by design; pure
                    // Multiply at raw coverage measured a ~5.5-byte mean delta on
                    // the fixture (reads as "no blush") — the gain lands it in the
                    // clearly-visible band while the texture keeps the shape
                    // (probe: mesh_strength_probe_test.dart). MIRROR iOS.
                    // Batch D soft-sat (parity: blushSoftSat): min(1,·) plateaued the
                    // inner core into a constant-alpha disc; tanh stays ≈linear where
                    // the old ramp was linear and keeps a live gradient through the
                    // peak (tanh(1.75) ≈ 0.941). MIRROR Dart/iOS.
                    val a = kotlin.math.tanh(cov * density * BLUSH_GAIN) * op
                    if (a > 0.002f) {
                        val yEnd = minOf(py + st, h)
                        val xEnd = minOf(px + st, w)
                        var byi = py
                        while (byi < yEnd) {
                            var bxi = px
                            while (bxi < xEnd) {
                                val pi = byi * w + bxi
                                val c = rgb[pi]
                                val rr = cMultiply(((c ushr 16) and 0xFF) / 255f, tr, a)
                                val gg = cMultiply(((c ushr 8) and 0xFF) / 255f, tg, a)
                                val bb = cMultiply((c and 0xFF) / 255f, tb, a)
                                rgb[pi] = (to8(rr) shl 16) or (to8(gg) shl 8) or to8(bb)
                                bxi++
                            }
                            byi++
                        }
                    }
                }
            }
        }
    }

    /** D.5 canonical-UV brows: recolor-in-place (painting a shape is the
     *  documented failure mode). The texture is only a FOOTPRINT; the pigment is
     *  gated by a region-relative hair gate — full strength at/below the brow
     *  region's P40 luma (hair), zero by P70 (skin between hairs) — so only
     *  existing brow content recolors (parity: `browHairGate`). Per-side
     *  histograms (lighting differs across the face). Batch D operator pick
     *  (parity: `browUsesMultiply`): Multiply can only DARKEN, so a lighter tint
     *  on dark hair did nothing — per side, Multiply when the tint is darker
     *  than the P40 hair reference (deepening, the old behavior), Soft-Light
     *  otherwise (lightens toward the tint while keeping hair texture — the
     *  eyeshadow operator family). MIRROR iOS. */
    private fun drawBrowsMesh(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot,
        mesh: MakeupMesh, tex: MakeupTexture, color: Int, op: Float,
    ) {
        MeshRaster.project(snap.xy, w, h, meshXy)
        val tr = ((color ushr 16) and 0xFF) / 255f
        val tg = ((color ushr 8) and 0xFF) / 255f
        val tb = (color and 0xFF) / 255f
        val tintY = (0.30f * tr + 0.59f * tg + 0.11f * tb) * 255f // byte scale, like p40
        for (f in BROW_FEATURES) {
            val subset = mesh.feature(f) ?: continue
            java.util.Arrays.fill(meshHist, 0f)
            var tot = 0f
            MeshRaster.rasterize(meshXy, mesh.uv, mesh.tris, subset, w, h) { px, py, u, v ->
                val t = MeshRaster.bilinearFetchArgb(tex, u, v)
                val cov = ((t ushr 24) and 0xFF) / 255f
                if (cov > 0.004f) {
                    val c = rgb[py * w + px]
                    val y = 0.30f * ((c ushr 16) and 0xFF) + 0.59f * ((c ushr 8) and 0xFF) +
                        0.11f * (c and 0xFF)
                    meshHist[(y.toInt() shr 3).coerceIn(0, 31)] += cov
                    tot += cov
                }
            }
            if (tot < 2f) continue
            val p40 = histPercentileByte(meshHist, tot, 0.40f)
            val p70 = maxOf(histPercentileByte(meshHist, tot, 0.70f), p40 + 8f)
            val mul = tintY < p40 // Batch D per-side operator (parity: browUsesMultiply)
            MeshRaster.rasterize(meshXy, mesh.uv, mesh.tris, subset, w, h) { px, py, u, v ->
                val t = MeshRaster.bilinearFetchArgb(tex, u, v)
                val cov = ((t ushr 24) and 0xFF) / 255f
                if (cov > 0.004f) {
                    val pi = py * w + px
                    val c = rgb[pi]
                    val rr0 = ((c ushr 16) and 0xFF) / 255f
                    val gg0 = ((c ushr 8) and 0xFF) / 255f
                    val bb0 = (c and 0xFF) / 255f
                    val y = (0.30f * rr0 + 0.59f * gg0 + 0.11f * bb0) * 255f
                    val gate = 1f - smoothstep(p40, p70, y)
                    val a = cov * op * gate
                    if (a > 0.003f) {
                        val rr = if (mul) cMultiply(rr0, tr, a) else cSoftLight(rr0, tr, a)
                        val gg = if (mul) cMultiply(gg0, tg, a) else cSoftLight(gg0, tg, a)
                        val bb = if (mul) cMultiply(bb0, tb, a) else cSoftLight(bb0, tb, a)
                        rgb[pi] = (to8(rr) shl 16) or (to8(gg) shl 8) or to8(bb)
                    }
                }
            }
        }
    }

    private fun drawLips(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float) {
        // D.1 mesh path: canonical-UV textured lips + luminance-preserving chroma
        // transfer (the professional pipeline). The legacy procedural annulus stays
        // behind MESH_MAKEUP as the rollout kill-switch (`meshMakeup` debug flag).
        if (MESH_MAKEUP) {
            val mesh = makeupMesh
            val tex = lipTexForStyle()
            if (mesh?.feature(MakeupMesh.FEATURE_LIPS) != null && tex != null) {
                drawLipsMesh(rgb, w, h, snap, mesh, tex, color, op)
                return
            }
        }
        val outerPts = OUTER_LIPS.map { pt(snap, it) }
        val feather = faceScale(0.008f, 0.004f) + 1.5f // #44 face-width basis
        val bb = bboxOf(outerPts, feather + 2f, w, h) ?: return
        // Annulus (outer minus inner) so teeth / open mouth aren't painted. Both rings are
        // Catmull-Rom densified (#10) so the vermillion border reads as a smooth curve, not a
        // 20-gon. outerPts above stays the RAW landmarks (the gloss centroid/radius wants them).
        val outerRing = if (CONTOUR_SMOOTH) smoothRing(outerPts) else outerPts
        val innerRing = INNER_LIPS.map { pt(snap, it) }.let { if (CONTOUR_SMOOTH) smoothRing(it) else it }
        val path = scratchPath.apply { // #76 reused scratch — consumed by rasterMask below
            rewind()
            fillType = Path.FillType.EVEN_ODD
            outerRing.forEachIndexed { i, p -> if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y) }
            close()
            innerRing.forEachIndexed { i, p -> if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y) }
            close()
        }
        rasterMask(path, feather, bb, null, SLOT_LIPS)
        val lipP85 = maskP85(rgb, w, bb) // #45 region-local lightThin threshold

        val tr = ((color ushr 16) and 0xFF) / 255f
        val tg = ((color ushr 8) and 0xFF) / 255f
        val tb = (color and 0xFF) / 255f
        // Linear-light target for the Color-blend recolor (2.2); used only when LINEAR_BLEND.
        val ltr = if (LINEAR_BLEND) s2l(tr) else tr
        val ltg = if (LINEAR_BLEND) s2l(tg) else tg
        val ltb = if (LINEAR_BLEND) s2l(tb) else tb
        val c = FloatArray(3) // scratch for the setLum Color blend (2.2)
        val style = lipStyle
        // Finish controls the additive specular sheen; blurred forces a matte stain.
        val glossMul0 = if (lipFinish == "matte") 0f else 0.5f
        val glossMul = if (style == "blurred") 0f else glossMul0
        // Lip centroid + characteristic radius for ombre/blurred + the gloss band.
        val fcx = outerPts.map { it.x }.average().toFloat()
        val fcy = outerPts.map { it.y }.average().toFloat()
        var radSum = 0f
        for (q in outerPts) {
            radSum += hypot((q.x - fcx).toDouble(), (q.y - fcy).toDouble()).toFloat()
        }
        val frad = maxOf(1f, radSum / outerPts.size)

        // Fixed top-left key light (image space: x right, y down, z to viewer) for
        // the lip gloss specular. Its azimuth SLIDES with head yaw so the highlight
        // tracks head turn (the real-vs-fake cue). Yaw sign is mirroring-dependent —
        // validate on device; the movement itself is what reads as real.
        var lkx = -0.40f
        if (snap.hasPose) lkx += (snap.headYaw * 0.010f).coerceIn(-0.5f, 0.5f)
        val lkl = Math.sqrt((lkx * lkx + 0.50f * 0.50f + 0.78f * 0.78f).toDouble()).toFloat()
        val lgx = lkx / lkl; val lgy = -0.50f / lkl; val lgz = 0.78f / lkl

        for (yy in 0 until bb.h) {
            val py = bb.y0 + yy
            val mrow = yy * bb.w
            val prow = py * w + bb.x0
            for (xx in 0 until bb.w) {
                val ma = (maskPx[mrow + xx] ushr 24) and 0xFF
                if (ma == 0) continue
                val dx = (bb.x0 + xx) - fcx
                val dy = py - fcy
                val d = hypot(dx.toDouble(), dy.toDouble()).toFloat() / frad
                var posA = 1f
                if (style == "ombre") posA = clamp01(0.60f + 0.55f * minOf(d, 1.2f))    // deeper at edges
                else if (style == "blurred") posA = 1f - smoothstep(0.45f, 1.05f, d)    // soft stain
                // #13 default full/satin: a subtle radial pigment-density ramp so the lip BODY
                // holds slightly fuller/higher-chroma colour and eases toward the vermillion
                // border (real lipstick isn't uniform to the edge). aL is clamped below so the
                // boost never over-shoots the target colour where coverage is already saturated.
                else posA = 1f + LIP_BODY_FULLNESS * (1f - smoothstep(0.55f, 1.0f, d))
                val a = ma / 255f * op * posA
                if (a <= 0f) continue
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                val y = lum(br, bg, bb2)
                // Recolor via the iris's luminance-preserving Color blend (2.2): keep the
                // lip's own light/dark (lip line + shading survive) and take the target
                // hue+sat — replaces the old target*(y/lumaLip) ratio that flattened in
                // shadow/highlight. reanchorSat restores chroma ClipColor would crush.
                val aL = (a * lightThin(y, lipP85)).coerceAtMost(1f) // clamp: the #13 body boost can push a>1

                // Gloss term (geometry only — same value in either color space); tight
                // specular off the lip dome lit by the yaw-tracking key light + a Schlick
                // wet rim. Screen-added below (in the working space). Off for matte/blurred.
                var gA = 0f
                if (glossMul > 0f) {
                    var nx = dx / frad; var ny = dy / frad
                    val nl = Math.sqrt((nx * nx + ny * ny + LIP_DOME * LIP_DOME).toDouble()).toFloat()
                    nx /= nl; ny /= nl
                    val nz = LIP_DOME / nl
                    val nd = (nx * lgx + ny * lgy + nz * lgz).coerceAtLeast(0f)
                    val nd2 = nd * nd; val spec = nd2 * nd2 * nd2 // nd^6 — tight highlight
                    val fr = 1f - nz; val fres = fr * fr * fr     // grazing-edge wet rim
                    // R11 anisotropic furrow modulation: vertical lip-furrow value noise
                    // (~14 cells across, ~3 vertically, lip-local frame) breaks the smooth
                    // specular dome so high-strength gloss reads as a wet textured lip, not
                    // a plastic sticker. The Fresnel wet rim stays smooth. MIRROR of iOS.
                    val furrow = 0.65f + 0.7f * valNoise(dx / frad * 14f, dy / frad * 3f)
                    gA = (spec * furrow * 0.55f + fres * 0.18f) * glossMul * (ma / 255f) * op
                }
                if (LINEAR_BLEND) {
                    val lbr = s2l(br); val lbg = s2l(bg); val lbb = s2l(bb2)
                    val ly = lum709(lbr, lbg, lbb)
                    c[0] = ltr; c[1] = ltg; c[2] = ltb
                    setLum(c, ly, true)
                    reanchorSat(c, ltr, ltg, ltb, ly, true)
                    var outR = lbr + (c[0] - lbr) * aL
                    var outG = lbg + (c[1] - lbg) * aL
                    var outB = lbb + (c[2] - lbb) * aL
                    if (gA > 0f) { outR += gA * (1f - outR); outG += gA * (1f - outG); outB += gA * (1f - outB) }
                    rgb[pi] = (to8(l2s(outR)) shl 16) or (to8(l2s(outG)) shl 8) or to8(l2s(outB))
                } else {
                    c[0] = tr; c[1] = tg; c[2] = tb
                    setLum(c, y)
                    reanchorSat(c, tr, tg, tb, y)
                    var outR = br + (c[0] - br) * aL
                    var outG = bg + (c[1] - bg) * aL
                    var outB = bb2 + (c[2] - bb2) * aL
                    if (gA > 0f) { outR += gA * (1f - outR); outG += gA * (1f - outG); outB += gA * (1f - outB) }
                    rgb[pi] = (to8(outR) shl 16) or (to8(outG) shl 8) or to8(outB)
                }
            }
        }
        // 2.4 lip-liner: a thin deepened edge just inside the lip line (skip the soft stain).
        if (style != "blurred" && LIP_LINER_W > 0f) drawLipLiner(rgb, w, h, outerPts, fcx, fcy, color, op)
    }

    /** Thin deepened outline just inside the OUTER_LIPS contour (2.4): gives the lip a
     *  defined edge so the fill doesn't read as a flat sticker. A darkened, desaturated
     *  shade of the lipstick, STROKED (not filled), inset by half the stroke width so it
     *  sits inside the lip, and Multiply-composited over the already-painted fill. */
    private fun drawLipLiner(
        rgb: IntArray, w: Int, h: Int, outerPts: List<PointF>, fcx: Float, fcy: Float, color: Int, op: Float,
    ) {
        val lw = maxOf(1.5f, faceScale(0.012f, 0.006f)) // #44 face-width basis
        val feather = fw * 0.003f + 1f
        // Inset toward the lip centroid by half the stroke so the line stays inside the lip.
        val inset = outerPts.map { p ->
            var nx = fcx - p.x; var ny = fcy - p.y
            val d = maxOf(1e-3f, hypot(nx.toDouble(), ny.toDouble()).toFloat())
            PointF(p.x + nx / d * (lw * 0.5f), p.y + ny / d * (lw * 0.5f))
        }
        val bb = bboxOf(inset, lw + feather + 2f, w, h) ?: return
        val path = scratchPath.apply { // #76 reused scratch — consumed by rasterMask below
            rewind()
            fillType = Path.FillType.WINDING
            inset.forEachIndexed { i, p -> if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y) }
            close()
        }
        rasterMask(path, feather, bb, null, -1, lw) // stroked, no EMA slot (thin)
        val tr = ((color ushr 16) and 0xFF) / 255f
        val tg = ((color ushr 8) and 0xFF) / 255f
        val tb = (color and 0xFF) / 255f
        // Liner pigment: a deeper shade of the lipstick (Multiply darkens toward it).
        val pr = tr * LIP_LINER_DARK; val pg = tg * LIP_LINER_DARK; val pb = tb * LIP_LINER_DARK
        for (yy in 0 until bb.h) {
            val mrow = yy * bb.w
            val prow = (bb.y0 + yy) * w + bb.x0
            for (xx in 0 until bb.w) {
                val ma = (maskPx[mrow + xx] ushr 24) and 0xFF
                if (ma == 0) continue
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                val a = ma / 255f * op * LIP_LINER_W
                if (a <= 0f) continue
                rgb[pi] = (to8(cMultiply(br, pr, a)) shl 16) or
                    (to8(cMultiply(bg, pg, a)) shl 8) or to8(cMultiply(bb2, pb, a))
            }
        }
    }

    private fun drawEyeColor(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float) {
        drawOneIris(rgb, w, h, snap, color, op * eyeVisibleGate(snap, EAR_0, EAR_1), IRIS0_CENTER, IRIS0_RING, EYE_RING_0, EAR_0, snap.blinkRight, SLOT_IRIS0)
        drawOneIris(rgb, w, h, snap, color, op * eyeVisibleGate(snap, EAR_1, EAR_0), IRIS1_CENTER, IRIS1_RING, EYE_RING_1, EAR_1, snap.blinkLeft, SLOT_IRIS1)
    }

    private fun drawOneIris(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float,
        center: Int, ring: IntArray, eyeRing: IntArray, ear: IntArray, blink: Float, slot: Int,
    ) {
        val cpt = pt(snap, center)
        var r = 0f
        for (id in ring) { val e = pt(snap, id); r += hypot((e.x - cpt.x).toDouble(), (e.y - cpt.y).toDouble()).toFloat() }
        r /= ring.size
        if (r < 2f) return
        val gate = eyeOpenGate(snap, ear, blink) * op // fade out on blink
        if (gate <= 0f) return
        val pupilR = 0.42f * r

        val pad = r * 1.25f
        val bb = bboxOf(
            listOf(PointF(cpt.x - pad, cpt.y - pad), PointF(cpt.x + pad, cpt.y + pad)), 0f, w, h,
        ) ?: return
        // Clip to the eye opening so half-closed lids don't bleed onto skin.
        rasterMask(pathOf(snap, eyeRing), r * 0.12f, bb, null, slot)

        val tr = ((color ushr 16) and 0xFF) / 255f
        val tg = ((color ushr 8) and 0xFF) / 255f
        val tb = (color and 0xFF) / 255f
        // Linear-light target (2.1): decoded once per eye; used only when LINEAR_BLEND.
        val ltr = s2l(tr); val ltg = s2l(tg); val ltb = s2l(tb)
        val c = FloatArray(3)
        for (yy in 0 until bb.h) {
            val mrow = yy * bb.w
            val py = bb.y0 + yy
            val prow = py * w + bb.x0
            for (xx in 0 until bb.w) {
                val eyeA = ((maskPx[mrow + xx] ushr 24) and 0xFF) / 255f
                if (eyeA <= 0f) continue
                val d = hypot((bb.x0 + xx - cpt.x).toDouble(), (py - cpt.y).toDouble()).toFloat()
                val irisM = smoothstep(r, 0.92f * r, d) // 1 inside limbus → 0 at edge
                if (irisM <= 0f) continue
                val pupilM = smoothstep(0.8f * pupilR, pupilR, d) // 0 in pupil → 1 outside
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                val y = lum(br, bg, bb2)
                val specM = 1f - smoothstep(0.80f, 0.92f, y) // protect the catch-light
                val m = irisM * pupilM * specM * eyeA * gate
                if (m <= 0f) continue
                if (LINEAR_BLEND) {
                    // Color blend in linear light: keep the iris's own (linear) luminance,
                    // take the target hue/sat, then alpha-lerp in linear before re-encoding.
                    val lbr = s2l(br); val lbg = s2l(bg); val lbb = s2l(bb2)
                    val ly = lum709(lbr, lbg, lbb)
                    c[0] = ltr; c[1] = ltg; c[2] = ltb
                    setLum(c, ly, true)
                    reanchorSat(c, ltr, ltg, ltb, ly, true)
                    rgb[pi] = (to8(l2s(lbr + (c[0] - lbr) * m)) shl 16) or
                        (to8(l2s(lbg + (c[1] - lbg) * m)) shl 8) or to8(l2s(lbb + (c[2] - lbb) * m))
                } else {
                    c[0] = tr; c[1] = tg; c[2] = tb
                    setLum(c, y) // keep original luminance, take target hue+sat
                    reanchorSat(c, tr, tg, tb, y) // restore sat ClipColor crushed on catch-lights (2.7)
                    rgb[pi] = (to8(br + (c[0] - br) * m) shl 16) or
                        (to8(bg + (c[1] - bg) * m) shl 8) or to8(bb2 + (c[2] - bb2) * m)
                }
            }
        }
    }

    /** Eye aspect ratio over [idx] = [P1,P2,P3,P4,P5,P6] (px space). */
    private fun earOf(snap: FaceSnapshot, idx: IntArray): Float {
        val p1 = pt(snap, idx[0]); val p2 = pt(snap, idx[1]); val p3 = pt(snap, idx[2])
        val p4 = pt(snap, idx[3]); val p5 = pt(snap, idx[4]); val p6 = pt(snap, idx[5])
        val v1 = hypot((p2.x - p6.x).toDouble(), (p2.y - p6.y).toDouble()).toFloat()
        val v2 = hypot((p3.x - p5.x).toDouble(), (p3.y - p5.y).toDouble()).toFloat()
        val hgt = hypot((p1.x - p4.x).toDouble(), (p1.y - p4.y).toDouble()).toFloat()
        return if (hgt < 1e-3f) 0f else (v1 + v2) / (2f * hgt)
    }

    /** Eye-openness gate (1 = open → effect on, 0 = closed → effect hidden). Prefers
     *  the MediaPipe blendshape eyeBlink ([blink] = 0 open → 1 closed), which is far
     *  smoother and less jittery than the landmark EAR; falls back to EAR when the
     *  model doesn't emit blendshapes. */
    private fun eyeOpenGate(snap: FaceSnapshot, ear: IntArray, blink: Float): Float =
        if (snap.hasBlend) 1f - smoothstep(0.35f, 0.60f, blink)
        else smoothstep(0.20f, 0.25f, earOf(snap, ear))

    /** Mouth openness with no blendshapes: the inner-lip gap (13→14) over the face's own
     *  vertical span (10→152). Both distances are measured in the same pixel space, so the
     *  ratio survives frame aspect, subject distance and face size — unlike a gap compared
     *  against face WIDTH, which a non-square frame would skew.
     *
     *  This replaces a fallback that returned a constant 1.0, i.e. "assume the mouth is
     *  always open". With the matrix-free mesh that fallback became the only path, so teeth
     *  whitening ran on a CLOSED mouth and lit up the pressed-lip seam — the white flashes
     *  on the lips reported on device 2026-09-11. */
    private fun jawOpenGeo(snap: FaceSnapshot): Float {
        val u = pt(snap, 13); val l = pt(snap, 14)
        val top = pt(snap, 10); val chin = pt(snap, 152)
        val faceH = hypot((chin.x - top.x).toDouble(), (chin.y - top.y).toDouble()).toFloat()
        if (faceH < 1f) return 0f
        return hypot((l.x - u.x).toDouble(), (l.y - u.y).toDouble()).toFloat() / faceH
    }

    /** How much of this eye the camera can actually SEE, from the two eyes' own widths.
     *
     *  The mesh always emits all 478 landmarks, including for an eye hidden behind the
     *  nose on a profile — it simply estimates where that eye would be. Nothing downstream
     *  used to ask whether the eye was visible, so on a head turn the iris tint, liner and
     *  sclera lift were painted onto whatever skin the estimate happened to land on: the
     *  brow and lid smears reported on device 2026-09-11.
     *
     *  A turned-away eye foreshortens while the near eye keeps its width, so the RATIO of
     *  the two corner-to-corner spans is the signal. Taking it as a ratio needs no head-size,
     *  distance or anatomy calibration and no yaw sign convention — it reads the same on
     *  every face and every device. Frontal ≈ 1.0; the far eye falls away as the head turns. */
    private fun eyeVisibleGate(snap: FaceSnapshot, mine: IntArray, other: IntArray): Float {
        val mw = cornerSpan(snap, mine)
        val ow = cornerSpan(snap, other)
        if (ow < 1f) return 1f
        return smoothstep(EYE_VIS_LO, EYE_VIS_HI, mw / ow)
    }

    /** Corner-to-corner span of an [EAR_0]/[EAR_1]-shaped ring: P1 → P4. */
    private fun cornerSpan(snap: FaceSnapshot, ear: IntArray): Float {
        val a = pt(snap, ear[0]); val b = pt(snap, ear[3])
        return hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble()).toFloat()
    }

    private fun drawEyeshadow(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float) {
        // D.2 mesh path (see drawEyeshadowMesh); legacy polygon fill = kill-switch.
        if (MESH_MAKEUP) {
            val mesh = makeupMesh
            val tex = eyeshadowTex
            if (mesh?.feature(MakeupMesh.FEATURE_EYE_L) != null && tex != null) {
                drawEyeshadowMesh(rgb, w, h, snap, mesh, tex, color, op)
                return
            }
        }
        // color = crease (lighter, top); eyeshadowColor2 = lash line (darker, bottom).
        val pr = ((color ushr 16) and 0xFF) / 255f
        val pg = ((color ushr 8) and 0xFF) / 255f
        val pb = (color and 0xFF) / 255f
        val c2 = eyeshadowColor2?.let { gradedTint(it) } // Batch E: harmonize with the LUT like tint1
        val qr = if (c2 != null) ((c2 ushr 16) and 0xFF) / 255f else pr
        val qg = if (c2 != null) ((c2 ushr 8) and 0xFF) / 255f else pg
        val qb = if (c2 != null) (c2 and 0xFF) / 255f else pb
        val shimmer = eyeshadowShimmer
        // Face roll axis (234↔454) so the shimmer flake cells live in a lid-local frame and
        // stay anchored to the lid as the head rolls (2.4 roll-stable shimmer), instead of
        // crawling across a screen-aligned grid.
        val fl0 = pt(snap, 234); val frp0 = pt(snap, 454)
        val rollA = atan2((frp0.y - fl0.y).toDouble(), (frp0.x - fl0.x).toDouble()).toFloat()
        val rca = cos(rollA); val rsa = sin(rollA)
        for ((ri, region) in listOf(LEFT_EYESHADOW, RIGHT_EYESHADOW).withIndex()) {
            val pts = region.map { pt(snap, it) }
            val feather = faceScale(0.024f, 0.012f) + 2f // #44 face-width basis
            val bb = bboxOf(pts, feather + 2f, w, h) ?: continue
            val cx = pts.map { it.x }.average().toFloat()
            val cyc = pts.map { it.y }.average().toFloat() // centroid y (lid-local flake origin)
            // Lid-local UV extents (2.3 box-UV material): rotate the region landmarks into the
            // roll-aligned frame so the material is sampled in a stable lid space.
            // #8(b) upper-lid V normalization: lvMin comes from the CREASE arc only (the
            // region's first CREASE_ARC_N landmarks — its brow-side ring) and lvMax from the
            // UPPER-LASH ring, so tv=1 IS the upper lash line. The old whole-region extents
            // put lvMax on the polygon bottom — the under-eye row — so the darker
            // eyeshadowColor2 'lash line' stop rendered BELOW the eye. The roll-aligned axis
            // math itself is unchanged; below the lash tv>1 fades pigment out (underFade).
            var luMin = Float.MAX_VALUE; var luMax = -Float.MAX_VALUE
            var lvMin = Float.MAX_VALUE; var lvMax = -Float.MAX_VALUE
            for ((i, p) in pts.withIndex()) {
                val ox = p.x - cx; val oy = p.y - cyc
                val lu = ox * rca + oy * rsa
                if (lu < luMin) luMin = lu; if (lu > luMax) luMax = lu
                if (i < CREASE_ARC_N) {
                    val lv = -ox * rsa + oy * rca
                    if (lv < lvMin) lvMin = lv
                }
            }
            val lash = if (ri == 0) LASH_UP_0 else LASH_UP_1
            for (id in lash) {
                val p = pt(snap, id)
                val ox = p.x - cx; val oy = p.y - cyc
                val lv = -ox * rsa + oy * rca
                if (lv > lvMax) lvMax = lv
            }
            val luSpan = maxOf(1f, luMax - luMin); val lvSpan = maxOf(1f, lvMax - lvMin)
            // #14 roll-stable: the crease→lash COLOR blend and DENSITY ramp are now driven by the
            // lid-local V (tv, computed per-pixel below) — the same roll-aligned frame the box-UV
            // material + shimmer flakes already use — instead of screen-vertical Y. So when the head
            // rolls, the darker lash colour + denser coverage rotate WITH the eye. The mask is now a
            // flat feathered alpha (shader = null); the old vertical LinearGradient density is
            // reproduced per-pixel as `dens` from tv.
            // #8(a) carve the eye OPENING out of the shadow mask so pigment/shimmer never
            // tint the sclera or iris of an open eye. Boolean DIFFERENCE instead of the
            // EVEN_ODD dual-contour: the region and eye rings are near-tangent at the eye
            // corners (226/243 vs 33/133) and the independent Catmull-Rom densifications
            // can overshoot into a crossing there — under EVEN_ODD the crossed overlap
            // INVERTS into painted slivers that flicker frame to frame; a true boolean op
            // just subtracts whatever overlaps. (drawLips keeps EVEN_ODD: its inner ring
            // sits well inside the outer, no tangency.) MIRROR of iOS.
            val eyeRing = if (ri == 0) EYE_RING_0 else EYE_RING_1
            val regionRing = if (CONTOUR_SMOOTH) smoothRing(pts) else pts
            val openRing = eyeRing.map { pt(snap, it) }.let { if (CONTOUR_SMOOTH) smoothRing(it) else it }
            val path = scratchPath.apply { // #76 reused scratch — consumed by rasterMask below
                rewind()
                fillType = Path.FillType.WINDING // reused scratch — undo a stale EVEN_ODD
                regionRing.forEachIndexed { i, p -> if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y) }
                close()
            }
            val hole = scratchPath2.apply {
                rewind()
                openRing.forEachIndexed { i, p -> if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y) }
                close()
            }
            if (!path.op(hole, Path.Op.DIFFERENCE)) {
                // Path.op can fail on degenerate input — fall back to the old carve.
                path.fillType = Path.FillType.EVEN_ODD
                path.addPath(hole)
            }
            rasterMask(path, feather, bb, null, SLOT_SHADOW_L + ri)
            val p85 = maskP85(rgb, w, bb) // #45 region-local lightThin threshold
            for (yy in 0 until bb.h) {
                val py = bb.y0 + yy
                val mrow = yy * bb.w
                val prow = py * w + bb.x0
                for (xx in 0 until bb.w) {
                    val ma = (maskPx[mrow + xx] ushr 24) and 0xFF
                    if (ma == 0) continue
                    val pi = prow + xx
                    val cc = rgb[pi]
                    val br = ((cc ushr 16) and 0xFF) / 255f
                    val bg = ((cc ushr 8) and 0xFF) / 255f
                    val bb2 = (cc and 0xFF) / 255f
                    val y = lum(br, bg, bb2)
                    // Light-aware: thin pigment over catch-lights so highlights show through.
                    val hf = (1f - smoothstep(0.85f, 1f, y)) * lightThin(y, p85)
                    // Lid-local frame (#14 + 2.3 box-UV material): rotate the pixel into the roll-
                    // aligned lid frame once, reuse for the crease→lash color/density AND the material.
                    val ox = (bb.x0 + xx) - cx; val oy = py - cyc
                    val lu = ((ox * rca + oy * rsa) - luMin) / luSpan
                    val tv = ((-ox * rsa + oy * rca) - lvMin) / lvSpan // 0 crease → 1 lash (roll-stable)
                    val tvc = tv.coerceIn(0f, 1f)
                    // Below the upper-lash line (tv > 1) the clamped ramp painted the
                    // darkest color2 at full density across the visible under-eye strip
                    // (device-confirmed smudge, 2026-07-05): fade pigment out below the
                    // lash instead — shadow lives on the lid, not under the eye. The 10%
                    // floor keeps a whisper of soft falloff at the lower lash roots.
                    val underFade = 1f - 0.9f * smoothstep(1.0f, 1.4f, tv)
                    // Two-tone crease→lash color in LID space (#14): crease color → lash color2.
                    val ppr = pr + (qr - pr) * tvc
                    val ppg = pg + (qg - pg) * tvc
                    val ppb = pb + (qb - pb) * tvc
                    // Density ramp in LID space (#14): crease-soft (0.6) → lash-dense (1.0), now
                    // roll-stable. Unified with the iOS vgrad floor (0.6) — was 0.588 on Android.
                    val dens = 0.6f + 0.4f * tvc
                    // 2.3 box-UV material: modulate pigment density by a lid-anchored material
                    // sampled in lid-local UV (procedural now; swap sampleEyeMaterial for a PNG).
                    val matMul = if (EYE_MATERIAL_W > 0f) sampleEyeMaterial(lu, tv) else 1f
                    // #97 clamp: matMul (≤1.15) at legal op≥~0.87 pushes a>1 and the Soft-Light
                    // lerp extrapolates past the blend target — mirrors drawLips' aL clamp.
                    val a = (ma / 255f * op * hf * matMul * dens * underFade).coerceAtMost(1f)
                    if (a <= 0f) continue
                    var fr = cSoftLight(br, ppr, a); var fg = cSoftLight(bg, ppg, a); var fbb = cSoftLight(bb2, ppb, a)
                    if (shimmer > 0f && !suppressShimmer) {
                        // Realistic shimmer (2.6): scattered flakes anchored to lid-relative
                        // cells (so they stick to the lid, not the screen), a sparse subset
                        // twinkling over time, denser toward the lash, brightest in a catch-
                        // light band that slides with head yaw. Screen-added (soft rolloff) so
                        // a flake never blows to a flat white sticker. Flakes are weighted by the
                        // crease→lash density (`dens`) so they're denser toward the lash — the mask
                        // alpha is now flat, so `dens` carries the ramp (iOS uses mm*vgrad). MIRROR.
                        val ref = skinRef()
                        val lit = smoothstep(0.30f * ref, 0.75f * ref, y) // skin-relative lit floor
                        if (lit > 0f) {
                            val sheen = smoothstep(0.45f, 0.80f, y) * SHIMMER_SHEEN_W
                            val lx = ox * rca + oy * rsa   // lid-local x (roll-aligned; ox/oy hoisted above)
                            val ly = -ox * rsa + oy * rca  // lid-local y
                            val cellX = floor(lx / SHIMMER_CELL).toInt()
                            val cellY = floor(ly / SHIMMER_CELL).toInt()
                            val isFlake = smoothstep(SHIMMER_THR, SHIMMER_THR + SHIMMER_THR_W, hash01(cellX, cellY, 0))
                            var sparkle = 0f
                            if (isFlake > 0f) {
                                val phase = hash01(cellX, cellY, 1) * 6.2831853f
                                val tw = 0.5f + 0.5f * sin(frameCounter * SHIMMER_SPEED + phase)
                                val u = xx.toFloat() / maxOf(1, bb.w - 1).toFloat()
                                var bc = 0.5f
                                if (snap.hasPose) bc += (snap.headYaw * SHIMMER_BAND_K).coerceIn(-0.35f, 0.35f)
                                val band = SHIMMER_BAND_FLOOR +
                                    (1f - SHIMMER_BAND_FLOOR) * (1f - smoothstep(0f, SHIMMER_BANDW, abs(u - bc)))
                                sparkle = isFlake * tw * band * SHIMMER_FLAKE_W
                            }
                            // No lightThin — flakes ARE highlights. Slight tint toward the pigment.
                            // *dens carries the crease→lash density (mask is flat now) == iOS mm*vgrad.
                            // *underFade: no sparkle in the under-eye strip either.
                            val g = shimmer * (ma / 255f) * dens * lit * (sheen + sparkle) * underFade
                            // Duochrome (2.5): per-cell hue variation (rotate RGB toward the next
                            // channel) so flakes read multi-tonal, not one flat hue. SHIMMER_DUO=0 off.
                            val duo = hash01(cellX, cellY, 2) * SHIMMER_DUO
                            val tR = ppr + (ppg - ppr) * duo
                            val tG = ppg + (ppb - ppg) * duo
                            val tB = ppb + (ppr - ppb) * duo
                            val gr = g * (0.85f + 0.15f * tR)
                            val ggl = g * (0.85f + 0.15f * tG)
                            val gb = g * (0.85f + 0.15f * tB)
                            fr = cScreenAdd(fr, gr); fg = cScreenAdd(fg, ggl); fbb = cScreenAdd(fbb, gb)
                        }
                    }
                    rgb[pi] = (to8(fr) shl 16) or (to8(fg) shl 8) or to8(fbb)
                }
            }
        }
        // 2.5 inner-corner highlight: a small champagne dab at each tear-duct corner.
        if (INNER_CORNER_W > 0f) drawInnerCornerLight(rgb, w, h, snap, color, op)
    }

    /** Inner-corner (tear-duct) highlight (2.5): a small soft champagne dab at each inner
     *  eye corner, screen-added so it brightens like real highlighter. Tinted from the crease
     *  pigment lightened toward white; hidden on blink. INNER_CORNER_W=0 disables. */
    private fun drawInnerCornerLight(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float) {
        val pr = ((color ushr 16) and 0xFF) / 255f
        val pg = ((color ushr 8) and 0xFF) / 255f
        val pb = (color and 0xFF) / 255f
        val hr = pr + (1f - pr) * INNER_CORNER_TINT
        val hg = pg + (1f - pg) * INNER_CORNER_TINT
        val hb = pb + (1f - pb) * INNER_CORNER_TINT
        innerCornerOne(rgb, w, h, snap, INNER_CORNER_0, EAR_0, snap.blinkRight, hr, hg, hb, op * eyeVisibleGate(snap, EAR_0, EAR_1))
        innerCornerOne(rgb, w, h, snap, INNER_CORNER_1, EAR_1, snap.blinkLeft, hr, hg, hb, op * eyeVisibleGate(snap, EAR_1, EAR_0))
    }

    private fun innerCornerOne(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, idx: Int, ear: IntArray, blink: Float,
        hr: Float, hg: Float, hb: Float, op: Float,
    ) {
        val gate = eyeOpenGate(snap, ear, blink) * op * INNER_CORNER_W
        if (gate <= 0f) return
        val cpt = pt(snap, idx)
        val r = faceScale(0.040f, 0.020f) // #44 face-width basis (was eye-sized on far faces)
        if (r < 1f) return
        val bb = bboxOf(listOf(PointF(cpt.x - r, cpt.y - r), PointF(cpt.x + r, cpt.y + r)), 0f, w, h) ?: return
        for (yy in 0 until bb.h) {
            val py = bb.y0 + yy
            val prow = py * w + bb.x0
            for (xx in 0 until bb.w) {
                val dx = (bb.x0 + xx) - cpt.x; val dy = py - cpt.y
                val nd = hypot(dx.toDouble(), dy.toDouble()).toFloat() / r
                if (nd >= 1f) continue
                val t = smoothstep(1f, 0f, nd); val g = t * t * gate
                if (g <= 0f) continue
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                rgb[pi] = (to8(cScreenAdd(br, g * hr)) shl 16) or
                    (to8(cScreenAdd(bg, g * hg)) shl 8) or to8(cScreenAdd(bb2, g * hb))
            }
        }
    }

    /** Fuller, darker brows — Multiply toward the brow color, gated to the darker
     *  (hair) pixels inside the brow polygon so the skin between hairs is spared. */
    private fun drawBrows(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float) {
        // D.5 mesh path (see drawBrowsMesh); legacy 10-pt polygon = kill-switch.
        if (MESH_MAKEUP) {
            val mesh = makeupMesh
            val tex = browTex
            if (mesh?.feature(MakeupMesh.FEATURE_BROW_L) != null && tex != null) {
                drawBrowsMesh(rgb, w, h, snap, mesh, tex, color, op)
                return
            }
        }
        val pr = ((color ushr 16) and 0xFF) / 255f
        val pg = ((color ushr 8) and 0xFF) / 255f
        val pb = (color and 0xFF) / 255f
        for ((ri, region) in listOf(LEFT_BROW, RIGHT_BROW).withIndex()) {
            val pts = region.map { pt(snap, it) }
            val feather = faceScale(0.016f, 0.008f) + 2f // #44 face-width basis
            val bb = bboxOf(pts, feather + 2f, w, h) ?: continue
            rasterMask(pathOf(snap, region), feather, bb, null, SLOT_BROW_L + ri)
            val p85 = maskP85(rgb, w, bb) // #45 region-local lightThin threshold
            for (yy in 0 until bb.h) {
                val mrow = yy * bb.w
                val prow = (bb.y0 + yy) * w + bb.x0
                for (xx in 0 until bb.w) {
                    val ma = (maskPx[mrow + xx] ushr 24) and 0xFF
                    if (ma == 0) continue
                    val pi = prow + xx
                    val cc = rgb[pi]
                    val br = ((cc ushr 16) and 0xFF) / 255f
                    val bg = ((cc ushr 8) and 0xFF) / 255f
                    val bb2 = (cc and 0xFF) / 255f
                    val y = lum(br, bg, bb2)
                    val ref = skinRef()
                    val hairGate = 1f - smoothstep(0.50f * ref, 0.80f * ref, y) // darken hairs, not skin gaps
                    // lightThin (2.4): let brow-bone catch-lights read through so the Multiply
                    // doesn't sticker at grazing light.
                    val a = ma / 255f * op * hairGate * lightThin(y, p85)
                    if (a <= 0f) continue
                    rgb[pi] = (to8(cMultiply(br, pr, a)) shl 16) or  // Multiply toward brow color
                        (to8(cMultiply(bg, pg, a)) shl 8) or to8(cMultiply(bb2, pb, a))
                }
            }
        }
    }

    private fun drawBlush(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float) {
        // D.4 mesh path (see drawBlushMesh); legacy rotated ellipse = kill-switch.
        if (MESH_MAKEUP) {
            val mesh = makeupMesh
            val tex = blushTex
            if (mesh?.feature(MakeupMesh.FEATURE_BLUSH_L) != null && tex != null) {
                drawBlushMesh(rgb, w, h, snap, mesh, tex, color, op)
                return
            }
        }
        val pr = ((color ushr 16) and 0xFF) / 255f
        val pg = ((color ushr 8) and 0xFF) / 255f
        val pb = (color and 0xFF) / 255f
        val baseR = faceScale(0.15f, 0.075f) // #44 face-width basis (was a quarter-face disc on far faces)
        // Face roll axis — the blush ellipse follows the cheekbone and tilts with head.
        val fl = pt(snap, 234); val frp = pt(snap, 454)
        val faceAngle = atan2((frp.y - fl.y).toDouble(), (frp.x - fl.x).toDouble()).toFloat()
        val ca = cos(faceAngle); val sa = sin(faceAngle)
        for (region in listOf(LEFT_CHEEK, RIGHT_CHEEK)) {
            val pts = region.map { pt(snap, it) }
            val cx = pts.map { it.x }.average().toFloat()
            val cy = pts.map { it.y }.average().toFloat()
            // Curvature-aware (2.11.3): oriented ellipse fitted from the cheek-landmark
            // spread along/perp to the face axis, mixed with the legacy circle by
            // BLUSH_ELLIPSE_MIX (0 = exact circle). Hugs the apple, not a flat disc.
            var maxU = 0f; var maxV = 0f
            for (q in pts) {
                val ox = q.x - cx; val oy = q.y - cy
                val u = abs(ox * ca + oy * sa); val v = abs(-ox * sa + oy * ca)
                if (u > maxU) maxU = u; if (v > maxV) maxV = v
            }
            val rx = maxOf(1f, baseR * (1f - BLUSH_ELLIPSE_MIX) + maxU * BLUSH_ELLIPSE_PAD * BLUSH_ELLIPSE_MIX)
            val ry = maxOf(1f, baseR * (1f - BLUSH_ELLIPSE_MIX) + maxV * BLUSH_ELLIPSE_PAD * BLUSH_ELLIPSE_MIX)
            val rmax = maxOf(rx, ry)
            val bb = bboxOf(
                listOf(PointF(cx - rmax, cy - rmax), PointF(cx + rmax, cy + rmax)), 0f, w, h,
            ) ?: continue
            // #45 region-local lightThin threshold: the blush ellipse is procedural (no mask
            // to reuse), so run a cheap first pass over its pixels — 32-bin luma histogram
            // → approximate P85 — before painting. MIRROR of iOS.
            val hist = regionHist
            java.util.Arrays.fill(hist, 0)
            var total = 0
            for (yy in 0 until bb.h) {
                val py = bb.y0 + yy
                val prow = py * w + bb.x0
                for (xx in 0 until bb.w) {
                    val ox = (bb.x0 + xx) - cx; val oy = py - cy
                    val dxr = ox * ca + oy * sa; val dyr = -ox * sa + oy * ca
                    val ndx = dxr / rx; val ndy = dyr / ry
                    if (ndx * ndx + ndy * ndy >= 1f) continue
                    val cc = rgb[prow + xx]
                    val y = lum(
                        ((cc ushr 16) and 0xFF) / 255f,
                        ((cc ushr 8) and 0xFF) / 255f,
                        (cc and 0xFF) / 255f,
                    )
                    var bin = (y * (REGION_HIST_BINS - 1)).toInt()
                    if (bin < 0) bin = 0 else if (bin >= REGION_HIST_BINS) bin = REGION_HIST_BINS - 1
                    hist[bin]++; total++
                }
            }
            val p85 = if (total > 0) percentile(hist, total, 0.85f) else -1f
            for (yy in 0 until bb.h) {
                val py = bb.y0 + yy
                val prow = py * w + bb.x0
                for (xx in 0 until bb.w) {
                    val ox = (bb.x0 + xx) - cx; val oy = py - cy
                    val dxr = ox * ca + oy * sa; val dyr = -ox * sa + oy * ca
                    val nd = sqrt((dxr / rx) * (dxr / rx) + (dyr / ry) * (dyr / ry))
                    if (nd >= 1f) continue
                    // Gaussian-like falloff: concentrated at the apple, very soft
                    // edges (squaring the ramp removes the visible ring).
                    val t = smoothstep(1f, 0f, nd)
                    val aMask = t * t // 1 at apple → 0 at edge
                    val pi = prow + xx
                    val cc = rgb[pi]
                    val br = ((cc ushr 16) and 0xFF) / 255f
                    val bg = ((cc ushr 8) and 0xFF) / 255f
                    val bb2 = (cc and 0xFF) / 255f
                    val y = lum(br, bg, bb2)
                    val hf = (1f - smoothstep(0.85f, 1f, y)) * lightThin(y, p85) // thin over catch-lights
                    val a = aMask * op * hf
                    if (a <= 0f) continue
                    rgb[pi] = (to8(cSoftLight(br, pr, a)) shl 16) or
                        (to8(cSoftLight(bg, pg, a)) shl 8) or to8(cSoftLight(bb2, pb, a))
                }
            }
        }
    }

    // ---- eyeliner (procedural upper lash-line stroke + optional wing) -------

    private fun centroidOf(snap: FaceSnapshot, idx: IntArray): PointF {
        var sx = 0f; var sy = 0f
        for (id in idx) { val q = pt(snap, id); sx += q.x; sy += q.y }
        return PointF(sx / idx.size, sy / idx.size)
    }

    private fun drawEyeliner(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float) {
        // D.3 SDF stroke (vector, not texture — research verdict); legacy polygon
        // fill = kill-switch via meshMakeup.
        if (MESH_MAKEUP) {
            eyelinerOneSdf(rgb, w, h, snap, color, op * eyeVisibleGate(snap, EAR_0, EAR_1), LASH_UP_0, EYE_RING_0, EAR_0, snap.blinkRight)
            eyelinerOneSdf(rgb, w, h, snap, color, op * eyeVisibleGate(snap, EAR_1, EAR_0), LASH_UP_1, EYE_RING_1, EAR_1, snap.blinkLeft)
            return
        }
        eyelinerOne(rgb, w, h, snap, color, op * eyeVisibleGate(snap, EAR_0, EAR_1), LASH_UP_0, EYE_RING_0, EAR_0, snap.blinkRight, SLOT_LINER0)
        eyelinerOne(rgb, w, h, snap, color, op * eyeVisibleGate(snap, EAR_1, EAR_0), LASH_UP_1, EYE_RING_1, EAR_1, snap.blinkLeft, SLOT_LINER1)
    }

    /**
     * Builds the eyeliner centreline into [sdfX]/[sdfY]/[sdfW] and returns how many points
     * it wrote, or 0 when there is nothing to draw. The resulting strength lands in
     * [linerGate].
     *
     * Extracted so the CPU stroke and the GPU stroke are the SAME geometry, not two
     * implementations of one description. A liner that sits a pixel differently on one
     * path than the other is exactly the kind of difference nobody catches in review and
     * everybody notices on their own face.
     */
    private fun buildLinerCenterline(
        snap: FaceSnapshot, op: Float,
        lash: IntArray, eyeRing: IntArray, ear: IntArray, blink: Float,
    ): Int {
        linerGate = 0f
        val open = eyeOpenGate(snap, ear, blink) // 1 open → 0 closed
        val gate = open * op
        if (gate <= 0.01f) return 0
        val pts = lash.map { pt(snap, it) } // inner → outer
        val n = pts.size
        if (n < 3) return 0
        val c = centroidOf(snap, eyeRing)
        val eyeW = hypot((pts[n - 1].x - pts[0].x).toDouble(), (pts[n - 1].y - pts[0].y).toDouble()).toFloat()
        if (eyeW < 6f) return 0
        val tight = eyelinerStyle == "tightline"
        val baseThick = eyeW * (if (tight) 0.05f else 0.11f) * (THICK_FLOOR + (1f - THICK_FLOOR) * open)
        val waterOff = if (tight) eyeW * 0.018f else 0f
        // Centerline = lash points (tightline-nudged) offset outward by half the
        // local tapered thickness; per-point half-width carries the taper.
        val m = if (eyelinerStyle == "wing") n + 1 else n
        // E.4: reused SDF scratch — zero per-frame allocation on this hot path.
        val cxA = sdfCx; val cyA = sdfCy; val hwA = sdfHw
        for (i in 0 until n) {
            val t = i.toFloat() / (n - 1)
            val thick = baseThick * (0.30f + 0.70f * t) // linerWidthProfile
            var nx = pts[i].x - c.x; var ny = pts[i].y - c.y
            val len = maxOf(0.001f, hypot(nx.toDouble(), ny.toDouble()).toFloat()); nx /= len; ny /= len
            val bx = pts[i].x - nx * waterOff; val by = pts[i].y - ny * waterOff
            cxA[i] = bx + nx * thick * 0.5f
            cyA[i] = by + ny * thick * 0.5f
            hwA[i] = maxOf(0.5f, thick * 0.5f)
        }
        if (m > n) {
            // Wing tip continues the lash tangent up-and-out; width tapers to a point.
            var tx = pts[n - 1].x - pts[n - 2].x; var ty = pts[n - 1].y - pts[n - 2].y
            val tl = maxOf(0.001f, hypot(tx.toDouble(), ty.toDouble()).toFloat()); tx /= tl; ty /= tl
            var nx = pts[n - 1].x - c.x; var ny = pts[n - 1].y - c.y
            val nl = maxOf(0.001f, hypot(nx.toDouble(), ny.toDouble()).toFloat()); nx /= nl; ny /= nl
            val wingLen = eyeW * 0.18f
            cxA[n] = cxA[n - 1] + tx * wingLen * 0.8f + nx * wingLen * 0.6f
            cyA[n] = cyA[n - 1] + ty * wingLen * 0.8f + ny * wingLen * 0.6f
            hwA[n] = maxOf(0.5f, hwA[n - 1] * 0.25f)
        }
        // Catmull-Rom densify (open polyline, endpoints clamped), 4 samples/segment.
        val dn = (m - 1) * 4 + 1
        val dxA = sdfX; val dyA = sdfY; val dwA = sdfW
        var k = 0
        for (i in 0 until m - 1) {
            val p0x = cxA[maxOf(0, i - 1)]; val p0y = cyA[maxOf(0, i - 1)]
            val p1x = cxA[i]; val p1y = cyA[i]
            val p2x = cxA[i + 1]; val p2y = cyA[i + 1]
            val p3x = cxA[minOf(m - 1, i + 2)]; val p3y = cyA[minOf(m - 1, i + 2)]
            val steps = if (i == m - 2) 5 else 4 // final segment includes t=1 once
            for (s in 0 until steps) {
                val t = s / 4f
                val t2 = t * t; val t3 = t2 * t
                dxA[k] = 0.5f * (2f * p1x + (-p0x + p2x) * t +
                    (2f * p0x - 5f * p1x + 4f * p2x - p3x) * t2 + (-p0x + 3f * p1x - 3f * p2x + p3x) * t3)
                dyA[k] = 0.5f * (2f * p1y + (-p0y + p2y) * t +
                    (2f * p0y - 5f * p1y + 4f * p2y - p3y) * t2 + (-p0y + 3f * p1y - 3f * p2y + p3y) * t3)
                dwA[k] = hwA[i] + (hwA[i + 1] - hwA[i]) * t
                k++
            }
        }
        linerGate = gate
        return dn
    }

    /**
     * D.3 SDF eyeliner (parity: `linerBandAlpha` / `linerWidthProfile`): a
     * Catmull-Rom-densified centerline along the upper lash ring, rendered as a
     * signed-distance band with per-vertex half-width — a crisp anti-aliased
     * stroke with no polygon-fill jaggies and no mask-blur feather. Same
     * geometry inputs as the legacy path (eye-centroid outward normal, tightline
     * waterline nudge, wing flick continuing the lash tangent, blink thinning
     * via THICK_FLOOR + the EAR/blendshape open gate). Multiply composite;
     * always full-res (1–3px features die at half-res). MIRROR iOS.
     */
    private fun eyelinerOneSdf(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float,
        lash: IntArray, eyeRing: IntArray, ear: IntArray, blink: Float,
    ) {
        val dn = buildLinerCenterline(snap, op, lash, eyeRing, ear, blink)
        if (dn == 0) return
        val gate = linerGate
        val dxA = sdfX; val dyA = sdfY; val dwA = sdfW
        // Band raster: per pixel in the padded bbox, distance to the nearest
        // centerline segment (tracking its interpolated half-width) → AA alpha.
        val aa = 0.75f
        var maxHw = 0f
        var minX = Float.MAX_VALUE; var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE; var maxYv = -Float.MAX_VALUE
        for (i in 0 until dn) {
            if (dwA[i] > maxHw) maxHw = dwA[i]
            if (dxA[i] < minX) minX = dxA[i]
            if (dxA[i] > maxX) maxX = dxA[i]
            if (dyA[i] < minY) minY = dyA[i]
            if (dyA[i] > maxYv) maxYv = dyA[i]
        }
        val pad = maxHw + aa + 1f
        val bx0 = maxOf(0, floor(minX - pad).toInt()); val bx1 = minOf(w - 1, ceil(maxX + pad).toInt())
        val by0 = maxOf(0, floor(minY - pad).toInt()); val by1 = minOf(h - 1, ceil(maxYv + pad).toInt())
        if (bx0 > bx1 || by0 > by1) return
        val tr = ((color ushr 16) and 0xFF) / 255f
        val tg = ((color ushr 8) and 0xFF) / 255f
        val tb = (color and 0xFF) / 255f
        // Linear-light pigment, hoisted: cMultiply decodes the PRODUCT colour on every
        // channel of every painted pixel, and the product colour does not change inside
        // the loop. Three table lookups per pixel, for a value that is constant per call.
        val ltr = s2l(tr); val ltg = s2l(tg); val ltb = s2l(tb)

        // ---- Per-row segment cull ----
        //
        // The loop below used to test the pixel against ALL 36 densified centreline
        // segments, and only look at the resulting alpha afterwards. Measured on device
        // (HONOR BRP-NX1, 2026-09-11) this made a 1-3 px line the most expensive effect in
        // the whole overlay — 19-21 ms, against 4.6 ms for the sclera lift which covers a
        // comparable box. It also barely moved between samples, which is the signature of
        // a cost that depends on the box and not on the content: roughly two thirds of the
        // pixels in a diagonal stroke's axis-aligned box are empty, and each was paying a
        // full 36-segment scan to find that out.
        //
        // The stroke is near-monotone in y, so for any given row only a handful of segments
        // can possibly be the nearest one. The reach is the GLOBAL maximum half-width, not
        // each segment's own — that is what makes the cull provably output-IDENTICAL rather
        // than merely close: a segment rejected at |Δy| > maxHw + aa is farther than the
        // widest the band ever gets, so neither it nor anything behind it could have
        // produced a visible alpha, whichever of them happened to win the distance test.
        val reach = maxHw + aa
        for (i in 0 until dn - 1) {
            sdfSegLo[i] = minOf(dyA[i], dyA[i + 1]) - reach
            sdfSegHi[i] = maxOf(dyA[i], dyA[i + 1]) + reach
        }
        for (py in by0..by1) {
            val cyp = py + 0.5f
            var nAct = 0
            var axMin = Float.MAX_VALUE; var axMax = -Float.MAX_VALUE
            for (i in 0 until dn - 1) {
                if (cyp < sdfSegLo[i] || cyp > sdfSegHi[i]) continue
                sdfActive[nAct++] = i
                val lo = minOf(dxA[i], dxA[i + 1]); val hi = maxOf(dxA[i], dxA[i + 1])
                if (lo < axMin) axMin = lo
                if (hi > axMax) axMax = hi
            }
            if (nAct == 0) continue
            // Same argument on the other axis: a pixel farther than `reach` in x from every
            // surviving segment cannot be painted, so the row need not be walked end to end.
            val rx0 = maxOf(bx0, floor(axMin - reach).toInt())
            val rx1 = minOf(bx1, ceil(axMax + reach).toInt())
            val prow = py * w
            for (px in rx0..rx1) {
                val cxp = px + 0.5f
                var best = Float.MAX_VALUE
                var bestHw = 0f
                for (a in 0 until nAct) {
                    val i = sdfActive[a]
                    val ax = dxA[i]; val ay = dyA[i]
                    val vx = dxA[i + 1] - ax; val vy = dyA[i + 1] - ay
                    val wx = cxp - ax; val wy = cyp - ay
                    val vv = vx * vx + vy * vy
                    val tSeg = if (vv > 1e-6f) ((wx * vx + wy * vy) / vv).coerceIn(0f, 1f) else 0f
                    val ex = wx - vx * tSeg; val ey = wy - vy * tSeg
                    val d2 = ex * ex + ey * ey
                    if (d2 < best) {
                        best = d2
                        bestHw = dwA[i] + (dwA[i + 1] - dwA[i]) * tSeg
                    }
                }
                val dist = sqrt(best)
                val alpha = (1f - smoothstep(bestHw - aa, bestHw + aa, dist)) * gate
                if (alpha > 0.003f) {
                    val pi = prow + px
                    val cc = rgb[pi]
                    val rr = cMultiplyLin(((cc ushr 16) and 0xFF) / 255f, ltr, alpha)
                    val gg = cMultiplyLin(((cc ushr 8) and 0xFF) / 255f, ltg, alpha)
                    val bb = cMultiplyLin((cc and 0xFF) / 255f, ltb, alpha)
                    rgb[pi] = (to8(rr) shl 16) or (to8(gg) shl 8) or to8(bb)
                }
            }
        }
    }

    /** Builds a thin, tapered sliver above the upper lash line (thin at the inner
     *  corner, thicker toward the outer corner) and fills it. The outward normal
     *  comes from the eye centroid so the stroke sits on the lid, not the eyeball.
     *  "wing" adds an up-and-out flick at the outer corner; hidden on blink (EAR). */
    private fun eyelinerOne(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, color: Int, op: Float,
        lash: IntArray, eyeRing: IntArray, ear: IntArray, blink: Float, slot: Int,
    ) {
        val open = eyeOpenGate(snap, ear, blink) // 1 open → 0 closed
        val gate = open * op // hide on blink
        if (gate <= 0f) return
        val pts = lash.map { pt(snap, it) } // inner → outer
        val n = pts.size
        if (n < 3) return
        val c = centroidOf(snap, eyeRing)
        val eyeW = hypot((pts[n - 1].x - pts[0].x).toDouble(), (pts[n - 1].y - pts[0].y).toDouble()).toFloat()
        if (eyeW < 6f) return
        // Taper thickness as the lid closes (2.11.4) — thins, not just fades. Fully open = unchanged.
        // Tightline (2.5): a thinner stroke nudged toward the eye so it hugs the lash root /
        // waterline instead of sitting up on the lid.
        val tight = eyelinerStyle == "tightline"
        val baseThick = eyeW * (if (tight) 0.05f else 0.11f) * (THICK_FLOOR + (1f - THICK_FLOOR) * open)
        val waterOff = if (tight) eyeW * 0.018f else 0f
        val basePts = if (!tight) pts else pts.map { p ->
            var nx = p.x - c.x; var ny = p.y - c.y
            val len = maxOf(0.001f, hypot(nx.toDouble(), ny.toDouble()).toFloat())
            PointF(p.x - nx / len * waterOff, p.y - ny / len * waterOff) // toward centroid (into waterline)
        }
        val top = ArrayList<PointF>(n)
        for (i in 0 until n) {
            val t = i.toFloat() / (n - 1)
            val thick = baseThick * (0.30f + 0.70f * t) // taper thin→thick
            var nx = basePts[i].x - c.x; var ny = basePts[i].y - c.y
            val len = maxOf(0.001f, hypot(nx.toDouble(), ny.toDouble()).toFloat()); nx /= len; ny /= len
            top.add(PointF(basePts[i].x + nx * thick, basePts[i].y + ny * thick))
        }
        val poly = ArrayList<PointF>()
        poly.addAll(basePts) // bottom: lash line inner→outer
        if (eyelinerStyle == "wing") {
            val outer = pts[n - 1]; val prev = pts[n - 2]
            var tx = outer.x - prev.x; var ty = outer.y - prev.y
            val tl = maxOf(0.001f, hypot(tx.toDouble(), ty.toDouble()).toFloat()); tx /= tl; ty /= tl
            var nx = outer.x - c.x; var ny = outer.y - c.y
            val nl = maxOf(0.001f, hypot(nx.toDouble(), ny.toDouble()).toFloat()); nx /= nl; ny /= nl
            val wingLen = eyeW * 0.18f
            poly.add(PointF(outer.x + tx * wingLen * 0.8f + nx * wingLen * 0.6f,
                outer.y + ty * wingLen * 0.8f + ny * wingLen * 0.6f))
        }
        for (i in top.indices.reversed()) poly.add(top[i]) // top: outer→inner
        val feather = faceScale(0.006f, 0.003f) + 1f // #44 face-width basis
        val bb = bboxOf(poly, feather + 2f, w, h) ?: return
        val path = scratchPath.apply { // #76 reused scratch — consumed by rasterMask below
            rewind()
            fillType = Path.FillType.WINDING
            moveTo(poly[0].x, poly[0].y)
            for (i in 1 until poly.size) lineTo(poly[i].x, poly[i].y)
            close()
        }
        rasterMask(path, feather, bb, null, slot)
        val p85 = maskP85(rgb, w, bb) // #45 region-local lightThin threshold
        val pr = ((color ushr 16) and 0xFF) / 255f
        val pg = ((color ushr 8) and 0xFF) / 255f
        val pb = (color and 0xFF) / 255f
        for (yy in 0 until bb.h) {
            val mrow = yy * bb.w
            val prow = (bb.y0 + yy) * w + bb.x0
            for (xx in 0 until bb.w) {
                val ma = (maskPx[mrow + xx] ushr 24) and 0xFF
                if (ma == 0) continue
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                // lightThin (2.4): let a lid catch-light read through the liner stroke.
                val a = ma / 255f * gate * lightThin(lum(br, bg, bb2), p85)
                if (a <= 0f) continue
                rgb[pi] = (to8(cMultiply(br, pr, a)) shl 16) or  // Multiply toward liner
                    (to8(cMultiply(bg, pg, a)) shl 8) or to8(cMultiply(bb2, pb, a))
            }
        }
    }

    // ---- sculpt (dodge/burn contour + highlight) ---------------------------

    private fun mid(a: PointF, b: PointF, t: Float) = PointF(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)

    /** Soft oriented-ellipse brush. [burn] darkens toward a cool gray (contour);
     *  otherwise dodges toward a warm white (highlight). Gaussian-ish falloff,
     *  gated to mid/bright skin so hair/nostrils/lashes are spared. */
    private fun softBrush(
        rgb: IntArray, w: Int, h: Int, cx: Float, cy: Float, rx: Float, ry: Float,
        angle: Float, cap: Float, burn: Boolean,
    ) {
        if (cap <= 0f || rx < 1f || ry < 1f) return
        val rmax = maxOf(rx, ry)
        val bb = bboxOf(listOf(PointF(cx - rmax, cy - rmax), PointF(cx + rmax, cy + rmax)), 0f, w, h) ?: return
        val ca = cos(angle); val sa = sin(angle)
        for (yy in 0 until bb.h) {
            val py = bb.y0 + yy
            val prow = py * w + bb.x0
            for (xx in 0 until bb.w) {
                val ox = (bb.x0 + xx) - cx; val oy = py - cy
                val dxr = ox * ca + oy * sa; val dyr = -ox * sa + oy * ca
                val ndx = dxr / rx; val ndy = dyr / ry
                val nd = sqrt(ndx * ndx + ndy * ndy)
                if (nd >= 1f) continue
                val t = smoothstep(1f, 0f, nd)
                val aMask = t * t
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                val y = lum(br, bg, bb2)
                val ref = skinRef()
                val skinish = smoothstep(0.18f * ref, 0.51f * ref, y)
                var a = aMask * cap * skinish
                if (a <= 0f) continue
                if (burn) {
                    // Shadow-aware burn (AO proxy, 2.11.1): full burn in natural hollows
                    // (darker skin), eased on lit cheekbones → sculpts instead of smearing.
                    val ao = AO_FLOOR + (1f - AO_FLOOR) * (1f - smoothstep(ref * 0.85f, ref * 1.15f, y))
                    a *= ao
                    // Cool shadow: darken R/G a touch more than B.
                    val nr = br * (1f - a * 0.95f); val ng = bg * (1f - a * 0.88f); val nb = bb2 * (1f - a * 0.80f)
                    rgb[pi] = (to8(nr) shl 16) or (to8(ng) shl 8) or to8(nb)
                } else {
                    a *= (1f - smoothstep(0.85f, 0.95f, y)) // skip true speculars (y≥0.95) — 2.11.2
                    val nr = br + (1f - br) * a * 0.9f; val ng = bg + (1f - bg) * a * 0.8f; val nb = bb2 + (1f - bb2) * a * 0.6f
                    rgb[pi] = (to8(nr) shl 16) or (to8(ng) shl 8) or to8(nb)
                }
            }
        }
    }

    /** Burn under the cheekbones (side→mouth-corner) and along the nose sides.
     *  Anchors derive from reliable landmarks (face sides 234/454, mouth corners
     *  61/291, nose 6/4); opacity is intentionally low + very soft. */
    /** R2: authored-UV face sculpt. Contour = Multiply toward a warm neutral
     *  (proportional darkening — tone-fair by construction) over the painted
     *  under-cheekbone/nose-side/jawline density; highlight = screen-add over
     *  the painted cheekbone-top/bridge/brow-bone/cupid's-bow density. Replaces
     *  the procedural dodge/burn bands on the mesh path. MIRROR iOS. */
    private fun drawSculptMesh(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot,
        mesh: MakeupMesh, tex: MakeupTexture, featureId: Int, amt: Float,
    ) {
        val subset = mesh.feature(featureId) ?: return
        MeshRaster.project(snap.xy, w, h, meshXy)
        val darken = featureId == MakeupMesh.FEATURE_CONTOUR
        val lowFx = meshLowFx
        // Sculpt layers are the softest of all — they take the coarse block mode
        // with the other soft layers (largest painted coverage in the set).
        val st = softStep
        MeshRaster.rasterize(meshXy, mesh.uv, mesh.tris, subset, w, h, st) { px, py, u, v ->
            // Only alpha (coverage) and red (density) are read below, so fetch only those
            // two — see MeshRaster.bilinearFetchAR. Bit-identical on both, and an empty
            // texel costs one filtered channel instead of four.
            val t = if (lowFx) MeshRaster.nearestFetchArgb(tex, u, v)
            else MeshRaster.bilinearFetchAR(tex, u, v)
            val cov = ((t ushr 24) and 0xFF) / 255f
            if (cov > 0.004f) {
                val density = ((t ushr 16) and 0xFF) / 255f
                val aC = cov * density * amt * 0.8f
                val gH = cov * density * amt * 0.30f
                if ((darken && aC > 0.002f) || (!darken && gH > 0.002f)) {
                    val yEnd = minOf(py + st, h)
                    val xEnd = minOf(px + st, w)
                    var byi = py
                    while (byi < yEnd) {
                        var bxi = px
                        while (bxi < xEnd) {
                            val pi = byi * w + bxi
                            val c = rgb[pi]
                            val rr0 = ((c ushr 16) and 0xFF) / 255f
                            val gg0 = ((c ushr 8) and 0xFF) / 255f
                            val bb0 = (c and 0xFF) / 255f
                            rgb[pi] = if (darken) {
                                (to8(cMultiplyLin(rr0, CONTOUR_R_LIN, aC)) shl 16) or
                                    (to8(cMultiplyLin(gg0, CONTOUR_G_LIN, aC)) shl 8) or
                                    to8(cMultiplyLin(bb0, CONTOUR_B_LIN, aC))
                            } else {
                                (to8(cScreenAdd(rr0, gH)) shl 16) or
                                    (to8(cScreenAdd(gg0, gH)) shl 8) or
                                    to8(cScreenAdd(bb0, gH))
                            }
                            bxi++
                        }
                        byi++
                    }
                }
            }
        }
    }

    private fun drawContour(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, amt: Float) {
        // R2 mesh path: authored contour texture; legacy dodge/burn = kill-switch.
        if (MESH_MAKEUP) {
            val mesh = makeupMesh
            val tex = contourTex
            if (mesh?.feature(MakeupMesh.FEATURE_CONTOUR) != null && tex != null) {
                drawSculptMesh(rgb, w, h, snap, mesh, tex, MakeupMesh.FEATURE_CONTOUR, amt)
                return
            }
        }
        val l = pt(snap, 234); val r = pt(snap, 454)
        val faceW = hypot((r.x - l.x).toDouble(), (r.y - l.y).toDouble()).toFloat()
        if (faceW < 8f) return
        val mouthL = pt(snap, 61); val mouthR = pt(snap, 291)
        val noseTop = pt(snap, 6); val noseTip = pt(snap, 4)
        val noseAngle = atan2((noseTip.y - noseTop.y).toDouble(), (noseTip.x - noseTop.x).toDouble()).toFloat()
        val capCheek = amt * 0.20f; val capNose = amt * 0.14f
        // Cheek hollows: elongated ellipse from the face side toward the mouth corner.
        val chL = mid(l, mouthL, 0.45f); val chR = mid(r, mouthR, 0.45f)
        val chAngL = atan2((mouthL.y - l.y).toDouble(), (mouthL.x - l.x).toDouble()).toFloat()
        val chAngR = atan2((mouthR.y - r.y).toDouble(), (mouthR.x - r.x).toDouble()).toFloat()
        softBrush(rgb, w, h, chL.x, chL.y, faceW * 0.20f, faceW * 0.055f, chAngL, capCheek, true)
        softBrush(rgb, w, h, chR.x, chR.y, faceW * 0.20f, faceW * 0.055f, chAngR, capCheek, true)
        // Nose sides: two thin vertical ellipses offset laterally from the bridge.
        val nMid = mid(noseTop, noseTip, 0.5f)
        val perpX = -sin(noseAngle); val perpY = cos(noseAngle)
        val off = faceW * 0.038f
        softBrush(rgb, w, h, nMid.x - perpX * off, nMid.y - perpY * off, faceW * 0.022f, faceW * 0.08f, noseAngle, capNose, true)
        softBrush(rgb, w, h, nMid.x + perpX * off, nMid.y + perpY * off, faceW * 0.022f, faceW * 0.08f, noseAngle, capNose, true)
    }

    /** Dodge the high points: nose bridge, cheekbone tops, cupid's bow, chin and
     *  the glabella/brow-bone center. Warm-white, soft, low opacity. */
    private fun drawHighlight(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, amt: Float) {
        // R2 mesh path: authored highlight texture; legacy bands = kill-switch.
        if (MESH_MAKEUP) {
            val mesh = makeupMesh
            val tex = highlightTex
            if (mesh?.feature(MakeupMesh.FEATURE_HIGHLIGHT) != null && tex != null) {
                drawSculptMesh(rgb, w, h, snap, mesh, tex, MakeupMesh.FEATURE_HIGHLIGHT, amt)
                return
            }
        }
        val l = pt(snap, 234); val r = pt(snap, 454)
        val faceW = hypot((r.x - l.x).toDouble(), (r.y - l.y).toDouble()).toFloat()
        if (faceW < 8f) return
        val faceAngle = atan2((r.y - l.y).toDouble(), (r.x - l.x).toDouble()).toFloat()
        val noseTop = pt(snap, 6); val noseTip = pt(snap, 4)
        val noseAngle = atan2((noseTip.y - noseTop.y).toDouble(), (noseTip.x - noseTop.x).toDouble()).toFloat()
        val philtrum = pt(snap, 164); val chin = pt(snap, 152); val glabella = pt(snap, 151); val forehead = pt(snap, 10)
        // Nose bridge.
        val nMid = mid(noseTop, noseTip, 0.45f)
        softBrush(rgb, w, h, nMid.x, nMid.y, faceW * 0.026f, faceW * 0.10f, noseAngle, amt * 0.28f, false)
        // #43 the 'raise up the face' offsets are rotated into the face frame — a raw
        // buffer-y lift (cy - faceW*0.02) points sideways on portrait (rotation 90/270)
        // buffers, where buffer-up isn't face-up. Local (0,-k) rotated by the 234↔454
        // faceAngle = (k·sin, -k·cos). MIRROR of iOS.
        val ca = cos(faceAngle); val sa = sin(faceAngle)
        val raise = faceW * 0.02f
        val rox = raise * sa; val roy = -raise * ca
        // Cheekbone tops (cheek centroid, raised toward the eye).
        val clc = centroidOf(snap, LEFT_CHEEK); val crc = centroidOf(snap, RIGHT_CHEEK)
        softBrush(rgb, w, h, clc.x + rox, clc.y + roy, faceW * 0.10f, faceW * 0.05f, faceAngle, amt * 0.22f, false)
        softBrush(rgb, w, h, crc.x + rox, crc.y + roy, faceW * 0.10f, faceW * 0.05f, faceAngle, amt * 0.22f, false)
        // Cupid's bow (above the upper lip).
        softBrush(rgb, w, h, philtrum.x, philtrum.y, faceW * 0.045f, faceW * 0.025f, faceAngle, amt * 0.20f, false)
        // Chin (raised up the face, same rotated offset).
        softBrush(rgb, w, h, chin.x + rox, chin.y + roy, faceW * 0.05f, faceW * 0.035f, faceAngle, amt * 0.16f, false)
        // Glabella / brow-bone center (subtle).
        val fc = mid(glabella, forehead, 0.5f)
        softBrush(rgb, w, h, fc.x, fc.y, faceW * 0.07f, faceW * 0.06f, faceAngle, amt * 0.14f, false)
    }

    // ---- selective brightening (teeth / sclera / under-eye) ----------------

    /** Whitens teeth inside the inner-lip opening: desaturate (kills yellow) +
     *  lift, gated to bright low-saturation pixels so gums/tongue/lips are spared. */
    private fun drawTeethWhiten(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, amt: Float) {
        // Gate on mouth-openness (jawOpen blendshape): teeth are only visible when the
        // mouth is open, so fade whitening out on a closed mouth (avoids whitening the
        // pressed-lip seam). No blendshapes → keep prior behavior (bright+sat gate copes).
        val amtJaw = amt * (
            if (snap.hasBlend) smoothstep(JAW_TEETH_LO, JAW_TEETH_HI, snap.jawOpen)
            else smoothstep(JAW_TEETH_GEO_LO, JAW_TEETH_GEO_HI, jawOpenGeo(snap))
        )
        if (amtJaw <= 0f) return
        val pts = INNER_LIPS.map { pt(snap, it) }
        val feather = fw * 0.004f + 1.5f
        val bb = bboxOf(pts, feather + 2f, w, h) ?: return
        rasterMask(pathOf(snap, INNER_LIPS), feather, bb, null, SLOT_TEETH)
        // 2.6 tone-even (re-scoped to Phase-3 tone work): measure the teeth luma percentile band
        // so each tooth can be normalized onto a canonical bright-even target (de-shadows uneven
        // teeth regardless of lighting). Per-region CDF→remap; TEETH_EVEN_W=0 disables.
        var pLo = 0f; var pHi = 1f; var doEven = false
        if (TEETH_EVEN_W > 0f) {
            val hist = IntArray(TEETH_BINS); var total = 0
            for (yy in 0 until bb.h) {
                val mrow = yy * bb.w
                val prow = (bb.y0 + yy) * w + bb.x0
                for (xx in 0 until bb.w) {
                    if (((maskPx[mrow + xx] ushr 24) and 0xFF) == 0) continue
                    val cc = rgb[prow + xx]
                    val br = ((cc ushr 16) and 0xFF) / 255f
                    val bg = ((cc ushr 8) and 0xFF) / 255f
                    val bb2 = (cc and 0xFF) / 255f
                    val y = lum(br, bg, bb2)
                    if (smoothstep(0.25f, 0.5f, y) <= 0f) continue            // same bright gate as apply
                    val mx = maxOf(br, bg, bb2); val mn = minOf(br, bg, bb2)
                    val sat = if (mx > 1e-3f) (mx - mn) / mx else 0f
                    if (1f - smoothstep(0.35f, 0.6f, sat) <= 0f) continue     // same sat gate as apply
                    var bin = (y * (TEETH_BINS - 1)).toInt()
                    if (bin < 0) bin = 0 else if (bin >= TEETH_BINS) bin = TEETH_BINS - 1
                    hist[bin]++; total++
                }
            }
            if (total >= TEETH_MIN_PIX) {
                pLo = percentile(hist, total, 0.2f); pHi = percentile(hist, total, 0.8f)
                if (pHi - pLo > 0.02f) doEven = true
            }
        }
        for (yy in 0 until bb.h) {
            val mrow = yy * bb.w
            val prow = (bb.y0 + yy) * w + bb.x0
            for (xx in 0 until bb.w) {
                val ma = (maskPx[mrow + xx] ushr 24) and 0xFF
                if (ma == 0) continue
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                val y = lum(br, bg, bb2)
                val bright = smoothstep(0.25f, 0.5f, y) // teeth are light; skip dark mouth
                if (bright <= 0f) continue
                val mx = maxOf(br, bg, bb2); val mn = minOf(br, bg, bb2)
                val sat = if (mx > 1e-3f) (mx - mn) / mx else 0f
                val satGate = 1f - smoothstep(0.35f, 0.6f, sat) // skip red gums/tongue
                val a = ma / 255f * amtJaw * bright * satGate
                if (a <= 0f) continue
                // Hue-aware (2.11.5): target the yellow cast (B below the R/G average)
                // instead of graying every hue, so teeth read whiter (not grayer).
                // Neutral teeth (yellow≈0) get only the brighten lift.
                val rg = (br + bg) * 0.5f
                val yellowGate = smoothstep(YELLOW_LO, YELLOW_HI, (rg - bb2).coerceAtLeast(0f))
                var nr = br
                var ng = bg
                var nb = bb2 + (rg - bb2) * DEYELLOW * yellowGate // lift blue toward neutral → de-yellow
                nr += (1f - nr) * WHITEN_LIFT; ng += (1f - ng) * WHITEN_LIFT; nb += (1f - nb) * WHITEN_LIFT
                if (doEven) {
                    // 2.6 tone-even: normalize this tooth's luma onto the canonical bright band.
                    val s = toneEvenScale(y, pLo, pHi, TEETH_TARGET_LO, TEETH_TARGET_HI, TEETH_EVEN_W)
                    nr *= s; ng *= s; nb *= s
                }
                rgb[pi] = (to8(br + (nr - br) * a) shl 16) or
                    (to8(bg + (ng - bg) * a) shl 8) or to8(bb2 + (nb - bb2) * a)
            }
        }
    }

    /** Brightens + de-reddens the eye whites (sclera): inside the eye opening but
     *  outside the iris, gated to bright pixels + EAR (hides on blink). */
    private fun drawEyeBrighten(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, amt: Float) {
        brightenOneSclera(rgb, w, h, snap, amt * eyeVisibleGate(snap, EAR_0, EAR_1), IRIS0_CENTER, IRIS0_RING, EYE_RING_0, EAR_0, snap.blinkRight, SLOT_SCLERA0)
        brightenOneSclera(rgb, w, h, snap, amt * eyeVisibleGate(snap, EAR_1, EAR_0), IRIS1_CENTER, IRIS1_RING, EYE_RING_1, EAR_1, snap.blinkLeft, SLOT_SCLERA1)
    }

    private fun brightenOneSclera(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, amt: Float,
        center: Int, ring: IntArray, eyeRing: IntArray, ear: IntArray, blink: Float, slot: Int,
    ) {
        val gate = eyeOpenGate(snap, ear, blink)
        if (gate <= 0f) return
        val cpt = pt(snap, center)
        var r = 0f
        for (id in ring) { val e = pt(snap, id); r += hypot((e.x - cpt.x).toDouble(), (e.y - cpt.y).toDouble()).toFloat() }
        r /= ring.size
        if (r < 2f) return
        val bb = bboxOf(eyeRing.map { pt(snap, it) }, 2f, w, h) ?: return
        rasterMask(pathOf(snap, eyeRing), r * 0.10f, bb, null, slot)
        for (yy in 0 until bb.h) {
            val mrow = yy * bb.w
            val py = bb.y0 + yy
            val prow = py * w + bb.x0
            for (xx in 0 until bb.w) {
                val eyeA = ((maskPx[mrow + xx] ushr 24) and 0xFF) / 255f
                if (eyeA <= 0f) continue
                val d = hypot((bb.x0 + xx - cpt.x).toDouble(), (py - cpt.y).toDouble()).toFloat()
                val scleraM = smoothstep(r * SCLERA_RAMP_START, r * SCLERA_RAMP_END, d) // 0 in iris → 1 outside
                if (scleraM <= 0f) continue
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                val y = lum(br, bg, bb2)
                val bright = smoothstep(0.35f, 0.6f, y) // sclera is bright; skip lashes
                val a = eyeA * amt * gate * scleraM * bright
                if (a <= 0f) continue
                val avgGB = (bg + bb2) * 0.5f
                var nr = br - (br - avgGB).coerceAtLeast(0f) * SCLERA_DEBLOODSHOT // de-bloodshot
                var ng = bg; var nb = bb2
                nr += (1f - nr) * SCLERA_LIFT; ng += (1f - ng) * SCLERA_LIFT; nb += (1f - nb) * SCLERA_LIFT
                rgb[pi] = (to8(br + (nr - br) * a) shl 16) or
                    (to8(bg + (ng - bg) * a) shl 8) or to8(bb2 + (nb - bb2) * a)
            }
        }
    }

    /** Lifts the tear-trough: a heavily-feathered ellipse below each eye, gated to
     *  mid/bright skin, brightens (warm-biased) to reduce the under-eye shadow. */
    private fun drawUnderEye(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, amt: Float) {
        underEyeOne(rgb, w, h, snap, amt, EYE_RING_0)
        underEyeOne(rgb, w, h, snap, amt, EYE_RING_1)
    }

    private fun underEyeOne(rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, amt: Float, eyeRing: IntArray) {
        val pts = eyeRing.map { pt(snap, it) }
        val cx = pts.map { it.x }.average().toFloat()
        val cy = pts.map { it.y }.average().toFloat()
        // #43 face-frame placement: the old buffer-space drop (ucy = maxY + ew*0.30, axis-
        // aligned ellipse) painted BESIDE the eye on portrait (rotation 90/270) buffers,
        // where buffer-down isn't face-down. Rotate into the face frame instead — 234↔454
        // roll axis (same ca/sa pattern as drawBlush), eye extents measured in that frame,
        // ellipse evaluated in rotated (dxr,dyr) coords. MIRROR of iOS.
        val fl = pt(snap, 234); val frp = pt(snap, 454)
        val faceAngle = atan2((frp.y - fl.y).toDouble(), (frp.x - fl.x).toDouble()).toFloat()
        val ca = cos(faceAngle); val sa = sin(faceAngle)
        var uMin = Float.MAX_VALUE; var uMax = -Float.MAX_VALUE
        var vMin = Float.MAX_VALUE; var vMax = -Float.MAX_VALUE
        for (p in pts) {
            val ox = p.x - cx; val oy = p.y - cy
            val u = ox * ca + oy * sa; val v = -ox * sa + oy * ca
            if (u < uMin) uMin = u; if (u > uMax) uMax = u
            if (v < vMin) vMin = v; if (v > vMax) vMax = v
        }
        val ew = uMax - uMin // eye width along the face axis (not the buffer x extent)
        if (ew < 4f) return
        // Down-the-face offset from the eye CENTROID: half the lid height reaches the lower
        // lid (the old maxY anchor), then the legacy ew*0.30 drop. '+v = down' is
        // disambiguated toward chin landmark 152 — if the rotated offset points away from
        // the chin, flip it — so a flipped/mirrored axis can't place the patch above the eye.
        var off = (vMax - vMin) * 0.5f + ew * 0.30f
        val chin = pt(snap, 152)
        val chinV = -(chin.x - cx) * sa + (chin.y - cy) * ca
        if (chinV < 0f) off = -off
        val ucx = cx - sa * off // rotated (0, off): x = cx - sin·off, y = cy + cos·off
        val ucy = cy + ca * off
        val rx = ew * 0.55f; val ry = ew * 0.38f
        val rmax = maxOf(rx, ry)
        val bb = bboxOf(
            listOf(PointF(ucx - rmax, ucy - rmax), PointF(ucx + rmax, ucy + rmax)), 0f, w, h,
        ) ?: return
        for (yy in 0 until bb.h) {
            val py = bb.y0 + yy
            val prow = py * w + bb.x0
            for (xx in 0 until bb.w) {
                val ox = (bb.x0 + xx) - ucx; val oy = py - ucy
                val dxr = ox * ca + oy * sa; val dyr = -ox * sa + oy * ca
                val dx = dxr / rx
                val dy = dyr / ry
                val nd = sqrt(dx * dx + dy * dy)
                if (nd >= 1f) continue
                val t = smoothstep(1f, 0f, nd)
                val aMask = t * t // heavy feather toward the edge
                val pi = prow + xx
                val cc = rgb[pi]
                val br = ((cc ushr 16) and 0xFF) / 255f
                val bg = ((cc ushr 8) and 0xFF) / 255f
                val bb2 = (cc and 0xFF) / 255f
                val y = lum(br, bg, bb2)
                val skinish = smoothstep(0.22f * skinRef(), 0.59f * skinRef(), y) // skip very dark (nostril/hair)
                val a = aMask * amt * skinish * 0.7f
                if (a <= 0f) continue
                val nr = br + (1f - br) * 0.12f
                val ng = bg + (1f - bg) * 0.10f
                val nb = bb2 + (1f - bb2) * 0.07f // less blue lift = warmer
                rgb[pi] = (to8(br + (nr - br) * a) shl 16) or
                    (to8(bg + (ng - bg) * a) shl 8) or to8(bb2 + (nb - bb2) * a)
            }
        }
    }

    // ---- accessories (transparent PNGs; SRC_OVER is correct) ---------------

    /** #98 Immutable snapshot of the nine @Volatile accessory flag/bitmap pairs, taken once
     *  at the top of [draw]. Each pair collapses to its Bitmap (null = off or art not yet
     *  loaded), so the anyAccessory gate and the composite always see the same set.
     *  MIRROR of iOS AccessorySnap. */
    private class AccessorySnap(
        val glasses: Bitmap?, val crown: Bitmap?, val catEars: Bitmap?,
        val sunglasses: Bitmap?, val flowerCrown: Bitmap?, val partyHat: Bitmap?,
        val bunnyEars: Bitmap?, val mustache: Bitmap?, val halo: Bitmap?,
    ) {
        val any: Boolean
            get() = glasses != null || crown != null || catEars != null ||
                sunglasses != null || flowerCrown != null || partyHat != null ||
                bunnyEars != null || mustache != null || halo != null
    }

    private fun drawAccessories(
        rgb: IntArray, w: Int, h: Int, snap: FaceSnapshot, acc: AccessorySnap, cf: Float,
    ) {
        ensureAccScratch(w, h) // #54 lazy — only an accessory frame pays for the scratch
        val bmp = bitmap ?: return
        val cv = accCanvas ?: return
        val argb = this.argb

        // #34 Measure pass: run the exact placement math with drawing suppressed to get the
        // union bbox of this frame's rotation-padded dest rects, then copy only that
        // sub-region in and out instead of four full-frame pixel passes.
        accUnion.setEmpty()
        accMeasuring = true
        drawEnabledAccessories(cv, snap, acc)
        accMeasuring = false
        val x0 = floor(accUnion.left).toInt().coerceIn(0, w)
        val y0 = floor(accUnion.top).toInt().coerceIn(0, h)
        val x1 = ceil(accUnion.right).toInt().coerceIn(0, w)
        val y1 = ceil(accUnion.bottom).toInt().coerceIn(0, h)
        val rw = x1 - x0
        val rh = y1 - y0
        if (rw <= 0 || rh <= 0) return // every accessory fully off-frame this frame

        // #47/R5 Fade accessories by the same confidence/head-pose cf as the makeup layers,
        // so they ease out on track loss / at the extreme-pose gate instead of popping at
        // the shared cf<=0 early-return. The 1.5× headroom keeps them FULLY opaque until
        // cf < 2/3 (2026-07-05 device fix: a linear cf fade made accessories visibly ghost
        // on every routine detection miss during head motion — physical objects shouldn't
        // breathe with tracker confidence; now they only fade over the last stretch of a
        // real track loss).
        accPaint.alpha = ((cf * 1.5f).coerceAtMost(1f) * 255f).toInt().coerceIn(0, 255)

        var di = 0
        var y = y0
        while (y < y1) {
            var si = y * w + x0
            val end = si + rw
            while (si < end) { argb[di++] = rgb[si++] or 0xFF000000.toInt() }
            y++
        }
        bmp.setPixels(argb, 0, rw, x0, y0, rw, rh)
        drawEnabledAccessories(cv, snap, acc)
        bmp.getPixels(argb, 0, rw, x0, y0, rw, rh)
        di = 0
        y = y0
        while (y < y1) {
            var si = y * w + x0
            val end = si + rw
            while (si < end) { rgb[si++] = argb[di++] and 0xFFFFFF }
            y++
        }
    }

    /** The nine per-accessory draws, shared by the measure and draw passes of
     *  [drawAccessories] so both see the identical placement math. */
    private fun drawEnabledAccessories(cv: Canvas, snap: FaceSnapshot, acc: AccessorySnap) {
        acc.glasses?.let { drawGlasses(cv, snap, it) }
        acc.crown?.let { drawCrown(cv, snap, it) }
        acc.catEars?.let { drawCatEars(cv, snap, it) }
        acc.sunglasses?.let { drawSunglasses(cv, snap, it) }
        acc.flowerCrown?.let { drawFlowerCrown(cv, snap, it) }
        acc.partyHat?.let { drawPartyHat(cv, snap, it) }
        acc.bunnyEars?.let { drawBunnyEars(cv, snap, it) }
        acc.mustache?.let { drawMustache(cv, snap, it) }
        acc.halo?.let { drawHalo(cv, snap, it) }
    }

    private fun drawAccessory(
        c: Canvas, img: Bitmap, anchor: PointF, faceW: Float, angleDeg: Float,
        widthScale: Float, topFrac: Float,
    ) {
        if (img.width <= 0) return
        val imgW = faceW * widthScale
        val imgH = imgW * img.height / img.width
        if (accMeasuring) {
            // #34 Rotation-safe bound: the dest rect rotates about the anchor, so a square of
            // half-side = circumradius (farthest dest corner from the pivot) covers every
            // angle; +2px absorbs the anti-aliased edge.
            val r = hypot(
                (imgW / 2f).toDouble(),
                (imgH * max(topFrac, abs(1f - topFrac))).toDouble(),
            ).toFloat() + 2f
            accUnion.union(anchor.x - r, anchor.y - r, anchor.x + r, anchor.y + r)
            return
        }
        c.save()
        c.translate(anchor.x, anchor.y)
        c.rotate(angleDeg)
        val dest = RectF(-imgW / 2f, -imgH * topFrac, imgW / 2f, imgH * (1f - topFrac))
        c.drawBitmap(img, null, dest, accPaint) // #47/R1 cached, cf-faded, bitmap-filtered
        c.restore()
    }

    private fun faceWidthAngle(left: PointF, right: PointF): Pair<Float, Float> {
        val dx = (right.x - left.x).toDouble()
        val dy = (right.y - left.y).toDouble()
        return hypot(dx, dy).toFloat() to Math.toDegrees(atan2(dy, dx)).toFloat()
    }

    /** True head width in px from the temple pair (127 ↔ 356), scaled by [HEAD_W_K] for the
     *  skull/hair beyond the mesh. Width basis for head-spanning accessories. MIRROR of iOS. */
    private fun headWidth(snap: FaceSnapshot): Float {
        val l = pt(snap, 127); val r = pt(snap, 356)
        return hypot((r.x - l.x).toDouble(), (r.y - l.y).toDouble()).toFloat() * HEAD_W_K
    }

    /** #46 Head-axis anchor for the ear accessories: project the forehead landmark ([top],
     *  pt 10) onto the head axis through the cheek midpoint, so the anchor stays on the
     *  roll-rotated axis instead of mixing roll-invariant x with rotated y (which slid the
     *  ears ~0.25·faceW sideways at ~25° roll). At zero roll this is exactly the old
     *  ((left.x+right.x)/2, top.y). MIRROR of iOS headTopAnchor. */
    private fun headTopAnchor(left: PointF, right: PointF, top: PointF): PointF {
        val midX = (left.x + right.x) / 2f
        val midY = (left.y + right.y) / 2f
        val dx = right.x - left.x
        val dy = right.y - left.y
        val len = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        if (len < 1e-3f) return PointF(midX, top.y)
        val px = -dy / len // unit perpendicular of (right − left) = the head axis
        val py = dx / len
        val t = (top.x - midX) * px + (top.y - midY) * py
        return PointF(midX + px * t, midY + py * t)
    }

    private fun drawGlasses(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val left = pt(snap, 234); val right = pt(snap, 454); val nose = pt(snap, 6)
        val (fwid, ang) = faceWidthAngle(left, right)
        drawAccessory(c, img, nose, fwid, ang, 1.1f, 0.35f)
    }

    private fun drawCrown(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val forehead = pt(snap, 10)
        val (_, ang) = faceWidthAngle(pt(snap, 234), pt(snap, 454)) // roll axis only
        // widthScale 1.04 ≈ 1.00 head-width / 0.96 PNG fill.
        drawAccessory(c, img, forehead, headWidth(snap), ang, 1.04f, 1.0f)
    }

    private fun drawCatEars(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val left = pt(snap, 234); val right = pt(snap, 454); val top = pt(snap, 10)
        val (_, ang) = faceWidthAngle(left, right) // roll axis only
        val center = headTopAnchor(left, right, top) // #46 stays on the head axis under roll
        // widthScale 1.08 ≈ 1.05 head-width / 0.97 PNG fill.
        drawAccessory(c, img, center, headWidth(snap), ang, 1.08f, 0.85f)
    }

    // Sunglasses share the glasses placement (nose-bridge anchor).
    private fun drawSunglasses(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val left = pt(snap, 234); val right = pt(snap, 454); val nose = pt(snap, 6)
        val (fwid, ang) = faceWidthAngle(left, right)
        drawAccessory(c, img, nose, fwid, ang, 1.1f, 0.35f)
    }

    // Flower crown sits on the hairline like the crown.
    private fun drawFlowerCrown(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val forehead = pt(snap, 10)
        val (_, ang) = faceWidthAngle(pt(snap, 234), pt(snap, 454)) // roll axis only
        // widthScale 1.04 ≈ 1.00 head-width / 0.96 PNG fill.
        drawAccessory(c, img, forehead, headWidth(snap), ang, 1.04f, 1.0f)
    }

    // Party hat perches above the forehead (tall PNG, narrower than the face).
    private fun drawPartyHat(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val forehead = pt(snap, 10)
        val (_, ang) = faceWidthAngle(pt(snap, 234), pt(snap, 454)) // roll axis only
        // widthScale 0.92 ≈ 0.60 head-width / 0.65 PNG fill — party_hat art fills only ~65% of
        // its canvas, so the division restores the intended on-head width. Long-term: re-canvas
        // party_hat.png tighter (~96% fill), then set this back to ~0.60.
        drawAccessory(c, img, forehead, headWidth(snap), ang, 0.92f, 1.0f)
    }

    // Bunny ears share the cat-ears placement (top-of-head center anchor).
    private fun drawBunnyEars(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val left = pt(snap, 234); val right = pt(snap, 454); val top = pt(snap, 10)
        val (_, ang) = faceWidthAngle(left, right) // roll axis only
        val center = headTopAnchor(left, right, top) // #46 stays on the head axis under roll
        // widthScale 1.02 ≈ 1.00 head-width / 0.98 PNG fill.
        drawAccessory(c, img, center, headWidth(snap), ang, 1.02f, 0.85f)
    }

    // Mustache anchors at the philtrum (landmark 164) just below the nose.
    private fun drawMustache(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val left = pt(snap, 234); val right = pt(snap, 454); val philtrum = pt(snap, 164)
        val (fwid, ang) = faceWidthAngle(left, right)
        drawAccessory(c, img, philtrum, fwid, ang, 0.62f, 0.30f)
    }

    // Halo floats above the head: large topFrac lifts it off the forehead anchor.
    private fun drawHalo(c: Canvas, snap: FaceSnapshot, img: Bitmap) {
        val forehead = pt(snap, 10)
        val (_, ang) = faceWidthAngle(pt(snap, 234), pt(snap, 454)) // roll axis only
        // widthScale 1.06 ≈ 0.95 head-width / 0.90 PNG fill. topFrac 4.0 floats it above the head.
        drawAccessory(c, img, forehead, headWidth(snap), ang, 1.06f, 4.0f)
    }

    fun dispose() {
        bitmap?.recycle(); bitmap = null; accCanvas = null
        maskBmp?.recycle(); maskBmp = null; maskCanvas = null
        glassesBmp?.recycle(); glassesBmp = null
        crownBmp?.recycle(); crownBmp = null
        catEarsBmp?.recycle(); catEarsBmp = null
        sunglassesBmp?.recycle(); sunglassesBmp = null
        flowerCrownBmp?.recycle(); flowerCrownBmp = null
        partyHatBmp?.recycle(); partyHatBmp = null
        bunnyEarsBmp?.recycle(); bunnyEarsBmp = null
        mustacheBmp?.recycle(); mustacheBmp = null
        haloBmp?.recycle(); haloBmp = null
        argb = IntArray(0); maskPx = IntArray(0); bw = 0; bh = 0
    }

    companion object {
        // Lip "dome" curvature for the gloss pseudo-normal (larger = flatter dome;
        // ~1.3 gives a normal that faces the viewer at the centre and tilts outward).
        private const val LIP_DOME = 1.3f

        // #10 Catmull-Rom contour smoothing: densify the sparse landmark polygons (lips/eyes/
        // eyeshadow/brows) into smooth curves so close-up makeup edges aren't faceted. SEG = points
        // emitted per landmark edge (4 → a 20-pt lip becomes ~80). MIRROR of iOS contourSmooth/Seg.
        private const val CONTOUR_SMOOTH = true
        // 4 → 6 (2026-07-05 round-2): 4 Catmull-Rom segments/edge still read faceted on
        // lip/shadow edges at selfie distance; 6 is visually smooth and adds ~50% points
        // only to the contour build, not the per-pixel fill.
        private const val CONTOUR_SEG = 6

        // #13 lip body fullness: extra recolor density in the lip body (d<0.55 of the lip radius)
        // easing to the vermillion border, so the default full/satin lip isn't a flat sticker.
        // MIRROR of iOS LIP_BODY_FULLNESS.
        private const val LIP_BODY_FULLNESS = 0.15f

        // 2.1 Linear-light composites. When true, Soft-Light / Multiply / screen / setLum(Color)
        // composite in linear light (sRGB↔linear via s2l/l2s, Rec.709 luma) instead of on
        // gamma-encoded bytes — physically correct mid-tones, the biggest makeup-realism lever.
        // NOW ON (v0.6 quality pass). The composite math is parity-locked (parity_color_math.dart
        // tests both modes), so the only on-device follow-up is OPACITY CALIBRATION: linear
        // Soft-Light/Multiply read slightly gentler than the old gamma-byte composite, so the
        // translucent products (eyeshadow/blush) may want a small opacity bump in the Dart presets
        // (video_effects_filters.dart) — the Color-blend products (lips/eye colour) preserve
        // luminance and are ~unchanged. MIRROR of iOS linearBlend — keep transfer constants +
        // Rec.709 weights identical. Flip back to false to A/B against the legacy gamma composite.
        private const val LINEAR_BLEND = true

        // Mask-stability EMA (1.1). Each polygon-mask call-site gets a stable "slot" so its
        // rasterized alpha can be temporally smoothed against the previous frame — killing
        // the sub-pixel edge "crawl" that survives landmark smoothing on a near-still face.
        // The blend is MOTION-GATED: any perceptible inter-frame movement of the region
        // forces the new mask through unchanged (== prior behavior), so it can never ghost
        // while moving — it only smooths a still mask. MIRROR of iOS; keep tunables in sync.
        // A.3 (makeup rework): now a runtime flag (`maskEma` on the debug channel), and
        // forced off per-frame while the tracker runs frame-exact sync landmarks (see
        // [trackingSync]) — with zero landmark staleness the EMA's residual mid-band
        // trail is pure harm; the async fallback path keeps it.
        @Volatile var MASK_EMA = true
        private const val MASK_EMA_ALPHA = 0.3f   // still-face weight on the NEW mask (lower = smoother)
        private const val MASK_MOVE_LO = 0.003f   // region motion (frac of faceW) where smoothing eases off
        // 0.018 → 0.012 (2026-07-05 round-2): reach full passthrough at moderate head
        // motion — the EMA'd mask added ~half a frame of trail ON TOP of landmark
        // staleness in the mid band, compounding the "makeup trails the face" read.
        private const val MASK_MOVE_HI = 0.012f   // motion where it's full passthrough (alpha = 1)
        private const val SLOT_LIPS = 0
        private const val SLOT_IRIS0 = 1
        private const val SLOT_IRIS1 = 2
        private const val SLOT_SHADOW_L = 3
        private const val SLOT_SHADOW_R = 4
        private const val SLOT_BROW_L = 5
        private const val SLOT_BROW_R = 6
        private const val SLOT_LINER0 = 7
        private const val SLOT_LINER1 = 8
        private const val SLOT_TEETH = 9
        private const val SLOT_SCLERA0 = 10
        private const val SLOT_SCLERA1 = 11
        private const val MASK_SLOTS = 12

        // Head-spanning accessories (crown / flowerCrown / partyHat / catEars / bunnyEars /
        // halo) are sized off headWidth() — the temple pair 127↔356 × HEAD_W_K — with each
        // item's widthScale = its target fraction of head width DIVIDED BY that PNG's
        // alpha-fill fraction (so transparent padding no longer makes items read small).
        // Glasses / sunglasses / mustache keep raw faceW (mesh-scaled — unchanged).
        // 1.08 → 1.22 after the 2026-07-05 device test: the June retune assumed the temple
        // pair is ~30% wider than the cheek pair 234↔454, but both sit on the SAME face-oval
        // silhouette ring (|127↔356| ≈ |234↔454|), so every head item rendered ~15% small
        // and — because vertical offsets are topFrac·imgH ∝ width — visibly LOW on the
        // head. 1.22 restores the intended skull+hair width over the mesh silhouette.
        // DEVICE-TUNABLE live via the diagnostics debug channel ("headWidthK"); MIRROR of
        // iOS headWidthK. Nudge to scale ALL head items (up = bigger).
        @Volatile var HEAD_W_K = 1.22f

        // B.3 diagnostics flag (`makeupDebugGrid` on the debug channel): render the
        // canonical-UV debug grid warped by the live mesh instead of trusting the
        // makeup shapes blind. The plugin lazy-loads mesh_data.bin + debug_grid.png
        // when this flips on. MIRROR of iOS makeupDebugGrid.
        @Volatile var MAKEUP_DEBUG_GRID = false
        @Volatile var MAKEUP_DEBUG_GATES = false

        // D mesh-makeup master switch (`meshMakeup` debug flag): ON = canonical-UV
        // textured rendering per feature (falls back per-feature to the legacy
        // procedural path while mesh/texture assets are missing); OFF = the legacy
        // renderer wholesale — the rollout kill-switch (R2). Delete the legacy
        // paths one release after the device gates pass. MIRROR iOS meshMakeup.
        @Volatile var MESH_MAKEUP = true

        // D.1 texture-retention cap on the lip transfer alpha — ≥25% of the
        // original pixel always survives. DEVICE-TUNABLE 0.6–0.8; parity-locked
        // (`lipAlphaCap`); MIRROR iOS.
        private const val LIP_ALPHA_CAP = 0.75f

        // D per-side feature-id pairs (sidedness caveat documented in tool/README).
        private val EYE_FEATURES = intArrayOf(MakeupMesh.FEATURE_EYE_L, MakeupMesh.FEATURE_EYE_R)
        private val BLUSH_FEATURES = intArrayOf(MakeupMesh.FEATURE_BLUSH_L, MakeupMesh.FEATURE_BLUSH_R)
        private val BROW_FEATURES = intArrayOf(MakeupMesh.FEATURE_BROW_L, MakeupMesh.FEATURE_BROW_R)

        // Blush alpha gain over the authored (soft-peaked) density — probe-tuned;
        // expectation locked in mesh_strength_probe_test.dart. MIRROR iOS.
        private const val BLUSH_GAIN = 1.75f

        // R2 contour pigment: warm neutral (#8B7060) — Multiply darkens the skin
        // proportionally, so depth reads tone-fair on every base. MIRROR iOS.
        private const val CONTOUR_R = 0.545f
        private const val CONTOUR_G = 0.439f
        private const val CONTOUR_B = 0.376f
        // The same three values in the space the blend works in, decoded once at class-init
        // instead of three 16 KB table lookups on every contoured pixel of every frame.
        private val CONTOUR_R_LIN = if (LINEAR_BLEND) s2lExactStatic(CONTOUR_R) else CONTOUR_R
        private val CONTOUR_G_LIN = if (LINEAR_BLEND) s2lExactStatic(CONTOUR_G) else CONTOUR_G
        private val CONTOUR_B_LIN = if (LINEAR_BLEND) s2lExactStatic(CONTOUR_B) else CONTOUR_B

        /** sRGB→linear for the companion-object constants above (the instance [s2l] table
         *  does not exist yet at class-init). Same transfer function, computed exactly. */
        private fun s2lExactStatic(v: Float): Float =
            if (v <= 0.04045f) v / 12.92f
            else Math.pow(((v + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()

        // Eyeshadow shimmer (2.6) tunables — MIRROR of the iOS FaceEffects statics;
        // keep both files in sync. Flakes are anchored to lid-relative cells so they
        // stick to the lid; a sparse subset twinkle over time, denser toward the lash,
        // brightest in a catch-light band that slides with head yaw.
        private const val SHIMMER_CELL = 2f       // flake cell size (px) in lid space
        private const val SHIMMER_THR = 0.86f     // hash > THR → flake (~14% of cells)
        private const val SHIMMER_THR_W = 0.06f   // soft flake edge width
        private const val SHIMMER_SPEED = 0.18f   // sin rad/frame (~1.2 s/cycle @30fps)
        private const val SHIMMER_BAND_K = 0.006f // yaw(deg)→band-center shift; sign = drawLips lkx
        private const val SHIMMER_BANDW = 0.45f   // catch-light band half-width in u
        private const val SHIMMER_BAND_FLOOR = 0.45f // off-band flakes still faintly twinkle
        private const val SHIMMER_SHEEN_W = 0.22f // continuous satin weight
        private const val SHIMMER_FLAKE_W = 0.85f // flake (sparkle) weight

        // 2.7 / 2.11 polish tunables — MIRROR of the iOS FaceEffects statics. Each
        // default is a near-no-op so the shipped look isn't regressed.
        private const val IRIS_SAT_CAP = 1.6f        // 2.7 max iris chroma boost (1.0 = off)
        private const val AO_FLOOR = 0.65f           // 2.11.1 burn on lit skin (1.0 = flat burn)
        private const val BLUSH_ELLIPSE_MIX = 0.5f   // 2.11.3 circle→fitted ellipse (0 = exact circle)
        private const val BLUSH_ELLIPSE_PAD = 1.35f  // 2.11.3 landmark-extent → blush footprint
        private const val THICK_FLOOR = 0.35f        // 2.11.4 min eyeliner thickness as lid closes
        // Retouch strengths. MIRROR iOS + `parity_color_math.dart`, which pins them —
        // both were reported from a device as "working but you can't see it", because a
        // nominal strength here is multiplied by four gates before it reaches a pixel.
        private const val DEYELLOW = 0.75f           // blue-deficit correction (was 0.6)
        private const val WHITEN_LIFT = 0.18f        // teeth brighten (was 0.10)
        /** Sclera lift toward white (was 0.18 — invisible after the gates multiply out). */
        private const val SCLERA_LIFT = 0.30f
        /** How far the red channel is pulled toward the green/blue average. This is what
         *  makes an eye read as CLEAR rather than merely bright, so it carries more of the
         *  effect than the lift does. */
        private const val SCLERA_DEBLOODSHOT = 0.55f
        /** Sclera ramp in multiples of the iris radius. The iris edge must stay untouched —
         *  brightening it is the "glowing alien eyes" failure — but ending at 1.15 spent
         *  most of the visible sclera fading in, so it ends at 1.05 now. */
        private const val SCLERA_RAMP_START = 0.95f
        private const val SCLERA_RAMP_END = 1.05f
        private const val YELLOW_LO = 0.02f          // 2.11.5 yellow-cast gate ramp lo
        private const val YELLOW_HI = 0.12f          // 2.11.5 yellow-cast gate ramp hi

        // jawOpen blendshape gate for teeth-whiten (0 = mouth closed → 1 = open). MIRROR iOS.
        private const val JAW_TEETH_LO = 0.06f       // jawOpen where teeth-whiten fades in
        private const val JAW_TEETH_HI = 0.22f       // jawOpen where teeth-whiten reaches full
        // Geometric mouth-openness thresholds for [jawOpenGeo] (inner-lip gap / face height),
        // used when the mesh emits no jawOpen blendshape. A closed mouth measures ~0.005
        // (the lips touch); teeth only start to show past ~0.015. Anatomical estimate —
        // read the MAKEUP_DEBUG_GATES log on device and retune if a closed mouth clears LO.
        private const val JAW_TEETH_GEO_LO = 0.014f
        private const val JAW_TEETH_GEO_HI = 0.035f
        // [eyeVisibleGate] thresholds on the two eyes' width ratio. A frontal face reads
        // ≈1.0 on both eyes; the far eye passes 0.70 at a mild turn and 0.40 well before
        // the mesh's estimate of it stops meaning anything.
        private const val EYE_VIS_LO = 0.40f
        private const val EYE_VIS_HI = 0.70f

        // 2.4 lip-liner: thin deepened edge inside the lip line (0 disables). MIRROR iOS.
        private const val LIP_LINER_W = 0.45f        // liner opacity (× lipstick op)
        private const val LIP_LINER_DARK = 0.55f     // liner shade = lipstick × this (deeper)

        // 2.5 eyeshadow extras (MIRROR iOS).
        private const val SHIMMER_DUO = 0.4f         // duochrome per-flake hue rotation (0 = monochrome)
        private const val INNER_CORNER_W = 0.5f      // inner-corner highlight opacity (0 disables)
        private const val INNER_CORNER_TINT = 0.75f  // champagne = crease pigment lightened toward white
        private const val INNER_CORNER_0 = 133       // inner (tear-duct) corner, eye 0
        private const val INNER_CORNER_1 = 362       // inner (tear-duct) corner, eye 1

        // 2.3 box-UV eyeshadow material (procedural bootstrap; 0 disables). MIRROR iOS.
        private const val EYE_MATERIAL_W = 0.22f     // material density modulation depth
        private const val EYE_MATERIAL_FREQ = 6f     // noise cells across the lid (UV → lattice)
        // (2026-07-05 round-2) 0.15 → 0.22: with the two-octave material the texture
        // reads as pressed powder; at 0.15 it was nearly invisible under Soft-Light.

        // 2.6 teeth tone-evening (per-region CDF → canonical band; 0 disables). MIRROR iOS.
        private const val TEETH_EVEN_W = 0.30f       // evening strength (blend toward canonical band)
        private const val TEETH_TARGET_LO = 0.55f    // canonical 20th-pct tooth luma
        private const val TEETH_TARGET_HI = 0.92f    // canonical 80th-pct tooth luma
        private const val TEETH_BINS = 32            // luma histogram bins
        private const val TEETH_MIN_PIX = 24         // min teeth pixels before evening engages

        // #45 region-local lightThin: luma histogram bins for the per-region P85 (maskP85 /
        // the drawBlush ellipse pre-pass). MIRROR iOS.
        private const val REGION_HIST_BINS = 32

        // Reliable mid-face skin landmarks (cheeks/nose/forehead) for the per-face
        // skin-luminance reference — avoids eyes/brows/lips/nostrils/hairline.
        private val SKIN_SAMPLE = intArrayOf(
            50, 280, 101, 330, 205, 425, 36, 266, 4, 195, 5, 1, 197, 151, 9, 8,
        )

        // Lips: outer ring and inner ring (the annulus between them is the paint
        // area; filling only the outer loop paints over teeth on an open mouth).
        private val OUTER_LIPS = intArrayOf(
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
        )
        /**
         * Vermilion sample points, as OUTER/INNER landmark pairs.
         *
         * The mean is taken at the MIDPOINT of each pair, which is the only place that is
         * reliably lip tissue. Sampling the inner ring directly — the first attempt — put
         * every point on the lip LINE, and an open mouth then averaged teeth and the dark
         * interior into the "lip colour". The transfer subtracts that mean from each
         * pixel, so too dark a mean pushes the whole lip past white and the headroom clip
         * flattens it there: the lips came out chalk white on device (2026-09-11).
         */
        // Probe layout — the order glProbePoints writes and the readers index by.
        private const val PROBE_SKIN = 0
        private const val PROBE_LIP = 16
        private const val LIP_COUNT = 54          // 18 pairs x 3 spans

        // Lip occlusion gate (see [lipOcclusionGate]). Offsets are in (r, g) chromaticity,
        // where real lips sit ~0.03-0.08 from the skin around them. DEVICE-TUNABLE.
        /** Fade the lipstick out when something skin-coloured covers the lips. OFF while the
         *  head-shake tracking is tuned, so it cannot be mistaken for a tracking fault. */
        @Volatile var LIP_OCCLUSION_GATE = false
        private const val LIP_OCC_MIN_CONTRAST = 0.02f // below this, colour can't tell lips from skin
        private const val LIP_OCC_LO = 0.45f           // moved-fraction: fully shown below...
        private const val LIP_OCC_HI = 0.85f           // ...fully hidden above
        private const val LIP_OCC_ADAPT = 0.35f        // only learn from frames that are clearly lips
        private const val LIP_OCC_DRIFT = 0.03f        // baseline follows lighting at this rate
        private const val LIP_OCC_HIDE = 0.6f          // fast: hide within ~2 frames
        private const val LIP_OCC_SHOW = 0.25f         // slow: no flicker back on
        private const val PROBE_BROW_HAIR = PROBE_LIP + LIP_COUNT
        private const val PROBE_BROW_SKIN = PROBE_BROW_HAIR + 10
        private const val PROBE_TOTAL = PROBE_BROW_SKIN + 10

        /** Where to sample across each outer->inner pair: the middle of the vermilion,
         *  and a third in from either edge. Never the endpoints — those ARE the borders. */
        private val LIP_SPAN = floatArrayOf(0.3f, 0.5f, 0.7f)
        private const val LIP_SAMPLE_MAX = 64

        private val LIP_PAIRS = intArrayOf(
            0, 13, 37, 82, 39, 81, 40, 80, 185, 191,
            267, 312, 269, 311, 270, 310, 409, 415,
            17, 14, 84, 87, 181, 178, 91, 88, 146, 95,
            314, 317, 405, 402, 321, 318, 375, 324,
        )
        /** On the brow ridge itself (hair). */
        private val BROW_HAIR_SAMPLE = intArrayOf(70, 63, 105, 66, 107, 336, 296, 334, 293, 300)
        /** Skin immediately above each brow — the population the gate must NOT paint. */
        private val BROW_SKIN_SAMPLE = intArrayOf(71, 68, 104, 69, 108, 337, 299, 333, 298, 301)

        private val INNER_LIPS = intArrayOf(
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
        )

        // Eyeshadow lid regions (above each eye). The first CREASE_ARC_N entries are the
        // upper (crease / brow-side) arc; the remainder is the infraorbital return row.
        // The crease arc anchors the tv=0 stop of the crease→lash ramp (#8b).
        private val LEFT_EYESHADOW = intArrayOf(226, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25)
        private val RIGHT_EYESHADOW = intArrayOf(463, 414, 286, 258, 257, 259, 260, 467, 446, 255, 339, 254, 253, 252, 256, 341)
        private const val CREASE_ARC_N = 9

        // Blush cheek regions.
        private val LEFT_CHEEK = intArrayOf(116, 111, 117, 118, 119, 120, 121, 126, 142)
        private val RIGHT_CHEEK = intArrayOf(345, 340, 346, 347, 348, 349, 350, 355, 371)

        // Eyebrow polygons (lower edge then upper edge → closed ring). Validate on
        // device; the hair-gate keeps an imperfect polygon from painting skin.
        private val RIGHT_BROW = intArrayOf(46, 53, 52, 65, 55, 107, 66, 105, 63, 70)
        private val LEFT_BROW = intArrayOf(276, 283, 282, 295, 285, 336, 296, 334, 293, 300)

        // Upper lash line per eye, ordered inner→outer (top arc of each eye ring).
        // The eyeliner sliver is built above these; the EAR blink-gate makes an
        // imperfect polygon safe — validate exact indices on device.
        private val LASH_UP_0 = intArrayOf(133, 173, 157, 158, 159, 160, 161, 246, 33)
        private val LASH_UP_1 = intArrayOf(362, 398, 384, 385, 386, 387, 388, 466, 263)

        // Iris: center + 4 boundary points per eye (radius = mean boundary dist).
        private const val IRIS0_CENTER = 468
        private val IRIS0_RING = intArrayOf(469, 470, 471, 472)
        private const val IRIS1_CENTER = 473
        private val IRIS1_RING = intArrayOf(474, 475, 476, 477)

        // Eye-opening rings (upper arc L→R then lower arc R→L) — clip + EAR.
        private val EYE_RING_0 = intArrayOf(33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)
        private val EYE_RING_1 = intArrayOf(362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)

        // EAR points [P1,P2,P3,P4,P5,P6] (corners + upper/lower lids) per eye.
        private val EAR_0 = intArrayOf(33, 160, 158, 133, 153, 144)
        private val EAR_1 = intArrayOf(362, 385, 387, 263, 373, 380)
    }
}
