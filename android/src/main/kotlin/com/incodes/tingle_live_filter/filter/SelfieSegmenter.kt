package com.incodes.tingle_live_filter.filter

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenterResult

/**
 * Async MediaPipe selfie segmentation provider for background blur.
 *
 * LIVE_STREAM mode, same non-blocking discipline as [FaceLandmarks]. Outputs a
 * uint8 **category mask**, normalized so 0 = background and nonzero = person
 * regardless of the loaded model (see [setModel] — the raw binary-model
 * mask is inverted and is flipped at extraction).
 *
 * (WS3.1) Rotation: with [SEG_ROTATE] on, sideways frames (rotation 90/270 — the
 * common portrait-phone case) are detected with `setRotationDegrees` so the model
 * sees an upright person (selfie segmentation degrades on sideways people). The
 * published snapshot carries the rotation, and it is AUTHORITATIVE for consumers:
 * MediaPipe returns the mask CONTENT in upright space regardless of its dims (the
 * graph sizes the output from the pre-rotation input, so upright content arrives
 * stretched into unswapped dims), and normalized (u,v) inverse-mapping handles
 * either dims convention. 0/180 keep the legacy unrotated path (a 180° person is
 * still segmentable). This resolves NATIVE.md's "revisit if portrait masks look
 * wrong" — device-confirmed 2026-07-05.
 *
 * (WS3.1) Temporal stability: alongside the raw category mask the snapshot now
 * carries a **soft person mask** (0..255), EMA-blended across results with
 * [MASK_EMA_SEG] so the blur edge doesn't flicker frame to frame; the blur
 * feathers on this soft value instead of a hard person/background cut.
 *
 * (F.1) Soft-mask SOURCE: the EMA now runs on MediaPipe's **confidence mask**
 * (float 0..1 person probability) instead of the binarized category mask, so
 * hair edges are genuinely soft rather than a feathered hard cut. Polarity is
 * self-checked per result against the category mask (mean confidence over
 * category-person vs category-background pixels) so a model-convention flip
 * can never invert the blur; on any confidence-extract failure the source
 * falls back to the category binarization (exactly the pre-F.1 behavior).
 * The category mask stays published for the diagnostics visualizer + the 3.2
 * face-skin class gate. MIRROR iOS SelfieSegmenter.
 */
class SelfieSegmenter(private val context: Context) {

    /** Immutable mask snapshot. [mask] is the row-major uint8 category mask
     *  (0 = background; nonzero = person — binary model normalized at extraction,
     *  multiclass classes keep their indices) at
     *  [width]×[height] (the downscaled detection size) — categorical, never
     *  smoothed. [person] is the temporally EMA'd soft person mask (0..255) at
     *  the same size. [rotationDegrees] is the rotation the detection ran with
     *  (0 when [SEG_ROTATE] is off or the frame was upright/180). */
    class MaskSnapshot(
        val mask: ByteArray,
        val width: Int,
        val height: Int,
        val rotationDegrees: Int = 0,
        val person: ByteArray = ByteArray(0),
    )

    /** Atomic (model path, polarity) pair. [multiclass] is true for the MULTICLASS
     *  model (argmax classes: 0 = background, 1..5 = hair/body-skin/face-skin/clothes/
     *  others → person = nonzero); false for the default BINARY selfie model, whose
     *  category mask is INVERTED: MediaPipe's tensors_to_segmentation_calculator emits
     *  `confidence > 0.5 ? 0 : 255` for single-channel models — i.e. **0 = person
     *  (foreground), 255 = background**. [onResult] normalizes the binary mask to
     *  person = 1 / background = 0 so every consumer keeps the uniform `!= 0 → person`
     *  contract (device-verified 2026-07-05: the un-normalized mask made background
     *  blur sharpen the background and blur the person). The pair is replaced
     *  WHOLESALE via [setModel] so [ensure] can never pair one setEffects call's path
     *  with another's flag; like the path it only takes effect for a freshly created
     *  segmenter (the model is cached on first use). */
    private class ModelSpec(val path: String, val multiclass: Boolean)
    @Volatile private var spec: ModelSpec? = null

    fun setModel(path: String?, multiclass: Boolean) {
        spec = if (path == null) null else ModelSpec(path, multiclass)
    }
    @Volatile private var closed = false
    @Volatile private var latest: MaskSnapshot? = null
    // Rotation the in-flight detection was dispatched with (callback reads it when
    // the result lands; drop-don't-queue makes the pairing safe, mirroring lastRotation
    // in FaceLandmarks).
    @Volatile private var lastRotation = 0
    // (WS3.1) EMA accumulator for the soft person mask (callback thread only).
    private var emaBuf = FloatArray(0)
    private var emaW = 0
    private var emaH = 0
    private var emaRot = 0
    // (F.1) Per-result person-probability scratch + polarity latch (callback thread
    // only). The latch carries the last decisive self-check across indeterminate
    // results (e.g. nobody in frame — no person pixels to compare against).
    private var probBuf = FloatArray(0)
    private var confInverted = false

    private var segmenter: ImageSegmenter? = null
    // Polarity LATCHED at segmenter creation ([ensure]): the segmenter caches its model
    // until restart, so if the [setModel] polarity flips mid-session (segmentationSkin toggle)
    // the OLD model keeps producing results — reading the live flag in [onResult] would
    // silently re-invert every subsequent mask. Callback thread reads it; written only
    // in ensure() before the first detect can complete.
    @Volatile private var activeMulticlass = false
    // See FaceLandmarks.inFlight — cross-thread, must be @Volatile.
    @Volatile private var inFlight = false
    // Permanent init failure (e.g. MediaPipe .so can't load on this device/ABI).
    // Once set we stop retrying; background blur degrades to a no-op.
    @Volatile private var failed = false
    private var loggedInitError = false

    fun snapshot(): MaskSnapshot? = latest

    /** True while a segmentation is in flight — the caller must NOT mutate/replace
     *  the bitmap it handed to [detect] until this returns false. */
    fun isBusy(): Boolean = inFlight

    fun detect(bitmap: Bitmap, timestampMs: Long, rotationDegrees: Int = 0) {
        if (closed) return
        val seg = ensure() ?: return
        if (inFlight) return
        inFlight = true
        // (WS3.1) Only sideways frames get the rotation hint — see the class doc.
        val rot = if (SEG_ROTATE && (rotationDegrees == 90 || rotationDegrees == 270)) rotationDegrees else 0
        lastRotation = rot
        try {
            if (rot != 0) {
                val opts = com.google.mediapipe.tasks.vision.core.ImageProcessingOptions.builder()
                    .setRotationDegrees(rot)
                    .build()
                seg.segmentAsync(BitmapImageBuilder(bitmap).build(), opts, timestampMs)
            } else {
                seg.segmentAsync(BitmapImageBuilder(bitmap).build(), timestampMs)
            }
        } catch (e: Throwable) {
            inFlight = false
            android.util.Log.w(TAG, "SelfieSegmenter.detect failed", e)
        }
    }

    private fun ensure(): ImageSegmenter? {
        segmenter?.let { return it }
        if (closed || failed) return null
        // Read the (path, polarity) pair ONCE — a concurrent setModel replaces the
        // whole spec, so the latch below can never mismatch the model being loaded.
        val s = spec ?: return null
        val path = s.path
        return try {
            val base = BaseOptions.builder()
                .setModelAssetPath(path)
                .setDelegate(Delegate.CPU)
                .build()
            val options = ImageSegmenter.ImageSegmenterOptions.builder()
                .setBaseOptions(base)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setOutputCategoryMask(true)
                // (F.1) Confidence masks feed the soft person mask (category stays on
                // for the visualizer + the 3.2 face-skin class gate). MIRROR iOS.
                .setOutputConfidenceMasks(true)
                .setResultListener { result, _ -> onResult(result) }
                .setErrorListener { e -> inFlight = false; android.util.Log.w(TAG, "ImageSegmenter error", e) }
                .build()
            ImageSegmenter.createFromOptions(context, options).also {
                segmenter = it
                activeMulticlass = s.multiclass // latch polarity to the model just loaded
                android.util.Log.i(TAG, "ImageSegmenter created (CPU, LIVE_STREAM) model=$path")
            }
        } catch (e: Throwable) {
            failed = true
            if (!loggedInitError) {
                loggedInitError = true
                android.util.Log.e(
                    TAG,
                    "ImageSegmenter init failed → background blur disabled " +
                        "(MediaPipe needs arm64-v8a, or API 28+ on 32-bit). Other effects unaffected.",
                    e,
                )
            }
            null
        }
    }

    private fun onResult(result: ImageSegmenterResult) {
        // (WS2.5) Release inFlight only AFTER the mask is fully extracted + published
        // (mirrors the FaceLandmarks M1 fix): the capture thread treats !isBusy() as
        // "the segmenter is completely done with this cycle", so an early release could
        // let a new dispatch overlap the extraction. The finally guarantees the release
        // on any throw (no permanent segmentation stall).
        try {
            if (closed) return
            val maskImg = result.categoryMask().orElse(null) ?: return
            try {
                val buf = ByteBufferExtractor.extract(maskImg)
                val w = maskImg.width
                val h = maskImg.height
                val bytes = ByteArray(w * h)
                buf.rewind()
                buf.get(bytes, 0, minOf(bytes.size, buf.remaining()))
                val n = w * h
                // Normalize the BINARY model's inverted category mask (0 = person,
                // 255 = background — see [setModel]) to the uniform person = 1 /
                // background = 0 contract every consumer assumes (`!= 0 → person`).
                // The multiclass mask already satisfies it (0 = background, classes keep
                // their indices for the 3.2 face-skin gate). Keyed on the CREATION-time
                // latch, not the live flag (see [activeMulticlass]).
                if (!activeMulticlass) {
                    var i = 0
                    while (i < n) { bytes[i] = if (bytes[i].toInt() == 0) 1 else 0; i++ }
                }
                // (F.1) Person-probability source for the soft mask: the confidence
                // mask when it extracts cleanly, else the binarized category mask
                // (pre-F.1 behavior, so a confidence failure can never break blur).
                val probs = extractPersonConfidence(result, w, h, bytes) ?: run {
                    if (probBuf.size != n) probBuf = FloatArray(n)
                    var i = 0
                    while (i < n) { probBuf[i] = if (bytes[i].toInt() != 0) 1f else 0f; i++ }
                    probBuf
                }
                // (WS3.1) Soft person mask: EMA the person probability across results
                // so the blur edge is temporally stable, then publish it as 0..255 bytes
                // the blur feathers on. Accumulator resets on a dims/rotation change
                // (orientation flip) — stale-space history must not bleed across.
                // Asymmetric alphas (device-lag fix): fast ATTACK toward person so a
                // person entering frame / moving edge sharpens within ~2 results, slower
                // RELEASE toward background so the edge still doesn't flicker.
                if (emaW != w || emaH != h || emaRot != lastRotation) {
                    emaBuf = FloatArray(n)
                    emaW = w; emaH = h; emaRot = lastRotation
                    var i = 0
                    while (i < n) { emaBuf[i] = probs[i]; i++ }
                } else if (MASK_EMA_SEG) {
                    var i = 0
                    while (i < n) {
                        val p = probs[i]
                        val a = if (p > emaBuf[i]) MASK_EMA_ATTACK_SEG else MASK_EMA_RELEASE_SEG
                        emaBuf[i] = emaBuf[i] * (1f - a) + p * a
                        i++
                    }
                } else {
                    var i = 0
                    while (i < n) { emaBuf[i] = probs[i]; i++ }
                }
                val person = ByteArray(n)
                var i = 0
                while (i < n) {
                    person[i] = (emaBuf[i] * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
                    i++
                }
                latest = MaskSnapshot(bytes, w, h, lastRotation, person)
            } catch (e: Throwable) {
                android.util.Log.w(TAG, "mask extract failed", e)
            }
        } finally {
            inFlight = false
        }
    }

    /** (F.1) Extract the person probability (0..1, row-major, [w]×[h]) from the
     *  result's confidence masks into [probBuf], or null on any mismatch/failure
     *  (caller falls back to the category binarization). Channel 0 is the person
     *  probability on the BINARY model and the background probability on the
     *  MULTICLASS model (inverted here); a per-result polarity SELF-CHECK against
     *  the category mask (mean confidence over category-person vs category-
     *  background pixels, both ≥1% coverage to be decisive) then corrects either
     *  convention — the binary model's category output is already inverted on
     *  device (see [setModel]), so the confidence convention is not trusted
     *  blindly. Latch persists across indeterminate (empty-frame) results.
     *  MIRROR iOS SelfieSegmenter. Callback thread only. */
    private fun extractPersonConfidence(
        result: ImageSegmenterResult,
        w: Int,
        h: Int,
        category: ByteArray,
    ): FloatArray? = try {
        val list = result.confidenceMasks().orElse(null)
        val img = if (list != null && list.isNotEmpty()) list[0] else null
        if (img == null || img.width != w || img.height != h) {
            null
        } else {
            val n = w * h
            val bb = ByteBufferExtractor.extract(img)
            bb.rewind()
            // extract() can hand back a view with the JVM-default BIG_ENDIAN order;
            // the tensor bytes are native-order floats.
            val fb = bb.order(java.nio.ByteOrder.nativeOrder()).asFloatBuffer()
            if (fb.remaining() < n) {
                null
            } else {
                if (probBuf.size != n) probBuf = FloatArray(n)
                fb.get(probBuf, 0, n)
                if (activeMulticlass) {
                    var i = 0
                    while (i < n) { probBuf[i] = 1f - probBuf[i]; i++ }
                }
                // Polarity self-check (see doc above).
                var sumP = 0.0; var cntP = 0
                var sumB = 0.0; var cntB = 0
                var i = 0
                while (i < n) {
                    if (category[i].toInt() != 0) { sumP += probBuf[i]; cntP++ } else { sumB += probBuf[i]; cntB++ }
                    i++
                }
                if (cntP * 100 > n && cntB * 100 > n) {
                    confInverted = sumP / cntP < sumB / cntB
                }
                if (confInverted) {
                    i = 0
                    while (i < n) { probBuf[i] = 1f - probBuf[i]; i++ }
                }
                i = 0
                while (i < n) { probBuf[i] = probBuf[i].coerceIn(0f, 1f); i++ }
                probBuf
            }
        }
    } catch (e: Throwable) {
        null // fall back to the category source; never break blur
    }

    fun close() {
        closed = true
        latest = null
        emaBuf = FloatArray(0)
        emaW = 0; emaH = 0; emaRot = 0
        probBuf = FloatArray(0)
        try { segmenter?.close() } catch (_: Throwable) {}
        segmenter = null
    }

    companion object {
        private const val TAG = "UtdVideoFx"

        // (WS3.1) Rotation-aware detection + temporal mask EMA. Runtime-settable for the
        // diagnostics debug channel (the seg-mask visualizer validates SEG_ROTATE on
        // device); keep in sync with iOS SelfieSegmenter.
        @Volatile var SEG_ROTATE = true
        @Volatile var MASK_EMA_SEG = true
        // Asymmetric EMA (device-lag fix, DEVICE-TUNABLE): the old single alpha 0.45
        // needed ~7 results (≈0.5-0.7s at device seg cadence) to cross the blur's
        // solid-person threshold, so a person entering frame (or a moving edge) stayed
        // part-blurred. Attack 0.7 crosses it in 2 results; release 0.35 keeps the
        // background edge as stable as before.
        private const val MASK_EMA_ATTACK_SEG = 0.7f
        private const val MASK_EMA_RELEASE_SEG = 0.35f

        /** (WS3.1) Map a frame-normalized coordinate into upright (rotated-mask) space.
         *  [rot] is the clockwise rotation that was applied for detection (90/270).
         *  MIRROR of the iOS `oriented(...)` mapping + the parity contract. */
        fun uprightU(xn: Float, yn: Float, rot: Int): Float = when (rot) {
            90 -> 1f - yn
            180 -> 1f - xn
            270 -> yn
            else -> xn
        }

        fun uprightV(xn: Float, yn: Float, rot: Int): Float = when (rot) {
            90 -> xn
            180 -> 1f - yn
            270 -> 1f - xn
            else -> yn
        }
    }
}
