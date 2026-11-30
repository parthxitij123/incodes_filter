package com.incodes.tingle_live_filter.filter

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * The face mesh run on the bare TFLite interpreter — the same two models MediaPipe
 * ships inside `face_landmarker.task`, without the Tasks graph around them.
 *
 * WHY THIS EXISTS. On an HONOR BRP-NX1 (Adreno 710, tier 3) the MediaPipe Tasks
 * FaceLandmarker costs 47-72 ms per inference at its smallest input (341x192), which
 * is over the sync budget, so the provider walks its whole fallback ladder —
 * GPU 320px -> GPU 256px -> CPU -> async — and lands at ~3 detections per second with
 * ~70 ms latency. That is why face sculpting looks dead and why the degrade ladder
 * sits at L4 (where smoothing is cut to one 8-tap ring). Google's own TFLite benchmark
 * of these two graphs on GPU is 3.6 ms + 11.4 ms. Upgrading Tasks from 0.10.29 to
 * 0.10.35 moved nothing (47.1 vs 48.2 ms). The models are not the cost; the graph is.
 *
 * OUTPUT CONTRACT. [detect] returns the same `FloatArray(2 * 478)` of NORMALISED x,y
 * that [FaceLandmarks] already builds from a MediaPipe result, in the same landmark
 * order, so every consumer downstream (One-Euro, Kalman, pose, warp, makeup, the
 * accessory anchors) is untouched by the swap.
 *
 * EVERY CONSTANT HERE WAS MEASURED, NOT REMEMBERED. The reference pipeline was built
 * and checked on the desktop against a real photo before any of it was written here:
 *   - anchors: 16x16x2 + 8x8x6 = 896, detection score 0.94 on the test face
 *   - rotation: with R = [[cos,-sin],[sin,cos]] in [cropRoi], the ROI angle is
 *     atan2(ye-ys, xe-xs). The opposite sign is IDENTICAL on an upright face and
 *     collapses the landmark model's presence logit from +27 to -7 at a 30 deg tilt,
 *     so it can only be caught on a tilted face — it was.
 *   - tracked ROI: re-deriving the ROI from the landmarks and re-running converges
 *     (drift 2.96 -> 1.39 -> 0.23 -> 0.09 px on a 547 px face), which is what makes
 *     skipping the detector on most frames safe.
 */
class TfliteFaceMesh(private val context: Context) {

    /** Asset paths (APK-relative), resolved by the plugin from the Flutter asset keys. */
    @Volatile var detectorAssetPath: String? = null
    @Volatile var landmarkAssetPath: String? = null

    /** Wall time of the last [detect], milliseconds. */
    @Volatile var lastMs: Float = 0f
        private set

    /**
     * Per-stage running means, milliseconds, over every [detect] since construction.
     * The bring-up run came out at 52 ms against Google's 15 ms benchmark of these
     * same two graphs, so the frame has to be split before anything is tuned:
     * guessing which of de-rotate / resample / float-fill / invoke owns the time is
     * how the last three days of this problem were lost.
     */
    private var msUpright = 0.0
    private var msDetPrep = 0.0
    private var msDetRun = 0.0
    private var msLmPrep = 0.0
    private var msLmRun = 0.0
    private var msPost = 0.0
    private var stageFrames = 0L

    /** One line naming where the frame actually goes. */
    fun stageReport(): String = if (stageFrames == 0L) "no frames" else
        ("upright %.1f | detPrep %.1f detRun %.1f | lmPrep %.1f lmRun %.1f | post %.1f " +
            "(n=%d, tracked %d, detector %d)")
            .format(
                        java.util.Locale.ROOT,
                msUpright / stageFrames, msDetPrep / stageFrames, msDetRun / stageFrames,
                msLmPrep / stageFrames, msLmRun / stageFrames, msPost / stageFrames,
                stageFrames, trackedFrames, detectorFrames,
            )

    /** Which delegate the interpreters actually came up on, for the perf report. */
    @Volatile var delegateName: String = "—"
        private set

    /** True once both interpreters exist. A null result from [detect] means "no face"
     *  when this is true and "this engine is not available" when it is false — the
     *  caller needs to tell those apart to know whether to fall back to MediaPipe. */
    val isUsable: Boolean
        get() = !failed && !closed && detector != null && landmarker != null

    /** Frames served from the tracked ROI (no detector pass) vs total — the whole
     *  point of the tracker, and the first number to read if this gets slow. */
    @Volatile var trackedFrames: Long = 0L
        private set
    @Volatile var detectorFrames: Long = 0L
        private set

    private var detector: Interpreter? = null
    private var landmarker: Interpreter? = null
    private var gpuDetector: GpuDelegate? = null
    private var gpuLandmarker: GpuDelegate? = null
    private var initTried = false
    @Volatile private var failed = false

    /** True once the engine gave up (model or interpreter failure): the caller falls back to MediaPipe. */
    val hasFailed: Boolean
        get() = failed
    private var closed = false

    // --- reusable buffers: the hot path allocates nothing ---
    // Input tensors are filled through a FloatBuffer view with ONE bulk put from a
    // scratch float[], never with per-component putFloat. The bring-up build did the
    // latter — 196,608 bounds-checked writes per frame — and the stage split put 36.3
    // of a 59 ms frame in exactly that loop, against 15.6 ms for the inference it was
    // feeding. The arithmetic is free; the way it reaches the tensor was not.
    private val detInput = ByteBuffer
        .allocateDirect(DET_SIZE * DET_SIZE * 3 * 4).order(ByteOrder.nativeOrder())
    private val lmInput = ByteBuffer
        .allocateDirect(LM_SIZE * LM_SIZE * 3 * 4).order(ByteOrder.nativeOrder())
    private val detInputF = detInput.asFloatBuffer()
    private val lmInputF = lmInput.asFloatBuffer()
    private val detFloats = FloatArray(DET_SIZE * DET_SIZE * 3)
    private val lmFloats = FloatArray(LM_SIZE * LM_SIZE * 3)
    private val rawBoxes = Array(1) { Array(NUM_ANCHORS) { FloatArray(16) } }
    private val rawScores = Array(1) { Array(NUM_ANCHORS) { FloatArray(1) } }
    private val lmOut = Array(1) { Array(1) { Array(1) { FloatArray(NUM_LANDMARKS * 3) } } }
    private val lmScore = Array(1) { Array(1) { Array(1) { FloatArray(1) } } }
    private val lmScore2 = Array(1) { FloatArray(1) }
    private val anchors = buildAnchors()
    private val detPixels = IntArray(DET_SIZE * DET_SIZE)
    private val lmPixels = IntArray(LM_SIZE * LM_SIZE)
    private var detCanvasBmp: Bitmap? = null
    private var lmCanvasBmp: Bitmap? = null
    // Filtered: the letterbox now scales straight from the source (~5x down at 640 px) in
    // the same draw that de-rotates, and nearest-neighbour at that ratio aliases badly.
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val out = FloatArray(2 * NUM_LANDMARKS)
    private val outZ = FloatArray(NUM_LANDMARKS)

    /**
     * Per-landmark relative depth from the last successful [detect], in source-bitmap
     * pixels (smaller = nearer the camera, the model's own convention). Reused buffer:
     * copy it before the next [detect]. Only the ORDERING is meaningful — the GPU makeup
     * pass uses it to depth-test the mesh, so the far cheek cannot paint over the nose
     * on a head turn. The xy contract above is unchanged.
     */
    val lastZ: FloatArray get() = outZ

    // --- tracker state: the ROI carried frame to frame, in source-bitmap pixels ---
    private var detectorRanThisFrame = false
    private var haveRoi = false
    private var roiCx = 0f
    private var roiCy = 0f
    private var roiSide = 0f
    private var roiAngle = 0f

    /**
     * Landmarks for [bitmap], or null when no face is found.
     *
     * [rotationDegrees] is the frame's clockwise rotation; the models are trained on
     * upright faces, so the source is de-rotated before anything else and the result
     * is reported in the DE-ROTATED image's normalised space — the same space a
     * MediaPipe result carries when the rotation is passed through
     * `ImageProcessingOptions`.
     */
    fun detect(bitmap: Bitmap, rotationDegrees: Int): FloatArray? {
        if (closed || failed) return null
        if (!ensure()) return null
        val t0 = System.nanoTime()
        try {
            detectorRanThisFrame = false
            // The source stays in its capture orientation; the de-rotation is folded into
            // the two resampling matrices below instead of materialising an upright copy.
            // That copy cost 11 ms of a ~20 ms detect on a vivo V2153 (2026-10-19 log:
            // `upright 11.2 | ... lmRun 9.0`) — more than the mesh model itself.
            val src = bitmap
            prepareUpright(bitmap, rotationDegrees)
            msUpright += (System.nanoTime() - t0) / 1e6
            stageFrames++
            val w = upW
            val h = upH

            // Most frames never touch the detector: the previous frame's landmarks
            // already say where the face is, and that ROI was measured to converge.
            if (!haveRoi && !runDetector(src, w, h)) return null

            var pts = runLandmarks(src, w, h)
            if (pts == null && haveRoi) {
                // The tracked ROI lost it (fast motion, or the face left). One
                // detector pass is the recovery, not a dropped frame.
                haveRoi = false
                if (!runDetector(src, w, h)) return null
                pts = runLandmarks(src, w, h)
            }
            return pts
        } catch (e: Throwable) {
            failed = true
            android.util.Log.e(TAG, "TfliteFaceMesh: inference failed → face mesh off", e)
            return null
        } finally {
            lastMs = (System.nanoTime() - t0) / 1e6f
        }
    }

    // ------------------------------------------------------------------ detector

    /** BlazeFace short-range. Letterboxes into 128x128, decodes 896 anchors, keeps
     *  the strongest face, and stores its ROI. Returns false when nothing is found. */
    private fun runDetector(src: Bitmap, w: Int, h: Int): Boolean {
        val det = detector ?: return false
        detectorFrames++
        detectorRanThisFrame = true
        val tDet = System.nanoTime()

        // Letterbox in FLOAT. Rounding the scaled size to whole pixels and halving an
        // integer difference for the pad put the ROI centre out by up to half a canvas
        // pixel — which is up to 5 px once mapped back to a 1280-wide frame — and, when
        // the rounding moved height but not width, made the effective x and y scales
        // differ, so a box decoded anisotropically from a letterbox whose whole purpose
        // is to preserve aspect. MediaPipe's PadRoi stays in floats throughout.
        val scale = min(DET_SIZE / w.toFloat(), DET_SIZE / h.toFloat())
        val padX = (DET_SIZE - w * scale) / 2f
        val padY = (DET_SIZE - h * scale) / 2f
        val canvasBmp = detCanvasBmp ?: Bitmap
            .createBitmap(DET_SIZE, DET_SIZE, Bitmap.Config.ARGB_8888)
            .also { detCanvasBmp = it }
        val lm = Matrix()
        lm.postScale(scale, scale)
        lm.postTranslate(padX, padY)
        lm.preConcat(upM) // source pixels -> upright pixels first (see [prepareUpright])
        Canvas(canvasBmp).apply {
            // BORDER_ZERO here is correct: the face DETECTOR graph explicitly overrides
            // the default to zero padding (unlike the landmark crop, see [cropRoi]).
            drawColor(android.graphics.Color.BLACK)
            drawBitmap(src, lm, paint)
        }
        canvasBmp.getPixels(detPixels, 0, DET_SIZE, 0, 0, DET_SIZE, DET_SIZE)
        var o = 0
        for (p in detPixels) {
            // [-1, 1], the range face_detector.tflite was trained on.
            detFloats[o++] = ((p shr 16 and 0xFF) - 127.5f) / 127.5f
            detFloats[o++] = ((p shr 8 and 0xFF) - 127.5f) / 127.5f
            detFloats[o++] = ((p and 0xFF) - 127.5f) / 127.5f
        }
        detInputF.rewind()
        detInputF.put(detFloats)
        detInput.rewind()
        val tPrep = System.nanoTime()
        msDetPrep += (tPrep - tDet) / 1e6
        det.runForMultipleInputsOutputs(
            arrayOf<Any>(detInput),
            mapOf(0 to rawBoxes, 1 to rawScores),
        )
        msDetRun += (System.nanoTime() - tPrep) / 1e6

        // Pick the highest-scoring anchor. numFaces is 1 everywhere in this kit, so
        // the NMS the reference pipeline runs collapses to an argmax.
        var bestI = -1
        var bestS = MIN_SCORE
        for (i in 0 until NUM_ANCHORS) {
            val s = sigmoid(rawScores[0][i][0])
            if (s > bestS) { bestS = s; bestI = i }
        }
        if (bestI < 0) { haveRoi = false; return false }

        val b = rawBoxes[0][bestI]
        val ax = anchors[2 * bestI]
        val ay = anchors[2 * bestI + 1]
        // Every regressor value is in input-size units, offset by its anchor centre.
        fun px(v: Float) = v / DET_SIZE + ax
        fun py(v: Float) = v / DET_SIZE + ay
        // Undo the letterbox back into source-bitmap pixels. One `scale` on both axes,
        // so the inverse cannot be anisotropic.
        fun sx(v: Float) = (v * DET_SIZE - padX) / scale
        fun sy(v: Float) = (v * DET_SIZE - padY) / scale

        val cx = sx(px(b[0]))
        val cy = sy(py(b[1]))
        val bw = b[2] / scale
        val bh = b[3] / scale
        // Keypoints 0 and 1 are the two eyes; they carry the head roll.
        val ex0 = sx(px(b[4])); val ey0 = sy(py(b[5]))
        val ex1 = sx(px(b[6])); val ey1 = sy(py(b[7]))

        roiCx = cx
        roiCy = cy
        roiSide = max(bw, bh) * ROI_SCALE
        roiAngle = atan2(ey1 - ey0, ex1 - ex0)
        haveRoi = true
        return true
    }

    // ----------------------------------------------------------------- landmarks

    /** Samples the rotated ROI into a 256x256 upright crop, runs the mesh, maps the
     *  478 points back to normalised source coords, and re-derives the ROI for the
     *  next frame. Returns null when the presence logit says there is no face. */
    private fun runLandmarks(src: Bitmap, w: Int, h: Int): FloatArray? {
        val lm = landmarker ?: return null
        if (!haveRoi) return null
        // Counted here and not in detect(): runLandmarks runs on detector frames too,
        // so incrementing unconditionally made `tracked` include every detector frame
        // and the two counters sum to more than the frame count.
        if (!detectorRanThisFrame) trackedFrames++
        val tLm = System.nanoTime()

        val canvasBmp = lmCanvasBmp ?: Bitmap
            .createBitmap(LM_SIZE, LM_SIZE, Bitmap.Config.ARGB_8888)
            .also { lmCanvasBmp = it }
        cropRoi(src, canvasBmp)
        // (Bring-up) What the mesh model ACTUALLY sees. roiSide is the crop's side in
        // SOURCE-bitmap pixels; the model always gets LM_SIZE. roiSide < LM_SIZE means the
        // crop is being upsampled, and every landmark it returns is quantized to
        // LM_SIZE/roiSide source pixels — the ceiling on how precisely makeup can sit.
        if (DEBUG_ROI && trackedFrames % 30 == 0L) {
            android.util.Log.i(
                TAG, "mesh input src=%dx%d roiSide=%.0fpx -> %dpx (upsample x%.2f)".format(
                        java.util.Locale.ROOT,
                    w, h, roiSide, LM_SIZE, LM_SIZE / roiSide.coerceAtLeast(1f),
                ),
            )
        }
        canvasBmp.getPixels(lmPixels, 0, LM_SIZE, 0, 0, LM_SIZE, LM_SIZE)
        var o = 0
        for (p in lmPixels) {
            // [0, 1], the range face_landmarks_detector.tflite was trained on.
            lmFloats[o++] = (p shr 16 and 0xFF) / 255f
            lmFloats[o++] = (p shr 8 and 0xFF) / 255f
            lmFloats[o++] = (p and 0xFF) / 255f
        }
        lmInputF.rewind()
        lmInputF.put(lmFloats)
        lmInput.rewind()
        val tLmPrep = System.nanoTime()
        msLmPrep += (tLmPrep - tLm) / 1e6
        lm.runForMultipleInputsOutputs(
            arrayOf<Any>(lmInput),
            mapOf(0 to lmOut, 1 to lmScore, 2 to lmScore2),
        )
        val tLmRun = System.nanoTime()
        msLmRun += (tLmRun - tLmPrep) / 1e6
        if (sigmoid(lmScore[0][0][0][0]) < MIN_PRESENCE) { haveRoi = false; return null }

        val raw = lmOut[0][0][0]
        val ca = cos(roiAngle)
        val sa = sin(roiAngle)
        val sc = roiSide / LM_SIZE
        var minX = Float.MAX_VALUE; var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
        val zDen = (if (hasInv) origW else w).toFloat().coerceAtLeast(1f)
        // Pass 1: crop pixels -> UPRIGHT source pixels. The ROI carried to the next
        // frame lives in this space, because that is the space the crop is taken in.
        var i = 0
        while (i < NUM_LANDMARKS) {
            val lx = (raw[3 * i] - LM_SIZE / 2f) * sc
            val ly = (raw[3 * i + 1] - LM_SIZE / 2f) * sc
            val X = roiCx + ca * lx - sa * ly
            val Y = roiCy + sa * lx + ca * ly
            mapScratch[2 * i] = X
            mapScratch[2 * i + 1] = Y
            // Depth is unaffected by the in-plane ROI rotation; only the crop scale applies.
            // Divided by the frame width so it is in the same units as x (the unit
            // MediaPipe's own z uses): the 3D accessories take x, y and z as one point set.
            outZ[i] = raw[3 * i + 2] * sc / zDen
            if (X < minX) minX = X
            if (X > maxX) maxX = X
            if (Y < minY) minY = Y
            if (Y > maxY) maxY = Y
            i++
        }

        // Next frame's ROI, from these landmarks. Same transformation as the detector
        // path, fed from landmarks 33 -> 263 (the two outer eye corners) instead of
        // the detector's eye keypoints.
        val ex0 = mapScratch[2 * LM_EYE_START]; val ey0 = mapScratch[2 * LM_EYE_START + 1]
        val ex1 = mapScratch[2 * LM_EYE_END]; val ey1 = mapScratch[2 * LM_EYE_END + 1]
        roiCx = (minX + maxX) / 2f
        roiCy = (minY + maxY) / 2f
        roiSide = max(maxX - minX, maxY - minY) * ROI_SCALE
        // start(33) -> end(263), matching the detector path's start(kp0) -> end(kp1).
        // Reversing the vector adds pi and flips the crop upside down.
        roiAngle = atan2(ey1 - ey0, ex1 - ex0)
        haveRoi = roiSide > 1f && abs(roiSide) < 8f * max(w, h)

        // Pass 2: back to the ORIGINAL bitmap's normalised space — where MediaPipe
        // reports and where every consumer of this array already works.
        if (hasInv) {
            invUpright.mapPoints(mapScratch)
            i = 0
            while (i < NUM_LANDMARKS) {
                out[2 * i] = mapScratch[2 * i] / origW
                out[2 * i + 1] = mapScratch[2 * i + 1] / origH
                i++
            }
        } else {
            i = 0
            while (i < NUM_LANDMARKS) {
                out[2 * i] = mapScratch[2 * i] / w
                out[2 * i + 1] = mapScratch[2 * i + 1] / h
                i++
            }
        }
        msPost += (System.nanoTime() - tLmRun) / 1e6
        return out
    }


    /** Sample the rotated ROI square into [dst] (LM_SIZE x LM_SIZE), upright. */
    private fun cropRoi(src: Bitmap, dst: Bitmap) {
        val sc = LM_SIZE / roiSide
        val m = Matrix()
        // Built as the INVERSE of "crop pixel -> source pixel", i.e. move the ROI
        // centre to the origin, rotate by -angle, scale to LM_SIZE, recentre.
        m.postTranslate(-roiCx, -roiCy)
        m.postRotate(-Math.toDegrees(roiAngle.toDouble()).toFloat())
        m.postScale(sc, sc)
        m.postTranslate(LM_SIZE / 2f, LM_SIZE / 2f)
        // The ROI lives in UPRIGHT pixels; the bitmap does not (see [prepareUpright]).
        m.preConcat(upM)
        // REPLICATE the edge, do not pad with black.
        //
        // MediaPipe's ImageToTensorCalculator defaults to BORDER_REPLICATE, and the
        // face-landmark preprocessing does not override it (the face DETECTOR does,
        // to BORDER_ZERO — which is why the letterbox above is black and this is not).
        // The 1.5x ROI runs outside the frame whenever the face is near an edge, and
        // drawing onto a cleared canvas left a hard black wall there: a high-contrast
        // feature the mesh model never saw in training, which drags contour landmarks
        // toward it and depresses the presence logit. Shader.TileMode.CLAMP is Skia's
        // edge-replicate and gives the model the same thing MediaPipe does.
        //
        // The shader is cached per source bitmap identity — building one per frame
        // would allocate on the hot path.
        if (cropShaderSrc !== src) {
            cropShader = android.graphics.BitmapShader(
                src, android.graphics.Shader.TileMode.CLAMP,
                android.graphics.Shader.TileMode.CLAMP,
            )
            cropShaderSrc = src
            cropPaint.shader = cropShader
        }
        cropShader?.setLocalMatrix(m)
        Canvas(dst).drawRect(0f, 0f, LM_SIZE.toFloat(), LM_SIZE.toFloat(), cropPaint)
    }

    private var cropShader: android.graphics.BitmapShader? = null
    private var cropShaderSrc: Bitmap? = null
    // BILINEAR, not nearest. This crop is rotated by the head's roll (any angle) and
    // scaled by a non-integer factor, so nearest-neighbour is never exact here: it
    // aliased the lip and lid edges differently every frame as the ROI moved, which
    // the mesh reads as landmark jitter. MediaPipe's ImageToTensor samples bilinearly.
    private val cropPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    /**
     * The de-rotation that makes the face upright, and the way back — as matrices only.
     *
     * `frame.rotation` is the CLOCKWISE rotation that makes the frame upright, and
     * `Matrix.postRotate` is clockwise in Android's y-down space, so the angle is
     * +r. The first bring-up run used -r: the dumped crop came back upside down and
     * the mesh model — trained on upright faces — found a face on 7 frames out of 60.
     *
     * [upM] maps source-bitmap pixels to upright pixels ([upW] x [upH]); the detector
     * letterbox and the landmark crop pre-concatenate it, so the pixels are resampled
     * once, straight from the source, and the upright image never exists. [invUpright]
     * is its exact inverse, so landmarks are still reported in the ORIGINAL bitmap's
     * space, which is where MediaPipe reports them and what every consumer expects.
     */
    private fun prepareUpright(bitmap: Bitmap, rotationDegrees: Int) {
        val r = ((rotationDegrees % 360) + 360) % 360
        origW = bitmap.width
        origH = bitmap.height
        upM.reset()
        if (r == 0) {
            hasInv = false
            upW = bitmap.width
            upH = bitmap.height
            return
        }
        val swap = r == 90 || r == 270
        upW = if (swap) bitmap.height else bitmap.width
        upH = if (swap) bitmap.width else bitmap.height
        upM.postTranslate(-bitmap.width / 2f, -bitmap.height / 2f)
        upM.postRotate(r.toFloat())
        upM.postTranslate(upW / 2f, upH / 2f)
        // Invert rather than re-derive: a second hand-written sign is a second place
        // to get it wrong, and this one would be silent (landmarks land on a face,
        // just the wrong way round).
        hasInv = upM.invert(invUpright)
    }

    private val upM = Matrix()
    private var upW = 0
    private var upH = 0
    private val invUpright = Matrix()
    private var hasInv = false
    private var origW = 0
    private var origH = 0
    private val mapScratch = FloatArray(2 * NUM_LANDMARKS)

    // ----------------------------------------------------------------- lifecycle

    /** Build both interpreters, GPU first. A GPU failure is not fatal: the CPU
     *  interpreter of these two models is still far cheaper than the Tasks graph. */
    private fun ensure(): Boolean {
        if (detector != null && landmarker != null) return true
        if (initTried) return false
        initTried = true
        val dPath = detectorAssetPath
        val lPath = landmarkAssetPath
        if (dPath == null || lPath == null) {
            android.util.Log.e(TAG, "TfliteFaceMesh: model asset paths not set")
            failed = true
            return false
        }
        return try {
            val dBuf = mapAsset(dPath)
            val lBuf = mapAsset(lPath)
            try {
                if (FORCE_CPU) throw IllegalStateException("CPU forced")
                val gd = GpuDelegate().also { gpuDetector = it }
                val gl = GpuDelegate().also { gpuLandmarker = it }
                detector = Interpreter(dBuf, Interpreter.Options().addDelegate(gd))
                landmarker = Interpreter(lBuf, Interpreter.Options().addDelegate(gl))
                delegateName = "GPU"
            } catch (e: Throwable) {
                android.util.Log.w(TAG, "TfliteFaceMesh: GPU delegate unavailable → CPU", e)
                releaseGpu()
                detector = Interpreter(dBuf, Interpreter.Options().setNumThreads(3))
                landmarker = Interpreter(lBuf, Interpreter.Options().setNumThreads(3))
                delegateName = "CPU"
            }
            android.util.Log.i(TAG, "TfliteFaceMesh ready on $delegateName (detector 128px, mesh 256px)")
            true
        } catch (e: Throwable) {
            failed = true
            android.util.Log.e(TAG, "TfliteFaceMesh: init failed → MediaPipe path unchanged", e)
            false
        }
    }

    private fun mapAsset(path: String): ByteBuffer {
        val fd = context.assets.openFd(path)
        FileInputStream(fd.fileDescriptor).use { fis ->
            return fis.channel.map(
                FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength,
            )
        }
    }

    private fun releaseGpu() {
        gpuDetector?.close(); gpuDetector = null
        gpuLandmarker?.close(); gpuLandmarker = null
    }

    fun close() {
        closed = true
        detector?.close(); detector = null
        landmarker?.close(); landmarker = null
        releaseGpu()
        // No recycle(): close() can be reached from a thread other than the worker (the
        // executor-rejected fallback), and a recycled bitmap hit by Canvas.drawBitmap
        // aborts the process natively. Let the GC free them.
        detCanvasBmp = null
        lmCanvasBmp = null
        cropShader = null
        cropShaderSrc = null
    }

    private companion object {
        const val TAG = "UtdVideoFx"
        /** CPU delegate by default. Measured on a Pixel 3: the GPU delegate (21 ms/inference) competes with the camera thread GL render and dropped the stream to 14-19 fps; CPU (34 ms, 3 threads) keeps ~28 fps and, running on the worker, costs the camera thread nothing. */
        // V2153 (Snapdragon 680 / Adreno 610) measured 2026-10-20: CPU mesh ~56 ms (landmarks 55-80 ms
        // old, one per ~100 ms), GPU ~12 ms (one per frame). GPU on to make the makeup frame-exact; set
        // back to true if the stream drops well below the CPU's ~20 fps.
        @Volatile var FORCE_CPU = false
        const val DET_SIZE = 128
        const val LM_SIZE = 256
        const val NUM_ANCHORS = 896
        const val NUM_LANDMARKS = 478
        const val MIN_SCORE = 0.5f
        const val MIN_PRESENCE = 0.5f
        const val ROI_SCALE = 1.5f
        /** (Bring-up) Log the mesh crop's true source resolution — see runLandmarks. */
        const val DEBUG_ROI = false
        // Outer eye corners in the 478-point mesh — the tracked ROI's roll source.
        const val LM_EYE_START = 33
        const val LM_EYE_END = 263

        fun sigmoid(x: Float): Float =
            1f / (1f + exp(-x.coerceIn(-100f, 100f)))

        /** SsdAnchorsCalculator for face_detection_short_range: strides [8,16,16,16]
         *  with fixed anchor size and an interpolated 1.0 aspect ratio, which merges
         *  into 16x16x2 (512) + 8x8x6 (384) = 896 centres. */
        fun buildAnchors(): FloatArray {
            val strides = intArrayOf(8, 16, 16, 16)
            val a = FloatArray(2 * NUM_ANCHORS)
            var n = 0
            var layer = 0
            while (layer < strides.size) {
                val stride = strides[layer]
                var last = layer
                while (last < strides.size && strides[last] == stride) last++
                val repeats = (last - layer) * 2
                val fm = DET_SIZE / stride
                for (y in 0 until fm) {
                    for (x in 0 until fm) {
                        repeat(repeats) {
                            a[2 * n] = (x + 0.5f) / fm
                            a[2 * n + 1] = (y + 0.5f) / fm
                            n++
                        }
                    }
                }
                layer = last
            }
            require(n == NUM_ANCHORS) { "anchor count $n != $NUM_ANCHORS" }
            return a
        }
    }
}
