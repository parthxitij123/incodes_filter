package com.incodes.tingle_live_filter.filter

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import kotlin.math.abs

/**
 * (WS3.2) Async MediaPipe PoseLandmarker provider — 33 body landmarks, optional and
 * OFF by default (`EffectsState.poseTracking`). Structural mirror of [FaceLandmarks]:
 * LIVE_STREAM (never blocks the capture thread), drop-don't-queue `inFlight` gate,
 * permanent-fail latch, CPU delegate, Kalman outlier gate + One-Euro display
 * smoothing, and a short coast with fading confidence on track loss.
 *
 * Deliberately simpler than the face provider:
 *  - `predicted()` is per-channel `v·dt` with a clamp only — NO rigid-similarity fit
 *    (a body is articulated; one rigid transform is the wrong model) and NO accel
 *    term (limb velocity is noisy enough that ½·a·dt² hurts more than helps at 33 pts).
 *  - The offset cap scales on the shoulder width |x11 − x12| (the pose-space analogue
 *    of the face's temple width).
 *  - Kalman constants are pose-specific (limbs move faster and noisier than faces):
 *    measVar 1e-6, accelVar 4, gateSigma 5. DEVICE-TUNABLE via the diagnostics screen.
 *
 * Consumed via the `getPoseLandmarks` debug/channel pull (Dart draws the skeleton);
 * no native drawing. Keep byte-in-sync with iOS `PoseLandmarks.swift`.
 */
class PoseLandmarks(private val context: Context) {

    /** Immutable snapshot. [xy] is the smoothed normalized landmark coordinates,
     *  interleaved `x0,y0,…` (length `2*count`); [vis] is the per-landmark visibility
     *  score 0..1 (0 when the model omits it) so consumers can hide off-screen limbs. */
    class PoseSnapshot(
        val xy: FloatArray,
        val vis: FloatArray,
        val count: Int,
        val rotationDegrees: Int,
        val detectTsMs: Long = 0L,
        val velocity: FloatArray? = null,
        val intervalMs: Float = 33f,
        val confidence: Float = 1f,
    )

    @Volatile var modelAssetPath: String? = null
    @Volatile private var closed = false
    @Volatile private var latest: PoseSnapshot? = null
    @Volatile private var lastRotation = 0
    @Volatile private var lastTs = 0L
    @Volatile private var avgIntervalMs = 33f
    @Volatile private var inFlight = false
    @Volatile private var failed = false
    private var loggedInitError = false

    // Callback-thread filter stack (see FaceLandmarks for the discipline).
    private val smoother = OneEuroFilter(2 * LANDMARK_COUNT)
    private val kalman = KalmanCV(
        2 * LANDMARK_COUNT,
        measVar = MEAS_VAR, accelVar = ACCEL_VAR, gateSigma = GATE_SIGMA,
    )
    // Capture-thread scratch for the extrapolated landmarks.
    private val predXy = FloatArray(2 * LANDMARK_COUNT)
    // Coast state (callback thread only).
    private var lastGood: PoseSnapshot? = null
    private var missCount = 0

    private var landmarker: PoseLandmarker? = null

    fun snapshot(): PoseSnapshot? = latest

    /** The newest snapshot extrapolated to render/read time [nowMs] along the smoothed
     *  velocity — per-channel `v·dt`, horizon-capped, per-landmark offset capped to
     *  ±[MAX_OFF_FRAC]·shoulderW. Same dt<=0 one-interval fallback as the face path. */
    fun predicted(nowMs: Long): PoseSnapshot? {
        val snap = latest ?: return null
        val v = snap.velocity ?: return snap
        var maxDt = (2f * snap.intervalMs / 1000f).coerceIn(0.02f, 0.18f)
        if (snap.confidence < 1f) maxDt *= COAST_DT_SCALE
        var dt = (nowMs - snap.detectTsMs) / 1000.0f
        dt = if (dt <= 0f) (snap.intervalMs / 1000f).coerceAtMost(maxDt) else minOf(dt, maxDt)

        val src = snap.xy
        val n = src.size
        val shoulderW = abs(src[2 * 11] - src[2 * 12])
        val sw = if (shoulderW > 1e-4f) shoulderW else 0.2f
        val maxOff = MAX_OFF_FRAC * sw
        val out = predXy
        var i = 0
        while (i < n) {
            var p = src[i] + v[i] * dt
            val lo = src[i] - maxOff
            val hi = src[i] + maxOff
            if (p < lo) p = lo else if (p > hi) p = hi
            out[i] = p
            i++
        }
        return PoseSnapshot(
            out, snap.vis, snap.count, snap.rotationDegrees, snap.detectTsMs,
            v, snap.intervalMs, snap.confidence,
        )
    }

    /** True while a detection is in flight — the caller must NOT mutate/replace the
     *  bitmap it handed to [detect] until this returns false. */
    fun isBusy(): Boolean = inFlight

    fun detect(bitmap: Bitmap, timestampMs: Long, rotationDegrees: Int) {
        if (closed) return
        val lm = ensure() ?: return
        if (inFlight) return
        inFlight = true
        lastRotation = rotationDegrees
        val iv = timestampMs - lastTs
        if (lastTs != 0L && iv in 1L..500L) avgIntervalMs = avgIntervalMs * 0.8f + iv * 0.2f
        lastTs = timestampMs
        try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            val opts = ImageProcessingOptions.builder()
                .setRotationDegrees(rotationDegrees)
                .build()
            lm.detectAsync(mpImage, opts, timestampMs)
        } catch (e: Throwable) {
            inFlight = false
            android.util.Log.w(TAG, "PoseLandmarks.detect failed", e)
        }
    }

    private fun ensure(): PoseLandmarker? {
        landmarker?.let { return it }
        if (closed || failed) return null
        val path = modelAssetPath ?: return null
        return try {
            val base = BaseOptions.builder()
                .setModelAssetPath(path)
                .setDelegate(Delegate.CPU)
                .build()
            val options = PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(base)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumPoses(1)
                .setMinPoseDetectionConfidence(MIN_POSE_DETECTION_CONFIDENCE)
                .setMinPosePresenceConfidence(MIN_POSE_PRESENCE_CONFIDENCE)
                .setMinTrackingConfidence(MIN_TRACKING_CONFIDENCE)
                .setOutputSegmentationMasks(false)
                .setResultListener { result, _ -> onResult(result) }
                .setErrorListener { e ->
                    // (Review fix) Mirror iOS: an inference error counts as a MISS
                    // (coast + confidence fade) instead of freezing the last pose at
                    // full confidence forever.
                    try { if (!closed) onMiss() } finally { inFlight = false }
                    android.util.Log.w(TAG, "PoseLandmarker error", e)
                }
                .build()
            PoseLandmarker.createFromOptions(context, options).also {
                landmarker = it
                android.util.Log.i(TAG, "PoseLandmarker created (CPU, LIVE_STREAM) model=$path")
            }
        } catch (e: Throwable) {
            failed = true
            if (!loggedInitError) {
                loggedInitError = true
                android.util.Log.e(
                    TAG,
                    "PoseLandmarker init failed → pose tracking disabled. Other effects unaffected.",
                    e,
                )
            }
            null
        }
    }

    private fun onResult(result: PoseLandmarkerResult) {
        // Same release discipline as FaceLandmarks: inFlight only clears after the
        // snapshot is fully published; finally guards any throw.
        try {
            if (closed) return
            val tsMs = result.timestampMs()
            val pose = result.landmarks().firstOrNull()
            if (pose != null && pose.size >= LANDMARK_COUNT) {
                val xy = FloatArray(2 * LANDMARK_COUNT)
                val vis = FloatArray(LANDMARK_COUNT)
                var i = 0
                while (i < LANDMARK_COUNT) {
                    val l = pose[i]
                    xy[2 * i] = l.x()
                    xy[2 * i + 1] = l.y()
                    vis[i] = l.visibility().orElse(0f)
                    i++
                }
                val tSec = tsMs / 1000.0
                kalman.filter(xy, tSec)
                smoother.filter(xy, tSec)
                val vel = FloatArray(2 * LANDMARK_COUNT)
                kalman.copyVelocity(vel)
                val snap = PoseSnapshot(
                    xy, vis, LANDMARK_COUNT, lastRotation, tsMs, vel, avgIntervalMs, 1f,
                )
                latest = snap
                lastGood = snap
                missCount = 0
            } else {
                onMiss()
            }
        } finally {
            inFlight = false
        }
    }

    /** Miss/coast bookkeeping shared by the empty-result path and the error listener
     *  (both fire on the MediaPipe callback thread). MIRROR of the iOS nil-result path. */
    private fun onMiss() {
        val lg = lastGood
        if (lg == null) {
            latest = null
        } else {
            missCount++
            if (missCount >= MAX_COAST) {
                latest = null
                lastGood = null
                smoother.reset()
                kalman.reset()
            } else {
                val cf = 1f - missCount.toFloat() / MAX_COAST
                latest = PoseSnapshot(
                    lg.xy, lg.vis, lg.count, lg.rotationDegrees, lg.detectTsMs,
                    lg.velocity, lg.intervalMs, cf,
                )
            }
        }
    }

    fun close() {
        closed = true
        latest = null
        lastGood = null
        missCount = 0
        smoother.reset()
        kalman.reset()
        try { landmarker?.close() } catch (_: Throwable) {}
        landmarker = null
    }

    companion object {
        private const val TAG = "UtdVideoFx"
        // PoseLandmarker emits 33 body landmarks (11 = left shoulder, 12 = right shoulder).
        private const val LANDMARK_COUNT = 33
        private const val MAX_COAST = 6
        private const val COAST_DT_SCALE = 3f
        // Per-landmark prediction offset cap as a fraction of the shoulder width.
        private const val MAX_OFF_FRAC = 0.25f
        // Pose-specific Kalman tuning (limbs are faster/noisier than faces). DEVICE-TUNABLE.
        private const val MEAS_VAR = 1e-6f
        private const val ACCEL_VAR = 4f
        private const val GATE_SIGMA = 5f
        private const val MIN_POSE_DETECTION_CONFIDENCE = 0.5f
        private const val MIN_POSE_PRESENCE_CONFIDENCE = 0.5f
        private const val MIN_TRACKING_CONFIDENCE = 0.5f
    }
}
