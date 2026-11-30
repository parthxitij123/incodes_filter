package com.incodes.tingle_live_filter.filter

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Async MediaPipe FaceLandmarker provider (478 landmarks incl. iris 468–477).
 *
 * Runs in **LIVE_STREAM** mode: [detect] dispatches and returns immediately so
 * the WebRTC capture thread is never blocked (the processor's `onFrame` runs
 * under the lock that gates frame delivery — a synchronous detect would stall
 * the whole stream). The MediaPipe result callback fires on an internal thread
 * and swaps an immutable [FaceSnapshot] published via `@Volatile`; the draw pass
 * reads the latest snapshot on the capture thread (accepting ~1 frame of lag).
 *
 * Detection runs on a downscaled copy for speed; landmarks are normalized so
 * they still map back to the full frame. Lazily initialized on first [detect];
 * [close] releases the native handle + worker thread (call on detach — the media engine
 * detaches/reattaches on every camera flip, so leaking here adds up fast).
 */
class FaceLandmarks(private val context: Context) {

    /** Immutable snapshot handed to the draw pass. [xy] is the **temporally
     *  smoothed** normalized landmark coordinates, interleaved `x0,y0,x1,y1,…`
     *  (length `2*count`); the draw pass reads them via plain index math, so it
     *  never touches the MediaPipe type. [rotationDegrees] is the rotation the
     *  detection ran with (kept for parity with the segmenter snapshot). */
    class FaceSnapshot(
        val xy: FloatArray,
        val count: Int,
        val rotationDegrees: Int,
        // Dispatch timestamp (ms) of the detection that produced this snapshot —
        // lets the draw pass extrapolate landmarks forward to the render time.
        val detectTsMs: Long = 0L,
        // Smoothed per-landmark velocity (normalized units / second), interleaved
        // like [xy]; null until the smoother has a velocity estimate.
        val velocity: FloatArray? = null,
        // Near-raw Kalman posterior position (interleaved like [xy]), captured BEFORE One-Euro
        // lags the displayed [xy]. The render-time extrapolation blends [xy] toward this as
        // motion rises so `v*dt` starts from the same frame the velocity refers to (self-
        // consistent base — kills rest→move onset lag). Null when KALMAN_GATE is off.
        val kalmanXy: FloatArray? = null,
        // Damped per-channel acceleration (normalized units / s², interleaved like [xy]),
        // finite-differenced from the Kalman velocity. Lets predicted() add a `½·a·dt²`
        // second-order term so the overlay anticipates motion onset / direction reversal
        // instead of trailing it. Null until two detections have been seen.
        val accel: FloatArray? = null,
        // EMA of the interval between detections (ms) — caps the prediction horizon.
        val intervalMs: Float = 33f,
        // Blendshape-derived eye openness gates (0 = open, 1 = fully closed) and
        // jaw-open, when the model emits face blendshapes. [hasBlend] is false when
        // unavailable so the draw pass can fall back to landmark EAR.
        val blinkLeft: Float = 0f,
        val blinkRight: Float = 0f,
        val jawOpen: Float = 0f,
        val hasBlend: Boolean = false,
        // Track confidence (1 = freshly detected, <1 = coasting after a brief loss).
        // The draw pass fades overlay strength by this so a momentary track drop
        // eases the makeup out instead of popping it off for a frame.
        val confidence: Float = 1f,
        // Head pose in degrees from the facial transformation matrix (yaw = turn,
        // pitch = nod, roll = in-plane tilt). Signs are convention/mirroring-
        // dependent — only magnitudes are consumed (extreme-angle gating). [hasPose]
        // false when the model doesn't emit the matrix.
        val headYaw: Float = 0f,
        val headPitch: Float = 0f,
        val headRoll: Float = 0f,
        val hasPose: Boolean = false,
        // Raw per-landmark relative depth (length [count], smaller = nearer) from the
        // detection that produced this snapshot — NOT smoothed or extrapolated, because
        // only its ordering is consumed: GlMakeup depth-tests the mesh with it so a
        // self-occluded layer (far cheek behind the nose on a turn) loses to the nearer
        // one. Null when the engine gave no depth; consumers then draw as before.
        val z: FloatArray? = null,
    )

    @Volatile var modelAssetPath: String? = null

    /** The bare-interpreter face mesh — the face engine, see [USE_TFLITE_MESH]. */
    val tflite = TfliteFaceMesh(context)

    @Volatile private var closed = false
    @Volatile private var latest: FaceSnapshot? = null
        // Losing the face ends the track: interpolating across the gap would drag the mesh
        // from the old pose to the new one, so the history goes with it.
        set(v) { field = v; if (v == null) clearHistory() }
    @Volatile private var lastRotation = 0

    // Recent REAL detections (never coast copies), oldest first. [snapshotAt] interpolates
    // between the two that bracket a frame's time. Written on the worker/callback thread,
    // read on the GL thread — hence the lock; entries are immutable once published.
    private val history = ArrayDeque<FaceSnapshot>()
    private val historyLock = Any()
    // Always-on EMA of the worker's dispatch→result time (avgLatencyMs only runs under
    // DEBUG_LATENCY); gates the join so a slow mesh never stalls the capture thread.
    @Volatile private var workerLatencyEmaMs = 0f

    /** EMA of the worker's dispatch→result time (ms); 0 until the first result. */
    fun workerLatencyMs(): Float = workerLatencyEmaMs

    /** EMA of the spacing between landmark dispatches (ms). */
    fun detectIntervalMs(): Float = avgIntervalMs

    private fun pushHistory(s: FaceSnapshot) {
        synchronized(historyLock) {
            history.addLast(s)
            while (history.size > HISTORY_MAX) history.removeFirst()
        }
    }

    private fun clearHistory() {
        synchronized(historyLock) { history.clear() }
    }

    /**
     * The face as it was at [tsMs], **interpolated** between the two real detections that
     * bracket it — or null when no pair brackets that time (the caller then falls back to
     * [predicted]).
     *
     * This is the piece that makes the delayed-render path exact. Extrapolating forward from
     * the last detection is a guess about the future and a head shake reverses faster than
     * any guess can follow; once the frame has been held back long enough for the detection
     * AFTER it to exist, the in-between is just a lerp of two measurements.
     *
     * The position of each end uses the same self-consistent base as [predicted]: the
     * One-Euro display position at rest (no shimmer), the near-raw Kalman posterior as the
     * face moves (no smoothing lag), blended by how far the anchors travelled between the
     * two detections. Pose, blink and jaw come from the nearer detection; depth is lerped.
     */
    fun snapshotAt(tsMs: Long): FaceSnapshot? {
        var a: FaceSnapshot? = null
        var b: FaceSnapshot? = null
        synchronized(historyLock) {
            for (s in history) {
                if (s.detectTsMs <= tsMs) a = s else { b = s; break }
            }
        }
        val sa = a ?: return null
        val sb = b
        if (sa.detectTsMs == tsMs) return sa
        if (sb == null) return null
        val span = sb.detectTsMs - sa.detectTsMs
        if (span <= 0L || span > MAX_BRACKET_MS) return null
        val n = sa.xy.size
        if (sb.xy.size != n) return null
        val t = (tsMs - sa.detectTsMs).toFloat() / span

        val out = FloatArray(n)
        val ka = sa.kalmanXy
        val kb = sb.kalmanXy
        if (ka != null && kb != null && ka.size == n && kb.size == n) {
            val fwRaw = abs(sa.xy[2 * 234] - sa.xy[2 * 454])
            val fw = if (fwRaw > 1e-4f) fwRaw else 0.25f
            var disp = 0f
            for (an in PRED_ANCHORS) {
                disp += hypot(
                    (kb[2 * an] - ka[2 * an]).toDouble(),
                    (kb[2 * an + 1] - ka[2 * an + 1]).toDouble(),
                ).toFloat()
            }
            disp /= PRED_ANCHORS.size
            val w = (disp / (REST_BLEND_FRAC * fw)).coerceIn(0f, 1f)
            var i = 0
            while (i < n) {
                val pa = sa.xy[i] + (ka[i] - sa.xy[i]) * w
                val pb = sb.xy[i] + (kb[i] - sb.xy[i]) * w
                out[i] = pa + (pb - pa) * t
                i++
            }
        } else {
            var i = 0
            while (i < n) { out[i] = sa.xy[i] + (sb.xy[i] - sa.xy[i]) * t; i++ }
        }
        val near = if (t < 0.5f) sa else sb
        val za = sa.z
        val zb = sb.z
        val z = if (za != null && zb != null && za.size == zb.size) {
            FloatArray(za.size) { za[it] + (zb[it] - za[it]) * t }
        } else near.z
        return FaceSnapshot(
            out, near.count, near.rotationDegrees, tsMs, near.velocity, null, near.accel,
            near.intervalMs, near.blinkLeft, near.blinkRight, near.jawOpen, near.hasBlend,
            1f, near.headYaw, near.headPitch, near.headRoll, near.hasPose, z,
        )
    }
    // Dispatch timestamp of the most recent detect (ms). Because we drop-don't-
    // queue, the result callback corresponds to this ts — used to drive the One
    // Euro filter with real (not assumed-30fps) timing.
    @Volatile private var lastTs = 0L
    // EMA of the dispatch-to-dispatch interval (ms); bounds the look-ahead so a
    // stalled detector can't fling the predicted mesh away.
    @Volatile private var avgIntervalMs = 33f

    // Temporal landmark smoother (478 landmarks × x,y). Touched only on the
    // MediaPipe callback thread, so no extra synchronization is needed.
    private val smoother = OneEuroFilter(2 * LANDMARK_COUNT)
    // Constant-velocity Kalman (1.2): gates raw landmark outliers + supplies an
    // outlier-robust velocity, feeding One-Euro a glitch-free posterior. Callback thread only.
    private val kalman = KalmanCV(2 * LANDMARK_COUNT)
    // Capture-thread scratch for the extrapolated landmarks + the self-consistent base
    // (see [predicted]). Capture thread only.
    private val predXy = FloatArray(2 * LANDMARK_COUNT)
    private val baseXy = FloatArray(2 * LANDMARK_COUNT)
    // Callback-thread accel-estimator state: previous detection's velocity + the EMA-damped
    // per-channel acceleration (finite-differenced from the Kalman velocity). Touched only on
    // the MediaPipe callback thread, so no synchronization needed.
    private val vPrev = FloatArray(2 * LANDMARK_COUNT)
    private val accEma = FloatArray(2 * LANDMARK_COUNT)
    private var accelStarted = false
    // Loss-of-track coast state (callback thread only). [lastGood] is the most
    // recent real detection; on a miss we republish it with a fading confidence
    // for up to [MAX_COAST] cycles before giving up.
    private var lastGood: FaceSnapshot? = null
    private var missCount = 0
    // (WS2.1) Coast velocity-glide state (callback thread only): the advanced coast
    // position/velocity while landmarks are missing, plus the frozen last-good pose
    // the glide's total displacement is capped against. [reacquireLeft] counts the
    // blend-in detections left after a coast so the overlay morphs back to the fresh
    // track instead of popping.
    private var coastXy: FloatArray? = null
    private var coastV: FloatArray? = null
    private var coastBase: FloatArray? = null
    private var reacquireLeft = 0
    // Head pose [yaw, pitch, roll] degrees + validity (callback thread only).
    private val poseOut = FloatArray(3)
    private var poseValid = false
    // (WS2.3) Runtime pose-sign auto-lock state. Written on the callback thread; the
    // locked multipliers + geo proxies are @Volatile so debug readers see them.
    @Volatile private var yawSignRt = 1f
    @Volatile private var pitchSignRt = 1f
    @Volatile private var yawSignLocked = false
    @Volatile private var pitchSignLocked = false
    private var yawCorr = 0
    private var yawCorrN = 0
    private var pitchCorr = 0
    private var pitchCorrN = 0
    private var pitchNeutral = Float.NaN
    @Volatile private var geoYawLast = 0f
    @Volatile private var geoPitchLast = 0f
    // Batch D publish-time pose/blink EMA state (callback thread only):
    // [yaw, pitch, roll, blinkL, blinkR, jawOpen] as last published. Seeded raw
    // (no smoothing) on the first detection after a miss/coast gap. MIRROR iOS.
    private val poseBlinkPrev = FloatArray(6)
    private var poseBlinkSeeded = false

    @Volatile private var landmarker: FaceLandmarker? = null
    private var rejectedMeshes = 0
    // A.1 sync-mode state (makeup rework). [builtSync] = running mode the CURRENT
    // landmarker instance was built with (VIDEO=sync vs LIVE_STREAM=async — baked at
    // create time, so a policy change swaps the instance via [maybeRebuild]).
    // [syncAllowed] = device-tier policy input, set once by the processor.
    // [syncLatchedOff] = session auto-fallback latch: a sustained streak of
    // over-budget sync inferences drops back to async+prediction (catches slow
    // devices and silent GPU→CPU delegate fallbacks). [syncInferMs] = EMA of the
    // synchronous inference wall time (capture thread only). [lastDrawAgeMs] =
    // snapshot age at the last draw, written by the processor for the debug channel.
    @Volatile private var builtSync = false
    @Volatile var syncAllowed = false
    @Volatile private var syncLatchedOff = false
    @Volatile private var syncInferMs = 0f
    private var syncOverStreak = 0
    private var syncUnderStreak = 0
    private var syncEmaOverSinceMs = 0L
    // Promote-failure backoff state (see the demote branch in detectSync).
    private var lastPromoteTs = 0L
    private var promoteBackoff = 1
    @Volatile var lastDrawAgeMs = -1f
    // How far the face travelled over the last detection interval, as a fraction of its
    // own width. Face-size and distance independent, so one threshold works on every
    // subject. Written on the detection thread, read by the processor's stride gate.
    @Volatile private var motionFrac = 0f

    /** True while the head is moving fast enough that a skipped detection would show.
     *
     *  The detection stride is a pure win on a still face and a pure loss on a moving one:
     *  with a full look the frame costs ~140 ms on a mid device, so a stride of 2 puts
     *  ~280 ms between landmark updates — a third of a second during which the makeup sits
     *  where the face USED to be and then catches up. That catch-up is what reads as "a
     *  filter stuck on" to a live viewer (device report 2026-09-11). Motion is exactly when
     *  the staleness costs something and stillness exactly when the stride is free, so the
     *  stride is spent where it is free and dropped where it is not. */
    fun motionHot(): Boolean = motionFrac > STRIDE_MOTION_FRAC
    // Sync inference wall time of THIS frame (0 when sync didn't run this frame) —
    // the processor zeroes it each frame and subtracts it from the degrade
    // ladder's input (unsheddable work must not drive shedding decisions).
    @Volatile var lastSyncMs = 0f
    // Latch-retry state: once the budget guard latches async, retry sync after a
    // doubling backoff instead of never (a transient stall — thermal spike, cold
    // GPU shaders — otherwise costs the whole session its frame-exact tracking).
    private var syncRetryAtMs = 0L
    private var syncRetryBackoffMs = SYNC_RETRY_BASE_MS

    /// How many times this session has un-latched sync to try again.
    ///
    /// The backoff bounded how OFTEN we retry; nothing bounded how many times.
    /// Every retry is two FaceLandmarker rebuilds — VIDEO on the way in,
    /// LIVE_STREAM on the way back out — and each rebuild reloads the model on
    /// the capture thread, which the user sees as the picture FREEZING, not as
    /// lower quality. A field log showed five rebuilds inside two minutes on an
    /// SM-A175F whose EMA never came near the 14 ms budget (95.7 → 80.8 → 33.7),
    /// i.e. ten model loads spent re-proving something the first stint had
    /// already established.
    ///
    /// After [SYNC_RETRY_MAX_CYCLES] the latch stands for the session. The
    /// device keeps async tracking, which is the correct answer for it, and
    /// stops paying a freeze to be asked again.
    private var syncRetryCycles = 0
    // (Latency v2, 2026-07-09 device runs) CPU-sync pivot: when the GPU delegate
    // blows the sync budget at the MINIMUM input rung, flip the sync attempt to
    // the CPU delegate before surrendering to async. [syncForceCpu] is the SYNC
    // build's delegate PREFERENCE, not a permanent latch (review fix: ~9s of
    // over-budget evidence is indistinguishable from a thermal transient): the
    // pivot sets it, and the async latch flips it away from the delegate that
    // just failed — so successive backoff retries alternate delegates, one
    // evidence window each, and a recovered delegate wins sync back. Async
    // builds keep GPU-first regardless (measured fine at ~31ms for prediction-
    // bridged async). Read by ensure() on the capture thread; @Volatile for the
    // platform-thread debugInfo readout only.
    @Volatile private var syncForceCpu = false
    // ---- Demand-driven extras (2026-09-11 device report: HONOR BRP-NX1, tier 3) ------
    // The `.task` bundle carries THREE graphs: face_detector, face_landmarks_detector
    // and face_blendshapes — plus the face-geometry pipeline behind the facial
    // transformation matrix. Only the landmark graph honours the delegate; the
    // blendshapes graph and the geometry solve are CPU post-processing that runs
    // serially inside the same detectForVideo call on EVERY frame, whatever the
    // delegate is. That is why the device report measured 47.7ms on GPU and 38.2ms on
    // CPU at the SAME minimum input: two entirely different compute backends within
    // 25% of each other means the dominant cost is not on either backend.
    //
    // [extrasWanted] is what the PROCESSOR needs this session: blendshapes drive the
    // blink/jaw gates and the matrix drives the head-pose gate, and every one of those
    // consumers lives in FaceEffects (makeup, teeth-whiten, eye-brighten, iris). Face
    // RESHAPE (FaceWarp) reads snapshot.xy and nothing else — so a sculpting-only
    // session pays for two graphs it never reads. [extrasLatchedOff] is the budget
    // ladder's own rung (see [syncLadderStep]) for when extras ARE consumed but sync
    // still cannot hold the budget with them: both consumers have first-class
    // fallbacks (landmark EAR for blink, no-op for the pose gate), so degrading THEM
    // beats surrendering frame-exact landmarks for everything. [builtExtras] is what
    // the CURRENT instance was actually built with — the running extras setting is
    // baked at create time exactly like the running mode, so a change swaps the
    // instance via [maybeRebuild].
    @Volatile var extrasWanted = true
    @Volatile private var builtExtras = true
    @Volatile private var extrasLatchedOff = false
    // Set when a model cannot emit extras at all (the extras build threw and the plain
    // one succeeded). Without it [extrasDesired] would stay true forever against a
    // [builtExtras] that can never become true — and [maybeRebuild]'s mismatch check
    // would close+recreate the landmarker on EVERY frame.
    @Volatile private var extrasUnavailable = false
    // Adaptive sync detect input (device-report round 3): before giving up on
    // frame-exact tracking, SHRINK the detector input (384 → 320 → 256) — the
    // landmark model crops the face to 256² internally, so a selfie-distance
    // face loses little placement accuracy while inference drops a tier. When
    // 256 still can't hold the budget the ladder pivots to the CPU delegate
    // (Latency v2), and only when THAT fails does the async latch fire.
    @Volatile var syncDetectLong = SYNC_DETECT_STEPS[0]
    @Volatile var syncDetectMinShort = SYNC_DETECT_MIN_SHORTS[0]
    private var syncDetectStep = 0
    // GPU→CPU delegate latch retry (same philosophy as the sync latch): cold
    // shader compiles / transient driver errors at startup otherwise cost the
    // session GPU inference — which costs sync — which costs the tracking.
    private var gpuRetryAtTs = 0L
    private var gpuRetryBackoffMs = GPU_RETRY_BASE_MS
    // Written true on the capture thread, false on MediaPipe's callback thread →
    // must be @Volatile for cross-thread visibility (else the capture thread can
    // observe a stale true and drop every detect forever).
    @Volatile private var inFlight = false
    // Permanent init failure (e.g. MediaPipe .so can't load on this device/ABI —
    // 32-bit armeabi-v7a below API 28 lacks `aligned_alloc`). Once set, we stop
    // retrying so the failure isn't re-thrown every frame; face effects degrade
    // to a no-op while the rest of the pipeline keeps running.
    @Volatile private var failed = false
    private var loggedInitError = false
    // Whether the active landmarker emits face blendshapes + the facial transform
    // matrix (set when [ensure] succeeds). Blendshapes drive the blink/jaw gates
    // (false → EAR fallback); the matrix drives head pose (false → no pose gate).
    @Volatile private var blendAvailable = false
    @Volatile private var poseAvailable = false
    // 1.4 GPU-delegate A/B instrumentation. [activeDelegate] = which delegate actually built;
    // [dispatchNanos]/[avgLatencyMs] measure dispatch→result latency when [DEBUG_LATENCY] is on.
    private var activeDelegate = Delegate.CPU
    @Volatile private var dispatchNanos = 0L
    private var avgLatencyMs = 0f
    // Async-window log counter: incremented on the callback thread in async mode,
    // reset by the capture thread when a sync stint runs (the modes never execute
    // concurrently — maybeRebuild swaps instances only when !inFlight — but the
    // reset must stay visible across the thread handoff, hence @Volatile). The
    // sync line keeps its own counter so a mode flip can't corrupt the async
    // "per 30 results" drops window.
    @Volatile private var latencyLogCount = 0
    private var syncLogCount = 0 // capture thread only
    // Latency-probe extras (DEBUG_LATENCY only): the detect-input dims actually
    // dispatched (either mode) and how many capture frames the processor skipped
    // because a detection was still in flight (async drop-don't-queue). Atomic
    // because the capture thread increments while the callback thread read+resets
    // — a lost reset would re-report a whole window's drops as new.
    @Volatile private var lastInputW = 0
    @Volatile private var lastInputH = 0
    private val busyDrops = java.util.concurrent.atomic.AtomicInteger(0)

    /** Newest landmark snapshot, or null if no face detected yet. */
    fun snapshot(): FaceSnapshot? = latest

    /**
     * The newest snapshot **extrapolated to render time [nowMs]**, so overlays line up with
     * the live frame instead of trailing it by the ≈1-frame detection latency. Call on the
     * capture thread. Returns the raw snapshot when there is no velocity yet.
     *
     * The extrapolation has four cooperating parts (each toggleable for device A/B — see the
     * companion constants; all-off reproduces the legacy per-channel `src + v·dt` predictor):
     *   1. **Self-consistent base** — blends the One-Euro display position toward the near-raw
     *      Kalman posterior as the face moves, so `v·dt` starts from the same frame the
     *      velocity refers to (One-Euro deliberately lags display; the Kalman velocity does
     *      not). Strict no-op at rest.
     *   2. **Damped acceleration** — adds a `½·a·dt²` term (a = EMA finite-difference of the
     *      Kalman velocity) so the overlay anticipates motion onset / direction reversal
     *      instead of trailing it. Faded out while coasting; capped to half the offset budget.
     *   3. **Rigid + residual** — fits ONE 2D similarity transform (translate+rotate+scale)
     *      over stable anchors and moves the whole mesh rigidly, adding only a tightly-capped
     *      per-landmark residual (blink/jaw/brow). Fast head turns lag rigidly (no shear /
     *      "snap back") rather than per-landmark clamping. Degenerate fits fall back to (4).
     *   4. **Safety clamps** — the look-ahead [dt] is capped (≈2 detection intervals; further
     *      while coasting) and every landmark's final offset is capped to ±[MAX_OFF_FRAC]·faceW.
     *
     * A `dt<=0` (stalled/rounded camera timestamp) no longer disables prediction — it falls
     * back to a one-interval look-ahead (the steady-state expectation). DEVICE-TUNABLE; keep
     * byte-in-sync with iOS (`FaceLandmarks.swift`).
     */
    fun predicted(nowMs: Long): FaceSnapshot? {
        val snap = latest ?: return null
        // (#57) Absolute staleness ceiling: detection dispatch stops while no face effect
        // is active but `latest` persists, so re-enabling face effects would otherwise
        // ghost-flash an arbitrarily old snapshot at full confidence for the 1-3 frames
        // until a fresh detection lands. Reject any snapshot older than max(500ms,
        // 10 detection intervals) — scaled by COAST_DT_SCALE while coasting, whose
        // republished detectTsMs advances each miss cycle so a live coast stays fresh.
        // MIRROR iOS FaceLandmarks.predicted + PoseLandmarks.
        val ageLimitMs = maxOf(STALE_CEIL_MS, STALE_CEIL_INTERVALS * snap.intervalMs) *
            (if (snap.confidence < 1f) COAST_DT_SCALE else 1f)
        if ((nowMs - snap.detectTsMs).toFloat() > ageLimitMs) return null
        // A.1 sync mode: when the snapshot was produced from THIS frame, extrapolation
        // would only add noise on top of frame-exact landmarks — return it as-is. But a
        // STALE sync snapshot (face detect strided at degrade L4, or a skipped frame)
        // MUST still extrapolate, or the makeup rides raw stale landmarks with no
        // bridging at all — worse than the async path it replaced (device-report fix).
        // Gate on an ABSOLUTE ~1.5-frame age: intervalMs converges to the strided
        // DETECT cadence at L4 (~100ms), so an interval-relative gate would call the
        // very frames that need bridging "fresh" (review finding).
        if (syncActive() && (nowMs - snap.detectTsMs).toFloat() <= SYNC_FRESH_MS) return snap
        // Worker join landed: this snapshot IS the frame being drawn (see [awaitWorkerFrame]).
        if (snap.detectTsMs == joinedTs) return snap
        val v = snap.velocity ?: return snap
        var maxDt = (2f * snap.intervalMs / 1000f).coerceIn(0.02f, 0.22f)
        // Coast-time extrapolation (1.3): while coasting (confidence < 1, no fresh detection)
        // let the prediction reach further so the overlay keeps gliding along its last
        // velocity instead of freezing — still bounded by the MAX_OFF_FRAC·faceW cap below.
        if (snap.confidence < 1f) maxDt *= COAST_DT_SCALE
        var dt = (nowMs - snap.detectTsMs) / 1000.0f
        // dt<=0 graceful fallback: a stalled/rounded camera timestamp must NEVER switch
        // prediction off (that reintroduces the full detection lag). Look one detection
        // interval ahead instead — the correct steady-state expectation (a fresh snapshot
        // is ≈one interval behind render time). Still bounded by maxDt + the offset cap.
        dt = if (dt <= 0f) (snap.intervalMs / 1000f).coerceAtMost(maxDt) else minOf(dt, maxDt)

        val oneEuro = snap.xy
        val n = oneEuro.size
        val faceW = abs(oneEuro[2 * 234] - oneEuro[2 * 454])
        val fw = if (faceW > 1e-4f) faceW else 0.25f
        val maxOff = MAX_OFF_FRAC * fw
        // Accel contribution may use at most half the offset budget so a noisy 2nd-order term
        // can never dominate the linear prediction. Faded out while coasting (accel is
        // unreliable without a fresh detection — aGain decays with confidence).
        val accLim = 0.5f * maxOff
        val acc = if (ACCEL_PREDICT) snap.accel else null
        val aGain = snap.confidence

        // (#3) Self-consistent base: blend the One-Euro display position toward the near-raw
        // Kalman posterior by a motion weight w (0 at rest → 1 once the face moves a small
        // fraction of its width per detection). At rest w≈0 ⇒ byte-identical to the smoothed
        // display (no added still-face shimmer); in motion the base is un-lagged so v*dt is
        // self-consistent with the (near-raw) Kalman velocity.
        val kpos = if (SELF_CONSISTENT_BASE) snap.kalmanXy else null
        val base = baseXy
        if (kpos != null) {
            var meanSpeed = 0f
            for (a in PRED_ANCHORS) {
                meanSpeed += hypot(v[2 * a].toDouble(), v[2 * a + 1].toDouble()).toFloat()
            }
            meanSpeed /= PRED_ANCHORS.size
            val disp = meanSpeed * (snap.intervalMs / 1000f)
            val w = (disp / (REST_BLEND_FRAC * fw)).coerceIn(0f, 1f)
            var i = 0
            while (i < n) { base[i] = oneEuro[i] + (kpos[i] - oneEuro[i]) * w; i++ }
        } else {
            System.arraycopy(oneEuro, 0, base, 0, n)
        }

        // (#2/#8) Rigid + residual prediction. Fit ONE 2D similarity transform (translation +
        // rotation + uniform scale) from the stable anchor base positions to their full
        // per-channel prediction, apply it to ALL landmarks (rigid head motion is bounded by
        // the smoothed fit, not per-landmark clamped → no shear/"snap back" on fast turns),
        // then add a tightly-capped per-landmark residual so blinks/jaw/brows still animate.
        // Degenerate fits fall back to the per-channel path verbatim (zero regression risk).
        var rigidOk = false
        var acx = 0f; var acy = 0f; var bcx = 0f; var bcy = 0f
        var cosTs = 1f; var sinTs = 0f
        if (RIGID_PREDICT) {
            val k = PRED_ANCHORS.size
            for (a in PRED_ANCHORS) {
                val bx = base[2 * a]; val by = base[2 * a + 1]
                acx += bx; acy += by
                bcx += predChannel(base, v, acc, 2 * a, dt, aGain, accLim)
                bcy += predChannel(base, v, acc, 2 * a + 1, dt, aGain, accLim)
            }
            acx /= k; acy /= k; bcx /= k; bcy /= k
            var sDot = 0f; var sCross = 0f; var normA = 0f
            for (a in PRED_ANCHORS) {
                val adx = base[2 * a] - acx; val ady = base[2 * a + 1] - acy
                val bdx = predChannel(base, v, acc, 2 * a, dt, aGain, accLim) - bcx
                val bdy = predChannel(base, v, acc, 2 * a + 1, dt, aGain, accLim) - bcy
                sDot += adx * bdx + ady * bdy
                sCross += adx * bdy - ady * bdx
                normA += adx * adx + ady * ady
            }
            if (normA > 1e-9f) {
                val scale = sqrt(sDot * sDot + sCross * sCross) / normA
                if (scale in 0.7f..1.4f) {
                    val theta = atan2(sCross.toDouble(), sDot.toDouble()).toFloat()
                    cosTs = cos(theta) * scale; sinTs = sin(theta) * scale
                    rigidOk = true
                }
            }
        }

        val out = predXy
        if (rigidOk) {
            val resCap = RESID_CAP_FRAC * fw
            var i = 0
            while (i < n) {
                val dx = base[i] - acx; val dy = base[i + 1] - acy
                val rx = bcx + cosTs * dx - sinTs * dy
                val ry = bcy + sinTs * dx + cosTs * dy
                var resX = predChannel(base, v, acc, i, dt, aGain, accLim) - rx
                var resY = predChannel(base, v, acc, i + 1, dt, aGain, accLim) - ry
                if (resX > resCap) resX = resCap else if (resX < -resCap) resX = -resCap
                if (resY > resCap) resY = resCap else if (resY < -resCap) resY = -resCap
                out[i] = clampOff(rx + resX, base[i], maxOff)
                out[i + 1] = clampOff(ry + resY, base[i + 1], maxOff)
                i += 2
            }
        } else {
            var i = 0
            while (i < n) {
                out[i] = clampOff(predChannel(base, v, acc, i, dt, aGain, accLim), base[i], maxOff)
                i++
            }
        }
        return FaceSnapshot(
            out, snap.count, snap.rotationDegrees, snap.detectTsMs, v, snap.kalmanXy, snap.accel,
            snap.intervalMs, snap.blinkLeft, snap.blinkRight, snap.jawOpen, snap.hasBlend,
            snap.confidence, snap.headYaw, snap.headPitch, snap.headRoll, snap.hasPose,
            snap.z,
        )
    }

    /** Full per-channel prediction for channel [i]: base + v·dt + a tightly-capped second-order
     *  ½·aGain·a·dt² term. [accLim] bounds the accel term to half the offset budget. */
    private fun predChannel(
        base: FloatArray, v: FloatArray, acc: FloatArray?, i: Int, dt: Float, aGain: Float, accLim: Float,
    ): Float {
        var p = base[i] + v[i] * dt
        if (acc != null) {
            var a = 0.5f * aGain * acc[i] * dt * dt
            // (WS2.4) The second-order term may modulate but never dominate the linear
            // prediction: cap it to |v·dt| as well as the accel budget, so a stale accel
            // can't reverse the direction of travel or fling a resting face.
            val vLim = abs(v[i] * dt)
            val lim = if (accLim < vLim) accLim else vLim
            if (a > lim) a = lim else if (a < -lim) a = -lim
            p += a
        }
        return p
    }

    /** Clamp [p] to within ±[maxOff] of [center] (the per-landmark safety backstop). */
    private fun clampOff(p: Float, center: Float, maxOff: Float): Float {
        val lo = center - maxOff; val hi = center + maxOff
        return if (p < lo) lo else if (p > hi) hi else p
    }

    /** True while a detection is in flight — the caller must NOT mutate/replace the
     *  bitmap it handed to [detect] until this returns false. */
    fun isBusy(): Boolean = inFlight

    /** (Latency probe) The processor skipped this capture frame's face dispatch
     *  because a detection was still in flight. The drop rate is what separates
     *  "inference is slow but keeps up" from "detection cadence fell below the
     *  camera fps" in the DEBUG_LATENCY report. */
    fun noteBusyDrop() { if (DEBUG_LATENCY) busyDrops.incrementAndGet() }

    /** (WS5) One-shot landmarker rebuild request (platform thread): the capture
     *  thread closes + relaunches it on the next [detect], so a [PREFER_GPU] change
     *  takes effect without tearing down the provider ([close] is terminal). */
    fun requestRebuild() { rebuildRequested = true }

    @Volatile private var rebuildRequested = false
    // GPU auto-fallback state: consecutive in-inference errors (callback thread) and
    // the CPU-only latch ensure() honors after GPU_ERROR_FALLBACK_N of them. The latch
    // is session-permanent (a driver that fails N inferences in a row won't heal).
    @Volatile private var gpuErrorStreak = 0
    @Volatile private var forceCpu = false

    /** (WS5) Diagnostics snapshot for the debug channel (loose map → Dart). Reads of
     *  callback-thread fields are unsynchronized but benign for a debug readout. */
    fun debugInfo(): Map<String, Any?> {
        val snap = latest
        return mapOf(
            "delegate" to activeDelegate.name,
            "avgLatencyMs" to avgLatencyMs.toDouble(),
            "detectIntervalMs" to avgIntervalMs.toDouble(),
            // A.1 sync-mode telemetry (device gate): active mode, sync inference EMA,
            // the auto-fallback latch, and the snapshot age at the last draw.
            "syncActive" to syncActive(),
            "syncInferMs" to syncInferMs.toDouble(),
            "syncFellBack" to syncLatchedOff,
            // (Latency v2) true while the sync delegate preference is pinned to CPU
            // (GPU measured over the sync budget at minimum input this stint).
            "syncCpuPivot" to syncForceCpu,
            // Extras telemetry. `extrasOn` is what the RUNNING instance emits (so the
            // diagnostics screen's `syncInferMs` can be read as with- or without-extras);
            // `extrasWanted` is what the session asked for, and `extrasDropped` says the
            // budget ladder took them away rather than the session not needing them.
            "extrasOn" to builtExtras,
            "extrasWanted" to extrasWanted,
            "extrasDropped" to extrasLatchedOff,
            "landmarkAgeMs" to lastDrawAgeMs.toDouble(),
            "syncDetectLong" to syncDetectLong,
            "syncDetectShort" to syncDetectMinShort,
            "hasPose" to (snap?.hasPose ?: false),
            "yaw" to (snap?.headYaw ?: 0f).toDouble(),
            "pitch" to (snap?.headPitch ?: 0f).toDouble(),
            "roll" to (snap?.headRoll ?: 0f).toDouble(),
            "geoYaw" to geoYawLast.toDouble(),
            "geoPitch" to geoPitchLast.toDouble(),
            "yawSign" to yawSignRt.toDouble(),
            "pitchSign" to pitchSignRt.toDouble(),
            "yawLocked" to yawSignLocked,
            "pitchLocked" to pitchSignLocked,
            "confidence" to (snap?.confidence ?: 0f).toDouble(),
            "tracking" to (snap != null),
        )
    }

    /**
     * A.1: whether landmarks for the frame being drawn come from THAT frame.
     *
     * Two consumers depend on this and both do the wrong thing when it lies:
     * `FaceEffects.trackingSync` disables the temporal mask EMA (blending this frame's mask
     * with the previous one is a bridge across stale landmarks, and pure smear once the
     * landmarks are exact), and [predicted] returns the snapshot untouched instead of
     * motion-extrapolating data that needs no extrapolation.
     *
     * [landmarker] is the MEDIAPIPE instance. With [USE_TFLITE_MESH] the bare-interpreter
     * mesh is the engine and MediaPipe is never built, so this read `builtSync && null`
     * and answered "async" forever — while the mesh was in fact running inside the frame
     * (its own log said `mode=sync` on the very frames the pipeline log called `sync=off`).
     * Both consumers were therefore adding lag and ghosting to already frame-exact
     * landmarks: the wobble on lips, lashes and lid reported on device 2026-09-11.
     */
    fun syncActive(): Boolean =
        if (USE_TFLITE_MESH && tflite.isUsable && !tfliteWorkerActive()) true else builtSync && landmarker != null

    /** Resolved extras policy: what the processor asked for, minus the budget ladder's
     *  own drop. [ensure] bakes this into the instance; [maybeRebuild] converges. */
    private fun extrasDesired(): Boolean =
        extrasWanted && !extrasLatchedOff && !extrasUnavailable

    /** A.1: resolved sync policy — force flags win; auto = tier-allowed and not
     *  latched off by the budget guard. The processor consults this per frame to
     *  pick the dispatch path; [maybeRebuild] converges the built instance to it. */
    fun syncDesired(): Boolean = when {
        // 🔴 The explicit overrides come FIRST. They used to sit below the tflite
        // arm, which made SYNC_MODE=2 ("force async") a dead switch on every build
        // where USE_TFLITE_MESH is on — i.e. all of them. A device drowning in the
        // sync path had no manual way out (field report 2026-09-22).
        tfliteWorkerActive() -> false // the worker is async by construction: dispatch via detect(), never in-frame
        SYNC_MODE == 1 -> true
        SYNC_MODE == 2 -> false
        // The bare-interpreter mesh is frame-exact and cheap on the devices it was
        // measured on (17.6 ms vs 38.8 for the Tasks graph), so it does not need the
        // device-tier gate MediaPipe needs — but it is NOT exempt from its own budget
        // guard. It was, and an 84 ms inference sat unbounded for a whole session
        // because nothing could latch it off. [guardTfliteBudget] arms the latch.
        USE_TFLITE_MESH -> !syncLatchedOff
        else -> syncAllowed && !syncLatchedOff
    }

    /** (WS5/A.1) Consume a pending rebuild request OR a running-mode mismatch before
     *  ensure(), so delegate flips and sync-policy changes relaunch the landmarker
     *  here on the capture thread (never mid-flight; the running mode is baked at
     *  create time). */
    private fun maybeRebuild() {
        val modeMismatch = landmarker != null && builtSync != syncDesired()
        // Extras are baked at create time exactly like the running mode, so the same
        // converge-here rule applies: a session that turns makeup off (or on) must swap
        // the instance on the capture thread, never mid-flight.
        val extrasMismatch = landmarker != null && builtExtras != extrasDesired()
        if ((rebuildRequested || modeMismatch || extrasMismatch) && !inFlight) {
            rebuildRequested = false
            try { landmarker?.close() } catch (_: Throwable) {}
            landmarker = null
            failed = false
        }
    }

    /**
     * A.1 frame-exact detection: run the landmarker SYNCHRONOUSLY (VIDEO mode) on the
     * capture thread and publish the result before returning, so the caller's draw
     * pass composites THIS frame with its own landmarks (zero structural trail).
     * Returns false when it cannot run sync (no model / init failure / provider built
     * async) — the caller should fall back to the async [detect]. An inference throw
     * counts as a miss (#9) and still returns true (handled; don't double-dispatch).
     *
     * Budget guard: sustained inference wall time above [SYNC_MAX_MS] walks the
     * input-rung ladder (384→320→256), then pivots sync to the CPU delegate
     * (Latency v2), and only then latches [syncLatchedOff] (unless sync is
     * forced) — [maybeRebuild] swaps to the new build on the next frame.
     */
    /** GPU-latch retry (capture thread): after the backoff window, un-latch
     *  [forceCpu] so ensure() attempts the GPU delegate again — a cold-start
     *  shader-compile error streak must not cost the session GPU inference
     *  (and with it, sync tracking). The error streak re-latches if it recurs. */
    private fun maybeRetryGpu(timestampMs: Long) {
        // (Latency v2 review fix) While a CPU-preferred SYNC stint runs, the GPU
        // error-latch retry is pointless by construction — ensure() resolves the
        // sync build CPU-first either way — so firing it would only close+recreate
        // an identical CPU landmarker mid-stint (capture-thread hitch) under a
        // misleading "retrying GPU" log. Defer (don't consume) the retry window;
        // it fires on the next build where GPU is actually reachable.
        if (builtSync && syncForceCpu) return
        if (forceCpu && PREFER_GPU && timestampMs >= gpuRetryAtTs && gpuRetryAtTs > 0L) {
            forceCpu = false
            gpuErrorStreak = 0
            rebuildRequested = true
            android.util.Log.i(TAG, "FaceLandmarks: retrying GPU delegate after backoff")
        }
    }

    /** Arm the GPU-latch retry window (call wherever [forceCpu] latches). */
    private fun armGpuRetry() {
        gpuRetryAtTs = lastTs + gpuRetryBackoffMs
        gpuRetryBackoffMs = minOf(gpuRetryBackoffMs * 2, GPU_RETRY_MAX_MS)
    }

    /** Apply the current [syncDetectStep] rung (detect-input long side + short-side
     *  floor) and restart the budget clocks — each rung re-measures from scratch. */
    private fun applySyncRung() {
        syncDetectLong = SYNC_DETECT_STEPS[syncDetectStep]
        syncDetectMinShort = SYNC_DETECT_MIN_SHORTS[syncDetectStep]
        resetSyncBudgetClocks()
    }

    private fun resetSyncBudgetClocks() {
        syncInferMs = 0f
        syncOverStreak = 0
        syncUnderStreak = 0
        syncEmaOverSinceMs = 0L
    }

    /** Asset paths for the two bare models, set beside [modelAssetPath]. */
    @Volatile var tfliteDetectorAssetPath: String? = null
    @Volatile var tfliteLandmarkAssetPath: String? = null

    /**
     * Run the frame through [TfliteFaceMesh] and publish the result. Returns false
     * only when the engine could not be brought up at all (missing asset paths, no
     * interpreter) — in which case the caller falls through to MediaPipe untouched,
     * so a device this does not work on keeps exactly the behaviour it has today.
     *
     * A frame with no face is a SUCCESSFUL detection of nothing: it publishes a miss
     * through the same path MediaPipe's empty result takes. Returning false there
     * would run both engines on every faceless frame.
     */
    /**
     * Which compute backend the face mesh is running on right now — "GPU", "CPU", or
     * the MediaPipe delegate when the tflite engine is not in play. Surfaced in the
     * perf stats because [TfliteFaceMesh] falls back GPU→CPU on init failure with only
     * a logcat warning: without this, "GPU only" is an unverifiable claim from the app.
     */
    fun delegateName(): String =
        if (USE_TFLITE_MESH && tflite.isUsable) tflite.delegateName else activeDelegate.name

    /** True while the sync budget guard has fallen back to async + prediction. */
    fun isSyncLatchedOff(): Boolean = syncLatchedOff

    /** Per-stage timing breakdown of the tflite engine (detector / mesh / de-rotate). */
    fun stageReport(): String = if (USE_TFLITE_MESH) tflite.stageReport() else "mediapipe"

    /**
     * Budget guard for the tflite sync path — the one the MediaPipe path has had all
     * along, and which this path was shipped without.
     *
     * 🔴 Why it exists (field measurement, 2026-09-22): on a Samsung SM-A175F the
     * inference sat at **84 ms** — six times [SYNC_MAX_MS] — for a whole session, on
     * every frame, while [detectSync] returned at its tflite arm BEFORE any of the
     * evidence below was evaluated. `mean 112 ms/frame · overBudget 97.8%` with
     * `raises: 0`: nothing could see it, so nothing could act. The engine was exempted
     * from the guard on the strength of ONE device measuring 17.6 ms; a second device
     * measured five times that, and the exemption had no floor under it.
     *
     * The tflite path has no input-size ladder to walk (the models crop internally, so
     * the 384→320→256 rungs are MediaPipe's lever, not ours) and no extras to drop.
     * Its only lever is the last one: latch sync off, fall back to async + prediction,
     * and retry on the same doubling backoff the MediaPipe latch uses. Frame-exact
     * tracking is worth a lot, but not a 9 fps stream — and at 84 ms it is not
     * frame-exact either, just late on the capture thread.
     *
     * Shares the streak + sustained-EMA evidence and the retry clock with the
     * MediaPipe guard on purpose: one budget, one definition of "over", one latch.
     */
    private fun guardTfliteBudget(ms: Float, timestampMs: Long, intervalMs: Long) {
        // SYNC_MODE==1 is "force sync" — the operator overrides the budget knowingly.
        if (SYNC_MODE == 1 || syncLatchedOff) return

        // Frame-relative budget. A flat 14 ms assumed a 33 ms frame; a camera delivering
        // every ~45 ms (vivo V2153) has room for more, and there frame-exact landmarks are
        // worth far more than the frame time they cost — on that device the in-frame mesh
        // measured 17-20 ms and the flat limit sent it back to the lagging worker. Capped,
        // so a genuinely slow device (84 ms on an SM-A175F) still latches.
        val budget = (TFLITE_SYNC_FRAME_FRAC * avgIntervalMs).coerceIn(SYNC_MAX_MS, TFLITE_SYNC_MAX_MS)
        if (ms > budget) syncOverStreak++ else syncOverStreak = 0
        // A capture gap (app background / camera pause) must not let the wall-clock
        // EMA trip fire on stale evidence — same hazard the MediaPipe guard handles.
        if (intervalMs > SYNC_GAP_RESET_MS) syncEmaOverSinceMs = 0L
        if (syncInferMs > budget) {
            if (syncEmaOverSinceMs == 0L) syncEmaOverSinceMs = timestampMs
        } else {
            syncEmaOverSinceMs = 0L
        }

        val overTrip = syncOverStreak >= SYNC_FALLBACK_N ||
            (syncEmaOverSinceMs != 0L && timestampMs - syncEmaOverSinceMs >= SYNC_EMA_TRIP_MS)
        if (!overTrip) return

        syncLatchedOff = true
        syncRetryAtMs = timestampMs + syncRetryBackoffMs
        val retryS = syncRetryBackoffMs / 1000
        syncRetryBackoffMs = minOf(syncRetryBackoffMs * 2, SYNC_RETRY_MAX_MS)
        android.util.Log.w(
            TAG,
            ("FaceLandmarks: tflite sync inference over ${budget.toInt()}ms " +
                "(streak $syncOverStreak, EMA %.1fms, delegate=%s) → async fallback " +
                "(retry in ${retryS}s)").format(java.util.Locale.ROOT, syncInferMs, tflite.delegateName),
        )
        resetSyncBudgetClocks()
    }

    private fun detectTflite(bitmap: Bitmap, timestampMs: Long, rotationDegrees: Int): Boolean {
        tflite.detectorAssetPath = tfliteDetectorAssetPath
        tflite.landmarkAssetPath = tfliteLandmarkAssetPath
        val xy = tflite.detect(bitmap, rotationDegrees)
        if (xy == null && !tflite.isUsable) return false

        lastRotation = rotationDegrees
        val iv = timestampMs - lastTs
        if (lastTs != 0L && iv in 1L..500L) avgIntervalMs = avgIntervalMs * 0.8f + iv * 0.2f
        lastTs = timestampMs
        dispatchNanos = 0L
        lastSyncMs = tflite.lastMs
        syncInferMs =
            if (syncInferMs <= 0f) tflite.lastMs else syncInferMs * 0.85f + tflite.lastMs * 0.15f
        guardTfliteBudget(tflite.lastMs, timestampMs, iv)
        if (DEBUG_LATENCY) {
            lastInputW = bitmap.width
            lastInputH = bitmap.height
            if (++syncLogCount % 30 == 0) {
                android.util.Log.i(
                    TAG,
                    ("FaceMesh latency ~%.1fms engine=tflite delegate=%s mode=sync " +
                        "input=%dx%d interval~%.0fms | %s")
                        .format(
                        java.util.Locale.ROOT,
                            syncInferMs, tflite.delegateName, lastInputW, lastInputH,
                            avgIntervalMs, tflite.stageReport(),
                        ),
                )
            }
        }
        // xy == null is a miss, and publishLandmarks owns the coast / confidence
        // fade / eventual clear exactly as it does for an empty MediaPipe result.
        publishLandmarks(xy?.copyOf(), timestampMs, null, if (xy != null) tflite.lastZ.copyOf() else null)
        return true
    }

    fun detectSync(bitmap: Bitmap, timestampMs: Long, rotationDegrees: Int): Boolean {
        if (closed) return false
        if (USE_TFLITE_MESH && detectTflite(bitmap, timestampMs, rotationDegrees)) return true
        maybeRetryGpu(timestampMs)
        maybeRebuild()
        val lm = ensure() ?: return false
        if (!builtSync) return false
        lastRotation = rotationDegrees
        val iv = timestampMs - lastTs
        if (lastTs != 0L && iv in 1L..500L) avgIntervalMs = avgIntervalMs * 0.8f + iv * 0.2f
        lastTs = timestampMs
        dispatchNanos = 0L // the async dispatch→result probe is meaningless in sync mode
        if (DEBUG_LATENCY) {
            lastInputW = bitmap.width; lastInputH = bitmap.height
            // A sync stint invalidates the async drops window: restart the counter
            // and the drop count so the first async line after a mode flip reports
            // a true 30-async-result window instead of leaking this stint's phase
            // (the auto sync↔async oscillation is by design on budget devices).
            latencyLogCount = 0
            busyDrops.set(0)
        }
        val t0 = System.nanoTime()
        return try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            val opts = ImageProcessingOptions.builder()
                .setRotationDegrees(rotationDegrees)
                .build()
            val result = lm.detectForVideo(mpImage, opts, timestampMs)
            val ms = (System.nanoTime() - t0) / 1e6f
            lastSyncMs = ms
            syncInferMs = if (syncInferMs <= 0f) ms else syncInferMs * 0.85f + ms * 0.15f
            // (Latency probe) sync-mode counterpart of the async dispatch→result
            // report: detectForVideo wall time on the capture thread carries no
            // queue or callback-hop share, so on the same device and input size
            // (async latency − this) ≈ MediaPipe dispatch/hop overhead.
            if (DEBUG_LATENCY && ++syncLogCount % 30 == 0) {
                android.util.Log.i(
                    TAG,
                    // `extras=` is the measurement that separates "the landmark graph is
                    // slow" from "the blendshapes + geometry post-processing is slow":
                    // the two are the same detectForVideo call, and only this flag says
                    // which of them the number contains.
                    ("FaceLandmarker latency ~%.1fms delegate=%s mode=sync rung=%dpx " +
                        "input=%dx%d extras=%s interval~%.0fms")
                        .format(
                        java.util.Locale.ROOT,
                            syncInferMs, activeDelegate, syncDetectLong, lastInputW, lastInputH,
                            if (builtExtras) "on" else "off", avgIntervalMs,
                        ),
                )
            }
            if (ms > SYNC_MAX_MS) syncOverStreak++ else syncOverStreak = 0
            // A capture gap must not let the wall-clock EMA trip fire on stale
            // evidence (review fix): the clock demands ~3 SUSTAINED seconds of
            // over-budget frames, but timestamps jump across app-background /
            // camera pauses — the first slow resume frame would otherwise trip
            // it with ~2 frames of real evidence. Same hazard class as the
            // 10..100ms delta clamp on the processor's cadence EMA.
            if (iv > SYNC_GAP_RESET_MS) syncEmaOverSinceMs = 0L
            // Sustained-EMA clock: a bimodal-latency device (e.g. 13/17ms alternation
            // from thermal oscillation / big.LITTLE scheduling) never accumulates
            // SYNC_FALLBACK_N CONSECUTIVE over-budget frames yet holds a >budget
            // average forever — it must trip the same ladder as a steady offender.
            if (syncInferMs > SYNC_MAX_MS) {
                if (syncEmaOverSinceMs == 0L) syncEmaOverSinceMs = timestampMs
            } else {
                syncEmaOverSinceMs = 0L
            }
            val overTrip = syncOverStreak >= SYNC_FALLBACK_N ||
                (syncEmaOverSinceMs != 0L && timestampMs - syncEmaOverSinceMs >= SYNC_EMA_TRIP_MS)
            val ladder = syncLadderStep(
                atMinInput = syncDetectStep >= SYNC_DETECT_STEPS.size - 1,
                onGpu = activeDelegate == Delegate.GPU,
                cpuPivoted = syncForceCpu,
                extrasOn = builtExtras,
            )
            if (overTrip && SYNC_MODE != 1 && !syncLatchedOff) {
                if (ladder == LADDER_SHRINK) {
                    // Promote-failure backoff (review fix): rung 0 keeps the legacy
                    // integer decimation, so the rung-1→0 input-area jump is 2.6-4×
                    // at VGA/720p (vs the ≤1.6× the 0.6× hysteresis assumes) — a
                    // device could promote, blow the budget, demote, and repeat
                    // every ~13s forever. A demote this soon after a promote doubles
                    // the under-streak the next attempt needs (capped ×16), so the
                    // oscillation decays instead of running unbounded.
                    if (lastPromoteTs != 0L && timestampMs - lastPromoteTs < PROMOTE_FAIL_WINDOW_MS) {
                        promoteBackoff = minOf(promoteBackoff * 2, 16)
                    }
                    // First lever: shrink the detector input a rung and re-measure —
                    // cheaper inference instead of surrendering frame-exactness.
                    syncDetectStep++
                    applySyncRung()
                    android.util.Log.w(
                        TAG,
                        "FaceLandmarks: sync over budget → shrinking detect input to " +
                            "${syncDetectLong}px (short ≥ ${syncDetectMinShort}px)",
                    )
                } else if (ladder == LADDER_CPU) {
                    // (Latency v2, 2026-07-09 device runs 1-2) GPU sync EMA ~32ms at
                    // EVERY rung vs the 14ms budget: input size is not the lever when
                    // the delegate is the bottleneck (the landmark model resizes
                    // internally, and the blendshapes subgraph is XNNPACK-CPU
                    // regardless — a GPU→CPU readback per frame, worse still when
                    // OpenCL fails to load and the delegate runs its GL fallback).
                    // Second lever: retry sync on the CPU delegate. The same budget
                    // guard polices it, so a slow CPU costs one more evidence window
                    // (~0.5-3s) before the async latch — while a fast CPU wins back
                    // frame-exact tracking at a fraction of the GPU latency. The rung
                    // survives the pivot (CPU gets the cheapest input first; the
                    // promote ladder climbs back on sustained headroom).
                    android.util.Log.w( // BEFORE the clock reset zeroes the evidence
                        TAG,
                        ("FaceLandmarks: sync over budget on GPU at minimum input " +
                            "(EMA %.1fms) → retrying sync on the CPU delegate").format(java.util.Locale.ROOT, syncInferMs),
                    )
                    syncForceCpu = true
                    rebuildRequested = true
                    resetSyncBudgetClocks()
                    promoteBackoff = 1 // fresh regime: the oscillation history was GPU's
                    lastPromoteTs = 0L
                } else if (ladder == LADDER_DROP_EXTRAS) {
                    // (2026-09-11 device report) Third lever: drop the extras. Neither
                    // input size nor the delegate moved this device — GPU 47.7ms and CPU
                    // 38.2ms at the SAME minimum input is two different compute backends
                    // agreeing, which means the cost is not on either of them. What runs
                    // identically on both is the CPU post-processing the extras add: the
                    // face_blendshapes graph and the face-geometry solve behind the
                    // transformation matrix, serially inside every detectForVideo call
                    // and completely indifferent to the input size the two rungs above
                    // were shrinking. This is the first lever aimed at that cost.
                    //
                    // It is a real quality step (unlike the CPU pivot), so it sits here
                    // and not earlier: blink falls back to landmark EAR and the extreme-
                    // angle pose gate goes quiet, both already first-class paths in
                    // FaceEffects. The alternative at this rung is the async latch, which
                    // costs every consumer frame-exact landmarks instead of costing two
                    // gates their precision.
                    android.util.Log.w( // BEFORE the clock reset zeroes the evidence
                        TAG,
                        ("FaceLandmarks: sync over budget at minimum input on %s " +
                            "(EMA %.1fms) → dropping blendshapes + transform matrix " +
                            "(blink falls back to landmark EAR, pose gate off)")
                            .format(java.util.Locale.ROOT, activeDelegate, syncInferMs),
                    )
                    extrasLatchedOff = true
                    rebuildRequested = true
                    resetSyncBudgetClocks()
                } else {
                    // Last resort: latch async, retry later with doubling backoff. The
                    // rung SURVIVES the latch (rung memory): the retry resumes at the
                    // last input size that was in play instead of re-burning the whole
                    // 384→320→256 walk (~9s of over-budget frames) to re-discover what
                    // the session already measured.
                    syncLatchedOff = true
                    // Alternate the delegate for the NEXT sync retry (review fix: the
                    // pivot must not become a permanent CPU pin — the GPU stall that
                    // caused it may have been a thermal transient, and this file's own
                    // latch-retry exists for exactly that case). Failing on CPU hands
                    // the backoff retry to GPU and vice versa; the doubling backoff
                    // alone bounds the genuinely-hopeless-on-both device.
                    syncForceCpu = activeDelegate == Delegate.GPU
                    val retryS = syncRetryBackoffMs / 1000
                    syncRetryAtMs = timestampMs + syncRetryBackoffMs
                    syncRetryBackoffMs = minOf(syncRetryBackoffMs * 2, SYNC_RETRY_MAX_MS)
                    android.util.Log.w(
                        TAG,
                        ("FaceLandmarks: sync inference over ${SYNC_MAX_MS.toInt()}ms at minimum " +
                            "input (streak $syncOverStreak, EMA %.1fms, delegate=$activeDelegate) " +
                            "→ async fallback (retry in ${retryS}s)")
                            .format(java.util.Locale.ROOT, syncInferMs),
                    )
                    resetSyncBudgetClocks()
                }
            } else if (syncDetectStep > 0 && !syncLatchedOff &&
                syncInferMs > 0f && syncInferMs < SYNC_PROMOTE_MS
            ) {
                // Step BACK UP after sustained headroom — a transient thermal spike
                // must not pin a healthy device at 256px for the whole session. The
                // 0.6× threshold is the hysteresis: promoting one rung costs ≲1.6×
                // the inference, so comfortably-under stays under after the promote.
                if (++syncUnderStreak >= SYNC_PROMOTE_N * promoteBackoff) {
                    syncDetectStep--
                    applySyncRung()
                    lastPromoteTs = timestampMs
                    android.util.Log.i(
                        TAG,
                        "FaceLandmarks: sync headroom sustained → restoring detect input to ${syncDetectLong}px",
                    )
                }
            } else {
                syncUnderStreak = 0
            }
            publishResult(result)
            true
        } catch (e: Throwable) {
            // A failed (possibly slow) inference still spent in-frame time — the
            // degrade subtraction must see it (mirror of the iOS measurement).
            lastSyncMs = (System.nanoTime() - t0) / 1e6f
            // Same contract as the async error listener (#9): an inference error is a
            // MISS (coast + confidence fade), and a GPU error streak latches CPU.
            onMiss()
            if (activeDelegate == Delegate.GPU && ++gpuErrorStreak >= GPU_ERROR_FALLBACK_N && !forceCpu) {
                forceCpu = true
                armGpuRetry()
                rebuildRequested = true
                android.util.Log.w(
                    TAG,
                    "FaceLandmarker: $gpuErrorStreak consecutive GPU inference errors → rebuilding on CPU",
                )
            }
            android.util.Log.w(TAG, "FaceLandmarks.detectSync failed", e)
            true
        }
    }

    /**
     * Dispatch async detection on [bitmap] (already downscaled by the caller),
     * stamping [timestampMs] (must be monotonically increasing) and detecting on
     * the image rotated upright by [rotationDegrees]. No-op if a prior detect is
     * still in flight (drop, don't queue) or the provider is closed.
     */
    fun detect(bitmap: Bitmap, timestampMs: Long, rotationDegrees: Int) {
        if (closed) return
        // Latch retry: after the backoff window, give sync another chance (the
        // stall may have been transient — thermal spike, cold GPU shaders).
        // [syncAllowed] is the device-tier gate MediaPipe's sync path needs; the tflite
        // path never consulted it (see [syncDesired]), so gating the RETRY on it would
        // make its new latch permanent on any device the tier policy left false — the
        // latch must be as reversible for tflite as it is for MediaPipe.
        if (syncLatchedOff && SYNC_MODE == 0 && (syncAllowed || USE_TFLITE_MESH) &&
            syncRetryCycles < SYNC_RETRY_MAX_CYCLES &&
            timestampMs >= syncRetryAtMs
        ) {
            syncRetryCycles++
            syncLatchedOff = false
            // The extras rung is part of the same stint the latch ended, so it retries
            // with it: a session that still wants extras gets them back and re-earns the
            // drop on fresh evidence (identical philosophy to the GPU-latch retry —
            // never pin a quality loss for the session on one transient window). A
            // session that no longer wants them is unaffected: [extrasWanted] governs.
            extrasLatchedOff = false
            resetSyncBudgetClocks() // stale over-budget EMA must not insta-relatch
            android.util.Log.i(TAG, "FaceLandmarks: retrying sync mode after backoff")
        }
        if (tfliteWorkerActive()) {
            detectTfliteOnWorker(bitmap, timestampMs, rotationDegrees)
            return
        }
        // The retry above just cleared the latch: the tflite mesh owns dispatch again and
        // runs in-frame from the next frame on. Falling through would start building the
        // MediaPipe graph for nothing.
        if (USE_TFLITE_MESH && !tfliteWorkerFailed && tflite.isUsable && syncDesired()) return
        maybeRetryGpu(timestampMs)
        maybeRebuild()
        val lm = ensureOffThread() ?: return // still building: frames pass without a face (never a stale / wrong one)
        if (builtSync) return // policy flipped to sync mid-frame — the sync path owns dispatch
        if (inFlight) return
        inFlight = true
        lastRotation = rotationDegrees
        val iv = timestampMs - lastTs
        if (lastTs != 0L && iv in 1L..500L) avgIntervalMs = avgIntervalMs * 0.8f + iv * 0.2f
        lastTs = timestampMs
        if (DEBUG_LATENCY) { lastInputW = bitmap.width; lastInputH = bitmap.height }
        try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            val opts = ImageProcessingOptions.builder()
                .setRotationDegrees(rotationDegrees)
                .build()
            dispatchNanos = System.nanoTime() // 1.4 latency A/B
            lm.detectAsync(mpImage, opts, timestampMs)
        } catch (e: Throwable) {
            inFlight = false
            android.util.Log.w(TAG, "FaceLandmarks.detect failed", e)
        }
    }

    private val buildExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r -> Thread(r, "FaceLandmarkerBuild") }
    private val building = java.util.concurrent.atomic.AtomicBoolean(false)

    /**
     * Async (LIVE_STREAM) path only. [ensure] loads the model and creates the GPU delegate, which took ~6.7 s on a
     * Pixel 3; run on libwebrtc's camera thread that froze every frame (host preview and viewers) for that long.
     * The build now runs on a worker; until it lands this returns null, and the caller simply skips detection.
     */
    // ---------------------------------------------------------------- TFLite face mesh on its own thread

    private val tfliteExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r -> Thread(r, "FaceMeshTflite") }
    private var tfliteEgl: OffscreenEgl? = null // touched on the worker thread only
    @Volatile private var tfliteWorkerFailed = false
    private var workerLogCount = 0
    // Frame-exact worker join (see [awaitWorkerFrame]): the frame the worker is inferring,
    // the gate it opens once that frame's landmarks are published, and the last frame a
    // join landed on — [predicted] returns that snapshot untouched.
    @Volatile private var workerTs = -1L
    @Volatile private var workerDone: java.util.concurrent.CountDownLatch? = null
    @Volatile private var joinedTs = -1L

    /**
     * The TFLite mesh runs on a worker with its own GL context instead of on libwebrtc's camera thread.
     *
     * Measured on a Pixel 3: building the GPU delegate on the camera thread starved the stream for ~13 s the first time
     * a face effect was used, and the in-frame inference (~33 ms) was over the sync budget, so the engine fell back to
     * the MediaPipe async path with 100-140 ms of landmark staleness. Here the camera thread only hands over a small
     * bitmap (and drops frames while the worker is busy, never queueing), capture stays at 30 fps, and tracking latency
     * is one inference.
     */
    // The worker is now the FALLBACK, not the default: the mesh runs in-frame (frame-exact,
    // what keeps makeup stuck to a moving face) until the sync budget guard latches, and
    // then moves here instead of to the far slower MediaPipe async graph. The guard's own
    // backoff retry clears the latch and brings tracking back in-frame.
    private fun tfliteWorkerActive(): Boolean =
        USE_TFLITE_MESH && (TFLITE_WORKER || syncLatchedOff || tfliteOwnedByWorker || tfliteBuildPending()) &&
            !tfliteWorkerFailed && !closed

    /**
     * The first face effect used to build the two TFLite interpreters (and their GPU delegates) INSIDE the first
     * filtered frame, i.e. on libwebrtc's camera thread: the live video froze for seconds (~13 s measured on a
     * Pixel 3) the first time the effect pipeline was used, e.g. when the engine is warmed up after the live starts.
     * Until the engine exists, detection therefore goes to the worker, which builds it there (own GL context) while
     * camera frames keep flowing without a face. A GPU delegate stays bound to the thread that created it, so an
     * engine built on the worker keeps running on the worker ([tfliteOwnedByWorker]).
     */
    private fun tfliteBuildPending(): Boolean = !tflite.isUsable && !tflite.hasFailed
    @Volatile private var tfliteOwnedByWorker = false

    /** True while face tracking runs on the worker: the processor then skips its "every Nth frame" stride, because the worker self-paces (drop, don't queue). */
    val workerMode: Boolean
        get() = tfliteWorkerActive()

    private fun detectTfliteOnWorker(bitmap: Bitmap, timestampMs: Long, rotationDegrees: Int) {
        if (inFlight) return
        inFlight = true
        lastRotation = rotationDegrees
        val iv = timestampMs - lastTs
        if (lastTs != 0L && iv in 1L..500L) avgIntervalMs = avgIntervalMs * 0.8f + iv * 0.2f
        lastTs = timestampMs
        if (DEBUG_LATENCY) { lastInputW = bitmap.width; lastInputH = bitmap.height }
        val dispatchedAt = System.nanoTime()
        dispatchNanos = dispatchedAt
        val done = java.util.concurrent.CountDownLatch(1)
        workerTs = timestampMs
        workerDone = done
        try {
            tfliteExecutor.execute {
                try {
                    if (closed) return@execute
                    if (tfliteEgl == null) tfliteEgl = OffscreenEgl().also { it.makeCurrent() }
                    tfliteOwnedByWorker = true // the interpreters / GPU delegates are created below, on this thread
                    tflite.detectorAssetPath = tfliteDetectorAssetPath
                    tflite.landmarkAssetPath = tfliteLandmarkAssetPath
                    val xy = tflite.detect(bitmap, rotationDegrees)
                    if (xy == null && tflite.hasFailed) {
                        // Engine unusable: every later frame takes the MediaPipe path (its build is off-thread too).
                        tfliteWorkerFailed = true
                        android.util.Log.w(TAG, "FaceLandmarks: tflite mesh unavailable -> MediaPipe async")
                    }
                    val workerMs = (System.nanoTime() - dispatchedAt) / 1e6f
                    workerLatencyEmaMs = if (workerLatencyEmaMs <= 0f) workerMs
                    else workerLatencyEmaMs * 0.8f + workerMs * 0.2f
                    if (DEBUG_LATENCY) {
                        val ms = workerMs
                        avgLatencyMs = if (avgLatencyMs <= 0f) ms else avgLatencyMs * 0.9f + ms * 0.1f
                        if (++workerLogCount % 30 == 0) {
                            android.util.Log.i(
                                TAG,
                                ("FaceMesh worker latency ~%.1fms (dispatch->result) delegate=%s interval~%.0fms | %s")
                                    .format(java.util.Locale.ROOT, avgLatencyMs, tflite.delegateName, avgIntervalMs, tflite.stageReport()),
                            )
                        }
                    }
                    // Timestamp of the frame the bitmap came from: predicted() extrapolates the age to the frame being drawn.
                    publishLandmarks(xy?.copyOf(), timestampMs, null, if (xy != null) tflite.lastZ.copyOf() else null)
                } catch (e: Throwable) {
                    android.util.Log.w(TAG, "FaceLandmarks.tfliteWorker failed", e)
                    tfliteWorkerFailed = true
                } finally {
                    inFlight = false
                    done.countDown() // after publish: a joined frame must see its own snapshot
                }
            }
        } catch (e: Throwable) { // executor shut down by close()
            inFlight = false
            done.countDown()
        }
    }

    /**
     * Wait, at most [timeoutMs], for the worker's landmarks of the frame dispatched as
     * [timestampMs], so that frame draws with its OWN landmarks — frame-exact, like the
     * in-frame sync path, while the inference itself ran in parallel with the grade.
     *
     * Prediction cannot do this: a head shake reverses direction within one landmark
     * interval, so any extrapolation overshoots and the makeup swings off the face.
     *
     * Returns false (the caller keeps prediction) when the worker is not in use, nothing was
     * dispatched for this frame, or it did not finish in time. Capture/GL thread only.
     */
    fun awaitWorkerFrame(timestampMs: Long, timeoutMs: Long): Boolean {
        if (!WORKER_JOIN || !tfliteWorkerActive() || workerTs != timestampMs) return false
        if (!tflite.isUsable) return false // the engine is still being built on the worker: never stall the camera thread on it
        if (workerLatencyEmaMs > JOIN_MAX_WORKER_MS) return false // too slow to stall the frame on
        val done = workerDone ?: return false
        val t0 = System.nanoTime()
        val ok = try {
            done.await(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            false
        }
        // The wait is this frame's in-frame inference cost: report it where the degrade
        // ladder and the latency log already look for exactly that (see [lastSyncMs]).
        lastSyncMs = (System.nanoTime() - t0) / 1e6f
        val snap = latest
        if (!ok || snap == null || snap.detectTsMs != timestampMs || snap.confidence < 1f) return false
        joinedTs = timestampMs
        return true
    }

    private fun ensureOffThread(): FaceLandmarker? {
        landmarker?.let { return it }
        if (closed || failed || modelAssetPath == null) return null
        if (building.compareAndSet(false, true)) {
            try {
                buildExecutor.execute {
                    try {
                        ensure()
                        if (closed) { // close() ran while the model was loading
                            try { landmarker?.close() } catch (_: Throwable) {}
                            landmarker = null
                        }
                    } finally {
                        building.set(false)
                    }
                }
            } catch (e: Throwable) { // executor already shut down by close()
                building.set(false)
            }
        }
        return null
    }

    private fun ensure(): FaceLandmarker? {
        landmarker?.let { return it }
        if (closed || failed) return null
        val path = modelAssetPath ?: return null
        // Delegate preference (1.4): with PREFER_GPU (default since v0.8.2), try the
        // GPU delegate first and fall back to CPU on create failure — or skip GPU
        // entirely once the in-inference error streak latched [forceCpu]. Within each,
        // prefer the extras (blendshapes + transform matrix); if a model can't emit
        // them, retry without — so we never lose the core landmarks just because an
        // extra output is unavailable.
        val sync = syncDesired() // A.1: running mode is baked at create time
        // (Latency v2) [syncForceCpu] flips the SYNC build's delegate PREFERENCE to
        // CPU after GPU measured over the sync budget at minimum input. GPU stays
        // in the list as the CREATE fallback (review fix: a CPU create-throw must
        // not `failed`-brick a session whose GPU landmarker worked one frame ago).
        // Async builds keep the GPU-first order.
        val delegates = when {
            !PREFER_GPU || forceCpu -> arrayOf(Delegate.CPU)
            sync && syncForceCpu -> arrayOf(Delegate.CPU, Delegate.GPU)
            else -> arrayOf(Delegate.GPU, Delegate.CPU)
        }
        // Extras are now DEMAND-DRIVEN (see [extrasWanted]): when nothing this session
        // reads the blendshapes or the transformation matrix, the blendshapes graph and
        // the geometry solve are never built, so they never run per frame. The
        // no-extras build stays the create-time fallback in every case, so an extras
        // build that throws still yields working core landmarks.
        val wantExtras = extrasDesired()
        for (d in delegates) {
            if (wantExtras) {
                build(path, d, withExtras = true, sync = sync)?.let {
                    blendAvailable = true; poseAvailable = true; activeDelegate = d; return it
                }
            }
            build(path, d, withExtras = false, sync = sync)?.let {
                // Only the CREATE-failure path (wantExtras but got a plain build) means
                // this model cannot emit extras — latch it so [maybeRebuild] stops
                // chasing a mismatch that can never converge. A deliberate no-extras
                // build must NOT latch: the session may ask for extras again.
                if (wantExtras) extrasUnavailable = true
                blendAvailable = false; poseAvailable = false; activeDelegate = d; return it
            }
        }
        failed = true
        if (!loggedInitError) {
            loggedInitError = true
            android.util.Log.e(
                TAG,
                "FaceLandmarker init failed → eye/makeup/accessories disabled " +
                    "(MediaPipe needs arm64-v8a, or API 28+ on 32-bit). Other effects unaffected.",
            )
        }
        return null
    }

    private fun build(path: String, delegate: Delegate, withExtras: Boolean, sync: Boolean): FaceLandmarker? = try {
        val base = BaseOptions.builder()
            .setModelAssetPath(path)
            .setDelegate(delegate)
            .build()
        val builder = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(base)
            // A.1: VIDEO = synchronous frame-exact (result returned to the caller on the
            // capture thread); LIVE_STREAM = async listener. Listeners are only legal in
            // LIVE_STREAM mode, so they're attached conditionally below.
            .setRunningMode(if (sync) RunningMode.VIDEO else RunningMode.LIVE_STREAM)
            .setNumFaces(1)
            // Confidence thresholds (0.3): set explicitly (were MediaPipe defaults) so
            // they're a tunable knob. See the companion constants for the sweep notes.
            .setMinFaceDetectionConfidence(MIN_FACE_DETECTION_CONFIDENCE)
            .setMinFacePresenceConfidence(MIN_FACE_PRESENCE_CONFIDENCE)
            .setMinTrackingConfidence(MIN_TRACKING_CONFIDENCE)
            .setOutputFaceBlendshapes(withExtras)
            .setOutputFacialTransformationMatrixes(withExtras)
        if (!sync) {
            builder.setResultListener { result, _ -> onResult(result) }
            builder.setErrorListener { e ->
                // (#9) Mirror iOS + the PoseLandmarks review fix: an inference error
                // counts as a MISS (coast + confidence fade + eventual clear/reset)
                // instead of freezing the last face at full confidence forever.
                // GPU auto-fallback: a streak of in-inference errors on the GPU
                // delegate latches CPU-only + rebuilds (create-time fallback can't
                // catch drivers that create fine but fail at runtime).
                try {
                    if (!closed) {
                        onMiss()
                        if (activeDelegate == Delegate.GPU && ++gpuErrorStreak >= GPU_ERROR_FALLBACK_N && !forceCpu) {
                            forceCpu = true
                            armGpuRetry()
                            rebuildRequested = true
                            android.util.Log.w(
                                TAG,
                                "FaceLandmarker: $gpuErrorStreak consecutive GPU inference errors → rebuilding on CPU",
                            )
                        }
                    }
                } finally { inFlight = false }
                android.util.Log.w(TAG, "FaceLandmarker error", e)
            }
        }
        FaceLandmarker.createFromOptions(context, builder.build()).also {
            landmarker = it
            builtSync = sync
            builtExtras = withExtras
            android.util.Log.i(
                TAG,
                "FaceLandmarker created ($delegate, ${if (sync) "VIDEO" else "LIVE_STREAM"}, extras=$withExtras) model=$path",
            )
        }
    } catch (e: Throwable) {
        android.util.Log.w(TAG, "FaceLandmarker create failed (delegate=$delegate, extras=$withExtras, sync=$sync)", e)
        null
    }

    private fun onResult(result: FaceLandmarkerResult) {
        // Clear inFlight only AFTER this result is fully published (the finally
        // below) so the capture thread can't re-enter detect() and overwrite
        // lastRotation/lastTs while we read them. The finally also guarantees
        // inFlight is released on any throw (no permanent detection stall).
        try { publishResult(result) } finally { inFlight = false }
    }

    /** Publish a landmarker result into the snapshot (Kalman → One-Euro → coast/
     *  re-acquire → [latest]). Runs on the MediaPipe callback thread in async mode
     *  and on the CAPTURE thread in sync mode — never both within one session
     *  ([maybeRebuild] swaps the instance before the mode changes, and it never
     *  closes mid-flight, so the "callback thread only" state above is always
     *  owned by exactly one thread). The timestamp comes from the result itself —
     *  detectAsync/detectForVideo echo the dispatch ts back — instead of the
     *  shared @Volatile lastTs, binding detectTsMs to THIS detection so
     *  predicted() never sees a too-new stamp (which makes dt<=0 and silently
     *  disables the 1.1 motion-extrapolation). */
    private fun publishResult(result: FaceLandmarkerResult) {
        val face = result.faceLandmarks().firstOrNull()
        var z: FloatArray? = null
        val xy = if (face != null && face.size >= LANDMARK_COUNT) {
            z = FloatArray(LANDMARK_COUNT)
            FloatArray(2 * LANDMARK_COUNT).also { a ->
                var i = 0
                while (i < LANDMARK_COUNT) {
                    a[2 * i] = face[i].x()
                    a[2 * i + 1] = face[i].y()
                    z[i] = face[i].z()
                    i++
                }
            }
        } else {
            null
        }
        publishLandmarks(xy, result.timestampMs(), result, z)
    }

    /**
     * Publish one detection's landmarks, whatever produced them.
     *
     * [xy] is 478 normalised x,y pairs in the source frame's space, or null for a
     * miss. [extras] is the MediaPipe result when MediaPipe produced this detection,
     * and null when [TfliteFaceMesh] did — the bare models emit landmarks only, so
     * blendshapes and the transformation matrix are simply absent rather than wrong.
     * Everything after this point (Kalman, One-Euro, coast, pose, the snapshot) is
     * engine-agnostic and untouched by the swap. [z] is the raw per-landmark depth
     * (see [FaceSnapshot.z]); it bypasses every filter and is only carried along.
     */
    private fun publishLandmarks(
        xy: FloatArray?,
        tsMs: Long,
        extras: FaceLandmarkerResult?,
        z: FloatArray? = null,
    ) {
        gpuErrorStreak = 0 // a good inference breaks the GPU auto-fallback streak
        if (closed) return
        if (xy != null && !LandmarkValidator.isPlausible(xy)) {
            // Not arranged like a face: never anchor makeup to it. Same handling as a missed detection (coast + fade).
            if (++rejectedMeshes % 30 == 1) android.util.Log.w(TAG, "FaceLandmarks: implausible mesh rejected (total=$rejectedMeshes)")
            publishLandmarks(null, tsMs, null)
            return
        }
        if (DEBUG_LATENCY && dispatchNanos != 0L) {
            val ms = (System.nanoTime() - dispatchNanos) / 1e6f
            avgLatencyMs = if (avgLatencyMs <= 0f) ms else avgLatencyMs * 0.9f + ms * 0.1f
            if (++latencyLogCount % 30 == 0) {
                // drops = capture frames skipped while a detect was in flight, per 30
                // async results — sustained >0 means detection cadence < camera fps.
                // interval~ is the dispatch-interval EMA; its pre-existing 1..500ms
                // accept-clamp freezes it under a full stall, so read drops as the
                // primary cadence-collapse signal. age@draw -1 = no face drawn.
                val drops = busyDrops.getAndSet(0)
                android.util.Log.i(
                    TAG,
                    ("FaceLandmarker latency ~%.1fms delegate=%s mode=async input=%dx%d " +
                        "interval~%.0fms drops=%d/30 age@draw~%.0fms")
                        .format(java.util.Locale.ROOT, avgLatencyMs, activeDelegate, lastInputW, lastInputH, avgIntervalMs, drops, lastDrawAgeMs),
                )
            }
        }
        if (xy != null) {
            // (WS2.2) Size-scaled One-Euro cutoff: normalized-unit landmark jitter and
            // motion amplitude both scale with the face's apparent size, so a fixed
            // minCutoff over-smooths a near face (visible lag) and under-smooths a far
            // one (shimmer). Scale the cutoff by faceW around the ~0.25 tuning size
            // (beta scales inversely inside the filter). Measured on the raw landmarks
            // before any filtering touches them.
            val cutoffScale = if (SIZE_SCALED_CUTOFF) {
                oneEuroCutoffScale(abs(xy[2 * 234] - xy[2 * 454]))
            } else 1f
            // A.2 (makeup rework): in sync mode run One-Euro under MediaPipe's production
            // convention — beta 80 on face-bbox-normalized values with a FLAT minCutoff
            // (the legacy beta=10 unnormalized is ~30× less velocity-responsive → motion
            // lag). The async fallback keeps the legacy tuning (no regression). Measured
            // on the raw landmarks, like cutoffScale above.
            var objectSize = 0f
            // `extras == null` is the bare tflite mesh, which never sets [builtSync] (that
            // flag describes the MediaPipe instance, and with the tflite engine MediaPipe is
            // never built). Gating on builtSync alone left the tflite engine — the default on
            // every device — on the legacy beta-10 tuning, whose 1 Hz derivative filter
            // averages a head shake's velocity to ~0 and so smooths HARDEST exactly while
            // the head moves: lipstick swinging behind the lips. Same class of bug
            // [syncActive] documents for its own consumers.
            if (ONE_EURO_NORM && (builtSync || (USE_TFLITE_MESH && extras == null))) {
                var minX = Float.MAX_VALUE; var maxX = -Float.MAX_VALUE
                var minY = Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
                var k = 0
                while (k < 2 * LANDMARK_COUNT) {
                    val px = xy[k]; val py = xy[k + 1]
                    if (px < minX) minX = px
                    if (px > maxX) maxX = px
                    if (py < minY) minY = py
                    if (py > maxY) maxY = py
                    k += 2
                }
                objectSize = maxOf(maxX - minX, maxY - minY)
            }
            // Constant-velocity Kalman (1.2) gates raw landmark outliers + yields a robust
            // velocity; One-Euro then smooths the gated posterior in place for display.
            val tSec = tsMs / 1000.0
            if (KALMAN_GATE) kalman.filter(xy, tSec)
            // Capture the near-raw Kalman posterior for predicted()'s self-consistent base
            // BEFORE One-Euro lags the displayed xy (One-Euro owns display smoothing only).
            var kpos: FloatArray? = null
            if (SELF_CONSISTENT_BASE && KALMAN_GATE) {
                kpos = FloatArray(2 * LANDMARK_COUNT)
                kalman.copyPosition(kpos)
            }
            smoother.filter(xy, tSec, cutoffScale, objectSize)
            val vel = FloatArray(2 * LANDMARK_COUNT)
            if (KALMAN_GATE) kalman.copyVelocity(vel) else smoother.copyVelocity(vel)
            // Damped per-channel acceleration: finite-difference of the Kalman velocity vs the
            // previous detection's, EMA-smoothed (raw v-differences are noisy). dt is the EMA
            // detection interval (robust vs per-frame jitter). Null on the first detection
            // (no previous velocity). Feeds predicted()'s ½·a·dt² term. Callback thread only.
            var accelOut: FloatArray? = null
            if (ACCEL_PREDICT) {
                val nCh = 2 * LANDMARK_COUNT
                val dtDet = (avgIntervalMs / 1000f).coerceIn(0.005f, 0.2f)
                if (accelStarted) {
                    var j = 0
                    while (j < nCh) {
                        // (WS2.4) Direction-reversal damping: a velocity sign flip means the
                        // accumulated acceleration now points the wrong way — decay it hard
                        // before folding in the new sample so the ½·a·dt² term can't
                        // overshoot the turn-around (the flagged failure mode of the
                        // predictor). No-op while motion keeps its direction.
                        if (vel[j] * vPrev[j] < 0f) accEma[j] *= REVERSAL_DAMP
                        val a = (vel[j] - vPrev[j]) / dtDet
                        accEma[j] = accEma[j] * (1f - ALPHA_A) + a * ALPHA_A
                        j++
                    }
                    accelOut = accEma.copyOf()
                } else {
                    accelStarted = true
                }
                System.arraycopy(vel, 0, vPrev, 0, nCh)
            }
            // Blendshape blink/jaw gates (smoother than landmark EAR). eyeBlink* is
            // 0 (open) → 1 (closed). "Left"/"Right" are the SUBJECT's eyes; map to
            // the iris-468 (subject right) / iris-473 (subject left) draw groups —
            // validate the pairing on device like the landmark-index ranges.
            var blL = 0f; var blR = 0f; var jaw = 0f; var hasBlend = false
            if (blendAvailable && extras != null) {
                val bs = extras.faceBlendshapes()
                val cats = if (bs.isPresent) bs.get().firstOrNull() else null
                if (cats != null) {
                    hasBlend = true
                    for (cat in cats) {
                        when (cat.categoryName()) {
                            "eyeBlinkLeft" -> blL = cat.score()
                            "eyeBlinkRight" -> blR = cat.score()
                            "jawOpen" -> jaw = cat.score()
                        }
                    }
                }
            }
            // Head pose from the facial transformation matrix (column-major 4×4).
            var hasPose = false
            if (poseAvailable && extras != null) {
                val mats = extras.facialTransformationMatrixes()
                val m = if (mats.isPresent) mats.get().firstOrNull() else null
                if (m != null) { decomposePose(m); hasPose = poseValid }
            }
            // The bare-interpreter mesh ([USE_TFLITE_MESH]) emits landmarks only — there is
            // no transform matrix, so `hasPose` would stay false forever and SIX consumers
            // in FaceEffects would silently go dead, the worst being the extreme-angle fade
            // that pulls makeup off a profile where the masks no longer mean anything
            // (2026-09-11 device report: makeup painted on estimated, self-occluded
            // landmarks during a head turn). Yaw and roll do not need the matrix — both
            // are recoverable from the landmarks themselves, exactly (see [geoYawDeg]).
            // Pitch is NOT: a geometric pitch needs a per-subject neutral that only the
            // matrix could teach, so it stays 0 and its fade stays inactive rather than
            // shipping a guess that would fade makeup off a level head.
            if (!hasPose) {
                poseOut[0] = geoYawDeg(xy)
                poseOut[1] = 0f
                poseOut[2] = geoRollDeg(xy[2 * 234], xy[2 * 234 + 1], xy[2 * 454], xy[2 * 454 + 1])
                geoYawLast = poseOut[0]
                hasPose = true
                // Geometric yaw is already in landmark space, so the matrix sign-lock
                // machinery below must not re-sign it.
                yawSignRt = 1f
                pitchSignRt = 1f
            }
            if (hasPose) {
                // (WS2.3) Geometric roll: the in-plane tilt IS the temple-line angle in
                // landmark space, so it replaces the matrix roll whose sign convention
                // depends on the camera mirroring — by construction sign-consistent with
                // the coordinates FaceEffects draws in.
                if (GEO_ROLL) {
                    poseOut[2] = geoRollDeg(
                        xy[2 * 234], xy[2 * 234 + 1], xy[2 * 454], xy[2 * 454 + 1],
                    )
                }
                // (WS2.3) Yaw/pitch sign auto-lock: correlate the matrix sign against a
                // landmark-geometric proxy and lock the runtime multiplier once decisive,
                // making the signed pose consistent with landmark space (what the gloss
                // key-light + shimmer band consumers actually need) on every device.
                if (AUTO_SIGN_LOCK) updateSignLock(xy)
            }
            // Sign-validation log (0.2): flip DEBUG_POSE on, turn your head and read the
            // signs (matrix vs geometric proxy vs locked multiplier), then bake *_SIGN.
            if (DEBUG_POSE && hasPose) {
                android.util.Log.i(TAG, "pose yaw=%.1f (geo %.3f lock %.0f) pitch=%.1f (geo %.3f lock %.0f) roll=%.1f"
                    .format(java.util.Locale.ROOT, poseOut[0], geoYawLast, yawSignRt, poseOut[1], geoPitchLast, pitchSignRt, poseOut[2]))
            }
            // (WS2.1) Re-acquire blend: after a coast ends, morph the published landmarks
            // from the last coast pose back onto the fresh track over REACQ_BLEND_N
            // detections instead of popping. A genuine subject jump (fresh pose far from
            // the coast pose) snaps immediately — blending would smear across the frame.
            // Only the published copy is blended; the Kalman/One-Euro state stays fresh.
            if (COAST_GLIDE) {
                val cxy = coastXy
                if (missCount > 0 && cxy != null) {
                    var dist = 0f
                    for (a in PRED_ANCHORS) {
                        dist += hypot(
                            (xy[2 * a] - cxy[2 * a]).toDouble(),
                            (xy[2 * a + 1] - cxy[2 * a + 1]).toDouble(),
                        ).toFloat()
                    }
                    dist /= PRED_ANCHORS.size
                    val fwNew = abs(xy[2 * 234] - xy[2 * 454])
                    val snapDist = REACQ_SNAP_FRAC * (if (fwNew > 1e-4f) fwNew else 0.25f)
                    reacquireLeft = if (dist > snapDist) 0 else REACQ_BLEND_N
                }
                if (reacquireLeft > 0 && cxy != null) {
                    val w = reacquireLeft.toFloat() / (REACQ_BLEND_N + 1)
                    var i = 0
                    while (i < xy.size) { xy[i] += (cxy[i] - xy[i]) * w; i++ }
                    reacquireLeft--
                    if (reacquireLeft == 0) clearCoast()
                } else if (missCount > 0) {
                    clearCoast()
                }
            } else if (missCount > 0 || reacquireLeft > 0 || coastXy != null) {
                // (Review fix) COAST_GLIDE flipped off mid-coast: drop stranded state so
                // a later re-enable can't glide/blend from an arbitrarily old pose.
                clearCoast()
            }
            // Batch D: light speed-adaptive EMA on the 6 published pose/blink scalars
            // ONLY (landmarks untouched). Raw per-frame pose noise wanders the eyeshadow
            // catch-light; partial blinks hovering in the 0.35–0.60 smoothstep window
            // flicker the SDF liner. alpha = min(1, base + |Δ|·k): near-still noise
            // smooths hard while a real turn/blink passes ≈unfiltered. Seeded raw on the
            // first detection after a miss/coast gap — never smoothed across a gap.
            // MIRROR iOS FaceLandmarks.swift (same constants).
            val rawYaw = if (hasPose) yawSignRt * poseOut[0] else 0f
            val rawPitch = if (hasPose) pitchSignRt * poseOut[1] else 0f
            val rawRoll = if (hasPose) poseOut[2] else 0f
            if (!poseBlinkSeeded || missCount > 0) {
                poseBlinkPrev[0] = rawYaw; poseBlinkPrev[1] = rawPitch
                poseBlinkPrev[2] = rawRoll; poseBlinkPrev[3] = blL
                poseBlinkPrev[4] = blR; poseBlinkPrev[5] = jaw
                poseBlinkSeeded = true
            } else {
                smoothChannel(0, rawYaw, POSE_SMOOTH_BASE, POSE_SMOOTH_K)
                smoothChannel(1, rawPitch, POSE_SMOOTH_BASE, POSE_SMOOTH_K)
                smoothChannel(2, rawRoll, POSE_SMOOTH_BASE, POSE_SMOOTH_K)
                smoothChannel(3, blL, BLINK_SMOOTH_BASE, BLINK_SMOOTH_K)
                smoothChannel(4, blR, BLINK_SMOOTH_BASE, BLINK_SMOOTH_K)
                smoothChannel(5, jaw, BLINK_SMOOTH_BASE, BLINK_SMOOTH_K)
            }
            // Head-motion magnitude for the processor's detection-stride gate (see
            // [motionHot]). Same measure the self-consistent prediction base uses: mean
            // anchor speed × the detection interval, over the face's own width.
            run {
                val fwm = abs(xy[2 * 234] - xy[2 * 454])
                if (fwm > 1e-4f) {
                    var sp = 0f
                    for (a in PRED_ANCHORS) sp += hypot(vel[2 * a].toDouble(), vel[2 * a + 1].toDouble()).toFloat()
                    motionFrac = (sp / PRED_ANCHORS.size) * (avgIntervalMs / 1000f) / fwm
                }
            }
            val snap = FaceSnapshot(
                xy, LANDMARK_COUNT, lastRotation, tsMs, vel, kpos, accelOut, avgIntervalMs,
                poseBlinkPrev[3], poseBlinkPrev[4], poseBlinkPrev[5], hasBlend,
                confidence = 1f,
                headYaw = poseBlinkPrev[0],
                headPitch = poseBlinkPrev[1],
                headRoll = poseBlinkPrev[2],
                hasPose = hasPose,
                z = z,
            )
            latest = snap
            pushHistory(snap)
            lastGood = snap
            missCount = 0
        } else {
            onMiss()
        }
    }

    /** Batch D: speed-adaptive EMA step for one published pose/blink channel —
     *  alpha = min(1, aBase + |x − prev|·k), so jitter smooths hard and fast real
     *  motion passes through. Callback thread only. MIRROR iOS smoothChannel. */
    private fun smoothChannel(i: Int, x: Float, aBase: Float, k: Float) {
        val prev = poseBlinkPrev[i]
        val alpha = minOf(1f, aBase + abs(x - prev) * k)
        poseBlinkPrev[i] = prev + alpha * (x - prev)
    }

    /** Loss-of-track path — no face in the result OR an inference error (#9, extracted
     *  so the error listener can coast/fade/clear exactly like a missed detection —
     *  same shape as [PoseLandmarks]'s onMiss). Coast on the last good snapshot for a
     *  few cycles with a fading confidence (overlays ease out) instead of snapping off
     *  for one frame. Give up — and reset the smoother — only after [MAX_COAST] misses.
     *  Callback thread only. */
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
                resetAccel()
                clearCoast()
            } else {
                val cf = 1f - missCount.toFloat() / MAX_COAST
                val lgV = lg.velocity
                if (COAST_GLIDE && lgV != null) {
                    // (WS2.1) Velocity-glide: advance the published position along an
                    // exponentially decaying velocity each miss cycle instead of freezing
                    // at the last-good pose. Republishing an advanced ts keeps the dt
                    // predicted() sees at ≈1 interval, so its maxDt horizon no longer
                    // freezes the overlay mid-coast. Total extra travel is bounded by the
                    // decay sum (≈3.3 velocity-intervals at 0.7) AND clamped per landmark
                    // to the same ±MAX_OFF_FRAC·faceW budget predicted() enforces, measured from
                    // the frozen last-good pose. Kalman posterior + accel are dropped —
                    // both are stale without a fresh detection and would fight the glide.
                    // Locals only (review fix): close() on the platform thread can
                    // clearCoast() between a null check and a use, so the fields are
                    // read ONCE and never deref'd with !!. A fresh loss (missCount==1)
                    // also RE-SEEDS from lastGood, so a second loss during the
                    // re-acquire blend can't glide from the previous coast's stale pose.
                    var cxy = coastXy; var cv = coastV; var cb = coastBase
                    if (missCount == 1 || cxy == null || cv == null || cb == null) {
                        cxy = lg.xy.copyOf()
                        cv = lgV.copyOf()
                        cb = lg.xy.copyOf()
                        coastXy = cxy; coastV = cv; coastBase = cb
                    }
                    val dtSec = lg.intervalMs / 1000f
                    val fw0 = abs(cb[2 * 234] - cb[2 * 454])
                    val maxOff = MAX_OFF_FRAC * (if (fw0 > 1e-4f) fw0 else 0.25f)
                    var i = 0
                    while (i < cxy.size) {
                        cxy[i] = clampOff(cxy[i] + cv[i] * dtSec, cb[i], maxOff)
                        cv[i] *= COAST_V_DECAY
                        i++
                    }
                    latest = FaceSnapshot(
                        cxy.copyOf(), lg.count, lg.rotationDegrees,
                        lg.detectTsMs + (missCount * lg.intervalMs).toLong(),
                        cv.copyOf(), null, null, lg.intervalMs,
                        lg.blinkLeft, lg.blinkRight, lg.jawOpen, lg.hasBlend, cf,
                        lg.headYaw, lg.headPitch, lg.headRoll, lg.hasPose, lg.z,
                    )
                } else {
                    latest = FaceSnapshot(
                        lg.xy, lg.count, lg.rotationDegrees, lg.detectTsMs, lg.velocity,
                        lg.kalmanXy, lg.accel, lg.intervalMs,
                        lg.blinkLeft, lg.blinkRight, lg.jawOpen, lg.hasBlend, cf,
                        lg.headYaw, lg.headPitch, lg.headRoll, lg.hasPose, lg.z,
                    )
                }
            }
        }
    }

    /** Decomposes the COLUMN-MAJOR 4×4 facial transform [m] (16 floats) into head
     *  [yaw, pitch, roll] degrees in [poseOut], setting [poseValid]. The columns
     *  carry MediaPipe's baked-in uniform scale, so each rotation column is
     *  normalized before the Tait-Bryan extraction (Y-up/X-right/Z-out frame).
     *  Signs are convention/mirroring-dependent; downstream uses magnitudes only. */
    private fun decomposePose(m: FloatArray) {
        poseValid = false
        if (m.size < 16) return
        val sx = Math.sqrt((m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).toDouble()).toFloat()
        val sy = Math.sqrt((m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).toDouble()).toFloat()
        val sz = Math.sqrt((m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).toDouble()).toFloat()
        if (sx < 1e-6f || sy < 1e-6f || sz < 1e-6f) return
        val r00 = m[0] / sx; val r10 = m[1] / sx; val r20 = m[2] / sx
        val r11 = m[5] / sy
        val r02 = m[8] / sz; val r12 = m[9] / sz; val r22 = m[10] / sz
        val deg = (180.0 / Math.PI).toFloat()
        val pitch = Math.asin((-r12).coerceIn(-1f, 1f).toDouble()).toFloat() * deg
        val yaw: Float
        val roll: Float
        if (Math.abs(r12) < 0.999999f) {
            yaw = Math.atan2(r02.toDouble(), r22.toDouble()).toFloat() * deg
            roll = Math.atan2(r10.toDouble(), r11.toDouble()).toFloat() * deg
        } else {
            yaw = Math.atan2((-r20).toDouble(), r00.toDouble()).toFloat() * deg
            roll = 0f
        }
        // Sign convention (0.2) is a device-validation item — see the companion sign
        // constants. Default +1 leaves the raw extraction unchanged.
        poseOut[0] = YAW_SIGN * yaw; poseOut[1] = PITCH_SIGN * pitch; poseOut[2] = ROLL_SIGN * roll
        poseValid = true
    }

    fun close() {
        closed = true
        // The interpreters and the GPU delegate belong to the worker thread's GL context: release them there.
        try {
            tfliteExecutor.execute {
                try { tflite.close() } catch (_: Throwable) {}
                try { tfliteEgl?.release() } catch (_: Throwable) {}
                tfliteEgl = null
            }
        } catch (_: Throwable) { tflite.close() }
        tfliteExecutor.shutdown()
        latest = null
        lastGood = null
        missCount = 0
        poseBlinkSeeded = false // Batch D: next session seeds the pose/blink EMA raw
        smoother.reset()
        kalman.reset()
        resetAccel()
        clearCoast()
        try { landmarker?.close() } catch (_: Throwable) {}
        landmarker = null
        buildExecutor.shutdown() // an in-flight build finishes, sees [closed] and releases its instance
    }

    /** Drop the accel-estimator state so a re-acquired face doesn't inherit the pre-loss
     *  acceleration for a few frames (the ½·a·dt² term would otherwise glide the overlay along
     *  the stale direction at full confidence). MIRROR of iOS resetAccel. */
    private fun resetAccel() {
        accelStarted = false
        java.util.Arrays.fill(accEma, 0f)
        java.util.Arrays.fill(vPrev, 0f)
    }

    /** (WS2.1) Drop the coast-glide + re-acquire state (full loss, blend done, or close). */
    private fun clearCoast() {
        coastXy = null
        coastV = null
        coastBase = null
        reacquireLeft = 0
    }

    /** (WS2.3) Accumulate agreement between the matrix yaw/pitch sign and a landmark-
     *  geometric proxy; lock the runtime multiplier once the correlation is decisive.
     *  Locking to the GEOMETRIC convention makes the signed pose consistent with landmark
     *  space (what FaceEffects' gloss key-light + shimmer band consume) regardless of the
     *  camera mirroring that makes the raw matrix sign device-dependent. A noisy window
     *  (below the agreement bar) resets and tries again rather than locking a bad sign.
     *  Callback thread only. MIRROR of iOS updateSignLock. */
    private fun updateSignLock(xy: FloatArray) {
        val fw = abs(xy[2 * 234] - xy[2 * 454])
        if (fw <= 1e-4f) return
        // Yaw proxy: nose-tip x offset from the temple midpoint — a head turn swings the
        // nose toward one temple in landmark space.
        val geoYaw = (xy[2 * 1] - 0.5f * (xy[2 * 234] + xy[2 * 454])) / fw
        geoYawLast = geoYaw
        if (!yawSignLocked && abs(poseOut[0]) > SIGN_MIN_DEG && abs(geoYaw) > SIGN_MIN_PROXY) {
            yawCorr += if ((geoYaw > 0f) == (poseOut[0] > 0f)) 1 else -1
            if (++yawCorrN >= SIGN_LOCK_N) {
                if (abs(yawCorr) >= SIGN_LOCK_AGREE * yawCorrN) {
                    yawSignRt = if (yawCorr > 0) 1f else -1f
                    yawSignLocked = true
                    android.util.Log.i(TAG, "pose yaw sign auto-locked: $yawSignRt")
                } else {
                    yawCorr = 0; yawCorrN = 0
                }
            }
        }
        // Pitch proxy: nose-tip y offset below the temple midpoint relative to its
        // neutral EMA (learned while the matrix says the head is level).
        val noseRel = (xy[2 * 1 + 1] - 0.5f * (xy[2 * 234 + 1] + xy[2 * 454 + 1])) / fw
        if (abs(poseOut[1]) < SIGN_NEUTRAL_DEG) {
            pitchNeutral = if (pitchNeutral.isNaN()) noseRel else pitchNeutral * 0.95f + noseRel * 0.05f
        }
        if (pitchNeutral.isNaN()) return
        val geoPitch = noseRel - pitchNeutral
        geoPitchLast = geoPitch
        if (!pitchSignLocked && abs(poseOut[1]) > SIGN_MIN_DEG && abs(geoPitch) > SIGN_MIN_PROXY) {
            pitchCorr += if ((geoPitch > 0f) == (poseOut[1] > 0f)) 1 else -1
            if (++pitchCorrN >= SIGN_LOCK_N) {
                if (abs(pitchCorr) >= SIGN_LOCK_AGREE * pitchCorrN) {
                    pitchSignRt = if (pitchCorr > 0) 1f else -1f
                    pitchSignLocked = true
                    android.util.Log.i(TAG, "pose pitch sign auto-locked: $pitchSignRt")
                } else {
                    pitchCorr = 0; pitchCorrN = 0
                }
            }
        }
    }

    companion object {
        private const val TAG = "UtdVideoFx"
        // FaceLandmarker emits 478 landmarks (468 mesh + 10 iris) with refine on.
        // NOTE: filtering only the landmarks referenced in SOURCE was tried and
        // reverted on 2026-09-11. Static analysis found 179 of 478 and saved ~6 ms a
        // frame — but the mesh-based makeup (eyeshadow, blush, brows, lips) takes its
        // vertex indices from `assets/makeup/mesh_data.bin` at RUNTIME, so those
        // landmarks are invisible to any scan of the code. They stopped being
        // temporally filtered, and unfiltered landmarks do not fail, they JITTER: the
        // owner reported the lips and the colour above the lashes drifting on a look
        // he otherwise called excellent. 6 ms is not worth makeup that will not sit
        // still. Any future attempt must read the mesh asset, not the source.
        private const val LANDMARK_COUNT = 478
        // Detection cycles to coast on the last good snapshot after a track loss
        // before giving up (confidence fades linearly to 0 across this window).
        private const val MAX_COAST = 6

        // 1.2 toggle: false → feed One-Euro the raw landmarks + use its velocity (pre-1.2
        // behavior). true → the CV-Kalman gates outliers and supplies the prediction velocity.
        private const val KALMAN_GATE = true

        // 1.3 coast-time extrapolation: how much further than the live-track horizon the
        // prediction may reach while coasting (confidence < 1). Bounded by the offset cap.
        private const val COAST_DT_SCALE = 3f

        // Per-landmark extrapolation cap as a fraction of face width, shared by the live
        // predicted() clamp and the coast glide clamp. 0.18 → 0.30 after the 2026-07-05
        // device test: at real on-device staleness (detector latency + stride) a normal
        // head turn needs >0.18·faceW of look-ahead, so makeup visibly detached during
        // motion and snapped back at rest. The rigid-similarity path moves the mesh as a
        // whole, so a larger budget cannot shear features. DEVICE-TUNABLE; MIRROR iOS.
        private const val MAX_OFF_FRAC = 0.30f

        // (#57) Absolute staleness ceiling for predicted(): a snapshot older than
        // max(STALE_CEIL_MS, STALE_CEIL_INTERVALS·intervalMs) — × COAST_DT_SCALE while
        // coasting — renders nothing instead of a full-confidence ghost at the old pose.
        private const val STALE_CEIL_MS = 500f
        private const val STALE_CEIL_INTERVALS = 10f

        // (WS2.1) Coast velocity-glide + re-acquire blend. COAST_GLIDE=false reverts to
        // the legacy freeze-at-last-good coast. COAST_V_DECAY is the per-cycle exponential
        // decay of the glide velocity (total extra travel ≈ v·interval/(1−decay) ≈ 3.3
        // intervals); REACQ_BLEND_N is how many detections the re-acquire morph spans;
        // REACQ_SNAP_FRAC (×faceW, mean anchor distance) is the genuine-jump escape hatch
        // that snaps instead of smearing a blend across the frame. DEVICE-TUNABLE; keep in
        // sync with iOS. Runtime-settable (@Volatile) for the diagnostics debug channel.
        @Volatile var COAST_GLIDE = true
        private const val COAST_V_DECAY = 0.7f
        private const val REACQ_BLEND_N = 3
        private const val REACQ_SNAP_FRAC = 0.5f

        // Batch D publish-time pose/blink EMA — speed-adaptive alpha floors + per-unit
        // delta gains (pose in degrees, blink/jaw in 0..1). MIRROR iOS (same constants).
        private const val POSE_SMOOTH_BASE = 0.30f
        private const val POSE_SMOOTH_K = 0.15f   // per degree of frame delta
        private const val BLINK_SMOOTH_BASE = 0.35f
        private const val BLINK_SMOOTH_K = 4.0f   // per unit of frame delta

        // (WS2.2) Size-scaled One-Euro cutoff (see the call site). Runtime-settable for A/B.
        @Volatile var SIZE_SCALED_CUTOFF = true
        // A.2 One-Euro MediaPipe-normalization in sync mode (`oneEuroNorm` debug flag):
        // beta 80 on face-bbox-normalized values, flat minCutoff. Only applies while
        // the landmarker runs sync (async fallback keeps the legacy tuning).
        @Volatile var ONE_EURO_NORM = true
        private const val CUTOFF_REF_FACE_W = 0.25f

        /** (WS2.2) One-Euro cutoff scale from the apparent face width (normalized units):
         *  clamp(faceW / 0.25, 0.5, 2). MIRROR of iOS + the parity contract
         *  (`oneEuroCutoffScale` in test/parity/parity_tracking_math.dart). */
        fun oneEuroCutoffScale(faceW: Float): Float {
            if (faceW <= 1e-4f) return 1f
            val s = faceW / CUTOFF_REF_FACE_W
            return if (s < 0.5f) 0.5f else if (s > 2f) 2f else s
        }

        // (WS2.3) Pose-sign self-validation. GEO_ROLL replaces the matrix roll with the
        // temple-line angle (sign-unambiguous in landmark space). AUTO_SIGN_LOCK correlates
        // matrix yaw/pitch signs against landmark-geometric proxies and locks the runtime
        // multipliers once decisive (SIGN_LOCK_N votes, SIGN_LOCK_AGREE agreement, votes
        // gated to |angle| > SIGN_MIN_DEG and |proxy| > SIGN_MIN_PROXY). Both runtime-
        // settable for the diagnostics screen; bake *_SIGN once device-confirmed.
        @Volatile var AUTO_SIGN_LOCK = true
        @Volatile var GEO_ROLL = true
        private const val SIGN_MIN_DEG = 8f
        private const val SIGN_MIN_PROXY = 0.02f
        private const val SIGN_NEUTRAL_DEG = 3f
        private const val SIGN_LOCK_N = 30
        private const val SIGN_LOCK_AGREE = 0.7f

        /** (WS2.3) In-plane head roll (degrees) from the temple line 234→454 in landmark
         *  space. MIRROR of iOS + the parity contract. */
        fun geoRollDeg(xL: Float, yL: Float, xR: Float, yR: Float): Float =
            (atan2((yR - yL).toDouble(), (xR - xL).toDouble()) * 180.0 / Math.PI).toFloat()

        /** Head yaw (degrees) from the landmarks alone — the fallback for a mesh that
         *  emits no transform matrix. Model the head as a cylinder: the temples (234, 454)
         *  sit on its surface at ±a from the axis and project at ±a·cosθ, while the nose
         *  bridge (6) sits on the front meridian, also at ≈a, and projects at a·sinθ.
         *  Their ratio is therefore tanθ — no per-device gain to calibrate, and the head's
         *  own size cancels. Measured along the temple axis so in-plane roll doesn't leak
         *  into the reading. Sign follows landmark space (positive = bridge toward 454).
         *  MIRROR of iOS + the parity contract. */
        fun geoYawDeg(xy: FloatArray): Float {
            val ax = xy[2 * 454] - xy[2 * 234]
            val ay = xy[2 * 454 + 1] - xy[2 * 234 + 1]
            val len2 = ax * ax + ay * ay
            if (len2 < 1e-8f) return 0f
            // Bridge position along the temple axis, as a fraction of the temple span.
            val t = ((xy[2 * 6] - xy[2 * 234]) * ax + (xy[2 * 6 + 1] - xy[2 * 234 + 1]) * ay) / len2
            val r = (2f * t - 1f).coerceIn(-GEO_YAW_R_MAX, GEO_YAW_R_MAX)
            return (atan(r.toDouble()) * 180.0 / Math.PI).toFloat()
        }

        /** tanθ clamp for [geoYawDeg]: ±3 caps the reading at ≈71°, past which the far
         *  half of the face is landmark guesswork anyway and every consumer has already
         *  faded out. Keeps a degenerate frame from reporting an absurd angle. */
        private const val GEO_YAW_R_MAX = 3f

        // (WS2.4) Accel damping on a per-channel velocity direction reversal (see the
        // estimator loop) — the anti-overshoot companion to the |v·dt| cap in predChannel.
        private const val REVERSAL_DAMP = 0.25f

        // ---- predicted() enhancement toggles (DEVICE-TUNABLE; keep in sync with iOS) -------
        // All three default ON. Set any to false to A/B-isolate it on device (false on all
        // three == the legacy per-channel `src + v*dt` clamped predictor, byte-for-byte).
        // SELF_CONSISTENT_BASE: blend the One-Euro display position toward the near-raw Kalman
        //   posterior as the face moves, so v*dt starts from the same frame v refers to (kills
        //   rest→move onset lag). Strict no-op at rest (w≈0).
        private const val SELF_CONSISTENT_BASE = true
        // ACCEL_PREDICT: add a damped ½·a·dt² second-order term (a = EMA finite-difference of
        //   the Kalman velocity) so the overlay anticipates motion onset / direction reversal.
        //   Faded out while coasting; clamped to half the offset budget.
        private const val ACCEL_PREDICT = true
        // RIGID_PREDICT: fit one 2D similarity transform over stable anchors and move the whole
        //   mesh rigidly, adding only a tightly-capped per-landmark residual — so fast turns lag
        //   rigidly (no shear / "snap back") instead of per-landmark clamping. Degenerate fits
        //   fall back to the per-channel path.
        private const val RIGID_PREDICT = true
        // EMA weight on the new accel sample (heavier damping = lower; raw v-diffs are noisy).
        private const val ALPHA_A = 0.2f
        // Face-width fraction of per-detection motion at which the base is fully the Kalman
        // posterior (below it the base eases back toward the smoothed display for a still face).
        private const val REST_BLEND_FRAC = 0.01f

        /** [motionHot] threshold: travel per detection interval, as a fraction of face
         *  width. 1% is the same displacement at which the prediction base starts leaving
         *  the smoothed position — i.e. the point where the system itself already decides
         *  the face is no longer at rest. Deliberately low: a false "moving" costs one
         *  extra inference, a false "still" costs visible makeup drift. */
        private const val STRIDE_MOTION_FRAC = 0.01f
        // Residual cap as a fraction of face width: the per-landmark expression motion left
        // after the rigid transform (blink/jaw/brow) may deviate at most this much from rigid.
        private const val RESID_CAP_FRAC = 0.04f
        // Stable, expression-robust anchor landmarks for the similarity fit + the base-blend
        // speed estimate: eye corners (33,263,133,362), nose bridge/nasion (1,6,168), temples
        // (127,356) and cheek sides (234,454). Excludes lips/jaw/iris (deform with expression).
        private val PRED_ANCHORS = intArrayOf(33, 263, 133, 362, 1, 6, 168, 127, 356, 234, 454)

        // 1.4 GPU delegate — DEFAULT ON since v0.8.2 (was gated off pending device
        // validation): detector latency is the root of the remaining on-device makeup
        // trail (2026-07-05 round-2), and the GPU delegate is the only lever that
        // SHRINKS it rather than papering over it with extrapolation. Now safe to
        // default: create-failure falls back to CPU (ensure() delegate order), and an
        // in-INFERENCE error streak auto-rebuilds on CPU (GPU_ERROR_FALLBACK_N below —
        // previously a flaky GPU driver would just count misses forever). NOTE:
        // first-inference is slower (shader/kernel warmup) — the coast layer covers the
        // one-time hiccup. DEBUG_LATENCY=true → log dispatch→result latency to A/B on
        // device. Runtime-settable (@Volatile) via the diagnostics debug channel; a
        // PREFER_GPU change only takes effect after a rebuild (close → next detect).
        @Volatile var PREFER_GPU = true
        @Volatile var DEBUG_LATENCY = true // TEMP: on while tuning the head-shake lag; set back to false

        // ---- A.1 sync VIDEO mode (frame-exact tracking; makeup rework) ---------------
        // 0 = auto (sync when the processor's tier policy allows and the budget holds),
        // 1 = force sync (device A/B; ignores the auto-fallback latch), 2 = force async.
        // Runtime-settable via the debug channel (`syncFace`); a change takes effect on
        // the next detect — the running mode is baked at create time, so maybeRebuild()
        // swaps the landmarker instance on the capture thread. DEVICE-TUNABLE; MIRROR iOS.
        @Volatile var SYNC_MODE = 0

        /**
         * Force the TFLite face mesh onto its own thread (see [tfliteWorkerActive]).
         *
         * Off by default since 2026-10-19. On the worker every frame was drawn with landmarks
         * from an EARLIER frame and extrapolated; a head shake reverses direction faster than
         * any predictor can follow, so the lipstick visibly swung off the lips (vivo V2153:
         * worker latency 35-105 ms, landmark interval 76-174 ms, the makeup ~200 px off on a
         * shake). In-frame tracking is what keeps makeup stuck — and once the GPU prepares
         * the input and the upright copy is gone, the mesh costs ~10 ms in-frame there. The
         * worker still takes over automatically when the in-frame budget guard latches.
         */
        @Volatile var TFLITE_WORKER = false

        /**
         * Frame-exact worker: the processor waits (bounded by [WORKER_JOIN_MAX_MS]) for the
         * worker's landmarks of the frame it is drawing, instead of extrapolating an older
         * snapshot. The wait sits right before the makeup pass, so the inference overlaps the
         * grade and costs only its overhang. vivo V2153 (2026-10-19): CPU mesh ~50 ms vs a
         * 14 ms sync budget, so the guard latched to the worker and a head shake left the
         * makeup trailing the face. False restores pure async + prediction.
         */
        @Volatile var WORKER_JOIN = true
        // Longest a frame waits for its own landmarks before falling back to prediction.
        // Covers the measured worker wall time (62-80 ms dispatch→result on the V2153).
        const val WORKER_JOIN_MAX_MS = 90L
        // The join is only worth its stall while the worker is quick. Measured 2026-10-20
        // (1280x720, CPU mesh): worker ~50 ms, so every frame blocked ~45 ms on the join and
        // onFrame ran ~100 ms — 8.5 fps out, landmarks every ~90 ms, WORSE than prediction.
        // Above this worker latency (EMA, dispatch→result) the frame skips the wait and
        // predicted() bridges it; the join comes back by itself when the worker speeds up.
        const val JOIN_MAX_WORKER_MS = 30f

        // Delayed render (see EffectsVideoProcessor.DELAYED_SYNC): how many real detections
        // [snapshotAt] can reach back over, and the widest gap between two of them it will
        // still interpolate across (a longer one means the track was lost in between).
        private const val HISTORY_MAX = 12
        private const val MAX_BRACKET_MS = 250L
        // Auto-fallback budget: a per-frame sync inference wall time above SYNC_MAX_MS
        // for SYNC_FALLBACK_N consecutive frames latches back to async+prediction for
        // the session (catches slow devices + silent GPU→CPU delegate fallbacks).
        // ~14ms leaves the rest of a 33ms frame to decode+grade+draw+encode on a mid
        // device; ~3s of sustained overshoot before falling back (one-off warmup spikes
        // reset the streak).
        /**
         * Face landmarks come from [TfliteFaceMesh] (the two bundled models on the
         * bare interpreter) instead of the MediaPipe Tasks graph.
         *
         * Measured on an HONOR BRP-NX1 (Adreno 710) over 60 frames, both engines on
         * the SAME bitmaps: MediaPipe 38.8 ms vs 17.6 ms, mean per-landmark
         * difference 1.0 px, a face found on 58/60 frames against MediaPipe's own
         * results. The stage split of the 17.6 is detector 0.9, mesh inference 12.0
         * (Google benchmarks these graphs at 11.4), de-rotate 2.2, the rest 2.5.
         *
         * MediaPipe stays wired as the fallback for any device where the interpreter
         * will not come up, and remains the only source of blendshapes and the
         * transformation matrix.
         */
        private const val USE_TFLITE_MESH = true


        /**
         * Per-frame sync inference budget. Public because the degrade ladder forgives
         * exactly this much of the face inference and must see the overshoot — see the
         * [EffectsVideoProcessor.updateDegrade] call site.
         */
        const val SYNC_MAX_MS = 14f
        /** tflite in-frame budget: this share of the measured capture interval, floored at
         *  [SYNC_MAX_MS] and capped at [TFLITE_SYNC_MAX_MS] (see [guardTfliteBudget]). */
        private const val TFLITE_SYNC_FRAME_FRAC = 0.45f
        private const val TFLITE_SYNC_MAX_MS = 22f
        private const val SYNC_FALLBACK_N = 90
        // Latch-retry backoff: first retry after 30s, doubling to a 4-minute cap.
        private const val SYNC_RETRY_BASE_MS = 30_000L
        private const val SYNC_RETRY_MAX_MS = 240_000L
        // ...and a hard cap on HOW MANY retries, because each one costs two model
        // reloads on the capture thread (a visible freeze). Three is enough to ride
        // out a thermal transient or a cold-shader start; past that the device has
        // answered.
        private const val SYNC_RETRY_MAX_CYCLES = 3
        // predicted() sync freshness gate: ~1.5 frames at 30fps, ABSOLUTE (never
        // relative to intervalMs, which tracks the strided detect cadence at L4).
        private const val SYNC_FRESH_MS = 50f
        // Adaptive sync detect-input ladder (long side px): step down before
        // surrendering frame-exactness — the landmark model crops to 256²
        // internally, so a selfie face loses little placement accuracy.
        private val SYNC_DETECT_STEPS = intArrayOf(384, 320, 256)
        // Short-side floor per rung. A fixed 256px floor made the ladder INERT at
        // every common capture size (integer decimation: 720p produced the same
        // 640×360 bitmap at all three rungs, 1080p the same 480×270, VGA the full
        // frame) — the floor now steps down in lockstep so each rung actually
        // shrinks the input. Rung 0 keeps the legacy floor and the legacy integer
        // box-decimation (bit-exact with pre-rescue behavior); deeper rungs switch
        // the fill to rational sampling (see EffectsVideoProcessor.fillDetectBitmap).
        private val SYNC_DETECT_MIN_SHORTS = intArrayOf(256, 224, 192)
        // Sustained-EMA fallback clock: a bimodal device alternating just-under/
        // just-over frames never trips the consecutive streak; an inference EMA held
        // over budget this long trips the same ladder (alpha 0.15 ≈ 6-frame constant,
        // so a one-off warmup spike decays well inside the window).
        private const val SYNC_EMA_TRIP_MS = 3_000L
        // Reset the EMA-trip clock across capture gaps (app background / camera
        // pause): the trip must measure SUSTAINED frames, not wall time that
        // jumped while no frames flowed. MIRROR iOS.
        private const val SYNC_GAP_RESET_MS = 500L
        // A demote within this window of a promote counts as a FAILED promote →
        // the next promote needs promoteBackoff× the under-streak. MIRROR iOS.
        private const val PROMOTE_FAIL_WINDOW_MS = 15_000L
        // Rung promote: EMA under 0.6×SYNC_MAX_MS for SYNC_PROMOTE_N frames (~10s at
        // 30fps) steps the input back UP one rung — a transient thermal spike must
        // not cost the whole session detect-input precision.
        private const val SYNC_PROMOTE_MS = SYNC_MAX_MS * 0.6f
        private const val SYNC_PROMOTE_N = 300
        // GPU-latch retry backoff: first retry after 60s, doubling to an 8-min cap.
        // ---- Sync budget ladder: which lever next --------------------------------
        // The rungs are ordered by QUALITY COST, cheapest first — not by how easy they
        // are to reach. Each costs one evidence window (~0.5-3s) before the next.
        const val LADDER_SHRINK = 0      // smaller detect input — the model re-crops anyway
        const val LADDER_CPU = 1         // pivot the sync delegate to CPU — costs nothing visible
        const val LADDER_DROP_EXTRAS = 2 // blink → landmark EAR, pose gate → off
        const val LADDER_ASYNC = 3       // surrender frame-exactness for EVERY consumer

        /**
         * Pure decision for the sync budget guard: given where the ladder already is,
         * which lever does it pull next? Split out so the ORDER is a checkable contract
         * rather than the shape of an if-chain (`sync_budget_ladder_test.dart` pins it).
         *
         * [LADDER_DROP_EXTRAS] sits BELOW [LADDER_ASYNC] because of what each one costs.
         * Dropping extras degrades two gates that both have first-class fallbacks in
         * FaceEffects (`hasBlend` false → landmark EAR; `hasPose` false → no extreme-
         * angle gate). Latching async degrades the LANDMARKS THEMSELVES for every
         * consumer — makeup, reshape, skin mask, teeth — down to extrapolated ones.
         * It also sits ABOVE [LADDER_CPU], which costs nothing a viewer can see.
         */
        fun syncLadderStep(
            atMinInput: Boolean,
            onGpu: Boolean,
            cpuPivoted: Boolean,
            extrasOn: Boolean,
        ): Int = when {
            !atMinInput -> LADDER_SHRINK
            onGpu && !cpuPivoted -> LADDER_CPU
            extrasOn -> LADDER_DROP_EXTRAS
            else -> LADDER_ASYNC
        }

        private const val GPU_RETRY_BASE_MS = 60_000L
        private const val GPU_RETRY_MAX_MS = 480_000L

        // Consecutive in-inference errors on the GPU delegate before ensure() latches
        // to CPU-only and rebuilds (the create-time fallback can't catch drivers that
        // create fine but fail at runtime).
        private const val GPU_ERROR_FALLBACK_N = 3

        // MediaPipe confidence thresholds. Made explicit (were left at the 0.5
        // defaults) so they're tunable. 2026-07-05 round-2: presence 0.5→0.35 and
        // tracking 0.4→0.3 — on device, fast head motion blurs the crop enough that
        // presence dipped under 0.5, producing a miss → coast → snap-back cycle that
        // reads as "makeup leaves the face, then comes back". A selfie pipeline with
        // NumFaces(1) has little false-positive exposure, so holding the face through
        // low-confidence motion frames is the right trade. Detection stays 0.5 (initial
        // acquisition should still be strict).
        private const val MIN_FACE_DETECTION_CONFIDENCE = 0.5f
        private const val MIN_FACE_PRESENCE_CONFIDENCE = 0.35f
        private const val MIN_TRACKING_CONFIDENCE = 0.3f

        // Head-pose sign convention (0.2) — a DEVICE-VALIDATION item. MediaPipe's matrix
        // sign depends on the mirrored front-camera frame, so the correct signs can't be
        // settled from code. With DEBUG_POSE on, turn your head RIGHT: if yaw logs
        // NEGATIVE, set YAW_SIGN=-1f (same for nod-down→pitch, tilt-right→roll). The
        // signed yaw drives the iris look-offset + eyeshadow shimmer band in FaceEffects.
        private const val YAW_SIGN = 1f
        private const val PITCH_SIGN = 1f
        private const val ROLL_SIGN = 1f
        @Volatile var DEBUG_POSE = false
    }
}
