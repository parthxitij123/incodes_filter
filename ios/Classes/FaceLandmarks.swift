import Foundation
import CoreVideo
import UIKit
import MediaPipeTasksVision

/// Async MediaPipe FaceLandmarker provider (478 landmarks incl. iris 468–477).
///
/// LIVE_STREAM mode so the WebRTC capture thread is never blocked — `onFrame`
/// runs under the lock that gates frame delivery, so a synchronous detect would
/// stall the whole stream (and iOS MediaPipe is CPU-only, making it worse). The
/// live-stream delegate callback fires on a MediaPipe thread and publishes an
/// immutable [Snapshot] under a lock; the draw pass reads the latest snapshot on
/// the capture thread (≈1 frame of lag).
///
/// Lazily initialized on first `detect`; `close()` releases the native handle.
public class FaceLandmarks: NSObject, FaceLandmarkerLiveStreamDelegate {

  /// Immutable snapshot for the draw pass. `xy` is the **temporally smoothed**
  /// normalized landmark coordinates, interleaved `x0,y0,x1,y1,…` (length
  /// `2*count`); the draw pass reads them via plain index math, so it never
  /// touches the MediaPipe type. `rotationDegrees` is kept for parity with the
  /// segmenter snapshot.
  public struct Snapshot {
    let xy: [Float]
    let count: Int
    let rotationDegrees: Int
    // Dispatch timestamp (ms) of the detection that produced this snapshot — lets
    // the draw pass extrapolate landmarks forward to the render time.
    var detectTsMs: Int = 0
    // Smoothed per-landmark velocity (normalized units / second), interleaved like
    // `xy`; nil until the smoother has a velocity estimate.
    var velocity: [Float]? = nil
    // Near-raw Kalman posterior position (interleaved like `xy`), captured BEFORE One-Euro
    // lags the displayed `xy`. predicted() blends `xy` toward this as motion rises so `v*dt`
    // starts from the same frame the velocity refers to (self-consistent base — kills
    // rest→move onset lag). nil when kalmanGate is off.
    var kalmanXy: [Float]? = nil
    // Damped per-channel acceleration (normalized units / s², interleaved like `xy`), finite-
    // differenced from the Kalman velocity. Feeds predicted()'s `½·a·dt²` second-order term so
    // the overlay anticipates motion onset / direction reversal. nil until two detections seen.
    var accel: [Float]? = nil
    // EMA of the interval between detections (ms) — caps the prediction horizon.
    var intervalMs: Float = 33
    // Blendshape-derived eye openness (0 = open, 1 = closed) and jaw-open, when the
    // model emits face blendshapes. `hasBlend` is false when unavailable so the draw
    // pass can fall back to landmark EAR.
    var blinkLeft: Float = 0
    var blinkRight: Float = 0
    var jawOpen: Float = 0
    var hasBlend: Bool = false
    // Track confidence (1 = freshly detected, <1 = coasting after a brief loss).
    // The draw pass fades overlay strength by this so a momentary track drop eases
    // the makeup out instead of popping it off for a frame.
    var confidence: Float = 1
    // Head pose in degrees from the facial transformation matrix (yaw = turn,
    // pitch = nod, roll = in-plane tilt). Signs are convention/mirroring-dependent —
    // only magnitudes are consumed (extreme-angle gating). `hasPose` false when the
    // model doesn't emit the matrix.
    var headYaw: Float = 0
    var headPitch: Float = 0
    var headRoll: Float = 0
    var hasPose: Bool = false
  }

  /// FaceLandmarker emits 478 landmarks (468 mesh + 10 iris) with refine on.
  private static let landmarkCount = 478

  // MediaPipe confidence thresholds. 2026-07-05 round-2 (MIRROR Android): presence
  // 0.5→0.35 and tracking 0.4→0.3 — fast head motion blurs the crop enough that
  // presence dipped under 0.5, producing a miss → coast → snap-back cycle that reads
  // as "makeup leaves the face, then comes back". numFaces=1 selfie pipeline has
  // little false-positive exposure, so holding the face through low-confidence motion
  // frames is the right trade. Detection stays 0.5 (initial acquisition stays strict).
  private static let minFaceDetectionConfidence: Float = 0.5
  private static let minFacePresenceConfidence: Float = 0.35
  private static let minTrackingConfidence: Float = 0.3

  // Head-pose sign convention (0.2) — a DEVICE-VALIDATION item. MediaPipe's matrix sign
  // depends on the mirrored front-camera frame. With `debugPose` on, turn your head
  // RIGHT: if yaw logs NEGATIVE, set yawSign = -1 (same for nod-down→pitch, tilt→roll).
  // The signed yaw drives the lip-gloss key light + eyeshadow shimmer band in FaceEffects.
  // debugPose is runtime-settable for the diagnostics debug channel.
  private static let yawSign: Float = 1
  private static let pitchSign: Float = 1
  private static let rollSign: Float = 1
  // Runtime-settable toggles (debugPose/autoSignLock/geoRollEnabled/coastGlide/
  // sizeScaledCutoff/preferGpu/debugLatency) are backed by locked accessors on this
  // shared flagsLock so the platform-thread writes in setDebugFlags are formally
  // synchronized with the capture/callback-thread reads — the Android mirrors are
  // all @Volatile. Uncontended; nanoseconds per read. flagsLock is never held while
  // taking the instance `lock` (accessors do nothing else), so no ordering cycle.
  private static let flagsLock = NSLock()
  private static var _debugPose = false
  static var debugPose: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _debugPose }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _debugPose = newValue }
  }

  // (WS2.3) Pose-sign self-validation. geoRollEnabled replaces the matrix roll with the
  // temple-line angle (sign-unambiguous in landmark space). autoSignLock correlates matrix
  // yaw/pitch signs against landmark-geometric proxies and locks the runtime multipliers
  // once decisive (signLockN votes, signLockAgree agreement, votes gated to
  // |angle| > signMinDeg and |proxy| > signMinProxy). Bake the static signs above once
  // device-confirmed. Keep in sync with FaceLandmarks.kt.
  private static var _autoSignLock = true
  static var autoSignLock: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _autoSignLock }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _autoSignLock = newValue }
  }
  private static var _geoRollEnabled = true
  static var geoRollEnabled: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _geoRollEnabled }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _geoRollEnabled = newValue }
  }
  private static let signMinDeg: Float = 8
  private static let signMinProxy: Float = 0.02
  private static let signNeutralDeg: Float = 3
  private static let signLockN = 30
  private static let signLockAgree: Float = 0.7

  /// (WS2.3) In-plane head roll (degrees) from the temple line 234→454 in landmark
  /// space. MIRROR of Android + the parity contract.
  static func geoRollDeg(_ xL: Float, _ yL: Float, _ xR: Float, _ yR: Float) -> Float {
    atan2(yR - yL, xR - xL) * Float(180.0 / Double.pi)
  }

  /// Head yaw (degrees) from the landmarks alone — the fallback when no transform matrix
  /// is available. Model the head as a cylinder: the temples (234, 454) sit on its surface
  /// at ±a from the axis and project at ±a·cosθ, while the nose bridge (6) sits on the
  /// front meridian, also at ≈a, and projects at a·sinθ. Their ratio is therefore tanθ —
  /// no per-device gain to calibrate, and the head's own size cancels. Measured along the
  /// temple axis so in-plane roll doesn't leak in. Sign follows landmark space (positive =
  /// bridge toward 454). MIRROR Android + the parity contract.
  static func geoYawDeg(_ xy: [Float]) -> Float {
    let ax = xy[2 * 454] - xy[2 * 234]
    let ay = xy[2 * 454 + 1] - xy[2 * 234 + 1]
    let len2 = ax * ax + ay * ay
    if len2 < 1e-8 { return 0 }
    let t = ((xy[2 * 6] - xy[2 * 234]) * ax + (xy[2 * 6 + 1] - xy[2 * 234 + 1]) * ay) / len2
    let r = min(geoYawRMax, max(-geoYawRMax, 2 * t - 1))
    return atan(r) * Float(180.0 / Double.pi)
  }

  /// tanθ clamp for `geoYawDeg`: ±3 caps the reading at ≈71°, past which the far half of
  /// the face is landmark guesswork anyway and every consumer has already faded out.
  /// MIRROR Android GEO_YAW_R_MAX.
  private static let geoYawRMax: Float = 3

  // (WS2.1) Coast velocity-glide + re-acquire blend. coastGlide=false reverts to the
  // legacy freeze-at-last-good coast. coastVDecay is the per-cycle exponential decay of
  // the glide velocity (total extra travel ≈ v·interval/(1−decay) ≈ 3.3 intervals);
  // reacqBlendN is how many detections the re-acquire morph spans; reacqSnapFrac
  // (×faceW, mean anchor distance) is the genuine-jump escape hatch. DEVICE-TUNABLE;
  // keep in sync with FaceLandmarks.kt. Runtime-settable for the debug channel.
  private static var _coastGlide = true
  static var coastGlide: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _coastGlide }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _coastGlide = newValue }
  }
  private static let coastVDecay: Float = 0.7
  private static let reacqBlendN = 3
  private static let reacqSnapFrac: Float = 0.5

  // (WS2.2) Size-scaled One-Euro cutoff (see the call site). Runtime-settable for A/B.
  private static var _sizeScaledCutoff = true
  static var sizeScaledCutoff: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _sizeScaledCutoff }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _sizeScaledCutoff = newValue }
  }
  // A.2 One-Euro MediaPipe-normalization in sync mode (`oneEuroNorm` debug flag):
  // beta 80 on face-bbox-normalized values, flat minCutoff. Only applies while the
  // landmarker runs sync (async fallback keeps the legacy tuning). MIRROR Android.
  private static var _oneEuroNorm = true
  static var oneEuroNorm: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _oneEuroNorm }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _oneEuroNorm = newValue }
  }
  private static let cutoffRefFaceW: Float = 0.25

  /// (WS2.2) One-Euro cutoff scale from the apparent face width (normalized units):
  /// clamp(faceW / 0.25, 0.5, 2). MIRROR of Android + the parity contract.
  static func oneEuroCutoffScale(_ faceW: Float) -> Float {
    if faceW <= 1e-4 { return 1 }
    let s = faceW / cutoffRefFaceW
    return s < 0.5 ? 0.5 : (s > 2 ? 2 : s)
  }

  // (WS2.4) Accel damping on a per-channel velocity direction reversal — the
  // anti-overshoot companion to the |v·dt| cap in predCh.
  private static let reversalDamp: Float = 0.25

  private var modelAssetPath: String?

  /// Locked setter for the model path: applyState (platform thread) writes it while
  /// the capture thread reads it in `ensureLocked()` under `lock` — an unlocked
  /// `String?` store can tear / over-release the prior value (same class as the
  /// fixed M2 race). The equality guard also skips the pointless release/reassign
  /// churn on every setEffects (the path is a session constant). MIRROR of
  /// Android's `@Volatile var modelAssetPath`.
  public func setModelAssetPath(_ p: String?) {
    lock.lock(); defer { lock.unlock() }
    if modelAssetPath != p { modelAssetPath = p }
  }

  private let lock = NSLock()
  private var landmarker: FaceLandmarker?
  private var latest: Snapshot?
  private var inFlight = false
  private var closed = false
  private var failed = false  // permanent init failure → stop retrying every frame
  private var lastRotation = 0
  private var loggedInitError = false
  // Previous detection timestamp + EMA of the inter-detection interval (ms), used
  // to bound the prediction horizon. Touched only under `lock`.
  private var prevTs = 0
  private var avgIntervalMs: Float = 33
  // Whether the active landmarker emits face blendshapes + the facial transform
  // matrix (set when `ensureLocked` succeeds). Blendshapes drive the blink/jaw gates
  // (false → EAR fallback); the matrix drives head pose (false → no pose gate).
  private var blendAvailable = false
  private var poseAvailable = false
  // 1.4 GPU-delegate A/B instrumentation. activeDelegate = which delegate actually built;
  // dispatchNanos/avgLatencyMs measure dispatch→result latency when debugLatency is on.
  private var activeDelegate = "CPU"
  private var dispatchNanos: UInt64 = 0
  private var avgLatencyMs: Float = 0
  private var latencyLogCount = 0
  // A.1 sync-mode state (makeup rework; MIRROR Android). builtSync = running mode the
  // CURRENT landmarker was built with (VIDEO=sync vs liveStream=async — baked at
  // create time, so a policy change swaps the instance via maybeRebuildLocked).
  // syncAllowed = device-tier policy input, set once by the processor. syncLatchedOff =
  // session auto-fallback latch after a sustained over-budget streak. syncInferMs =
  // EMA of the synchronous inference wall time. lastDrawAgeMs = snapshot age at the
  // last draw, written by the processor for the debug channel (benign race, telemetry).
  private var builtSync = false
  public var syncAllowed = false
  private var syncLatchedOff = false
  private var syncInferMs: Float = 0
  private var syncOverStreak = 0
  private var syncUnderStreak = 0
  private var syncEmaOverSinceMs = 0
  // Promote-failure backoff state (see the demote branch in detectSync). MIRROR Android.
  private var lastPromoteTs = 0
  private var promoteBackoff = 1
  public var lastDrawAgeMs: Float = -1
  // Sync inference wall time of THIS frame (0 when sync didn't run this frame) —
  // the processor zeroes it each frame and subtracts it from the degrade
  // ladder's input (unsheddable work must not drive shedding). MIRROR Android.
  public var lastSyncMs: Float = 0
  // Latch-retry state (under `lock`): after the budget guard latches async,
  // retry sync after a doubling backoff instead of never. MIRROR Android.
  private var syncRetryAtMs = 0
  private var syncRetryBackoffMs = FaceLandmarks.syncRetryBaseMs
  // Adaptive sync detect input (device-report round 3): shrink the detector
  // input (384 → 320 → 256) before surrendering frame-exactness — the landmark
  // model crops the face to 256² internally. MIRROR Android.
  public var syncDetectLong = FaceLandmarks.syncDetectSteps[0]
  public var syncDetectMinShort = FaceLandmarks.syncDetectMinShorts[0]
  private var syncDetectStep = 0
  // GPU→CPU delegate latch retry (cold shader compiles must not cost the
  // session GPU inference — and with it, sync tracking). MIRROR Android.
  private var gpuRetryAtTs = 0
  private var gpuRetryBackoffMs = FaceLandmarks.gpuRetryBaseMs
  // Loss-of-track coast state (callback thread, under `lock`). `lastGood` is the
  // most recent real detection; on a miss we republish it with a fading confidence
  // for up to `maxCoast` cycles before giving up.
  private var lastGood: Snapshot?
  private var missCount = 0
  private static let maxCoast = 6
  // (WS2.1) Coast velocity-glide state (under `lock`): the advanced coast position/
  // velocity while landmarks are missing, plus the frozen last-good pose the glide's
  // total displacement is capped against. `reacquireLeft` counts the blend-in
  // detections left after a coast so the overlay morphs back instead of popping.
  private var coastXy: [Float]?
  private var coastV: [Float]?
  private var coastBase: [Float]?
  private var reacquireLeft = 0
  // (WS2.3) Runtime pose-sign auto-lock state (under `lock`).
  private var yawSignRt: Float = 1
  private var pitchSignRt: Float = 1
  private var yawSignLocked = false
  private var pitchSignLocked = false
  private var yawCorr = 0
  private var yawCorrN = 0
  private var pitchCorr = 0
  private var pitchCorrN = 0
  private var pitchNeutral = Float.nan
  private var geoYawLast: Float = 0
  private var geoPitchLast: Float = 0
  // 1.2 toggle: false → feed One-Euro the raw landmarks + use its velocity (pre-1.2
  // behavior). true → the CV-Kalman gates outliers and supplies the prediction velocity.
  private static let kalmanGate = true

  // 1.3 coast-time extrapolation: how much further than the live-track horizon the
  // prediction may reach while coasting (confidence < 1). Bounded by the offset cap.
  private static let coastDtScale: Float = 3

  // Per-landmark extrapolation cap as a fraction of face width, shared by the live
  // predicted() clamp and the coast glide clamp. 0.18 → 0.30 after the 2026-07-05
  // device test: at real on-device staleness (detector latency + stride) a normal head
  // turn needs >0.18·faceW of look-ahead, so makeup visibly detached during motion and
  // snapped back at rest. The rigid-similarity path moves the mesh as a whole, so a
  // larger budget cannot shear features. DEVICE-TUNABLE; MIRROR Android MAX_OFF_FRAC.
  private static let maxOffFrac: Float = 0.30

  // (#57) Absolute ceiling on snapshot age served by predicted():
  // max(staleCeilMs, staleCeilIntervals·intervalMs) — × coastDtScale while
  // coasting. MIRROR FaceLandmarks.kt STALE_CEIL_MS / STALE_CEIL_INTERVALS.
  private static let staleCeilMs: Float = 500
  private static let staleCeilIntervals: Float = 10

  // ---- predicted() enhancement toggles (DEVICE-TUNABLE; keep byte-in-sync with FaceLandmarks.kt) --
  // All three default ON. Set any to false to A/B-isolate it on device (false on all three ==
  // the legacy per-channel `src + v*dt` clamped predictor). selfConsistentBase: blend the
  // One-Euro display position toward the near-raw Kalman posterior as the face moves (kills
  // rest→move onset lag; no-op at rest). accelPredict: add a damped ½·a·dt² second-order term
  // (anticipates onset/reversal; faded on coast; capped to half the offset budget). rigidPredict:
  // fit ONE 2D similarity transform over stable anchors + a tightly-capped residual so fast
  // turns lag rigidly (no shear). iOS matters MORE: CPU-only detection ⇒ larger dt ⇒ larger
  // linear-extrapolation error, so the 2nd-order + rigid terms help more here than on Android.
  private static let selfConsistentBase = true
  private static let accelPredict = true
  private static let rigidPredict = true
  private static let alphaA: Float = 0.2          // EMA weight on each new accel sample
  private static let restBlendFrac: Float = 0.01  // per-detection motion (×faceW) for full Kalman base
  private static let residCapFrac: Float = 0.04   // residual cap (×faceW) left after the rigid fit
  // Stable, expression-robust anchor landmarks for the similarity fit + base-blend speed
  // estimate: eye corners, nose bridge/nasion, temples, cheek sides. Excludes lips/jaw/iris.
  private static let predAnchors: [Int] = [33, 263, 133, 362, 1, 6, 168, 127, 356, 234, 454]
  // Callback-thread accel-estimator state (under `lock`): previous detection's velocity + the
  // EMA-damped per-channel acceleration (finite-differenced from the Kalman velocity).
  private var vPrev = [Float](repeating: 0, count: 2 * 478)
  private var accEma = [Float](repeating: 0, count: 2 * 478)
  private var accelStarted = false

  // Batch D: light speed-adaptive EMA on the six published pose/blendshape scalars
  // (headYaw/headPitch/headRoll + blinkL/blinkR/jawOpen) — they are consumed raw
  // today, so per-frame pose noise wanders the eyeshadow catch-light band and a
  // partial blink hovering in the SDF liner's 0.35–0.60 smoothstep window flickers
  // it. alpha = min(1, base + |x − prev|·k): near-static input smooths hard, fast
  // motion passes straight through (no added lag on a real turn/blink). Applied at
  // PUBLISH time only (landmark Kalman/One-Euro untouched); seeded raw on the first
  // detection after a miss/coast gap. MIRROR Android.
  private static let poseSmoothBase: Float = 0.30   // pose EMA floor (yaw/pitch/roll)
  private static let poseSmoothK: Float = 0.15      // pose alpha gain per degree of change
  private static let blinkSmoothBase: Float = 0.35  // blink/jaw EMA floor
  private static let blinkSmoothK: Float = 4.0      // blink/jaw alpha gain per unit change
  // Publish-time smoother state (under `lock`): previous published values
  // [yaw, pitch, roll, blinkL, blinkR, jawOpen] + whether they are valid.
  private var poseSmPrev = [Float](repeating: 0, count: 6)
  private var poseSmSeeded = false

  // 1.4 GPU delegate — DEFAULT ON since v0.8.2 (MIRROR Android): detector latency is
  // the root of the remaining on-device makeup trail, and the GPU delegate is the only
  // lever that SHRINKS it. Safe to default: create-failure falls back to CPU, and an
  // in-INFERENCE error streak auto-rebuilds on CPU (gpuErrorFallbackN). The Metal
  // shader-compile cost is a one-time first-inference hiccup the coast layer covers.
  // debugLatency=true → log dispatch→result latency to A/B on device. Runtime-settable
  // for the diagnostics debug channel; a preferGpu change only takes effect after the
  // landmarker is rebuilt (close → next detect).
  private static var _preferGpu = true
  static var preferGpu: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _preferGpu }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _preferGpu = newValue }
  }
  private static var _debugLatency = false
  static var debugLatency: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _debugLatency }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _debugLatency = newValue }
  }
  // ---- A.1 sync VIDEO mode (frame-exact tracking; makeup rework; MIRROR Android) ----
  // 0 = auto (sync when the processor's tier policy allows and the budget holds),
  // 1 = force sync (device A/B; ignores the auto-fallback latch), 2 = force async.
  // Runtime-settable via the debug channel (`syncFace`); takes effect on the next
  // detect (running mode is baked at create time → maybeRebuildLocked swaps it).
  private static var _syncMode = 0
  static var syncMode: Int {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _syncMode }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _syncMode = newValue }
  }
  // Auto-fallback budget: a per-frame sync inference wall time above syncMaxMs for
  // syncFallbackN consecutive frames latches back to async+prediction for the session
  // (catches slow devices + silent GPU→CPU delegate fallbacks). ~14ms leaves the rest
  // of a 33ms frame to the CI grade + draw + I420 encode; one-off Metal warmup spikes
  // reset the streak, so only sustained overshoot falls back (~3s at 30fps).
  private static let syncMaxMs: Float = 14
  private static let syncFallbackN = 90
  // Latch-retry backoff: first retry after 30s, doubling to a 4-minute cap.
  private static let syncRetryBaseMs = 30_000
  private static let syncRetryMaxMs = 240_000
  // Adaptive sync detect-input ladder (long side px). MIRROR Android.
  static let syncDetectSteps = [384, 320, 256]
  // Short-side floor per rung. A fixed 256px floor made the ladder INERT at every
  // common capture size (integer decimation: all three rungs produced the same
  // buffer at 720p/1080p/VGA) — the floor steps down in lockstep so each rung
  // actually shrinks the input. Rung 0 keeps the legacy floor + integer decimation
  // (bit-exact with pre-rescue behavior); deeper rungs go fractional (see
  // LutVideoProcessor.detectionBuffer). MIRROR Android.
  static let syncDetectMinShorts = [256, 224, 192]
  // Sustained-EMA fallback clock: a bimodal device alternating just-under/just-over
  // frames never trips the consecutive streak; an inference EMA held over budget
  // this long trips the same ladder (alpha 0.15 ≈ 6-frame constant). MIRROR Android.
  private static let syncEmaTripMs = 3_000
  // Reset the EMA-trip clock across capture gaps (app background / camera pause):
  // the trip must measure SUSTAINED frames, not wall time that jumped while no
  // frames flowed. MIRROR Android.
  private static let syncGapResetMs = 500
  // A demote within this window of a promote counts as a FAILED promote → the
  // next promote needs promoteBackoff× the under-streak. MIRROR Android.
  private static let promoteFailWindowMs = 15_000
  // Rung promote: EMA under 0.6×syncMaxMs for syncPromoteN frames (~10s at 30fps)
  // steps the input back UP one rung — a transient thermal spike must not cost the
  // whole session detect-input precision. MIRROR Android.
  private static let syncPromoteMs: Float = FaceLandmarks.syncMaxMs * 0.6
  private static let syncPromoteN = 300
  // GPU-latch retry backoff: first retry after 60s, doubling to an 8-min cap.
  private static let gpuRetryBaseMs = 60_000
  private static let gpuRetryMaxMs = 480_000
  // predicted() sync freshness gate: ~1.5 frames at 30fps, ABSOLUTE (never
  // relative to intervalMs, which tracks the strided detect cadence at L4).
  private static let syncFreshMs: Float = 50
  // Temporal landmark smoother (478 landmarks × x,y). Touched only on the
  // MediaPipe callback thread under `lock`, so no extra synchronization needed.
  private let smoother = OneEuroFilter(count: 2 * 478)
  // Constant-velocity Kalman (1.2): gates raw landmark outliers + supplies an
  // outlier-robust velocity, feeding One-Euro a glitch-free posterior. Callback thread.
  private let kalman = KalmanCV(count: 2 * 478)

  public func snapshot() -> Snapshot? {
    lock.lock(); defer { lock.unlock() }
    return latest
  }

  /// The newest snapshot **extrapolated to render time `nowMs`** along the smoothed
  /// landmark velocity, so overlays line up with the live frame instead of trailing
  /// it by the ≈1-frame detection latency. Falls back to the raw snapshot when there
  /// is no velocity yet or the horizon is non-positive. Call on the capture thread.
  ///
  /// Two guards keep a bad velocity estimate from tearing the face: the look-ahead
  /// `dt` is capped (≈2 detection intervals), and each landmark's offset is capped
  /// to `maxOffFrac`·faceW. These caps have been raised twice (dt 0.12→0.18→0.22s,
  /// offset 0.10→0.18→0.30·faceW) because they were the dominant cause of the "overlay
  /// leaves the face on fast motion, then snaps back" artifact: on a quick head turn
  /// `v·dt` exceeded the old cap, so the overlay clamped SHORT of the face and only
  /// caught up when the next detection landed. The caps only bind during motion (a
  /// still face has v≈0), so loosening them adds no rest-state jitter. DEVICE-TUNABLE —
  /// raise further if the overlay still trails fast motion, lower if it overshoots on
  /// direction reversals. Keep iOS and Android (`FaceLandmarks.kt`) in sync.
  public func predicted(nowMs: Int) -> Snapshot? {
    lock.lock()
    let snap = latest
    let sync = builtSync && landmarker != nil
    lock.unlock()
    guard let s = snap else { return nil }
    // (#57) Absolute staleness ceiling: without it an arbitrarily old snapshot
    // still renders at full confidence for the first frames after a face-loss
    // gap (ghost flash). max(500ms, 10·intervalMs), × coastDtScale while
    // coasting — MIRROR FaceLandmarks.kt ageLimitMs (STALE_CEIL_MS/_INTERVALS).
    let ageLimitMs = max(Self.staleCeilMs, Self.staleCeilIntervals * s.intervalMs) *
      (s.confidence < 1 ? Self.coastDtScale : 1)
    if Float(nowMs - s.detectTsMs) > ageLimitMs { return nil }
    // A.1 sync mode: when the snapshot was produced from THIS frame, extrapolation
    // would only add noise on top of frame-exact landmarks — return it as-is. But a
    // STALE sync snapshot (face detect strided at degrade L4, or a skipped frame)
    // MUST still extrapolate, or the makeup rides raw stale landmarks with no
    // bridging at all — worse than the async path it replaced (device-report fix).
    // Gate on an ABSOLUTE ~1.5-frame age: intervalMs converges to the strided
    // DETECT cadence at L4 (~100ms), so an interval-relative gate would call the
    // very frames that need bridging "fresh" (review finding). MIRROR Android.
    if sync && Float(nowMs - s.detectTsMs) <= Self.syncFreshMs { return s }
    guard let v = s.velocity else { return s }
    var maxDt = min(max(2 * s.intervalMs / 1000.0, 0.02), 0.22)
    // Coast-time extrapolation (1.3): while coasting (confidence < 1, no fresh detection)
    // let the prediction reach further so the overlay keeps gliding along its last velocity
    // instead of freezing — still bounded by the maxOffFrac·faceW cap below.
    if s.confidence < 1 { maxDt *= Self.coastDtScale }
    var dt = Float(nowMs - s.detectTsMs) / 1000.0
    // dt<=0 graceful fallback: a stalled/rounded camera timestamp must NEVER switch prediction
    // off (that reintroduces the full detection lag). Look one detection interval ahead instead.
    dt = dt <= 0 ? min(s.intervalMs / 1000.0, maxDt) : min(dt, maxDt)

    let oneEuro = s.xy
    let n = oneEuro.count
    let faceW = abs(oneEuro[2 * 234] - oneEuro[2 * 454])
    let fw = faceW > 1e-4 ? faceW : 0.25
    let maxOff = Self.maxOffFrac * fw
    let accLim = 0.5 * maxOff
    let acc = Self.accelPredict ? s.accel : nil
    let aGain = s.confidence

    // (#3) Self-consistent base: blend the One-Euro display position toward the near-raw Kalman
    // posterior by a motion weight w (0 at rest → 1 once the face moves a small fraction of its
    // width per detection). At rest w≈0 ⇒ the smoothed display (no added still-face shimmer).
    let kpos = Self.selfConsistentBase ? s.kalmanXy : nil
    var base = oneEuro
    if let kp = kpos {
      var meanSpeed: Float = 0
      for a in Self.predAnchors {
        meanSpeed += (v[2 * a] * v[2 * a] + v[2 * a + 1] * v[2 * a + 1]).squareRoot()
      }
      meanSpeed /= Float(Self.predAnchors.count)
      let disp = meanSpeed * (s.intervalMs / 1000.0)
      let w = min(max(disp / (Self.restBlendFrac * fw), 0), 1)
      var i = 0
      while i < n { base[i] = oneEuro[i] + (kp[i] - oneEuro[i]) * w; i += 1 }
    }

    func predCh(_ i: Int) -> Float {
      var p = base[i] + v[i] * dt
      if let a = acc {
        var t = 0.5 * aGain * a[i] * dt * dt
        // (WS2.4) The second-order term may modulate but never dominate the linear
        // prediction: cap it to |v·dt| as well as the accel budget, so a stale accel
        // can't reverse the direction of travel or fling a resting face.
        let vLim = abs(v[i] * dt)
        let lim = min(accLim, vLim)
        if t > lim { t = lim } else if t < -lim { t = -lim }
        p += t
      }
      return p
    }

    // (#2/#8) Rigid + residual prediction. Fit ONE 2D similarity transform from the stable
    // anchor base positions to their full per-channel prediction, apply it to ALL landmarks
    // (rigid head motion bounded by the smoothed fit, not per-landmark clamped → no shear),
    // then add a tightly-capped per-landmark residual so blinks/jaw/brows still animate.
    var rigidOk = false
    var acx: Float = 0, acy: Float = 0, bcx: Float = 0, bcy: Float = 0
    var cosTs: Float = 1, sinTs: Float = 0
    if Self.rigidPredict {
      let k = Float(Self.predAnchors.count)
      for a in Self.predAnchors {
        acx += base[2 * a]; acy += base[2 * a + 1]
        bcx += predCh(2 * a); bcy += predCh(2 * a + 1)
      }
      acx /= k; acy /= k; bcx /= k; bcy /= k
      var sDot: Float = 0, sCross: Float = 0, normA: Float = 0
      for a in Self.predAnchors {
        let adx = base[2 * a] - acx, ady = base[2 * a + 1] - acy
        let bdx = predCh(2 * a) - bcx, bdy = predCh(2 * a + 1) - bcy
        sDot += adx * bdx + ady * bdy
        sCross += adx * bdy - ady * bdx
        normA += adx * adx + ady * ady
      }
      if normA > 1e-9 {
        let scale = (sDot * sDot + sCross * sCross).squareRoot() / normA
        if scale >= 0.7 && scale <= 1.4 {
          let theta = atan2(sCross, sDot)
          cosTs = cos(theta) * scale; sinTs = sin(theta) * scale
          rigidOk = true
        }
      }
    }

    var out = oneEuro // copy-on-write; first write below detaches it
    if rigidOk {
      let resCap = Self.residCapFrac * fw
      var i = 0
      while i < n {
        let dx = base[i] - acx, dy = base[i + 1] - acy
        let rx = bcx + cosTs * dx - sinTs * dy
        let ry = bcy + sinTs * dx + cosTs * dy
        var resX = predCh(i) - rx, resY = predCh(i + 1) - ry
        if resX > resCap { resX = resCap } else if resX < -resCap { resX = -resCap }
        if resY > resCap { resY = resCap } else if resY < -resCap { resY = -resCap }
        out[i] = clampOff(rx + resX, base[i], maxOff)
        out[i + 1] = clampOff(ry + resY, base[i + 1], maxOff)
        i += 2
      }
    } else {
      var i = 0
      while i < n { out[i] = clampOff(predCh(i), base[i], maxOff); i += 1 }
    }
    return Snapshot(xy: out, count: s.count, rotationDegrees: s.rotationDegrees,
                    detectTsMs: s.detectTsMs, velocity: v, kalmanXy: s.kalmanXy, accel: s.accel,
                    intervalMs: s.intervalMs,
                    blinkLeft: s.blinkLeft, blinkRight: s.blinkRight,
                    jawOpen: s.jawOpen, hasBlend: s.hasBlend, confidence: s.confidence,
                    headYaw: s.headYaw, headPitch: s.headPitch, headRoll: s.headRoll, hasPose: s.hasPose)
  }

  /// Clamp `p` to within ±`maxOff` of `center` (the per-landmark safety backstop).
  private func clampOff(_ p: Float, _ center: Float, _ maxOff: Float) -> Float {
    let lo = center - maxOff, hi = center + maxOff
    return p < lo ? lo : (p > hi ? hi : p)
  }

  /// Decomposes the COLUMN-MAJOR 4×4 facial transform (`m` = 16-float buffer) into
  /// head (yaw, pitch, roll) degrees. Columns carry MediaPipe's baked-in uniform
  /// scale, so each rotation column is normalized before the Tait-Bryan extraction
  /// (Y-up/X-right/Z-out). Signs are convention/mirroring-dependent; downstream uses
  /// magnitudes only. Returns nil on a degenerate (zero-scale) matrix.
  private static func decomposePose(_ m: UnsafeMutablePointer<Float>) -> (Float, Float, Float)? {
    let sx = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).squareRoot()
    let sy = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).squareRoot()
    let sz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).squareRoot()
    if sx < 1e-6 || sy < 1e-6 || sz < 1e-6 { return nil }
    let r00 = m[0] / sx, r10 = m[1] / sx, r20 = m[2] / sx
    let r11 = m[5] / sy
    let r02 = m[8] / sz, r12 = m[9] / sz, r22 = m[10] / sz
    let deg = Float(180.0 / Double.pi)
    let pitch = asin(max(-1, min(1, -r12))) * deg
    let yaw: Float
    let roll: Float
    if abs(r12) < 0.999999 {
      yaw = atan2(r02, r22) * deg
      roll = atan2(r10, r11) * deg
    } else {
      yaw = atan2(-r20, r00) * deg
      roll = 0
    }
    // Sign convention (0.2): device-validation item; default +1 leaves it unchanged.
    return (yawSign * yaw, pitchSign * pitch, rollSign * roll)
  }

  /// True while a detection is in flight, so the caller can skip dispatching a
  /// new one (and avoid the BGRA conversion that feeds it).
  public func isBusy() -> Bool {
    lock.lock(); defer { lock.unlock() }
    return inFlight
  }

  /// True once a landmarker exists. Otherwise kicks off the background build and returns false, so the
  /// caller can skip the (~20ms) detection-buffer conversion instead of doing it every frame for nothing
  /// while the model / GPU delegate is still loading.
  public func readyOrWarm() -> Bool {
    lock.lock(); defer { lock.unlock() }
    maybeRebuildLocked()
    return ensureOrWarmLocked() != nil
  }

  // (WS5) One-shot landmarker rebuild request: consumed at the next detect so a
  // preferGpu change takes effect without tearing the provider down.
  private var rebuildRequested = false
  public func requestRebuild() {
    lock.lock(); rebuildRequested = true; lock.unlock()
  }
  // GPU auto-fallback state (under `lock`): consecutive in-inference errors and the
  // CPU-only latch ensureLocked honors after gpuErrorFallbackN of them — the
  // create-time fallback can't catch drivers/Metal paths that create fine but fail at
  // runtime. Session-permanent once latched. MIRROR Android.
  private var gpuErrorStreak = 0
  private var forceCpu = false
  private static let gpuErrorFallbackN = 3

  /// (WS5) Diagnostics snapshot for the debug channel (loose map → Dart).
  public func debugInfo() -> [String: Any] {
    lock.lock(); defer { lock.unlock() }
    return [
      "delegate": activeDelegate,
      "avgLatencyMs": Double(avgLatencyMs),
      // A.1 sync-mode telemetry (device gate): active mode, sync inference EMA,
      // the auto-fallback latch, and the snapshot age at the last draw.
      "syncActive": builtSync && landmarker != nil,
      "syncInferMs": Double(syncInferMs),
      "syncFellBack": syncLatchedOff,
      "landmarkAgeMs": Double(lastDrawAgeMs),
      "syncDetectLong": syncDetectLong,
      "syncDetectShort": syncDetectMinShort,
      "hasPose": latest?.hasPose ?? false,
      "yaw": Double(latest?.headYaw ?? 0),
      "pitch": Double(latest?.headPitch ?? 0),
      "roll": Double(latest?.headRoll ?? 0),
      "geoYaw": Double(geoYawLast),
      "geoPitch": Double(geoPitchLast),
      "yawSign": Double(yawSignRt),
      "pitchSign": Double(pitchSignRt),
      "yawLocked": yawSignLocked,
      "pitchLocked": pitchSignLocked,
      "confidence": Double(latest?.confidence ?? 0),
      "tracking": latest != nil,
    ]
  }

  /// A.1: whether the CURRENT landmarker instance runs synchronous VIDEO mode.
  public func syncActive() -> Bool {
    lock.lock(); defer { lock.unlock() }
    return builtSync && landmarker != nil
  }

  /// A.1: resolved sync policy — force flags win; auto = tier-allowed and not
  /// latched off by the budget guard. The processor consults this per frame to
  /// pick the dispatch path; maybeRebuildLocked converges the built instance to it.
  public func syncDesired() -> Bool {
    lock.lock(); defer { lock.unlock() }
    return syncDesiredLocked()
  }

  private func syncDesiredLocked() -> Bool {
    switch Self.syncMode {
    case 1: return true
    case 2: return false
    default: return syncAllowed && !syncLatchedOff
    }
  }

  /// GPU-latch retry (must hold `lock`): after the backoff window, un-latch
  /// `forceCpu` so ensureLocked attempts the GPU delegate again — a cold-start
  /// shader-compile error streak must not cost the session GPU inference (and
  /// with it, sync tracking). The error streak re-latches if it recurs.
  private func maybeRetryGpuLocked(_ timestampMs: Int) {
    if forceCpu && Self.preferGpu && gpuRetryAtTs > 0 && timestampMs >= gpuRetryAtTs {
      forceCpu = false
      gpuErrorStreak = 0
      rebuildRequested = true
      utdLog("[UtdVideoFx] FaceLandmarks: retrying GPU delegate after backoff")
    }
  }

  /// Arm the GPU-latch retry window (call wherever `forceCpu` latches; `lock` held).
  private func armGpuRetryLocked() {
    gpuRetryAtTs = prevTs + gpuRetryBackoffMs
    gpuRetryBackoffMs = min(gpuRetryBackoffMs * 2, Self.gpuRetryMaxMs)
  }

  /// (WS5/A.1) Must be called with `lock` held. Consumes a pending rebuild request
  /// OR a running-mode mismatch before ensureLocked, so delegate flips and
  /// Apply the current rung (detect-input long side + short-side floor) and restart
  /// the budget clocks — each rung re-measures from scratch. Caller holds `lock`.
  private func applySyncRungLocked() {
    syncDetectLong = Self.syncDetectSteps[syncDetectStep]
    syncDetectMinShort = Self.syncDetectMinShorts[syncDetectStep]
    resetSyncBudgetClocksLocked()
  }

  private func resetSyncBudgetClocksLocked() {
    syncInferMs = 0
    syncOverStreak = 0
    syncUnderStreak = 0
    syncEmaOverSinceMs = 0
  }

  /// sync-policy changes relaunch the landmarker here (never mid-flight; the
  /// running mode is baked at create time).
  private func maybeRebuildLocked() {
    let modeMismatch = landmarker != nil && builtSync != syncDesiredLocked()
    if (rebuildRequested || modeMismatch) && !inFlight {
      rebuildRequested = false
      landmarker = nil
      failed = false
    }
  }

  /// A.1 frame-exact detection: run the landmarker SYNCHRONOUSLY (VIDEO mode) on the
  /// capture thread and publish the result before returning, so the caller's draw
  /// pass composites THIS frame with its own landmarks (zero structural trail).
  /// Returns false when it cannot run sync (no model / init failure / provider built
  /// async) — the caller should fall back to the async `detect`. An inference throw
  /// counts as a miss (published through the same path) and still returns true.
  ///
  /// Budget guard: a per-frame inference wall time above `syncMaxMs` for
  /// `syncFallbackN` consecutive frames latches `syncLatchedOff` (unless sync is
  /// forced) — maybeRebuildLocked then swaps back to async on the next frame.
  public func detectSync(_ pixelBuffer: CVPixelBuffer,
                         timestampMs: Int,
                         orientation: UIImage.Orientation,
                         rotationDegrees: Int) -> Bool {
    lock.lock()
    if closed { lock.unlock(); return false }
    maybeRetryGpuLocked(timestampMs)
    maybeRebuildLocked()
    guard let lm = ensureOrWarmLocked(), builtSync else { lock.unlock(); return false }
    lastRotation = rotationDegrees
    let iv = timestampMs - prevTs
    if prevTs != 0 && iv >= 1 && iv <= 500 {
      avgIntervalMs = avgIntervalMs * 0.8 + Float(iv) * 0.2
    }
    prevTs = timestampMs
    dispatchNanos = 0 // the async dispatch→result probe is meaningless in sync mode
    lock.unlock()
    // Inference runs OUTSIDE the lock (5-15ms) so platform-thread readers
    // (debugInfo/requestRebuild) can't stall on it; in sync mode the capture thread
    // is the only detect caller, so provider state can't change underneath us.
    var result: FaceLandmarkerResult?
    var inferError: Error?
    let t0 = DispatchTime.now().uptimeNanoseconds
    do {
      let image = try MPImage(pixelBuffer: pixelBuffer, orientation: orientation)
      result = try lm.detect(videoFrame: image, timestampInMilliseconds: timestampMs)
    } catch {
      inferError = error
      utdLog("[UtdVideoFx] FaceLandmarks.detectSync failed: \(error)")
    }
    let ms = Float(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    lock.lock()
    lastSyncMs = ms
    syncInferMs = syncInferMs <= 0 ? ms : syncInferMs * 0.85 + ms * 0.15
    if ms > Self.syncMaxMs { syncOverStreak += 1 } else { syncOverStreak = 0 }
    // A capture gap must not let the wall-clock EMA trip fire on stale evidence
    // (review fix): the clock demands ~3 SUSTAINED seconds of over-budget
    // frames, but timestamps jump across app-background/camera pauses — the
    // first slow resume frame would otherwise trip it with ~2 frames of real
    // evidence. MIRROR Android.
    if iv > Self.syncGapResetMs { syncEmaOverSinceMs = 0 }
    // Sustained-EMA clock (MIRROR Android): a bimodal-latency device (e.g. 13/17ms
    // alternation) never accumulates syncFallbackN CONSECUTIVE over-budget frames
    // yet holds a >budget average forever — it must trip the same ladder.
    if syncInferMs > Self.syncMaxMs {
      if syncEmaOverSinceMs == 0 { syncEmaOverSinceMs = timestampMs }
    } else {
      syncEmaOverSinceMs = 0
    }
    let overTrip = syncOverStreak >= Self.syncFallbackN ||
      (syncEmaOverSinceMs != 0 && timestampMs - syncEmaOverSinceMs >= Self.syncEmaTripMs)
    if overTrip && Self.syncMode != 1 && !syncLatchedOff {
      if syncDetectStep < Self.syncDetectSteps.count - 1 {
        // Promote-failure backoff (review fix): rung 0 keeps the legacy integer
        // decimation, so the rung-1→0 input-area jump is 2.6-4× at VGA/720p (vs
        // the ≤1.6× the 0.6× hysteresis assumes) — a device could promote, blow
        // the budget, demote, and repeat every ~13s forever. A demote this soon
        // after a promote doubles the under-streak the next attempt needs
        // (capped ×16), so the oscillation decays. MIRROR Android.
        if lastPromoteTs != 0 && timestampMs - lastPromoteTs < Self.promoteFailWindowMs {
          promoteBackoff = min(promoteBackoff * 2, 16)
        }
        // First lever: shrink the detector input a rung and re-measure —
        // cheaper inference instead of surrendering frame-exactness.
        syncDetectStep += 1
        applySyncRungLocked()
        utdLog("[UtdVideoFx] FaceLandmarks: sync over budget → shrinking detect input to \(syncDetectLong)px (short ≥ \(syncDetectMinShort)px)")
      } else {
        // Last resort: latch async, retry later with doubling backoff. The rung
        // SURVIVES the latch (rung memory): the retry resumes at the last input
        // size that was in play instead of re-burning the whole 384→320→256 walk
        // (~9s of over-budget frames) to re-discover what the session measured.
        syncLatchedOff = true
        let retryS = syncRetryBackoffMs / 1000
        syncRetryAtMs = timestampMs + syncRetryBackoffMs
        syncRetryBackoffMs = min(syncRetryBackoffMs * 2, Self.syncRetryMaxMs)
        utdLog(String(format: "[UtdVideoFx] FaceLandmarks: sync inference over %.0fms at minimum input (streak %d, EMA %.1fms) → async fallback (retry in %ds)",
                      Self.syncMaxMs, syncOverStreak, syncInferMs, retryS))
        resetSyncBudgetClocksLocked()
      }
    } else if syncDetectStep > 0 && !syncLatchedOff && syncInferMs > 0 && syncInferMs < Self.syncPromoteMs {
      // Step BACK UP after sustained headroom — a transient thermal spike must not
      // pin a healthy device at 256px for the whole session. The 0.6× threshold is
      // the hysteresis: promoting one rung costs ≲1.6× the inference, so
      // comfortably-under stays under after the promote.
      syncUnderStreak += 1
      if syncUnderStreak >= Self.syncPromoteN * promoteBackoff {
        syncDetectStep -= 1
        applySyncRungLocked()
        lastPromoteTs = timestampMs
        utdLog("[UtdVideoFx] FaceLandmarks: sync headroom sustained → restoring detect input to \(syncDetectLong)px")
      }
    } else {
      syncUnderStreak = 0
    }
    lock.unlock()
    // Publish through the exact same path the async delegate uses (single publish
    // code path — GPU error streak, miss/coast, snapshot build). inFlight is a
    // harmless no-op here (never set on the sync path).
    self.faceLandmarker(lm, didFinishDetection: result,
                        timestampInMilliseconds: timestampMs, error: inferError)
    return true
  }

  /// Dispatch async detection on [pixelBuffer], detecting on the image rotated
  /// upright by [orientation] (which corresponds to [rotationDegrees]).
  public func detect(_ pixelBuffer: CVPixelBuffer,
                     timestampMs: Int,
                     orientation: UIImage.Orientation,
                     rotationDegrees: Int) {
    lock.lock()
    if closed || inFlight { lock.unlock(); return }
    // Latch retry: after the backoff window, give sync another chance (the
    // stall may have been transient — thermal spike, cold GPU shaders).
    if syncLatchedOff && Self.syncMode == 0 && syncAllowed && timestampMs >= syncRetryAtMs {
      syncLatchedOff = false
      resetSyncBudgetClocksLocked() // stale over-budget EMA must not insta-relatch
      utdLog("[UtdVideoFx] FaceLandmarks: retrying sync mode after backoff")
    }
    maybeRetryGpuLocked(timestampMs)
    maybeRebuildLocked()
    guard let lm = ensureOrWarmLocked(), !builtSync else {
      // Built sync (policy flipped mid-frame) — the sync path owns dispatch.
      lock.unlock()
      return
    }
    inFlight = true
    lastRotation = rotationDegrees
    // Interval EMA measured at DISPATCH (review fix): Android updates avgIntervalMs
    // per detect cycle regardless of hit/miss; measuring at hit-results only made
    // the horizon math diverge after any miss. MIRROR of FaceLandmarks.kt.
    let iv = timestampMs - prevTs
    if prevTs != 0 && iv >= 1 && iv <= 500 {
      avgIntervalMs = avgIntervalMs * 0.8 + Float(iv) * 0.2
    }
    prevTs = timestampMs
    dispatchNanos = DispatchTime.now().uptimeNanoseconds // 1.4 latency A/B
    lock.unlock()
    do {
      let image = try MPImage(pixelBuffer: pixelBuffer, orientation: orientation)
      try lm.detectAsync(image: image, timestampInMilliseconds: timestampMs)
    } catch {
      lock.lock(); inFlight = false; lock.unlock()
      utdLog("[UtdVideoFx] FaceLandmarks.detect failed: \(error)")
    }
  }

  private var warming = false

  /// Non-blocking variant for the CAPTURE thread. Creating a FaceLandmarker (model load + GPU delegate
  /// shader compile) takes seconds; doing it inline froze the camera for that long right after the
  /// first face effect (live-stream start prewarm / first filter apply). Here the build runs on a
  /// background queue WITHOUT holding `lock`, and until it lands this returns nil, so the frame is
  /// passed through (the previous landmarks keep being extrapolated). Must be called with `lock` held.
  private func ensureOrWarmLocked() -> FaceLandmarker? {
    if let lm = landmarker { return lm }
    if closed || failed || warming { return nil }
    guard let path = modelAssetPath else { return nil }
    warming = true
    let sync = syncDesiredLocked()
    let tryGpu = Self.preferGpu && !forceCpu
    DispatchQueue.global(qos: .userInitiated).async { [weak self] in
      guard let self = self else { return }
      var built: FaceLandmarker?
      var extras = false
      var delegate = "CPU"
      let attempts: [(Delegate, Bool)] = (tryGpu ? [(.GPU, true), (.GPU, false)] : []) + [(.CPU, true), (.CPU, false)]
      for (d, withExtras) in attempts {
        if let lm = self.makeLandmarker(path, d, withExtras: withExtras, sync: sync) {
          built = lm; extras = withExtras; delegate = d == .GPU ? "GPU" : "CPU"; break
        }
      }
      self.lock.lock()
      self.warming = false
      if let lm = built, !self.closed, self.landmarker == nil {
        self.landmarker = lm
        self.builtSync = sync
        self.blendAvailable = extras
        self.poseAvailable = extras
        self.activeDelegate = delegate
      } else if built == nil {
        self.failed = true
        if !self.loggedInitError {
          self.loggedInitError = true
          utdLog("[UtdVideoFx] FaceLandmarker init failed → eye/makeup/accessories disabled")
        }
      }
      self.lock.unlock()
    }
    return nil
  }

  /// Lock-free landmarker construction (pure: touches no provider state).
  private func makeLandmarker(_ path: String, _ delegate: Delegate, withExtras: Bool, sync: Bool) -> FaceLandmarker? {
    do {
      let options = FaceLandmarkerOptions()
      options.baseOptions.modelAssetPath = path
      options.baseOptions.delegate = delegate
      options.runningMode = sync ? .video : .liveStream
      options.numFaces = 1
      options.minFaceDetectionConfidence = Self.minFaceDetectionConfidence
      options.minFacePresenceConfidence = Self.minFacePresenceConfidence
      options.minTrackingConfidence = Self.minTrackingConfidence
      options.outputFaceBlendshapes = withExtras
      options.outputFacialTransformationMatrixes = withExtras
      if !sync { options.faceLandmarkerLiveStreamDelegate = self }
      let lm = try FaceLandmarker(options: options)
      utdLog("[UtdVideoFx] FaceLandmarker created async (\(delegate == .GPU ? "GPU" : "CPU"), \(sync ? "video" : "liveStream"), extras=\(withExtras))")
      return lm
    } catch {
      utdLog("[UtdVideoFx] FaceLandmarker create failed (delegate=\(delegate == .GPU ? "GPU" : "CPU"), extras=\(withExtras), sync=\(sync)): \(error)")
      return nil
    }
  }

  /// Must be called with [lock] held.
  private func ensureLocked() -> FaceLandmarker? {
    if let lm = landmarker { return lm }
    if closed || failed { return nil }
    guard let path = modelAssetPath else { return nil }
    // Delegate preference (1.4): with preferGpu (default since v0.8.2), try the GPU
    // delegate first and fall back to CPU on create failure — or skip GPU entirely once
    // the in-inference error streak latched forceCpu. Within each, prefer the extras
    // (blendshapes + transform matrix); if a model can't emit them, retry without so we
    // never lose the core landmarks just because an extra output is unavailable.
    let sync = syncDesiredLocked() // A.1: running mode is baked at create time
    if Self.preferGpu && !forceCpu {
      if let lm = buildLocked(path, .GPU, withExtras: true, sync: sync) { blendAvailable = true; poseAvailable = true; activeDelegate = "GPU"; return lm }
      if let lm = buildLocked(path, .GPU, withExtras: false, sync: sync) { blendAvailable = false; poseAvailable = false; activeDelegate = "GPU"; return lm }
    }
    if let lm = buildLocked(path, .CPU, withExtras: true, sync: sync) { blendAvailable = true; poseAvailable = true; activeDelegate = "CPU"; return lm }
    if let lm = buildLocked(path, .CPU, withExtras: false, sync: sync) { blendAvailable = false; poseAvailable = false; activeDelegate = "CPU"; return lm }
    failed = true
    if !loggedInitError {
      loggedInitError = true
      utdLog("[UtdVideoFx] FaceLandmarker init failed → eye/makeup/accessories disabled")
    }
    return nil
  }

  private func buildLocked(_ path: String, _ delegate: Delegate, withExtras: Bool, sync: Bool) -> FaceLandmarker? {
    do {
      let options = FaceLandmarkerOptions()
      options.baseOptions.modelAssetPath = path
      options.baseOptions.delegate = delegate
      // A.1: .video = synchronous frame-exact (result returned to the caller on the
      // capture thread); .liveStream = async delegate. The live-stream delegate is
      // only legal in liveStream mode, so it's attached conditionally below.
      options.runningMode = sync ? .video : .liveStream
      options.numFaces = 1
      // Confidence thresholds (0.3): explicit (were defaults) + tunable. See constants.
      options.minFaceDetectionConfidence = Self.minFaceDetectionConfidence
      options.minFacePresenceConfidence = Self.minFacePresenceConfidence
      options.minTrackingConfidence = Self.minTrackingConfidence
      options.outputFaceBlendshapes = withExtras
      options.outputFacialTransformationMatrixes = withExtras
      if !sync { options.faceLandmarkerLiveStreamDelegate = self }
      let lm = try FaceLandmarker(options: options)
      landmarker = lm
      builtSync = sync
      utdLog("[UtdVideoFx] FaceLandmarker created (\(delegate == .GPU ? "GPU" : "CPU"), \(sync ? "video" : "liveStream"), extras=\(withExtras)) model=\(path)")
      return lm
    } catch {
      utdLog("[UtdVideoFx] FaceLandmarker create failed (delegate=\(delegate == .GPU ? "GPU" : "CPU"), extras=\(withExtras), sync=\(sync)): \(error)")
      return nil
    }
  }

  // MARK: - FaceLandmarkerLiveStreamDelegate

  public func faceLandmarker(_ faceLandmarker: FaceLandmarker,
                            didFinishDetection result: FaceLandmarkerResult?,
                            timestampInMilliseconds: Int,
                            error: Error?) {
    lock.lock(); defer { lock.unlock() }
    inFlight = false
    if closed { return }
    // GPU auto-fallback: a streak of in-inference errors on the GPU delegate latches
    // CPU-only + rebuilds (a no-face frame is NOT an error and doesn't count).
    if error != nil {
      if activeDelegate == "GPU", !forceCpu {
        gpuErrorStreak += 1
        if gpuErrorStreak >= Self.gpuErrorFallbackN {
          forceCpu = true
          armGpuRetryLocked()
          rebuildRequested = true
          utdLog("[UtdVideoFx] FaceLandmarker: \(gpuErrorStreak) consecutive GPU inference errors → rebuilding on CPU")
        }
      }
    } else {
      gpuErrorStreak = 0 // any error-free inference breaks the streak (== Android onResult)
    }
    if Self.debugLatency && dispatchNanos != 0 {
      let ms = Float(DispatchTime.now().uptimeNanoseconds - dispatchNanos) / 1e6
      avgLatencyMs = avgLatencyMs <= 0 ? ms : avgLatencyMs * 0.9 + ms * 0.1
      latencyLogCount += 1
      if latencyLogCount % 30 == 0 {
        utdLog(String(format: "[UtdVideoFx] FaceLandmarker latency ~%.1fms", avgLatencyMs) + " delegate=\(activeDelegate)")
      }
    }
    if let face = result?.faceLandmarks.first, face.count >= Self.landmarkCount {
      let n = Self.landmarkCount
      var xy = [Float](repeating: 0, count: 2 * n)
      for i in 0..<n {
        xy[2 * i] = face[i].x
        xy[2 * i + 1] = face[i].y
      }
      // (WS2.2) Size-scaled One-Euro cutoff: normalized-unit landmark jitter and motion
      // amplitude both scale with the face's apparent size, so a fixed minCutoff
      // over-smooths a near face (lag) and under-smooths a far one (shimmer). Measured
      // on the raw landmarks before any filtering touches them.
      let cutoffScale = Self.sizeScaledCutoff
        ? Self.oneEuroCutoffScale(abs(xy[2 * 234] - xy[2 * 454])) : 1
      // A.2 (makeup rework): in sync mode run One-Euro under MediaPipe's production
      // convention — beta 80 on face-bbox-normalized values with a FLAT minCutoff
      // (the legacy beta=10 unnormalized is ~30× less velocity-responsive → motion
      // lag). The async fallback keeps the legacy tuning (no regression). Measured
      // on the raw landmarks, like cutoffScale above. MIRROR Android.
      var objectSize: Float = 0
      if Self.oneEuroNorm && builtSync {
        var minX = Float.greatestFiniteMagnitude; var maxX = -Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude; var maxY = -Float.greatestFiniteMagnitude
        var k = 0
        while k < 2 * n {
          let px = xy[k]; let py = xy[k + 1]
          if px < minX { minX = px }
          if px > maxX { maxX = px }
          if py < minY { minY = py }
          if py > maxY { maxY = py }
          k += 2
        }
        objectSize = max(maxX - minX, maxY - minY)
      }
      // Constant-velocity Kalman (1.2) gates raw landmark outliers + yields a robust
      // velocity; One-Euro then smooths the gated posterior in place for display.
      let tSec = Double(timestampInMilliseconds) / 1000.0
      if Self.kalmanGate { kalman.filter(&xy, tSec: tSec) }
      // Capture the near-raw Kalman posterior for predicted()'s self-consistent base BEFORE
      // One-Euro lags the displayed xy (One-Euro owns display smoothing only).
      let kpos: [Float]? = (Self.selfConsistentBase && Self.kalmanGate) ? kalman.position() : nil
      smoother.filter(&xy, tSec: tSec, cutoffScale: cutoffScale, objectSize: objectSize)
      // Damped per-channel acceleration: finite-difference of the Kalman velocity vs the
      // previous detection's, EMA-smoothed (raw v-differences are noisy). dt is the EMA
      // detection interval (robust vs per-frame jitter). nil on the first detection. Feeds
      // predicted()'s ½·a·dt² term. Callback thread (under lock).
      let vel = Self.kalmanGate ? kalman.velocity() : smoother.velocity()
      var accelOut: [Float]? = nil
      if Self.accelPredict {
        let nCh = 2 * n
        let dtDet = min(max(avgIntervalMs / 1000.0, 0.005), 0.2)
        if accelStarted {
          var j = 0
          while j < nCh {
            // (WS2.4) Direction-reversal damping: a velocity sign flip means the
            // accumulated acceleration now points the wrong way — decay it hard before
            // folding in the new sample so the ½·a·dt² term can't overshoot the
            // turn-around. No-op while motion keeps its direction.
            if vel[j] * vPrev[j] < 0 { accEma[j] *= Self.reversalDamp }
            let a = (vel[j] - vPrev[j]) / dtDet
            accEma[j] = accEma[j] * (1 - Self.alphaA) + a * Self.alphaA
            j += 1
          }
          accelOut = accEma
        } else {
          accelStarted = true
        }
        vPrev = vel
      }
      // Blendshape blink/jaw gates (smoother than landmark EAR). eyeBlink* is
      // 0 (open) → 1 (closed); "Left"/"Right" are the SUBJECT's eyes, mapped to the
      // iris-468 (subject right) / iris-473 (subject left) draw groups in FaceEffects.
      var blL: Float = 0, blR: Float = 0, jaw: Float = 0, hasBlend = false
      if blendAvailable, let bs = result?.faceBlendshapes.first {
        hasBlend = true
        for cat in bs.categories {
          guard let name = cat.categoryName else { continue }
          if name == "eyeBlinkLeft" { blL = cat.score }
          else if name == "eyeBlinkRight" { blR = cat.score }
          else if name == "jawOpen" { jaw = cat.score }
        }
      }
      // Head pose from the facial transformation matrix. NOTE: read the raw data
      // pointer (column-major) — MPPTransformMatrix.value(atRow:column:) is bugged
      // (row-major indexing over a column-major buffer → returns the transpose).
      var yaw: Float = 0, pitch: Float = 0, roll: Float = 0, hasPose = false
      if poseAvailable, let mtx = result?.facialTransformationMatrixes.first {
        if let p = Self.decomposePose(mtx.data) { yaw = p.0; pitch = p.1; roll = p.2; hasPose = true }
      }
      if hasPose {
        // (WS2.3) Geometric roll: the in-plane tilt IS the temple-line angle in landmark
        // space, so it replaces the matrix roll whose sign convention depends on the
        // camera mirroring — by construction sign-consistent with the coordinates
        // FaceEffects draws in.
        if Self.geoRollEnabled {
          roll = Self.geoRollDeg(xy[2 * 234], xy[2 * 234 + 1], xy[2 * 454], xy[2 * 454 + 1])
        }
        // (WS2.3) Yaw/pitch sign auto-lock: correlate the matrix sign against a
        // landmark-geometric proxy and lock the runtime multiplier once decisive, making
        // the signed pose consistent with landmark space on every device.
        if Self.autoSignLock { updateSignLock(xy, yaw: yaw, pitch: pitch) }
      } else {
        // No transform matrix (the no-extras landmarker build, or the budget ladder having
        // dropped the extras): `hasPose` would stay false and SIX consumers in FaceEffects
        // would silently go dead — the worst being the extreme-angle fade that pulls makeup
        // off a profile where the landmark masks no longer mean anything. Yaw and roll do
        // not need the matrix; both come from the landmarks exactly (see `geoYawDeg`).
        // Pitch does: a geometric pitch needs a per-subject neutral only the matrix can
        // teach, so it stays 0 and its fade stays inactive rather than fading makeup off a
        // level head. MIRROR Android FaceLandmarks.
        yaw = Self.geoYawDeg(xy)
        pitch = 0
        roll = Self.geoRollDeg(xy[2 * 234], xy[2 * 234 + 1], xy[2 * 454], xy[2 * 454 + 1])
        geoYawLast = yaw
        hasPose = true
        // Geometric yaw is already in landmark space — the matrix sign lock must not re-sign it.
        yawSignRt = 1
        pitchSignRt = 1
      }
      // Sign-validation log (0.2): flip `debugPose` on, turn your head, read the signs
      // (RAW matrix values, with the locked multiplier shown separately — MIRROR of the
      // Android log so the bake procedure reads identically on both platforms), then
      // bake the static signs. Logged BEFORE the runtime multipliers apply.
      if Self.debugPose && hasPose {
        utdLog(String(format: "[UtdVideoFx] pose yaw=%.1f (geo %.3f lock %.0f) pitch=%.1f (geo %.3f lock %.0f) roll=%.1f",
                      yaw, geoYawLast, yawSignRt, pitch, geoPitchLast, pitchSignRt, roll))
      }
      if hasPose {
        yaw *= yawSignRt
        pitch *= pitchSignRt
      }
      // (WS2.1) Re-acquire blend: after a coast ends, morph the published landmarks from
      // the last coast pose back onto the fresh track over reacqBlendN detections instead
      // of popping. A genuine subject jump (fresh pose far from the coast pose) snaps
      // immediately — blending would smear across the frame. Only the published copy is
      // blended; the Kalman/One-Euro state stays fresh.
      if Self.coastGlide {
        if missCount > 0, let cxy = coastXy {
          var dist: Float = 0
          for a in Self.predAnchors {
            let dx = xy[2 * a] - cxy[2 * a], dy = xy[2 * a + 1] - cxy[2 * a + 1]
            dist += (dx * dx + dy * dy).squareRoot()
          }
          dist /= Float(Self.predAnchors.count)
          let fwNew = abs(xy[2 * 234] - xy[2 * 454])
          let snapDist = Self.reacqSnapFrac * (fwNew > 1e-4 ? fwNew : 0.25)
          reacquireLeft = dist > snapDist ? 0 : Self.reacqBlendN
        }
        if reacquireLeft > 0, let cxy = coastXy {
          let w = Float(reacquireLeft) / Float(Self.reacqBlendN + 1)
          var i = 0
          while i < xy.count { xy[i] += (cxy[i] - xy[i]) * w; i += 1 }
          reacquireLeft -= 1
          if reacquireLeft == 0 { clearCoastLocked() }
        } else if missCount > 0 {
          clearCoastLocked()
        }
      } else if missCount > 0 || reacquireLeft > 0 || coastXy != nil {
        // (Review fix) coastGlide flipped off mid-coast: drop stranded state so a
        // later re-enable can't glide/blend from an arbitrarily old pose.
        clearCoastLocked()
      }
      // Batch D: speed-adaptive EMA on the published pose/blendshape scalars
      // (poseSmoothBase/K, blinkSmoothBase/K above). SEEDED raw on the first
      // detection after a miss/coast gap (missCount > 0 here until the reset
      // below) — pose must not be smoothed across a gap. Under `lock`.
      if poseSmSeeded && missCount == 0 {
        yaw = smoothChannel(yaw, poseSmPrev[0], Self.poseSmoothBase, Self.poseSmoothK)
        pitch = smoothChannel(pitch, poseSmPrev[1], Self.poseSmoothBase, Self.poseSmoothK)
        roll = smoothChannel(roll, poseSmPrev[2], Self.poseSmoothBase, Self.poseSmoothK)
        blL = smoothChannel(blL, poseSmPrev[3], Self.blinkSmoothBase, Self.blinkSmoothK)
        blR = smoothChannel(blR, poseSmPrev[4], Self.blinkSmoothBase, Self.blinkSmoothK)
        jaw = smoothChannel(jaw, poseSmPrev[5], Self.blinkSmoothBase, Self.blinkSmoothK)
      }
      poseSmPrev[0] = yaw; poseSmPrev[1] = pitch; poseSmPrev[2] = roll
      poseSmPrev[3] = blL; poseSmPrev[4] = blR; poseSmPrev[5] = jaw
      poseSmSeeded = true
      let snap = Snapshot(xy: xy, count: n, rotationDegrees: lastRotation,
                          detectTsMs: timestampInMilliseconds,
                          velocity: vel, kalmanXy: kpos, accel: accelOut,
                          intervalMs: avgIntervalMs,
                          blinkLeft: blL, blinkRight: blR, jawOpen: jaw, hasBlend: hasBlend,
                          confidence: 1,
                          headYaw: yaw, headPitch: pitch, headRoll: roll, hasPose: hasPose)
      latest = snap
      lastGood = snap
      missCount = 0
    } else {
      // Loss of track. Coast on the last good snapshot for a few cycles with a
      // fading confidence (overlays ease out) instead of snapping off for one
      // frame. Give up — and reset the smoother — only after maxCoast misses.
      guard var lg = lastGood else { latest = nil; return }
      missCount += 1
      if missCount >= Self.maxCoast {
        latest = nil
        lastGood = nil
        smoother.reset()
        kalman.reset()
        resetAccel()
        clearCoastLocked()
        poseSmSeeded = false // Batch D: next detection re-seeds the pose EMA raw
      } else {
        let cf = 1 - Float(missCount) / Float(Self.maxCoast)
        if Self.coastGlide, let lgV = lg.velocity {
          // (WS2.1) Velocity-glide: advance the published position along an exponentially
          // decaying velocity each miss cycle instead of freezing at the last-good pose.
          // Republishing an advanced ts keeps the dt predicted() sees at ≈1 interval, so
          // its maxDt horizon no longer freezes the overlay mid-coast. Total extra travel
          // is bounded by the decay sum (≈3.3 velocity-intervals at 0.7) AND clamped per
          // landmark to the same ±maxOffFrac·faceW budget predicted() enforces, measured
          // from the frozen last-good pose. Kalman posterior + accel are dropped — both are
          // stale without a fresh detection and would fight the glide.
          // A fresh loss (missCount==1) RE-SEEDS from lastGood, so a second loss
          // during the re-acquire blend can't glide from the previous coast's
          // stale pose (review fix; MIRROR of Android).
          if missCount == 1 || coastXy == nil {
            coastXy = lg.xy
            coastV = lgV
            coastBase = lg.xy
          }
          var cxy = coastXy!, cv = coastV!
          let cb = coastBase!
          let dtSec = lg.intervalMs / 1000
          let fw0 = abs(cb[2 * 234] - cb[2 * 454])
          let maxOff = Self.maxOffFrac * (fw0 > 1e-4 ? fw0 : 0.25)
          var i = 0
          while i < cxy.count {
            cxy[i] = clampOff(cxy[i] + cv[i] * dtSec, cb[i], maxOff)
            cv[i] *= Self.coastVDecay
            i += 1
          }
          coastXy = cxy
          coastV = cv
          latest = Snapshot(xy: cxy, count: lg.count, rotationDegrees: lg.rotationDegrees,
                            detectTsMs: lg.detectTsMs + Int(Float(missCount) * lg.intervalMs),
                            velocity: cv, kalmanXy: nil, accel: nil,
                            intervalMs: lg.intervalMs,
                            blinkLeft: lg.blinkLeft, blinkRight: lg.blinkRight,
                            jawOpen: lg.jawOpen, hasBlend: lg.hasBlend, confidence: cf,
                            headYaw: lg.headYaw, headPitch: lg.headPitch,
                            headRoll: lg.headRoll, hasPose: lg.hasPose)
        } else {
          lg.confidence = cf
          latest = lg
        }
      }
    }
  }

  /// (WS2.1) Drop the coast-glide + re-acquire state (full loss, blend done, or close).
  /// Must be called with `lock` held.
  private func clearCoastLocked() {
    coastXy = nil
    coastV = nil
    coastBase = nil
    reacquireLeft = 0
  }

  /// (WS2.3) Accumulate agreement between the matrix yaw/pitch sign and a landmark-
  /// geometric proxy; lock the runtime multiplier once the correlation is decisive.
  /// Locking to the GEOMETRIC convention makes the signed pose consistent with landmark
  /// space (what FaceEffects' gloss key-light + shimmer band consume) regardless of the
  /// camera mirroring that makes the raw matrix sign device-dependent. A noisy window
  /// (below the agreement bar) resets and tries again rather than locking a bad sign.
  /// Must be called with `lock` held. MIRROR of Android updateSignLock.
  private func updateSignLock(_ xy: [Float], yaw: Float, pitch: Float) {
    let fw = abs(xy[2 * 234] - xy[2 * 454])
    if fw <= 1e-4 { return }
    // Yaw proxy: nose-tip x offset from the temple midpoint — a head turn swings the
    // nose toward one temple in landmark space.
    let geoYaw = (xy[2 * 1] - 0.5 * (xy[2 * 234] + xy[2 * 454])) / fw
    geoYawLast = geoYaw
    if !yawSignLocked && abs(yaw) > Self.signMinDeg && abs(geoYaw) > Self.signMinProxy {
      yawCorr += (geoYaw > 0) == (yaw > 0) ? 1 : -1
      yawCorrN += 1
      if yawCorrN >= Self.signLockN {
        if Float(abs(yawCorr)) >= Self.signLockAgree * Float(yawCorrN) {
          yawSignRt = yawCorr > 0 ? 1 : -1
          yawSignLocked = true
          utdLog("[UtdVideoFx] pose yaw sign auto-locked: \(yawSignRt)")
        } else {
          yawCorr = 0; yawCorrN = 0
        }
      }
    }
    // Pitch proxy: nose-tip y offset below the temple midpoint relative to its neutral
    // EMA (learned while the matrix says the head is level).
    let noseRel = (xy[2 * 1 + 1] - 0.5 * (xy[2 * 234 + 1] + xy[2 * 454 + 1])) / fw
    if abs(pitch) < Self.signNeutralDeg {
      pitchNeutral = pitchNeutral.isNaN ? noseRel : pitchNeutral * 0.95 + noseRel * 0.05
    }
    if pitchNeutral.isNaN { return }
    let geoPitch = noseRel - pitchNeutral
    geoPitchLast = geoPitch
    if !pitchSignLocked && abs(pitch) > Self.signMinDeg && abs(geoPitch) > Self.signMinProxy {
      pitchCorr += (geoPitch > 0) == (pitch > 0) ? 1 : -1
      pitchCorrN += 1
      if pitchCorrN >= Self.signLockN {
        if Float(abs(pitchCorr)) >= Self.signLockAgree * Float(pitchCorrN) {
          pitchSignRt = pitchCorr > 0 ? 1 : -1
          pitchSignLocked = true
          utdLog("[UtdVideoFx] pose pitch sign auto-locked: \(pitchSignRt)")
        } else {
          pitchCorr = 0; pitchCorrN = 0
        }
      }
    }
  }

  /// Batch D speed-adaptive EMA step for one published pose/blendshape channel:
  /// alpha = min(1, base + |x − prev|·k); smoothed = prev + alpha·(x − prev).
  /// Under `lock`. MIRROR Android smoothChannel.
  private func smoothChannel(_ x: Float, _ prev: Float, _ base: Float, _ k: Float) -> Float {
    prev + min(1, base + abs(x - prev) * k) * (x - prev)
  }

  /// Drop the accel-estimator state so a re-acquired face doesn't inherit the pre-loss
  /// acceleration for a few frames (the ½·a·dt² term would otherwise glide the overlay along the
  /// stale direction at full confidence). Under `lock`. MIRROR of Android resetAccel.
  private func resetAccel() {
    accelStarted = false
    for i in 0..<accEma.count { accEma[i] = 0 }
    for i in 0..<vPrev.count { vPrev[i] = 0 }
  }

  public func close() {
    lock.lock()
    closed = true
    latest = nil
    lastGood = nil
    missCount = 0
    smoother.reset()
    kalman.reset()
    resetAccel()
    clearCoastLocked()
    poseSmSeeded = false // Batch D: pose EMA must not bridge a close/reopen
    landmarker = nil
    lock.unlock()
  }
}
