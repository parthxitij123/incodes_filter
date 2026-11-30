import Foundation
import CoreVideo
import UIKit
import MediaPipeTasksVision

/// (WS3.2) Async MediaPipe PoseLandmarker provider — 33 body landmarks, optional and
/// OFF by default (`EffectsState.poseTracking`). Structural mirror of `FaceLandmarks`:
/// LIVE_STREAM (never blocks the capture thread), drop-don't-queue `inFlight` gate,
/// permanent-fail latch, CPU delegate, Kalman outlier gate + One-Euro display
/// smoothing, and a short coast with fading confidence on track loss.
///
/// Deliberately simpler than the face provider: `predicted()` is per-channel `v·dt`
/// with a clamp only — no rigid fit (a body is articulated), no accel term. The
/// offset cap scales on the shoulder width |x11 − x12|. Pose-specific Kalman tuning
/// (limbs are faster/noisier than faces): measVar 1e-6, accelVar 4, gateSigma 5.
/// Keep byte-in-sync with Android `PoseLandmarks.kt`.
public class PoseLandmarks: NSObject, PoseLandmarkerLiveStreamDelegate {

  /// Immutable snapshot. `xy` is the smoothed normalized landmarks, interleaved
  /// `x0,y0,…`; `vis` is the per-landmark visibility 0..1 (0 when the model omits it).
  public struct Snapshot {
    let xy: [Float]
    let vis: [Float]
    let count: Int
    let rotationDegrees: Int
    var detectTsMs: Int = 0
    var velocity: [Float]? = nil
    var intervalMs: Float = 33
    var confidence: Float = 1
  }

  // PoseLandmarker emits 33 body landmarks (11 = left shoulder, 12 = right shoulder).
  private static let landmarkCount = 33
  private static let maxCoast = 6
  private static let coastDtScale: Float = 3
  private static let maxOffFrac: Float = 0.25
  private static let minPoseDetectionConfidence: Float = 0.5
  private static let minPosePresenceConfidence: Float = 0.5
  private static let minTrackingConfidence: Float = 0.5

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
  private var landmarker: PoseLandmarker?
  private var latest: Snapshot?
  private var inFlight = false
  private var closed = false
  private var failed = false
  private var loggedInitError = false
  private var lastRotation = 0
  private var prevTs = 0
  private var avgIntervalMs: Float = 33
  private var lastGood: Snapshot?
  private var missCount = 0

  private let smoother = OneEuroFilter(count: 2 * 33)
  private let kalman = KalmanCV(count: 2 * 33, measVar: 1e-6, accelVar: 4, gateSigma: 5)

  public func snapshot() -> Snapshot? {
    lock.lock(); defer { lock.unlock() }
    return latest
  }

  /// The newest snapshot extrapolated to read time `nowMs` — per-channel `v·dt`,
  /// horizon-capped, per-landmark offset capped to ±0.25·shoulderW. Same dt<=0
  /// one-interval fallback as the face path.
  public func predicted(nowMs: Int) -> Snapshot? {
    lock.lock()
    let snap = latest
    lock.unlock()
    guard let s = snap else { return nil }
    guard let v = s.velocity else { return s }
    var maxDt = min(max(2 * s.intervalMs / 1000.0, 0.02), 0.18)
    if s.confidence < 1 { maxDt *= Self.coastDtScale }
    var dt = Float(nowMs - s.detectTsMs) / 1000.0
    dt = dt <= 0 ? min(s.intervalMs / 1000.0, maxDt) : min(dt, maxDt)

    let src = s.xy
    let n = src.count
    let shoulderW = abs(src[2 * 11] - src[2 * 12])
    let sw = shoulderW > 1e-4 ? shoulderW : 0.2
    let maxOff = Self.maxOffFrac * sw
    var out = src
    var i = 0
    while i < n {
      var p = src[i] + v[i] * dt
      let lo = src[i] - maxOff, hi = src[i] + maxOff
      if p < lo { p = lo } else if p > hi { p = hi }
      out[i] = p
      i += 1
    }
    return Snapshot(xy: out, vis: s.vis, count: s.count, rotationDegrees: s.rotationDegrees,
                    detectTsMs: s.detectTsMs, velocity: v, intervalMs: s.intervalMs,
                    confidence: s.confidence)
  }

  public func isBusy() -> Bool {
    lock.lock(); defer { lock.unlock() }
    return inFlight
  }

  public func detect(_ pixelBuffer: CVPixelBuffer,
                     timestampMs: Int,
                     orientation: UIImage.Orientation,
                     rotationDegrees: Int) {
    lock.lock()
    if closed || inFlight { lock.unlock(); return }
    guard let lm = ensureLocked() else { lock.unlock(); return }
    inFlight = true
    lastRotation = rotationDegrees
    // Interval EMA at DISPATCH — MIRROR of PoseLandmarks.kt (review fix).
    let iv = timestampMs - prevTs
    if prevTs != 0 && iv >= 1 && iv <= 500 {
      avgIntervalMs = avgIntervalMs * 0.8 + Float(iv) * 0.2
    }
    prevTs = timestampMs
    lock.unlock()
    do {
      let image = try MPImage(pixelBuffer: pixelBuffer, orientation: orientation)
      try lm.detectAsync(image: image, timestampInMilliseconds: timestampMs)
    } catch {
      lock.lock(); inFlight = false; lock.unlock()
      utdLog("[UtdVideoFx] PoseLandmarks.detect failed: \(error)")
    }
  }

  /// Must be called with `lock` held.
  private func ensureLocked() -> PoseLandmarker? {
    if let lm = landmarker { return lm }
    if closed || failed { return nil }
    guard let path = modelAssetPath else { return nil }
    do {
      let options = PoseLandmarkerOptions()
      options.baseOptions.modelAssetPath = path
      options.baseOptions.delegate = .CPU
      options.runningMode = .liveStream
      options.numPoses = 1
      options.minPoseDetectionConfidence = Self.minPoseDetectionConfidence
      options.minPosePresenceConfidence = Self.minPosePresenceConfidence
      options.minTrackingConfidence = Self.minTrackingConfidence
      options.shouldOutputSegmentationMasks = false
      options.poseLandmarkerLiveStreamDelegate = self
      let lm = try PoseLandmarker(options: options)
      landmarker = lm
      utdLog("[UtdVideoFx] PoseLandmarker created (CPU, liveStream) model=\(path)")
      return lm
    } catch {
      failed = true
      if !loggedInitError {
        loggedInitError = true
        utdLog("[UtdVideoFx] PoseLandmarker init failed → pose tracking disabled: \(error)")
      }
      return nil
    }
  }

  // MARK: - PoseLandmarkerLiveStreamDelegate

  public func poseLandmarker(_ poseLandmarker: PoseLandmarker,
                             didFinishDetection result: PoseLandmarkerResult?,
                             timestampInMilliseconds: Int,
                             error: Error?) {
    lock.lock(); defer { lock.unlock() }
    inFlight = false
    if closed { return }
    if let pose = result?.landmarks.first, pose.count >= Self.landmarkCount {
      let n = Self.landmarkCount
      var xy = [Float](repeating: 0, count: 2 * n)
      var vis = [Float](repeating: 0, count: n)
      for i in 0..<n {
        xy[2 * i] = pose[i].x
        xy[2 * i + 1] = pose[i].y
        vis[i] = pose[i].visibility?.floatValue ?? 0
      }
      let tSec = Double(timestampInMilliseconds) / 1000.0
      kalman.filter(&xy, tSec: tSec)
      smoother.filter(&xy, tSec: tSec)
      let snap = Snapshot(xy: xy, vis: vis, count: n, rotationDegrees: lastRotation,
                          detectTsMs: timestampInMilliseconds,
                          velocity: kalman.velocity(), intervalMs: avgIntervalMs,
                          confidence: 1)
      latest = snap
      lastGood = snap
      missCount = 0
    } else {
      guard var lg = lastGood else { latest = nil; return }
      missCount += 1
      if missCount >= Self.maxCoast {
        latest = nil
        lastGood = nil
        smoother.reset()
        kalman.reset()
      } else {
        lg.confidence = 1 - Float(missCount) / Float(Self.maxCoast)
        latest = lg
      }
    }
  }

  public func close() {
    lock.lock()
    closed = true
    latest = nil
    lastGood = nil
    missCount = 0
    smoother.reset()
    kalman.reset()
    landmarker = nil
    lock.unlock()
  }
}
