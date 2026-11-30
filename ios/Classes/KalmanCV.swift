import Foundation

/// Per-channel **constant-velocity Kalman filter** over a fixed-length vector of independent
/// 1-D channels — the interleaved x/y of every face landmark (`2 * 478`). Each channel tracks
/// `[position, velocity]` with a 2×2 covariance, fed the **raw** MediaPipe landmark each
/// detection (1.2). MIRROR of `KalmanCV.kt`; keep the recurrence + tunables in sync.
///
/// Two jobs the heuristic extrapolation in `FaceLandmarks.predicted` could not do:
///   1. **Outlier gate** — a measurement whose innovation `z − x̂` exceeds `gateSigma`·√S is
///      soft-rejected (re-run with an inflated `outlierVar`) so a single spurious landmark
///      jump is damped toward the prediction instead of flicking the overlay. The CV model
///      predicts steady motion, so the innovation stays small while the head moves smoothly —
///      the gate fires only on un-modeled jumps, not real motion.
///   2. **Principled velocity** — a cleaner, outlier-robust velocity estimate for prediction.
///
/// One-Euro still owns the position smoothing; this filter's posterior just feeds it
/// glitch-free, and its velocity drives the render-time extrapolation. Tuned for normalized
/// ([0,1]) coords at ~30 fps.
final class KalmanCV {

  private let count: Int
  private let measVar: Float    // R: measurement-noise variance (small ⇒ trust raw landmark)
  private let accelVar: Float   // q: white-acceleration process noise
  private let gateSigma: Float  // innovation gate in sigmas
  private let outlierVar: Float // measurement variance substituted for a gated outlier

  private var x: [Float]   // position
  private var vel: [Float] // velocity
  private var p00: [Float]
  private var p01: [Float]
  private var p11: [Float]
  private var tPrev: Double = 0
  private var started = false

  init(count: Int, measVar: Float = 1e-7, accelVar: Float = 1.0,
       gateSigma: Float = 4, outlierVar: Float = 1e-2) {
    self.count = count
    self.measVar = measVar
    self.accelVar = accelVar
    self.gateSigma = gateSigma
    self.outlierVar = outlierVar
    self.x = [Float](repeating: 0, count: count)
    self.vel = [Float](repeating: 0, count: count)
    self.p00 = [Float](repeating: 0, count: count)
    self.p01 = [Float](repeating: 0, count: count)
    self.p11 = [Float](repeating: 0, count: count)
  }

  /// Drop history so the next `filter` seeds fresh (call on track loss).
  func reset() { started = false }

  /// Predict→gate→update each channel from raw measurements `values` at monotonic `tSec`,
  /// writing the posterior position back in place (feeds One-Euro). First call only seeds.
  func filter(_ values: inout [Float], tSec: Double) {
    guard values.count == count else { return }
    if !started {
      started = true; tPrev = tSec
      x = values
      for i in 0..<count { vel[i] = 0; p00[i] = measVar; p01[i] = 0; p11[i] = 1 }
      return
    }
    var dt = Float(tSec - tPrev)
    if dt <= 0 { dt = 1.0 / 30.0 }   // guard non-increasing timestamps
    if dt > 0.2 { dt = 0.2 }         // guard a long stall
    tPrev = tSec
    let dt2 = dt * dt, dt3 = dt2 * dt
    let qpp = accelVar * dt3 / 3, qpv = accelVar * dt2 / 2, qvv = accelVar * dt
    for i in 0..<count {
      // Predict: x' = F x ; P' = F P Fᵀ + Q  (F = [[1,dt],[0,1]])
      let xx0 = x[i] + dt * vel[i]
      let vv0 = vel[i]
      let a00 = p00[i] + dt * (2 * p01[i] + dt * p11[i]) + qpp
      let a01 = p01[i] + dt * p11[i] + qpv
      let a11 = p11[i] + qvv
      // Update with measurement z (H = [1,0]); gate the innovation.
      let z = values[i]
      let y = z - xx0
      let sGate = a00 + measVar
      let r = (sGate > 1e-12 && y * y > gateSigma * gateSigma * sGate) ? outlierVar : measVar
      let s = a00 + r
      let k0 = a00 / s
      let k1 = a01 / s
      x[i] = xx0 + k0 * y
      vel[i] = vv0 + k1 * y
      p00[i] = (1 - k0) * a00
      p01[i] = (1 - k0) * a01
      p11[i] = a11 - k1 * a01
      values[i] = x[i] // posterior → feeds One-Euro
    }
  }

  /// Latest filtered per-channel velocity (normalized units / second). Zero until `filter` ran.
  func velocity() -> [Float] { vel }

  /// Latest filtered per-channel posterior POSITION (normalized). Because `measVar` is tiny the
  /// posterior tracks the raw measurement closely, so this is the **un-lagged** base the render-
  /// time extrapolation should start from (One-Euro deliberately lags the *displayed* position,
  /// but the prediction velocity is this near-raw posterior's — see FaceLandmarks.predicted's
  /// self-consistent base blend). Zero until `filter` ran. MIRROR of KalmanCV.kt copyPosition.
  func position() -> [Float] { x }
}
