import Foundation

/// One Euro filter (Casiez, Roussel & Vogel 2012) over a fixed-length vector of
/// independent 1-D channels — here the interleaved x/y of every face landmark
/// (`2 * 478`). Smooths the MediaPipe landmarks **before** the draw pass builds
/// its masks, which removes the per-frame shimmer/crawl that made the overlays
/// look amateur.
///
/// Speed-adaptive low-pass: a still face drops to `minCutoff` (heavy smoothing →
/// no jitter); head motion opens the cutoff with landmark velocity (via `beta`)
/// so fast motion isn't lagged. Each channel keeps its own state and the filter
/// is driven by the real detection timestamp so uneven/dropped frames don't
/// corrupt velocity. Defaults are tuned for **normalized** ([0,1]) coords at
/// ~30 fps (small coords → large `beta`).
final class OneEuroFilter {

  private let count: Int
  private let minCutoff: Float
  private let beta: Float
  private let dCutoff: Float

  private var xPrev: [Float]
  private var dxPrev: [Float]
  private var tPrev: Double = 0
  private var started = false

  // minCutoff 0.4: lowered from 0.1 (prediction layer 1.1 hides the small added lag) to
  // cut still-face shimmer. Device-sweep 0.02..0.1; keep in sync with Android OneEuroFilter.
  init(count: Int, minCutoff: Float = 0.05, beta: Float = 10, dCutoff: Float = 1) {
    self.count = count
    self.minCutoff = minCutoff
    self.beta = beta
    self.dCutoff = dCutoff
    self.xPrev = [Float](repeating: 0, count: count)
    self.dxPrev = [Float](repeating: 0, count: count)
  }

  /// Drop history so the next `filter` seeds fresh (call on face loss to avoid a
  /// one-frame snap when the face is re-acquired).
  func reset() { started = false }

  /// Smooths `values` (length must be `count`) in place using monotonic
  /// timestamp `tSec` (seconds). The first call after init/reset only seeds.
  ///
  /// `cutoffScale` (WS2.2) scales `minCutoff` (and inversely scales `beta`) so the
  /// smoothing adapts to the subject's apparent size: normalized-unit jitter and
  /// speed both grow with face width, so a larger face wants a higher cutoff (less
  /// lag) and proportionally less velocity boost. 1 = tuned behavior, unchanged.
  func filter(_ values: inout [Float], tSec: Double, cutoffScale: Float = 1, objectSize: Float = 0) {
    guard values.count == count else { return }
    if !started {
      started = true
      tPrev = tSec
      xPrev = values
      for i in 0..<count { dxPrev[i] = 0 }
      return
    }
    var te = Float(tSec - tPrev)
    if te <= 0 { te = 1.0 / 30.0 } // guard non-increasing timestamps
    let rate = 1.0 / te
    // A.2 (makeup rework): MediaPipe-production normalization — when `objectSize`
    // (face bbox max side, normalized units) is supplied, filter as if the values
    // were divided by it: FLAT minCutoff + betaEff = normBeta/objectSize. Output-
    // identical to filtering value/objectSize with beta=normBeta (the alpha blend is
    // amplitude-linear; only the cutoff term sees the scale) — exactly MediaPipe's
    // landmarks_smoothing_calculator convention (0.05 / 80 / 1 on 1/object_size-
    // scaled values). objectSize <= 0 keeps the legacy size-scaled-cutoff heuristic.
    // MIRROR Android + the `oneEuroNormalizedCutoff` parity contract.
    let mc: Float
    let betaEff: Float
    if objectSize > 1e-4 {
      mc = minCutoff
      betaEff = Self.normBeta / objectSize * Self.betaScale(rate)
    } else {
      let cs = cutoffScale > 1e-3 ? cutoffScale : 1
      mc = minCutoff * cs
      // FPS-adaptive beta (1.3): scale the speed coefficient by target/actual rate so the
      // velocity-responsiveness is consistent across frame rates (no-op at ~targetRate).
      betaEff = beta * Self.betaScale(rate) / cs
    }
    let aD = alpha(rate: rate, cutoff: dCutoff)
    for i in 0..<count {
      let x = values[i]
      let dx = (x - xPrev[i]) * rate
      let edx = aD * dx + (1 - aD) * dxPrev[i]
      let cutoff = mc + betaEff * abs(edx)
      let a = alpha(rate: rate, cutoff: cutoff)
      let xHat = a * x + (1 - a) * xPrev[i]
      xPrev[i] = xHat
      dxPrev[i] = edx
      values[i] = xHat
    }
    tPrev = tSec
  }

  /// The latest smoothed per-channel velocity (normalized units / second),
  /// interleaved like the filtered values. All-zero until `filter` has run. Used
  /// to extrapolate the smoothed landmarks forward to the render timestamp so
  /// overlays don't trail the live frame (detection runs ≈1 frame behind).
  func velocity() -> [Float] { dxPrev }

  private func alpha(rate: Float, cutoff: Float) -> Float {
    let tau = 1.0 / (2.0 * Float.pi * cutoff)
    let te = 1.0 / rate
    return 1.0 / (1.0 + tau / te)
  }

  /// FPS-adaptive beta scale (1.3): target/actual rate, clamped. 1.0 at `targetRate`.
  /// MIRROR of Android `betaScale` + the `oneEuroBetaScale` parity contract.
  private static func betaScale(_ rate: Float) -> Float {
    if rate <= 1e-3 { return 1 }
    let f = targetRate / rate
    return f < betaScaleMin ? betaScaleMin : (f > betaScaleMax ? betaScaleMax : f)
  }
  private static let targetRate: Float = 30      // beta tuned at ~30 fps → scale relative to this
  private static let betaScaleMin: Float = 0.5   // floor (≥60 fps): don't over-smooth
  private static let betaScaleMax: Float = 3     // ceil (~≤10 fps): don't over-open the cutoff
  // A.2: MediaPipe FaceLandmarker's production speed coefficient, defined on
  // face-size-normalized values (beta=80 with 1/object_size value scaling).
  private static let normBeta: Float = 80
}
