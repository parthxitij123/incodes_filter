package com.incodes.tingle_live_filter.filter

/**
 * Per-channel **constant-velocity Kalman filter** over a fixed-length vector of independent
 * 1-D channels — here the interleaved x/y of every face landmark (`2 * 478`). Each channel
 * tracks `[position, velocity]` with a 2×2 covariance, fed the **raw** MediaPipe landmark
 * each detection (1.2).
 *
 * It does two jobs the heuristic extrapolation in [FaceLandmarks.predicted] could not:
 *   1. **Outlier gate** — a measurement whose innovation `z − x̂` exceeds [gateSigma]·√S is
 *      *soft-rejected* (re-run with an inflated [outlierVar]) so a single spurious landmark
 *      jump is damped toward the prediction instead of flicking the overlay. Because the CV
 *      model already predicts steady motion, the innovation stays small while the head moves
 *      smoothly — the gate fires only on un-modeled jumps, not on real motion.
 *   2. **Principled velocity** — the filtered velocity is a cleaner, outlier-robust estimate
 *      than the One-Euro derivative, used to extrapolate the overlay to render time.
 *
 * The One-Euro filter still owns the *position* smoothing (speed-adaptive jitter rejection);
 * this filter's posterior just feeds it glitch-free, and its velocity drives prediction. The
 * portable predict/update recurrence is mirrored 1:1 in `KalmanCV.swift` and locked by the
 * `kalman*` parity tests. Tuned for **normalized** ([0,1]) coords at ~30 fps.
 */
class KalmanCV(
    private val count: Int,
    // R: measurement-noise variance (normalized²). Small ⇒ trust the raw landmark, so a
    // normal frame's posterior ≈ the measurement (One-Euro does the smoothing).
    private val measVar: Float = 1e-7f,
    // q: process (white-acceleration) noise. Larger ⇒ velocity may change faster (less lag
    // on real acceleration, wider gate). Drives the Q = q·[[dt³/3,dt²/2],[dt²/2,dt]] term.
    // 10 → 60: a fast head shake reverses direction several times a second; at 10 the velocity
    // trailed the true velocity by a couple of frames and the gate read the motion as outliers.
    private val accelVar: Float = 60.0f,
    // Innovation gate in sigmas: |z − x̂| > gateSigma·√S ⇒ treat as an outlier.
    // 5 → 8: with the wider S above, only a genuine teleport trips it.
    private val gateSigma: Float = 8f,
    // Measurement variance substituted for a gated outlier (≫ measVar ⇒ near-total reject;
    // self-heals over a few frames as P grows). Absolute, not a multiplier.
    // 1e-2 → 1e-3: 1e-2 rejected ~99% of the measurement and froze a point on its stale
    // prediction while its neighbours moved — a torn mesh. 1e-3 still damps a glitch.
    private val outlierVar: Float = 1e-3f,
) {
    private val x = FloatArray(count)   // position estimate
    private val v = FloatArray(count)   // velocity estimate
    private val p00 = FloatArray(count) // cov(pos,pos)
    private val p01 = FloatArray(count) // cov(pos,vel)
    private val p11 = FloatArray(count) // cov(vel,vel)
    private var tPrev = 0.0
    private var started = false
    // Per-landmark gate verdict, decided for the WHOLE face before any channel is updated.
    private val outlierFlag = BooleanArray((count + 1) / 2)

    /** Drop history so the next [filter] seeds fresh (call on track loss). */
    fun reset() { started = false }

    /**
     * Predict→gate→update each channel from the raw measurements [values] (length [count])
     * at monotonic timestamp [tSec], writing the posterior position back **in place** (this
     * is what feeds One-Euro). The first call after construction/[reset] only seeds.
     */
    fun filter(values: FloatArray, tSec: Double) {
        if (values.size != count) return
        if (!started) {
            started = true; tPrev = tSec
            System.arraycopy(values, 0, x, 0, count)
            java.util.Arrays.fill(v, 0f)
            java.util.Arrays.fill(p00, measVar) // confident position…
            java.util.Arrays.fill(p01, 0f)
            java.util.Arrays.fill(p11, 1f)      // …unknown velocity
            return
        }
        var dt = (tSec - tPrev).toFloat()
        if (dt <= 0f) dt = 1f / 30f       // guard non-increasing timestamps
        if (dt > 0.2f) dt = 0.2f          // guard a long stall (don't fling the prediction)
        tPrev = tSec
        val dt2 = dt * dt; val dt3 = dt2 * dt
        val qpp = accelVar * dt3 / 3f; val qpv = accelVar * dt2 / 2f; val qvv = accelVar * dt

        // Gate per LANDMARK (its x and y together) and judge the whole face first. Gating each
        // channel alone let one axis of a point follow the measurement while the other froze on
        // its prediction, and a fast shake tore the mesh. If many landmarks fail at once the
        // whole head moved — that is signal, not an outlier — so the gate stands down.
        var gated = 0
        var j = 0
        while (j < count) {
            val bad = isOutlier(values, j, dt, qpp)
            outlierFlag[j shr 1] = bad
            if (bad) gated++
            j += 2
        }
        val gateOn = gated * 2 <= count * COHERENT_GATE_FRAC
        var i = 0
        while (i < count) {
            // Predict: x' = F x ; P' = F P Fᵀ + Q   (F = [[1,dt],[0,1]])
            val xx0 = x[i] + dt * v[i]
            val vv0 = v[i]
            val a00 = p00[i] + dt * (2f * p01[i] + dt * p11[i]) + qpp
            val a01 = p01[i] + dt * p11[i] + qpv
            val a11 = p11[i] + qvv
            // Update with measurement z (H = [1,0]); gate the innovation.
            val z = values[i]
            val y = z - xx0
            val r = if (gateOn && outlierFlag[i shr 1]) outlierVar else measVar
            val s = a00 + r
            val k0 = a00 / s
            val k1 = a01 / s
            x[i] = xx0 + k0 * y
            v[i] = vv0 + k1 * y
            p00[i] = (1f - k0) * a00
            p01[i] = (1f - k0) * a01
            p11[i] = a11 - k1 * a01
            values[i] = x[i] // posterior → feeds One-Euro (≈ raw normally, prediction on outliers)
            i++
        }
    }

    /** True when the landmark at channels [j], [j]+1 fails the innovation gate on either axis. */
    private fun isOutlier(values: FloatArray, j: Int, dt: Float, qpp: Float): Boolean {
        var c = j
        while (c <= j + 1 && c < count) {
            val y = values[c] - (x[c] + dt * v[c])
            val s = p00[c] + dt * (2f * p01[c] + dt * p11[c]) + qpp + measVar
            if (s > 1e-12f && y * y > gateSigma * gateSigma * s) return true
            c++
        }
        return false
    }

    /** Copies the latest filtered per-channel velocity (normalized units / second) into
     *  [dst] (length must equal [count]). All-zero until [filter] has run. */
    fun copyVelocity(dst: FloatArray) {
        if (dst.size == count) System.arraycopy(v, 0, dst, 0, count)
    }

    /** Copies the latest filtered per-channel posterior POSITION (normalized) into [dst]
     *  (length must equal [count]). Because [measVar] is tiny the posterior tracks the raw
     *  measurement closely, so this is the **un-lagged** base the render-time extrapolation
     *  should start from (One-Euro deliberately lags the *displayed* position, but the
     *  prediction velocity is this near-raw posterior's — see FaceLandmarks.predicted's
     *  self-consistent base blend). All-zero until [filter] has run. */
    fun copyPosition(dst: FloatArray) {
        if (dst.size == count) System.arraycopy(x, 0, dst, 0, count)
    }

    private companion object {
        // Fraction of landmarks that may fail the gate before it is treated as head motion.
        const val COHERENT_GATE_FRAC = 0.2f
    }
}
