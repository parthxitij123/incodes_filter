package com.incodes.tingle_live_filter.filter

import kotlin.math.abs

/**
 * One Euro filter (Casiez, Roussel & Vogel 2012) over a fixed-length vector of
 * independent 1-D channels — here the interleaved x/y of every face landmark
 * (`2 * 478`). Smooths the MediaPipe landmarks **before** the draw pass builds
 * its masks, which is what removes the per-frame shimmer/crawl that made the
 * overlays look amateur.
 *
 * It's a speed-adaptive low-pass: when the face is still the cutoff drops to
 * [minCutoff] (heavy smoothing → no jitter); when the head moves the cutoff
 * opens up with the landmark velocity (controlled by [beta]) so fast motion
 * isn't lagged. Each channel keeps its own state; the filter is driven by the
 * **real** detection timestamp so dropped/uneven frames don't corrupt velocity.
 *
 * Defaults are tuned for **normalized** ([0,1]) landmark coordinates at ~30 fps.
 * Because the coords are tiny, [beta] is large (velocity is small). To retune:
 * with [beta]=0 lower [minCutoff] until a still face stops shimmering, then
 * raise [beta] until a head turn no longer lags.
 */
class OneEuroFilter(
    private val count: Int,
    // 0.4: lowered from 0.1 (the prediction layer 1.1 now hides the small added lag) to
    // cut still-face shimmer. Device-sweep 0.02..0.1; keep in sync with iOS OneEuroFilter.
    private val minCutoff: Float = 0.05f,
    private val beta: Float = 10f,
    private val dCutoff: Float = 1f,
) {
    private val xPrev = FloatArray(count)
    private val dxPrev = FloatArray(count)
    private var tPrev = 0.0
    private var started = false

    /** Drop all history so the next [filter] seeds fresh (call on face loss to
     *  avoid a one-frame snap when the face is re-acquired). */
    fun reset() {
        started = false
    }

    /**
     * Smooths [values] (length must be [count]) **in place** using monotonic
     * timestamp [tSec] (seconds). The first call after construction/[reset] just
     * seeds state and leaves [values] unchanged.
     *
     * [cutoffScale] (WS2.2) scales [minCutoff] (and inversely scales [beta]) so the
     * smoothing adapts to the subject's apparent size: normalized-unit jitter and
     * speed both grow with face width, so a larger face wants a higher cutoff (less
     * lag) and proportionally less velocity boost. 1 = tuned behavior, unchanged.
     */
    fun filter(values: FloatArray, tSec: Double, cutoffScale: Float = 1f, objectSize: Float = 0f) {
        if (values.size != count) return
        if (!started) {
            started = true
            tPrev = tSec
            System.arraycopy(values, 0, xPrev, 0, count)
            java.util.Arrays.fill(dxPrev, 0f)
            return
        }
        var te = (tSec - tPrev).toFloat()
        if (te <= 0f) te = 1f / 30f // guard non-increasing timestamps
        val rate = 1f / te
        // A.2 (makeup rework): MediaPipe-production normalization — when [objectSize]
        // (face bbox max side, normalized units) is supplied, filter as if the values
        // were divided by it: FLAT minCutoff + betaEff = NORM_BETA/objectSize. This is
        // output-identical to filtering value/objectSize with beta=NORM_BETA (the
        // alpha blend is amplitude-linear; only the cutoff term sees the scale), which
        // is exactly MediaPipe's landmarks_smoothing_calculator convention
        // (min_cutoff 0.05, beta 80, derivate_cutoff 1 on 1/object_size-scaled values).
        // objectSize <= 0 keeps the legacy size-scaled-cutoff heuristic. MIRROR iOS +
        // the `oneEuroNormalizedCutoff` parity contract.
        val mc: Float
        val betaEff: Float
        if (objectSize > 1e-4f) {
            mc = minCutoff
            betaEff = NORM_BETA / objectSize * betaScale(rate)
        } else {
            val cs = if (cutoffScale > 1e-3f) cutoffScale else 1f
            mc = minCutoff * cs
            // FPS-adaptive beta (1.3): scale the speed coefficient by target/actual rate so
            // velocity-responsiveness is consistent across frame rates (no-op at ~TARGET_RATE).
            betaEff = beta * betaScale(rate) / cs
        }
        val aD = alpha(rate, dCutoff)
        var i = 0
        while (i < count) {
            val x = values[i]
            val dx = (x - xPrev[i]) * rate
            val edx = aD * dx + (1f - aD) * dxPrev[i]
            val cutoff = mc + betaEff * abs(edx)
            val a = alpha(rate, cutoff)
            val xHat = a * x + (1f - a) * xPrev[i]
            xPrev[i] = xHat
            dxPrev[i] = edx
            values[i] = xHat
            i++
        }
        tPrev = tSec
    }

    /** Copies the latest smoothed per-channel velocity (normalized units / second)
     *  into [dst] (length must equal [count]). All-zero until [filter] has run.
     *  Used to extrapolate the smoothed landmarks forward to the render timestamp
     *  so overlays don't trail the live frame (detection runs ≈1 frame behind). */
    fun copyVelocity(dst: FloatArray) {
        if (dst.size == count) System.arraycopy(dxPrev, 0, dst, 0, count)
    }

    private fun alpha(rate: Float, cutoff: Float): Float {
        val tau = 1.0 / (2.0 * Math.PI * cutoff)
        val te = 1.0 / rate
        return (1.0 / (1.0 + tau / te)).toFloat()
    }

    /** FPS-adaptive beta scale (1.3): target/actual rate, clamped. 1.0 at [TARGET_RATE].
     *  MIRROR of iOS `betaScale` + the `oneEuroBetaScale` parity contract. */
    private fun betaScale(rate: Float): Float {
        if (rate <= 1e-3f) return 1f
        val f = TARGET_RATE / rate
        return if (f < BETA_SCALE_MIN) BETA_SCALE_MIN else if (f > BETA_SCALE_MAX) BETA_SCALE_MAX else f
    }

    companion object {
        private const val TARGET_RATE = 30f      // beta is tuned at ~30 fps → scale relative to this
        private const val BETA_SCALE_MIN = 0.5f  // floor (≥60 fps): don't over-smooth
        private const val BETA_SCALE_MAX = 3f    // ceil (~≤10 fps): don't over-open the cutoff
        // A.2: MediaPipe FaceLandmarker's production speed coefficient, defined on
        // face-size-normalized values (beta=80 with 1/object_size value scaling).
        private const val NORM_BETA = 80f
    }
}
