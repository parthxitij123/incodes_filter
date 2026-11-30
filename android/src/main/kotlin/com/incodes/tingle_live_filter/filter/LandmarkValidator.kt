package com.incodes.tingle_live_filter.filter

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Geometric sanity check for one 478-point face mesh (normalised x,y pairs), applied BEFORE the tracker accepts it.
 *
 * The detectors only report a score; a low-quality mesh (profile view, hand over the mouth, motion blur, a second
 * face half-in-frame) can still pass it with landmarks that are not arranged like a face. Makeup anchored to such a
 * mesh lands on the cheek / nose / chin, so a mesh that fails here is treated as a MISS: the existing coast + confidence
 * fade takes over instead of drawing lipstick at wrong coordinates.
 *
 * Orientation-independent: every test is relative to the forehead -> chin axis of the mesh itself.
 */
object LandmarkValidator {
    private const val FOREHEAD = 10
    private const val CHIN = 152
    private const val FACE_LEFT = 234
    private const val FACE_RIGHT = 454
    private const val MOUTH_LEFT = 61
    private const val MOUTH_RIGHT = 291
    private const val NOSE_TIP = 1

    private const val MIN_FACE_LEN = 0.04f // fraction of the frame; smaller is not a usable face
    private const val MIN_ASPECT = 0.5f // face length / face width (yaw narrows the width, so the upper bound is loose)
    private const val MAX_ASPECT = 3.5f

    // Position of a landmark along forehead -> chin, 0 = forehead, 1 = chin
    private const val MOUTH_AXIS_MIN = 0.45f
    private const val MOUTH_AXIS_MAX = 0.95f
    private const val NOSE_AXIS_MIN = 0.30f
    private const val NOSE_AXIS_MAX = 0.80f
    private const val MAX_LATERAL = 0.30f // mouth centre off the axis, as a fraction of the face length
    private const val MIN_MOUTH_W = 0.10f
    private const val MAX_MOUTH_W = 0.75f

    fun isPlausible(xy: FloatArray): Boolean {
        if (xy.size < 2 * 478) return false
        val fx = x(xy, FOREHEAD); val fy = y(xy, FOREHEAD)
        val cx = x(xy, CHIN); val cy = y(xy, CHIN)
        val lx = x(xy, FACE_LEFT); val ly = y(xy, FACE_LEFT)
        val rx = x(xy, FACE_RIGHT); val ry = y(xy, FACE_RIGHT)
        val mlx = x(xy, MOUTH_LEFT); val mly = y(xy, MOUTH_LEFT)
        val mrx = x(xy, MOUTH_RIGHT); val mry = y(xy, MOUTH_RIGHT)
        val nx = x(xy, NOSE_TIP); val ny = y(xy, NOSE_TIP)
        for (v in floatArrayOf(fx, fy, cx, cy, lx, ly, rx, ry, mlx, mly, mrx, mry, nx, ny)) {
            if (!v.isFinite() || abs(v) > 3f) return false
        }

        val ax = cx - fx; val ay = cy - fy
        val len = hypot(ax, ay)
        if (len < MIN_FACE_LEN) return false
        val width = hypot(rx - lx, ry - ly)
        if (width < 1e-4f) return false
        val aspect = len / width
        if (aspect < MIN_ASPECT || aspect > MAX_ASPECT) return false

        val ux = ax / len; val uy = ay / len
        // along = distance along the axis, across = signed distance off it (both as a fraction of len)
        fun along(px: Float, py: Float) = ((px - fx) * ux + (py - fy) * uy) / len
        fun across(px: Float, py: Float) = ((px - fx) * -uy + (py - fy) * ux) / len

        val mx = (mlx + mrx) / 2f; val my = (mly + mry) / 2f
        val mouthAlong = along(mx, my)
        if (mouthAlong < MOUTH_AXIS_MIN || mouthAlong > MOUTH_AXIS_MAX) return false
        if (abs(across(mx, my)) > MAX_LATERAL) return false

        val noseAlong = along(nx, ny)
        if (noseAlong < NOSE_AXIS_MIN || noseAlong > NOSE_AXIS_MAX) return false
        if (noseAlong >= mouthAlong) return false // nose must sit between the forehead and the mouth

        val mouthW = hypot(mrx - mlx, mry - mly) / len
        return mouthW in MIN_MOUTH_W..MAX_MOUTH_W
    }

    private fun x(xy: FloatArray, i: Int) = xy[2 * i]
    private fun y(xy: FloatArray, i: Int) = xy[2 * i + 1]
}
