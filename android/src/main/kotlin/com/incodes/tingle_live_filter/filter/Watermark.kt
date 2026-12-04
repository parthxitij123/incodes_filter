package com.incodes.tingle_live_filter.filter

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Typeface
import org.webrtc.VideoFrame

/**
 * The "INCODESBEAUTY" watermark drawn on every processed frame while the license is not valid.
 *
 * One ARGB pattern (tiled, tilted text, white fill + dark outline so it shows on any background) is built per
 * (frame size, rotation) and cached. The same pattern serves both output paths:
 *  - GL path: uploaded as a texture and blended on the frame's texture ([GlWatermark]).
 *  - CPU path: blended into the I420 planes by [applyToI420].
 *
 * The pattern is made upright for a viewer and then rotated by the frame's rotation, so after WebRTC applies
 * the rotation the text reads normally. While [mirrored] is set (front camera) the upright text is flipped first:
 * apps show the selfie camera mirrored, on the host preview and on the viewers, and that flip turns it back.
 */
internal object Watermark {
    const val TEXT = "INCODESBEAUTY"

    /** [key] changes whenever the pattern was rebuilt, so the GL side knows to re-upload. */
    class Pattern(
        val key: Long,
        val width: Int,
        val height: Int,
        val bitmap: Bitmap,
        val pixels: IntArray,
        /** First / last column with any ink per row; rowMin > rowMax means the row is empty. */
        val rowMin: IntArray,
        val rowMax: IntArray,
    )

    /** True while the front camera is open (set from Dart; the camera starts on the front one). */
    @Volatile
    var mirrored = true

    private var cached: Pattern? = null
    private var cachedW = 0
    private var cachedH = 0
    private var cachedRotation = -1
    private var cachedMirrored = false
    private var nextKey = 1L

    /** Pattern for a [w] x [h] buffer whose frame rotation is [rotation] (0, 90, 180, 270). */
    @Synchronized
    fun patternFor(w: Int, h: Int, rotation: Int): Pattern {
        val rot = ((rotation % 360) + 360) % 360
        val flip = mirrored
        cached?.let { if (cachedW == w && cachedH == h && cachedRotation == rot && cachedMirrored == flip) return it }

        val sideways = rot == 90 || rot == 270
        val uw = if (sideways) h else w
        val uh = if (sideways) w else h
        val upright = drawUpright(uw, uh)
        val bitmap = if (rot == 0 && !flip) {
            upright
        } else {
            val m = Matrix().apply {
                if (flip) postScale(-1f, 1f) // in viewer space, so before the rotation
                postRotate(-rot.toFloat())
            }
            Bitmap.createBitmap(upright, 0, 0, uw, uh, m, true).also { upright.recycle() }
        }
        check(bitmap.width == w && bitmap.height == h) { "watermark size ${bitmap.width}x${bitmap.height} != ${w}x$h" }

        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        val rowMin = IntArray(h) { w }
        val rowMax = IntArray(h) { -1 }
        for (y in 0 until h) {
            val base = y * w
            for (x in 0 until w) {
                if ((pixels[base + x] ushr 24) != 0) {
                    if (x < rowMin[y]) rowMin[y] = x
                    rowMax[y] = x
                }
            }
        }

        val pattern = Pattern(nextKey++, w, h, bitmap, pixels, rowMin, rowMax)
        cached = pattern
        cachedW = w; cachedH = h; cachedRotation = rot; cachedMirrored = flip
        return pattern
    }

    /** Tiled, tilted text on a transparent [uw] x [uh] canvas. */
    private fun drawUpright(uw: Int, uh: Int): Bitmap {
        val bitmap = Bitmap.createBitmap(uw, uh, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val size = (minOf(uw, uh) * 0.06f).coerceAtLeast(14f)

        val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textSize = size
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            color = 0xFFFFFFFF.toInt()
            alpha = 120
        }
        val outline = Paint(fill).apply {
            style = Paint.Style.STROKE
            strokeWidth = size * 0.14f
            color = 0xFF000000.toInt()
            alpha = 90
        }

        val textW = fill.measureText(TEXT)
        val stepX = textW * 1.6f
        val stepY = size * 4.5f
        val diag = Math.hypot(uw.toDouble(), uh.toDouble()).toFloat()

        canvas.save()
        canvas.rotate(-28f, uw / 2f, uh / 2f)
        var row = 0
        var y = (uh - diag) / 2f
        while (y < (uh + diag) / 2f) {
            var x = (uw - diag) / 2f - if (row % 2 == 0) 0f else stepX / 2f
            while (x < (uw + diag) / 2f) {
                canvas.drawText(TEXT, x, y, outline)
                canvas.drawText(TEXT, x, y, fill)
                x += stepX
            }
            y += stepY
            row++
        }
        canvas.restore()
        return bitmap
    }

    /**
     * Blends the pattern into [buffer]'s Y / U / V planes in place. [buffer] must be a writable I420 buffer of the
     * pattern's size (the CPU path's own output buffer is).
     */
    fun applyToI420(buffer: VideoFrame.I420Buffer, rotation: Int) {
        val w = buffer.width
        val h = buffer.height
        val p = patternFor(w, h, rotation)
        val dataY = buffer.dataY
        val dataU = buffer.dataU
        val dataV = buffer.dataV
        val strideY = buffer.strideY
        val strideU = buffer.strideU
        val strideV = buffer.strideV

        for (y in 0 until h) {
            val lo = p.rowMin[y]
            val hi = p.rowMax[y]
            if (lo > hi) continue
            val rowBase = y * w
            val yBase = y * strideY
            for (x in lo..hi) {
                val argb = p.pixels[rowBase + x]
                val a = argb ushr 24
                if (a == 0) continue
                val target = luma(argb)
                val i = yBase + x
                val old = dataY.get(i).toInt() and 0xFF
                dataY.put(i, (old + ((target - old) * a) / 255).toByte())
            }
        }

        // Chroma: one sample per 2x2 block, pulled toward neutral (128) where the text is.
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        for (cy in 0 until ch) {
            val y = minOf(cy * 2, h - 1)
            val lo = p.rowMin[y] / 2
            val hi = minOf(p.rowMax[y] / 2, cw - 1)
            if (p.rowMin[y] > p.rowMax[y]) continue
            for (cx in lo..hi) {
                val a = p.pixels[y * w + minOf(cx * 2, w - 1)] ushr 24
                if (a == 0) continue
                val iu = cy * strideU + cx
                val iv = cy * strideV + cx
                val u = dataU.get(iu).toInt() and 0xFF
                val v = dataV.get(iv).toInt() and 0xFF
                dataU.put(iu, (u + ((128 - u) * a) / 255).toByte())
                dataV.put(iv, (v + ((128 - v) * a) / 255).toByte())
            }
        }
    }

    /** BT.601 limited-range luma of a (non-premultiplied) ARGB pixel. */
    private fun luma(argb: Int): Int {
        val r = (argb shr 16) and 0xFF
        val g = (argb shr 8) and 0xFF
        val b = argb and 0xFF
        return 16 + ((66 * r + 129 * g + 25 * b + 128) shr 8)
    }
}
