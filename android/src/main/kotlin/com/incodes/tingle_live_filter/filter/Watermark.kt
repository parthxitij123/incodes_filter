package com.incodes.tingle_live_filter.filter

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.os.SystemClock
import org.webrtc.VideoFrame

/**
 * What the viewers see while the license is not valid, written into every processed frame:
 *
 *  1. A news-style amber banner at [BANNER_TOP] of the picture height. The banner itself stands still; a warning
 *     icon and the message run through it from right to left, endlessly.
 *  2. The word INCODESBEAUTY (white, no background, the size the old tiled watermark had) at [BRAND_TOP], running
 *     from left to right, endlessly.
 *
 * Each part is a [Layer]: a small bitmap built once per frame size and cached. A scrolling layer repeats
 * horizontally, so the loop is seamless and moving it is only a change of the start offset (no pixels are rebuilt
 * per frame). The same layers serve both output paths:
 *  - GL path: each layer is uploaded as a texture and drawn as one quad on the frame's texture ([GlWatermark]).
 *  - CPU path: blended into the I420 planes by [applyToI420].
 *
 * All geometry is worked out in the picture the VIEWER sees ("display space"). The frame's buffer is rotated by
 * the frame's rotation before it is shown, and while [mirrored] is set (front camera) apps show it flipped, so
 * the layers are mapped back through both and read normally and move in the right direction on screen.
 */
internal object Watermark {
    const val TEXT = "Your Live Filter License Is Not Activated – Contact +91 9909515320 to Get Started!"
    const val BRAND = "INCODESBEAUTY"

    /** Where each part starts, as a share of the display height. */
    private const val BANNER_TOP = 0.20f
    private const val BRAND_TOP = 0.65f

    /** Banner height as a share of the shorter display side. */
    private const val BANNER_HEIGHT = 0.075f

    /** Scroll speed in display widths per second (about 144 px/s on a 720 px wide picture). */
    private const val SPEED = 0.2

    /** Scroll directions of a [Layer]. */
    const val STILL = 0
    const val RIGHT_TO_LEFT = 1
    const val LEFT_TO_RIGHT = -1

    /** [key] changes whenever the layer was rebuilt, so the GL side knows to re-upload. */
    class Layer(
        val key: Long,
        val width: Int,
        val height: Int,
        /** Display row where the layer starts. */
        val top: Int,
        /** [STILL], [RIGHT_TO_LEFT] or [LEFT_TO_RIGHT]. */
        val scroll: Int,
        val bitmap: Bitmap,
        val pixels: IntArray,
    )

    /** True while the front camera is open (set from Dart; the camera starts on the front one). */
    @Volatile
    var mirrored = true

    private var cached: Array<Layer>? = null
    private var cachedW = 0
    private var cachedH = 0
    private var nextKey = 1L

    /** Display (upright) width / height of a [w] x [h] buffer whose frame rotation is [rotation]. */
    fun uprightW(w: Int, h: Int, rotation: Int): Int = if (isSideways(rotation)) h else w
    fun uprightH(w: Int, h: Int, rotation: Int): Int = if (isSideways(rotation)) w else h

    private fun isSideways(rotation: Int): Boolean {
        val rot = ((rotation % 360) + 360) % 360
        return rot == 90 || rot == 270
    }

    /** Layers, back to front, for a display picture of [upW] x [upH]. Built on first use and when the size changes. */
    @Synchronized
    fun layersFor(upW: Int, upH: Int): Array<Layer> {
        cached?.let { if (cachedW == upW && cachedH == upH) return it }

        val bannerH = (minOf(upW, upH) * BANNER_HEIGHT).toInt().coerceAtLeast(24)
        val bannerTop = (upH * BANNER_TOP).toInt().coerceAtMost(upH - bannerH).coerceAtLeast(0)
        val brandSize = (minOf(upW, upH) * 0.06f).coerceAtLeast(14f)
        val brandH = (brandSize * 1.7f).toInt()
        val brandTop = (upH * BRAND_TOP).toInt().coerceAtMost(upH - brandH).coerceAtLeast(0)

        val layers = arrayOf(
            layer(upW, bannerH, bannerTop, STILL) { drawBannerBackground(it, upW, bannerH) },
            bannerMessage(bannerH, bannerTop),
            brandLayer(brandSize, brandH, brandTop),
        )
        cached = layers
        cachedW = upW
        cachedH = upH
        return layers
    }

    private fun layer(width: Int, height: Int, top: Int, scroll: Int, draw: (Canvas) -> Unit): Layer {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        draw(Canvas(bitmap))
        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
        return Layer(nextKey++, width, height, top, scroll, bitmap, pixels)
    }

    // ---------------------------------------------------------------- drawing the layers

    /** Amber gradient with two slanted light stripes near each end, like a TV breaking-news bar. */
    private fun drawBannerBackground(canvas: Canvas, w: Int, h: Int) {
        val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                0f, 0f, 0f, h.toFloat(),
                intArrayOf(0xFFFFB92E.toInt(), 0xFFF08C0E.toInt(), 0xFFC96806.toInt()),
                floatArrayOf(0f, 0.55f, 1f),
                Shader.TileMode.CLAMP,
            )
        }
        canvas.drawRect(0f, 0f, w.toFloat(), h.toFloat(), fill)

        val stripe = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x55FFFFFF }
        val lean = h * 0.7f // how far the stripes slant to the right over the band's height
        fun stripeAt(x: Float, width: Float) {
            val path = Path().apply {
                moveTo(x + lean, 0f)
                lineTo(x + lean + width, 0f)
                lineTo(x + width, h.toFloat())
                lineTo(x, h.toFloat())
                close()
            }
            canvas.drawPath(path, stripe)
        }
        val wide = h * 0.55f
        val thin = h * 0.18f
        val gap = h * 0.28f
        stripeAt(w * 0.035f, wide)
        stripeAt(w * 0.035f + wide + gap, thin)
        stripeAt(w * 0.945f, wide)
        stripeAt(w * 0.945f + wide + gap, thin)

        // A thin light line on the top edge and a dark one at the bottom give the bar some depth.
        val edge = Paint().apply { color = 0x66FFFFFF }
        canvas.drawRect(0f, 0f, w.toFloat(), 1f, edge)
        edge.color = 0x55000000
        canvas.drawRect(0f, h - 1f, w.toFloat(), h.toFloat(), edge)
    }

    /** Warning icon + the message + a gap, repeated while it scrolls right to left over the banner. */
    private fun bannerMessage(bannerH: Int, top: Int): Layer {
        val size = bannerH * 0.5f
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textSize = size
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            color = 0xFFFFFFFF.toInt()
            setShadowLayer(size * 0.12f, 0f, size * 0.07f, 0xAA000000.toInt())
        }
        val iconH = bannerH * 0.7f
        val iconW = iconH * 1.1f
        val textX = size * 1.5f + iconW + size * 0.7f
        val width = (textX + paint.measureText(TEXT) + size * 5f).toInt() // gap before the icon comes round again
        return layer(width, bannerH, top, RIGHT_TO_LEFT) { canvas ->
            drawWarningIcon(canvas, size * 1.5f, (bannerH - iconH) / 2f, iconW, iconH)
            val baseline = bannerH / 2f - (paint.ascent() + paint.descent()) / 2f
            canvas.drawText(TEXT, textX, baseline, paint)
        }
    }

    /** Yellow rounded warning triangle with a dark exclamation mark. */
    private fun drawWarningIcon(canvas: Canvas, x: Float, y: Float, w: Float, h: Float) {
        val outline = h * 0.09f
        val triangle = Path().apply {
            moveTo(x + w / 2f, y + outline)
            lineTo(x + w - outline, y + h - outline)
            lineTo(x + outline, y + h - outline)
            close()
        }
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            strokeJoin = Paint.Join.ROUND
            strokeWidth = outline * 2f
        }
        paint.style = Paint.Style.FILL_AND_STROKE
        paint.color = 0xFFFFC62B.toInt()
        canvas.drawPath(triangle, paint)
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = outline * 0.7f
        paint.color = 0xFFB47A00.toInt()
        canvas.drawPath(triangle, paint)

        paint.style = Paint.Style.FILL
        paint.color = 0xFF3B2A10.toInt()
        val cx = x + w / 2f
        canvas.drawRoundRect(RectF(cx - h * 0.06f, y + h * 0.34f, cx + h * 0.06f, y + h * 0.66f), h * 0.05f, h * 0.05f, paint)
        canvas.drawCircle(cx, y + h * 0.79f, h * 0.07f, paint)
    }

    /** INCODESBEAUTY as the old tiled watermark drew it: white, a little see-through, soft dark outline. */
    private fun brandLayer(size: Float, height: Int, top: Int): Layer {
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
        val textW = fill.measureText(BRAND)
        val width = (textW * 1.6f + size).toInt() // same spacing the tiled watermark had
        return layer(width, height, top, LEFT_TO_RIGHT) { canvas ->
            val baseline = height / 2f - (fill.ascent() + fill.descent()) / 2f
            canvas.drawText(BRAND, size * 0.5f, baseline, outline)
            canvas.drawText(BRAND, size * 0.5f, baseline, fill)
        }
    }

    // ---------------------------------------------------------------- scrolling

    /**
     * Whole-pixel amount to add to a display column before looking it up in [layer] (it wraps at the layer's
     * width). 0 for a still layer. Wall clock, so the speed does not depend on the FPS.
     */
    fun offsetPx(layer: Layer, upW: Int): Int {
        if (layer.scroll == STILL) return 0
        val travelled = (SystemClock.elapsedRealtime() * (upW * SPEED) / 1000.0).toLong() % layer.width
        val shift = travelled.toInt()
        // Right to left: the content slides toward smaller columns, so a column shows what is `shift` further along.
        return if (layer.scroll == RIGHT_TO_LEFT) shift else (layer.width - shift) % layer.width
    }

    // ---------------------------------------------------------------- geometry (buffer <-> display)

    /** Display column of buffer pixel ([bx], [by]) (before the front camera flip). */
    fun uprightX(bx: Int, by: Int, w: Int, rotation: Int, upW: Int): Int = when (((rotation % 360) + 360) % 360) {
        90 -> upW - 1 - by
        180 -> w - 1 - bx
        270 -> by
        else -> bx
    }

    /** Display row of buffer pixel ([bx], [by]). */
    fun uprightY(bx: Int, by: Int, h: Int, rotation: Int, upH: Int): Int = when (((rotation % 360) + 360) % 360) {
        90 -> bx
        180 -> h - 1 - by
        270 -> upH - 1 - bx
        else -> by
    }

    /** Buffer rectangle (x0, y0, x1, y1, end exclusive) that a layer covering display rows [top] until [top]+[height] covers. */
    fun bufferRect(top: Int, height: Int, upH: Int, w: Int, h: Int, rotation: Int): IntArray {
        val t0 = top
        val t1 = top + height
        return when (((rotation % 360) + 360) % 360) {
            90 -> intArrayOf(t0, 0, t1, h)
            180 -> intArrayOf(0, h - t1, w, h - t0)
            270 -> intArrayOf(upH - t1, 0, upH - t0, h)
            else -> intArrayOf(0, t0, w, t1)
        }
    }

    /**
     * Display position (x, y in [out]) of the buffer point ([cx], [cy]) given in buffer pixels, with the front
     * camera flip applied. Continuous (not pixel indices): used for the corners of the GL quads.
     */
    fun toDisplay(cx: Float, cy: Float, w: Int, h: Int, rotation: Int, upW: Int, upH: Int, flip: Boolean, out: FloatArray) {
        val u: Float
        val v: Float
        when (((rotation % 360) + 360) % 360) {
            90 -> { u = upW - cy; v = cx }
            180 -> { u = w - cx; v = h - cy }
            270 -> { u = cy; v = upH - cx }
            else -> { u = cx; v = cy }
        }
        out[0] = if (flip) upW - u else u
        out[1] = v
    }

    // ---------------------------------------------------------------- CPU path

    /**
     * Blends the layers into [buffer]'s Y / U / V planes in place. [buffer] must be a writable I420 buffer (the CPU
     * path's own output buffer is). Only the layers' pixels are touched.
     */
    fun applyToI420(buffer: VideoFrame.I420Buffer, rotation: Int) {
        val w = buffer.width
        val h = buffer.height
        val upW = uprightW(w, h, rotation)
        val upH = uprightH(w, h, rotation)
        val flip = mirrored
        val dataY = buffer.dataY
        val dataU = buffer.dataU
        val dataV = buffer.dataV
        val strideY = buffer.strideY
        val strideU = buffer.strideU
        val strideV = buffer.strideV
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2

        for (layer in layersFor(upW, upH)) {
            val offset = offsetPx(layer, upW)
            val r = bufferRect(layer.top, layer.height, upH, w, h, rotation)

            // Layer pixel for buffer pixel (x, y), or 0 outside the layer.
            fun pixel(x: Int, y: Int): Int {
                val u = uprightX(x, y, w, rotation, upW)
                val dx = if (flip) upW - 1 - u else u
                val ty = uprightY(x, y, h, rotation, upH) - layer.top
                if (ty < 0 || ty >= layer.height) return 0
                return layer.pixels[ty * layer.width + (dx + offset) % layer.width]
            }

            for (y in r[1] until r[3]) {
                val yBase = y * strideY
                for (x in r[0] until r[2]) {
                    val argb = pixel(x, y)
                    val a = argb ushr 24
                    if (a == 0) continue
                    val i = yBase + x
                    val old = dataY.get(i).toInt() and 0xFF
                    dataY.put(i, (old + ((luma(argb) - old) * a) / 255).toByte())
                }
            }

            // Chroma: one sample per 2x2 block, pulled toward the colour of the layer's pixel at that block.
            for (cy in (r[1] / 2) until minOf((r[3] + 1) / 2, ch)) {
                for (cx in (r[0] / 2) until minOf((r[2] + 1) / 2, cw)) {
                    val x = minOf(cx * 2, w - 1)
                    val y = minOf(cy * 2, h - 1)
                    if (x < r[0] || x >= r[2] || y < r[1] || y >= r[3]) continue
                    val argb = pixel(x, y)
                    val a = argb ushr 24
                    if (a == 0) continue
                    val iu = cy * strideU + cx
                    val iv = cy * strideV + cx
                    val u = dataU.get(iu).toInt() and 0xFF
                    val v = dataV.get(iv).toInt() and 0xFF
                    dataU.put(iu, (u + ((chromaU(argb) - u) * a) / 255).toByte())
                    dataV.put(iv, (v + ((chromaV(argb) - v) * a) / 255).toByte())
                }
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

    private fun chromaU(argb: Int): Int {
        val r = (argb shr 16) and 0xFF
        val g = (argb shr 8) and 0xFF
        val b = argb and 0xFF
        return (128 + ((-38 * r - 74 * g + 112 * b + 128) shr 8)).coerceIn(16, 240)
    }

    private fun chromaV(argb: Int): Int {
        val r = (argb shr 16) and 0xFF
        val g = (argb shr 8) and 0xFF
        val b = argb and 0xFF
        return (128 + ((112 * r - 94 * g - 18 * b + 128) shr 8)).coerceIn(16, 240)
    }
}
