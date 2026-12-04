package com.incodes.tingle_live_filter.filter

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The ticker band must land on the same display rows whatever the frame rotation (pure maths, no Android classes). */
class WatermarkGeometryTest {
    private val height = 10

    @Test fun bufferRectCoversExactlyTheBandRowsForEveryRotation() {
        for (rotation in intArrayOf(0, 90, 180, 270)) {
            val w = 48
            val h = 64
            val upW = Watermark.uprightW(w, h, rotation)
            val upH = Watermark.uprightH(w, h, rotation)
            val bandTop = upH * 4 / 5
            val r = Watermark.bufferRect(bandTop, height, upH, w, h, rotation)
            var inside = 0
            for (y in 0 until h) for (x in 0 until w) {
                val v = Watermark.uprightY(x, y, h, rotation, upH)
                val inBand = v >= bandTop && v < bandTop + height
                val inRect = x >= r[0] && x < r[2] && y >= r[1] && y < r[3]
                assertEquals("rotation $rotation pixel $x,$y", inBand, inRect)
                val u = Watermark.uprightX(x, y, w, rotation, upW)
                assertTrue(u in 0 until upW && v in 0 until upH)
                if (inRect) inside++
            }
            assertEquals(upW * height, inside)
        }
    }

    @Test fun continuousMappingAgreesWithPixelMapping() {
        val out = FloatArray(2)
        for (rotation in intArrayOf(0, 90, 180, 270)) {
            val w = 48
            val h = 64
            val upW = Watermark.uprightW(w, h, rotation)
            val upH = Watermark.uprightH(w, h, rotation)
            for (flip in booleanArrayOf(false, true)) {
                for ((x, y) in listOf(0 to 0, 5 to 7, 47 to 63, 20 to 40)) {
                    // Centre of the pixel, so the mapped point must fall inside the mapped pixel.
                    Watermark.toDisplay(x + 0.5f, y + 0.5f, w, h, rotation, upW, upH, flip, out)
                    val u = Watermark.uprightX(x, y, w, rotation, upW)
                    val expectedX = if (flip) upW - 1 - u else u
                    assertEquals(expectedX, out[0].toInt())
                    assertEquals(Watermark.uprightY(x, y, h, rotation, upH), out[1].toInt())
                }
            }
        }
    }
}
