package com.incodes.tingle_live_filter.filter

import android.graphics.Bitmap
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Decoded RGBA makeup texture in canonical-UV space (v = 0 is the TOP row —
 * image convention; see tool/makeupgen.py). Pixels are packed ARGB ints
 * (Bitmap.getPixels order), sampled by [MeshRaster.bilinearFetchArgb].
 */
class MakeupTexture(val argb: IntArray, val width: Int, val height: Int) {
    companion object {
        fun fromBitmap(bmp: Bitmap): MakeupTexture {
            val px = IntArray(bmp.width * bmp.height)
            bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
            return MakeupTexture(px, bmp.width, bmp.height)
        }
    }
}

/**
 * Parsed `assets/makeup/mesh_data.bin` (format 'UMK1' v1, little-endian; emitted
 * by tool/makeupgen.py `--emit-mesh`): the canonical MediaPipe 468-landmark UV
 * table + the aperture-free triangle list + per-feature triangle subsets.
 *
 * - UVs use v=0-at-TOP (never the OBJ `vt` order — mediapipe#4910 index trap).
 * - The base list already EXCLUDES eye/mouth aperture triangles, so an open
 *   mouth or blink can never rasterize makeup across the aperture (structural
 *   guarantee; the D-phase teeth guard is the per-pixel backstop).
 * - Feature subsets hold TRIANGLE indices into the base list. Sidedness caveat
 *   (tool/README.md): eyeL/blushL are image-LEFT but browL is image-RIGHT,
 *   following the FaceEffects landmark-table names verbatim.
 *
 * [parse] fails CLOSED (null) on any structural violation — bad magic/version,
 * out-of-range index, UV outside [0,1], truncation — and the caller keeps the
 * legacy procedural renderer. MIRROR of iOS `MakeupMesh` + the Dart
 * `parseMeshData` parity contract (test/parity/parity_makeup_math.dart).
 */
class MakeupMesh private constructor(
    /** 2·468 canonical UVs, interleaved u0,v0,u1,v1,… */
    val uv: FloatArray,
    /** 3·triCount vertex indices (each < 468; iris 468–477 never appears). */
    val tris: ShortArray,
    private val features: Array<ShortArray?>,
) {
    val triCount: Int get() = tris.size / 3

    /** Triangle-index subset for [featureId], or null when absent. */
    fun feature(featureId: Int): ShortArray? =
        if (featureId in 0 until FEATURE_COUNT) features[featureId] else null

    companion object {
        const val LANDMARKS = 468

        // Feature ids — MIRROR tool/makeupgen.py + the Dart parity constants.
        const val FEATURE_LIPS = 0
        const val FEATURE_EYE_L = 1
        const val FEATURE_EYE_R = 2
        const val FEATURE_BLUSH_L = 3
        const val FEATURE_BLUSH_R = 4
        const val FEATURE_BROW_L = 5
        const val FEATURE_BROW_R = 6
        // Round 2: authored face-sculpt layers (single subset each, both sides).
        const val FEATURE_CONTOUR = 7
        const val FEATURE_HIGHLIGHT = 8
        const val FEATURE_COUNT = 9

        fun parse(bytes: ByteArray): MakeupMesh? = try {
            val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            if (bytes.size < 8 ||
                b.get() != 'U'.code.toByte() || b.get() != 'M'.code.toByte() ||
                b.get() != 'K'.code.toByte() || b.get() != '1'.code.toByte()
            ) {
                null
            } else {
                val version = b.short.toInt() and 0xFFFF
                val lm = b.short.toInt() and 0xFFFF
                if (version != 1 || lm != LANDMARKS) {
                    null
                } else {
                    parseBody(b, lm)
                }
            }
        } catch (_: Throwable) {
            null // BufferUnderflow on truncation etc. → fail closed
        }

        private fun parseBody(b: ByteBuffer, lm: Int): MakeupMesh? {
            val uv = FloatArray(2 * lm)
            for (i in uv.indices) {
                val f = b.float
                if (f < 0f || f > 1f || f.isNaN()) return null
                uv[i] = f
            }
            val triCount = b.short.toInt() and 0xFFFF
            val tris = ShortArray(3 * triCount)
            for (i in tris.indices) {
                val v = b.short.toInt() and 0xFFFF
                if (v >= lm) return null
                tris[i] = v.toShort()
            }
            val featureCount = b.get().toInt() and 0xFF
            val features = arrayOfNulls<ShortArray>(FEATURE_COUNT)
            for (f in 0 until featureCount) {
                val id = b.get().toInt() and 0xFF
                val n = b.short.toInt() and 0xFFFF
                val arr = ShortArray(n)
                for (i in 0 until n) {
                    val t = b.short.toInt() and 0xFFFF
                    if (t >= triCount) return null
                    arr[i] = t.toShort()
                }
                if (id < FEATURE_COUNT) features[id] = arr
            }
            return MakeupMesh(uv, tris, features)
        }
    }
}
