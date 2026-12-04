package com.incodes.tingle_live_filter.filter

import android.opengl.GLES20
import android.opengl.GLUtils
import org.webrtc.GlShader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Draws the [Watermark] ticker band onto a frame's GL texture (the GL path's output). Runs on the frame's GL thread
 * only (see EffectsVideoProcessor.onGlThread), where the program, FBO and texture live.
 */
internal class GlWatermark {
    private var program: GlShader? = null
    private var fbo = 0
    private val tex = IntArray(LAYERS)
    private val uploadedKey = LongArray(LAYERS)

    // Rewritten every frame (8 floats each): the band's corners on the frame, and the tile coordinates there.
    private val quad: FloatBuffer = floats(0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f)
    private val texQuad: FloatBuffer = floats(0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f)
    private val point = FloatArray(2)

    /** Draws the layers (banner, message, INCODESBEAUTY) for a ([w] x [h]) frame with [rotation] onto [targetTex] in place. */
    fun draw(targetTex: Int, w: Int, h: Int, rotation: Int) {
        ensureGl()
        val upW = Watermark.uprightW(w, h, rotation)
        val upH = Watermark.uprightH(w, h, rotation)
        val layers = Watermark.layersFor(upW, upH)
        for ((i, layer) in layers.withIndex()) {
            if (uploadedKey[i] != layer.key) {
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex[i])
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, layer.bitmap, 0)
                uploadedKey[i] = layer.key
            }
        }

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, targetTex, 0)
        GLES20.glViewport(0, 0, w, h)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDisable(GLES20.GL_CULL_FACE)
        GLES20.glEnable(GLES20.GL_BLEND)
        // The bitmap is premultiplied; keep the frame's own alpha.
        GLES20.glBlendFuncSeparate(GLES20.GL_ONE, GLES20.GL_ONE_MINUS_SRC_ALPHA, GLES20.GL_ZERO, GLES20.GL_ONE)

        val p = program!!
        p.useProgram()
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glUniform1i(p.getUniformLocation("uTex"), 0)
        val flip = Watermark.mirrored
        for ((i, layer) in layers.withIndex()) {
            // The layer's rectangle on the buffer, as a strip of two triangles. Clip y is up, buffer y is down.
            // Each corner also gets its layer coordinate: u runs along the (scrolled) layer and wraps in the shader,
            // v runs down it. The display mapping carries the rotation and the front camera flip.
            val offset = Watermark.offsetPx(layer, upW)
            val r = Watermark.bufferRect(layer.top, layer.height, upH, w, h, rotation)
            quad.position(0)
            texQuad.position(0)
            for (corner in 0 until 4) {
                val cx = (if (corner % 2 == 0) r[0] else r[2]).toFloat()
                val cy = (if (corner < 2) r[1] else r[3]).toFloat()
                quad.put(2f * cx / w - 1f).put(1f - 2f * cy / h)
                Watermark.toDisplay(cx, cy, w, h, rotation, upW, upH, flip, point)
                texQuad.put((point[0] + offset) / layer.width).put((point[1] - layer.top) / layer.height)
            }
            quad.position(0)
            texQuad.position(0)

            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex[i])
            p.setVertexAttribArray("aPos", 2, quad)
            p.setVertexAttribArray("aTex", 2, texQuad)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        }

        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ZERO)
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, 0, 0)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        // Sync point, like the other passes: the preview / encoder samples this texture from another GL context, so
        // without it the frame is often read before the watermark has landed on it.
        GLES20.glFinish()
    }

    private fun ensureGl() {
        if (program != null) return
        program = GlShader(VERTEX, FRAGMENT)
        val f = IntArray(1)
        GLES20.glGenFramebuffers(1, f, 0)
        fbo = f[0]
        GLES20.glGenTextures(LAYERS, tex, 0)
        for (t in tex) {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        }
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
    }

    /** Call on the GL thread. */
    fun release() {
        program?.release(); program = null
        if (fbo != 0) { GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0); fbo = 0 }
        if (tex[0] != 0) { GLES20.glDeleteTextures(LAYERS, tex, 0); tex.fill(0) }
        uploadedKey.fill(0L)
    }

    private companion object {
        /** Banner background, banner message, INCODESBEAUTY: one texture each (see [Watermark.layersFor]). */
        const val LAYERS = 3

        fun floats(vararg v: Float): FloatBuffer =
            ByteBuffer.allocateDirect(v.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply { put(v); position(0) }

        const val VERTEX = """
            attribute vec2 aPos;
            attribute vec2 aTex;
            varying vec2 vTex;
            void main() { gl_Position = vec4(aPos, 0.0, 1.0); vTex = aTex; }
        """

        const val FRAGMENT = """
            #ifdef GL_FRAGMENT_PRECISION_HIGH
            precision highp float;
            #else
            precision mediump float;
            #endif
            varying vec2 vTex;
            uniform sampler2D uTex;
            // The tile repeats along u (not a power of two, so the wrap is done here, not by GL_REPEAT).
            void main() { gl_FragColor = texture2D(uTex, vec2(fract(vTex.x), vTex.y)); }
        """
    }
}
