package com.incodes.tingle_live_filter.filter

import android.opengl.GLES20
import android.opengl.GLUtils
import org.webrtc.GlShader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Draws the [Watermark] pattern onto a frame's GL texture (the GL path's output). Runs on the frame's GL thread
 * only (see EffectsVideoProcessor.onGlThread), where the program, FBO and texture live.
 */
internal class GlWatermark {
    private var program: GlShader? = null
    private var fbo = 0
    private var tex = 0
    private var uploadedKey = 0L

    private val quad: FloatBuffer = floats(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)

    // Texture row 0 is the TOP of the bitmap, but row 0 of a frame texture is its BOTTOM, so v is flipped.
    private val texQuad: FloatBuffer = floats(0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f)

    /** Blends the pattern for ([w] x [h], [rotation]) onto [targetTex] in place. */
    fun draw(targetTex: Int, w: Int, h: Int, rotation: Int) {
        ensureGl()
        val pattern = Watermark.patternFor(w, h, rotation)
        if (uploadedKey != pattern.key) {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
            GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, pattern.bitmap, 0)
            uploadedKey = pattern.key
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
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glUniform1i(p.getUniformLocation("uTex"), 0)
        p.setVertexAttribArray("aPos", 2, quad)
        p.setVertexAttribArray("aTex", 2, texQuad)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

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
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        tex = t[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
    }

    /** Call on the GL thread. */
    fun release() {
        program?.release(); program = null
        if (fbo != 0) { GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0); fbo = 0 }
        if (tex != 0) { GLES20.glDeleteTextures(1, intArrayOf(tex), 0); tex = 0 }
        uploadedKey = 0L
    }

    private companion object {
        fun floats(vararg v: Float): FloatBuffer =
            ByteBuffer.allocateDirect(v.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply { put(v); position(0) }

        const val VERTEX = """
            attribute vec2 aPos;
            attribute vec2 aTex;
            varying vec2 vTex;
            void main() { gl_Position = vec4(aPos, 0.0, 1.0); vTex = aTex; }
        """

        const val FRAGMENT = """
            precision mediump float;
            varying vec2 vTex;
            uniform sampler2D uTex;
            void main() { gl_FragColor = texture2D(uTex, vTex); }
        """
    }
}
