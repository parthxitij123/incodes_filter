package com.incodes.tingle_live_filter.filter

import android.graphics.Bitmap
import android.opengl.GLES11Ext
import android.opengl.GLES20
import org.webrtc.GlShader
import org.webrtc.GlUtil
import org.webrtc.RendererCommon
import org.webrtc.VideoFrame
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Builds the face detector's input bitmap on the GPU, straight from the camera texture.
 *
 * WHY THIS EXISTS. On the GL fast path the frame lives in a texture, but the detector
 * wants a small CPU bitmap, and the old route to one was: convert the WHOLE 1280x720
 * frame to I420 on the GPU, read all of it back, then walk 230k pixels in Kotlin doing
 * a YUV->RGB transfer each. Measured on a vivo V2153 (Snapdragon "bengal", 2026-10-19):
 * readback 7-41 ms + sample 18.5 ms, on the camera thread, every frame — four times the
 * cost of the face mesh it fed (lmRun 9 ms). That is what held capture at 13-18 fps and
 * the landmarks 35-105 ms behind the face, i.e. the lipstick swinging off the lips.
 *
 * HOW. One draw of the camera texture into a target already at detector size, then one
 * glReadPixels of just that (921 KB at 640x360 instead of the full frame), copied into
 * the bitmap natively. The draw samples bilinearly, so the 2:1 downscale averages each
 * 2x2 block instead of keeping one pixel of four — the old nearest decimation aliased
 * lip and lid edges differently every frame.
 *
 * ORIENTATION. The output must be pixel-for-pixel the image the I420 route produced:
 * top row first, the camera transform applied, NOT rotated (the frame rotation stays a
 * detector argument). GlGrade's copy pass defines the frame's GL space — landmark y=0
 * sits at texture t=1 — so this pass uses the same transform with the t axis reversed,
 * which makes glReadPixels' bottom-first rows come out top-first. The processor checks
 * that claim once per session against the I420 route before trusting it.
 */
class GlDetectInput {

    private var ready = false
    private var oesProgram: GlShader? = null
    private var rgbProgram: GlShader? = null
    private var fbo = 0
    private var tex = 0
    private var texW = 0
    private var texH = 0
    private var pixels: ByteBuffer? = null

    /** Wall time of the last [render], ms (ends in the readback's GPU sync). */
    @Volatile var lastMs = 0f
        private set

    private val fullQuad: FloatBuffer = GlUtil.createFloatBuffer(
        floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
    )
    // t reversed against GlGrade's quad: see ORIENTATION above.
    private val flippedTexQuad: FloatBuffer = GlUtil.createFloatBuffer(
        floatArrayOf(0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f)
    )

    private fun ensureGl() {
        if (ready) return
        oesProgram = GlShader(VERTEX, OES_FRAGMENT)
        rgbProgram = GlShader(VERTEX, RGB_FRAGMENT)
        val fb = IntArray(1)
        GLES20.glGenFramebuffers(1, fb, 0)
        fbo = fb[0]
        ready = true
    }

    private fun ensureTarget(w: Int, h: Int) {
        if (tex != 0 && texW == w && texH == h) return
        if (tex != 0) GLES20.glDeleteTextures(1, intArrayOf(tex), 0)
        val id = IntArray(1)
        GLES20.glGenTextures(1, id, 0)
        tex = id[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null,
        )
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, tex, 0,
        )
        val st = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        if (st != GLES20.GL_FRAMEBUFFER_COMPLETE) {
            throw IllegalStateException("GlDetectInput: framebuffer incomplete 0x${Integer.toHexString(st)}")
        }
        pixels = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        texW = w; texH = h
    }

    /**
     * Draws [input] into [dst] (its own size, ARGB_8888) — top row first, unrotated.
     * MUST run on the GL thread that owns [input]. Throws on any GL failure; the caller
     * falls back to the I420 route for the session.
     */
    fun render(input: VideoFrame.TextureBuffer, dst: Bitmap) {
        val t0 = System.nanoTime()
        ensureGl()
        val w = dst.width
        val h = dst.height
        ensureTarget(w, h)
        try {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
            GLES20.glViewport(0, 0, w, h)
            GLES20.glDisable(GLES20.GL_BLEND)
            val isOes = input.type == VideoFrame.TextureBuffer.Type.OES
            val p = if (isOes) oesProgram!! else rgbProgram!!
            p.useProgram()
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(
                if (isOes) GLES11Ext.GL_TEXTURE_EXTERNAL_OES else GLES20.GL_TEXTURE_2D, input.textureId,
            )
            GLES20.glUniform1i(p.getUniformLocation("sTex"), 0)
            val m = RendererCommon.convertMatrixFromAndroidGraphicsMatrix(input.transformMatrix)
            GLES20.glUniformMatrix4fv(p.getUniformLocation("uTexMatrix"), 1, false, m, 0)
            p.setVertexAttribArray("aPos", 2, fullQuad)
            p.setVertexAttribArray("aTex", 2, flippedTexQuad)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            val buf = pixels!!
            buf.rewind()
            GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
            buf.rewind()
            // ARGB_8888 is stored R,G,B,A in memory — exactly glReadPixels' RGBA bytes.
            dst.copyPixelsFromBuffer(buf)
            buf.rewind()
            if (isOes) GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, 0)
        } finally {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        }
        val err = GLES20.glGetError()
        if (err != GLES20.GL_NO_ERROR) {
            throw IllegalStateException("GlDetectInput: GL error 0x${Integer.toHexString(err)}")
        }
        lastMs = (System.nanoTime() - t0) / 1e6f
    }

    /** `0xRRGGBB` of pixel ([x], [y]) (top-left origin) from the last [render]. */
    fun pixel(x: Int, y: Int): Int {
        val buf = pixels ?: return 0
        val o = (y * texW + x) * 4
        return ((buf.get(o).toInt() and 0xFF) shl 16) or
            ((buf.get(o + 1).toInt() and 0xFF) shl 8) or
            (buf.get(o + 2).toInt() and 0xFF)
    }

    val width: Int get() = texW
    val height: Int get() = texH

    /** Releases every GL object. MUST run on the GL thread. */
    fun release() {
        oesProgram?.release(); oesProgram = null
        rgbProgram?.release(); rgbProgram = null
        if (tex != 0) { GLES20.glDeleteTextures(1, intArrayOf(tex), 0); tex = 0 }
        if (fbo != 0) { GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0); fbo = 0 }
        texW = 0; texH = 0
        pixels = null
        ready = false
    }

    private companion object {
        const val VERTEX = """
            attribute vec4 aPos;
            attribute vec4 aTex;
            uniform mat4 uTexMatrix;
            varying vec2 vTex;
            void main() {
              gl_Position = aPos;
              vTex = (uTexMatrix * aTex).xy;
            }
        """

        const val OES_FRAGMENT = """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 vTex;
            uniform samplerExternalOES sTex;
            void main() { gl_FragColor = vec4(texture2D(sTex, vTex).rgb, 1.0); }
        """

        const val RGB_FRAGMENT = """
            precision mediump float;
            varying vec2 vTex;
            uniform sampler2D sTex;
            void main() { gl_FragColor = vec4(texture2D(sTex, vTex).rgb, 1.0); }
        """
    }
}
