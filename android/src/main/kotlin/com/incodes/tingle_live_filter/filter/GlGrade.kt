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
 * The colour grade on the GPU: the exact transfer [CpuEffects] applies, as two
 * fragment passes on the camera texture.
 *
 * WHY this exists, as MEASURED (2026-09-11, HONOR BRP-NX1 / SM6450 / Android 16, 521
 * frames against a 33ms budget). This file used to claim the grade was ~90% of the frame
 * and that most of THAT was `toI420()`, a GPU→CPU readback. Half of that was wrong, and
 * the correction matters because it changes what the port buys:
 *
 *     mean frame 364.5ms  —  grade 226.6ms (62%)   <- the arithmetic itself
 *                            decode  96.5ms (26%)   <- YUV->RGB
 *                            encode  60.4ms (16%)   <- RGB->YUV
 *                            readback 4.3ms  (1%)   <- NOT the dominant cost
 *
 * The readback is nearly free; the arithmetic was the cost, and the decode/encode pair
 * exists only because the pixels had to come to the CPU to be worked on. So going GL
 * wins on THREE counts — the GPU does the arithmetic, and both conversions stop
 * existing — which is a bigger win than the old claim predicted, for a different reason.
 * Do not restore the old explanation: it was measured false.
 *
 * The ladder could not have fixed this. At 11x over budget it pinned the device at level
 * 4 on 509 of 521 frames, which switches face sculpting off entirely and drops skin
 * smoothing from 24 taps to 8 — the owner reported exactly that (sculpting, skin and
 * pore smoothing doing nothing; cheap teeth whitening, which survives the ladder,
 * working fine). The fix is to stop the frames being slow, not to shed more.
 *
 * WHAT this is NOT. This is the colour chain only. Face geometry (warp), makeup, the
 * mesh-drawn effects, the background composite, the post tail and the segmentation skin
 * gate all still run on the CPU, so a frame that needs any of them takes the CPU path
 * whole. `EffectsVideoProcessor.glEligible` is the one place that decides, per frame;
 * this class is never a replacement for the CPU grade, only a fast path beside it.
 * On the measured device 146 of 521 frames (28%) qualified.
 *
 * PARITY. This is the third implementation of one transfer (Kotlin CPU, Swift CIKL, now
 * GLSL). Their shared contract is `test/parity/parity_color_math.dart`, and every
 * constant below is annotated with the name it mirrors. Changing one of the three
 * without the other two is a cross-platform look divergence, which is the bug class
 * that contract exists to catch.
 *
 * COLOUR SPACE. Textures are RGBA8 sampled with the default (non-sRGB) internal format,
 * so `texture2D` returns the byte values normalized — the same sRGB-encoded numbers
 * `CpuEffects` works on. No transfer conversion here, unlike iOS, which works in a
 * linear space and converts at each kernel boundary.
 */
class GlGrade {

    class Output(val textureId: Int, val width: Int, val height: Int)

    // ---- Grade parameters. Names and ranges MIRROR CpuEffects. ----
    @Volatile var smoothing = 0f
    @Volatile var textureDetail = 0.5f
    @Volatile var clarity = 0f
    @Volatile var whitening = 0f
    @Volatile var skinAmount = 0f
    @Volatile var skinToneShift = 0f
    @Volatile var filterIntensity = 1f

    /** Degrade-ladder ring cap (1..3). MIRROR `CpuEffects.smoothingRingCap`. */
    @Volatile var smoothingRingCap = 3

    /** Sampled face-skin chroma centre; `false` selects the fixed fallback window. */
    @Volatile var skinAdaptive = false
    @Volatile var skinCb = 0.425f
    @Volatile var skinCr = 0.415f
    @Volatile var skinYLo = 0f
    @Volatile var skinYHi = 0f

    /** Face box in pixels; `faceBoxHalfW <= 0` means no face this frame. */
    @Volatile var faceBoxCx = 0f
    @Volatile var faceBoxCy = 0f
    @Volatile var faceBoxHalfW = 0f
    @Volatile var faceBoxHalfH = 0f

    /** Landmark-derived face width; drives the bilateral radii. */
    @Volatile var faceWidthPx = 0f

    /** Last non-zero [faceWidthPx], and how many frames it has been coasted for. */
    private var lastFaceWidthPx = 0f
    private var faceCoast = 0

    /** EMA of the face width; every kernel radius is derived from THIS, never raw. */
    private var fwSmoothed = 0f

    private var ready = false
    private var loggedGlError = false

    private var copyProgram: GlShader? = null
    private var lowpassProgram: GlShader? = null
    private var gradeProgram: GlShader? = null

    private var fbo = 0

    private var srcTex = 0
    private var lpTex = 0
    private var texW = 0
    private var texH = 0

    private var lutTex = 0
    private var skinTex = 0
    private var bgTex = 0
    private var exclTex = 0
    private var exclW = 0
    private var exclH = 0
    private var neutralTex = 0

    private val fullQuad: FloatBuffer = GlUtil.createFloatBuffer(
        floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
    )
    private val texQuad: FloatBuffer = GlUtil.createFloatBuffer(
        floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f)
    )

    @Volatile private var pendingLut: Bitmap? = null
    @Volatile private var pendingSkin: Bitmap? = null
    @Volatile private var pendingBg: Bitmap? = null
    @Volatile private var clearLut = false
    @Volatile private var clearSkin = false
    @Volatile private var pendingExcl: ByteArray? = null
    @Volatile private var pendingExclW = 0
    @Volatile private var pendingExclH = 0
    @Volatile private var clearExcl = false

    fun setLutBitmap(bmp: Bitmap?) { if (bmp == null) clearLut = true else pendingLut = bmp }

    fun setSkinBitmaps(skin: Bitmap?, bg: Bitmap?) {
        if (skin == null || bg == null) clearSkin = true else { pendingSkin = skin; pendingBg = bg }
    }

    /** Quarter-res facial-feature exclusion mask. MIRROR `CpuEffects.smoothExclMask`. */
    fun setExclusionMask(mask: ByteArray?, w: Int, h: Int) {
        if (mask == null || w <= 0 || h <= 0) {
            clearExcl = true
        } else {
            pendingExcl = mask; pendingExclW = w; pendingExclH = h
        }
    }

    /**
     * Grades [input] and returns a NEW texture the caller owns.
     *
     * A fresh output texture per frame, never a reused one: the encoder holds the frame
     * past this call, so writing the next frame into the same texture would corrupt the
     * one in flight. The caller returns it via [releaseTexture].
     */
    fun render(input: VideoFrame.TextureBuffer): Output {
        ensureGl()
        uploadPending()

        val w = input.width
        val h = input.height
        ensureTargets(w, h)

        val texMatrix = RendererCommon.convertMatrixFromAndroidGraphicsMatrix(input.transformMatrix)
        val isOes = input.type == VideoFrame.TextureBuffer.Type.OES

        // ---- Pass 1: camera texture -> srcTex, applying the transform ----
        bindTarget(srcTex, w, h)
        val copy = copyProgram!!
        copy.useProgram()
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(
            if (isOes) GLES11Ext.GL_TEXTURE_EXTERNAL_OES else GLES20.GL_TEXTURE_2D, input.textureId
        )
        GLES20.glUniform1i(copy.getUniformLocation("sTex"), 0)
        GLES20.glUniformMatrix4fv(copy.getUniformLocation("uTexMatrix"), 1, false, texMatrix, 0)
        drawQuad(copy)

        val sm = smoothing.coerceIn(0f, 1f)
        val cl = clarity.coerceIn(-1f, 1f)
        val needLowpass = sm > 0f || cl != 0f

        // ---- Pass 2: srcTex -> lpTex, the edge-preserving low-pass ----
        if (needLowpass) {
            bindTarget(lpTex, w, h)
            val lp = lowpassProgram!!
            lp.useProgram()
            bind2D(0, srcTex, lp, "sTex")
            GLES20.glUniform2f(lp.getUniformLocation("uTexel"), 1f / w, 1f / h)
            GLES20.glUniformMatrix4fv(lp.getUniformLocation("uTexMatrix"), 1, false, IDENTITY, 0)

            // Adaptive radii from the measured face width. MIRROR CpuEffects.lowpass.
            // Radii grow with the slider. The tap COUNT is fixed at 24, so reaching
            // further costs nothing — and the band a viewer calls "uneven skin" lives
            // at roughly 8-20 px, which radii of 2/4/8 (a 168 px face) never averaged.
            val reach = 1f + RADIUS_REACH * sm
            // Coast the face width across a brief loss of tracking.
            //
            // Without this, one missed detection drops the radii from 9/22/39 px to
            // the no-face fallback 2/5/9 — the smoothing does not soften, it VANISHES
            // and then snaps back. The owner saw exactly that when he moved the phone
            // side to side: "the filter stops applying to me".
            //
            // A face does not change size between frames, so the last known width is a
            // far better estimate than a constant. Held for COAST_FRAMES and then
            // released, so a genuinely empty scene still ends up on the fallback.
            if (faceWidthPx > 1f) {
                lastFaceWidthPx = faceWidthPx
                faceCoast = 0
            } else if (lastFaceWidthPx > 1f && faceCoast < COAST_FRAMES) {
                faceCoast++
            } else {
                lastFaceWidthPx = 0f
            }
            val fwRaw = if (faceWidthPx > 1f) faceWidthPx else lastFaceWidthPx
            // Smooth the face width before ANY kernel geometry is derived from it.
            //
            // It is re-derived from landmarks every frame and jitters even on a still
            // subject — measured 69 -> 69 -> 63 px on consecutive frames. Every radius
            // below is a function of it, and the radii used to be truncated with
            // .toInt(), so the kernel SNAPPED between integer sizes frame to frame.
            // The low-pass then changed shape, and with it everything that reads it:
            // the structure gate, the blemish mask, clarity.
            //
            // That is the flicker that got the spot-healing pass blamed and switched
            // off. The heal arithmetic was not the unstable part; its inputs were.
            // None of the reference beauty filters (GPUImage BeautifyFilter, YuAo
            // HighPassSkinSmoothing, gpupixel) has a per-frame-varying kernel at all —
            // they use fixed radii and are structurally incapable of this artifact.
            fwSmoothed = if (fwSmoothed <= 1f) fwRaw
            else fwSmoothed + (fwRaw - fwSmoothed) * FACE_W_EMA
            val fwpx = fwSmoothed
            val r1: Float
            val r2: Float
            val r3: Float
            if (fwpx > 1f) {
                // Continuous, NOT .toInt(): truncation snapped the kernel between
                // integer sizes as the (jittery) face width crossed a boundary. The
                // sampler takes a float offset perfectly well.
                r1 = (fwpx * 0.012f * reach).coerceIn(1f, 24f)
                r2 = (fwpx * 0.028f * reach).coerceIn(2f, 32f)
                r3 = (fwpx * 0.050f * reach).coerceIn(3f, 40f)
            } else {
                r1 = 2f * reach; r2 = 5f * reach; r3 = 9f * reach
            }
            GLES20.glUniform3f(lp.getUniformLocation("uRadii"), r1, r2, r3)

            // Edge hardness. At 8.0 the blur will not cross ANY luminance step — and a
            // freckle, a dark spot and an under-eye shadow ARE luminance steps, so the
            // pass was protecting exactly what the control is asked to remove.
            // Measured on the forehead at slider 100, hardness 8: the "uneven skin"
            // band (8 px apart) fell 13.30 -> 11.79, i.e. 11%.
            //
            // Softening it with the slider lets the blur average across blemishes.
            // Real facial structure is NOT protected by this term afterwards — it is
            // protected by the facial-feature exclusion mask the grade pass already
            // applies (uHasExcl), which knows where lips and brows are instead of
            // guessing from contrast.
            // ...but only the INNER ring may cross freely. A single softened value for
            // all three let the outer ring — up to 30 px away at a 400 px face — average
            // beard, brow and eye socket into the cheek: the owner saw grey smudges
            // beside his eyes and along his jaw that moved with him. Contrast alone
            // cannot tell a freckle from a beard; DISTANCE can. Near samples are almost
            // certainly the same patch of skin, far ones are probably another feature,
            // so hardness rises with the radius.
            GLES20.glUniform3f(
                lp.getUniformLocation("uEdge"),
                EDGE_HARD_MAX - (EDGE_HARD_MAX - EDGE_INNER_MIN) * sm,
                EDGE_HARD_MAX - (EDGE_HARD_MAX - EDGE_MID_MIN) * sm,
                EDGE_HARD_MAX - (EDGE_HARD_MAX - EDGE_OUTER_MIN) * sm,
            )

            // Ring count: clarity forces all three (its band is independent of the
            // smoothing slider), otherwise the slider drops the lightly-weighted outer
            // rings. The degrade cap clamps either. MIRROR CpuEffects.lowpass.
            val fullRings = cl != 0f
            val smRings = when {
                fullRings -> 3
                sm < RING_DROP3_BELOW -> 1
                sm < RING_DROP2_BELOW -> 2
                else -> 3
            }
            val rings = minOf(smRings, smoothingRingCap.coerceIn(1, 3))
            GLES20.glUniform1f(lp.getUniformLocation("uRings"), rings.toFloat())

            // NO face crop on this path — the whole frame is low-passed.
            //
            // The crop was a work-saving trick inherited from the CPU path: skip the 24
            // taps outside a box around the face, because the skin weight zeroes them
            // downstream anyway. That reasoning holds only while smoothing is weak. With
            // the slider actually reaching skin, the box edge became a hard line — the
            // owner saw a RECTANGLE of smoothed face with untouched skin around it, and
            // he is right: the crop has no soft edge and never did.
            //
            // Enlarging or feathering the box would be defending an optimisation the GPU
            // does not need. The pass is a full-screen quad either way; the branch saved
            // only texture fetches, and the entire low-pass measures ~5 ms of a 33 ms
            // budget. Correctness wins; the crop is gone.
            drawQuad(lp)
            // The blurred band itself. If ITS roughness is close to the source's, the
            // bilateral is not removing the fine texture and no mixing weight
            // downstream can put smoothing back — a different bug from a starved mask.
        }

        // ---- Pass 3: srcTex + lpTex -> a fresh output texture ----
        val outTex = GlUtil.generateTexture(GLES20.GL_TEXTURE_2D)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, outTex)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null
        )
        bindTarget(outTex, w, h)

        val fx = gradeProgram!!
        fx.useProgram()
        GLES20.glUniformMatrix4fv(fx.getUniformLocation("uTexMatrix"), 1, false, IDENTITY, 0)
        bind2D(0, srcTex, fx, "sSrc")
        bind2D(1, if (needLowpass) lpTex else srcTex, fx, "sLp")
        bind2D(2, if (lutTex != 0) lutTex else neutralTex, fx, "sLut")
        bind2D(3, if (skinTex != 0) skinTex else neutralTex, fx, "sSkinLut")
        bind2D(4, if (bgTex != 0) bgTex else neutralTex, fx, "sBgLut")
        bind2D(5, if (exclTex != 0) exclTex else neutralTex, fx, "sExcl")

        GLES20.glUniform1f(fx.getUniformLocation("uLowpass"), if (needLowpass) 1f else 0f)
        GLES20.glUniform1f(fx.getUniformLocation("uSmoothing"), sm)
        // One slider, one idea of "good skin": the same control that smooths also
        // fills spots and lifts under-eye shadow, because that is what a user means
        // by it. Four separate sliders for one outcome was the owner's complaint.
        GLES20.glUniform2f(fx.getUniformLocation("uTexel"), 1f / w, 1f / h)
        // Structure-gate tap distance: a fraction of the face, so "large" means the
        // same thing whether the subject is leaning into the camera or sitting back.
        GLES20.glUniform1f(
            fx.getUniformLocation("uEdgeStep"),
            // Floor 1.5, not 4: at EDGE_STEP_FACE_FRAC a 385 px face wants 3.1 texels,
            // so a floor of 4 pinned this uniform at exactly 4.0 for every realistic
            // face size and the face-scaling below it never took effect.
            (if (fwSmoothed > 1f) fwSmoothed * EDGE_STEP_FACE_FRAC else 3f)
                .coerceIn(1.5f, 24f),
        )
        GLES20.glUniform1f(fx.getUniformLocation("uDetail"), textureDetail.coerceIn(0f, 1f))
        GLES20.glUniform1f(fx.getUniformLocation("uClarity"), cl)
        GLES20.glUniform1f(fx.getUniformLocation("uWhitening"), whitening.coerceIn(0f, 1f))
        GLES20.glUniform1f(
            fx.getUniformLocation("uSkinAmount"),
            if (skinTex != 0 && bgTex != 0) skinAmount.coerceIn(0f, 1f) else 0f
        )
        GLES20.glUniform1f(fx.getUniformLocation("uSkinShift"), skinToneShift.coerceIn(-1f, 1f))
        GLES20.glUniform1f(
            fx.getUniformLocation("uLutMix"),
            if (lutTex != 0) filterIntensity.coerceIn(0f, 1f) else 0f
        )
        GLES20.glUniform1f(fx.getUniformLocation("uHasExcl"), if (exclTex != 0) 1f else 0f)
        GLES20.glUniform1f(fx.getUniformLocation("uSkinAdaptive"), if (skinAdaptive) 1f else 0f)
        GLES20.glUniform2f(fx.getUniformLocation("uSkinCbCr"), skinCb, skinCr)
        GLES20.glUniform2f(fx.getUniformLocation("uSkinYBand"), skinYLo, skinYHi)

        drawQuad(fx)

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)

        // The frame leaves this thread the instant we return, and whoever consumes it —
        // the preview renderer, the encoder — samples the texture from ANOTHER context.
        // GL commands are asynchronous: without a sync point the consumer can bind a
        // texture the GPU has not finished writing.
        //
        // Measured, 2026-09-11, HONOR BRP-NX1: a glReadPixels probe pulled a correct
        // image out of this very framebuffer (skin tones, tracking the light frame to
        // frame) while the preview was black and flickering. A correct render that
        // arrives late reads exactly like a broken shader — which is the whole reason
        // this glFinish is here and not an optimisation to be tidied away later.
        //
        // glFinish rather than a fence: fences need EGL_KHR_fence_sync and a second
        // context to wait on, and this path already costs a fraction of the CPU grade it
        // replaces. Correct first; a fence is an optimisation to measure later.
        GLES20.glFinish()
        val err = GLES20.glGetError()
        if (err != GLES20.GL_NO_ERROR && !loggedGlError) {
            loggedGlError = true
            android.util.Log.e(
                TAG,
                "render: glGetError=0x" + Integer.toHexString(err) +
                    " (w=" + w + " h=" + h + " oes=" + isOes + ") — graded output is likely " +
                    "wrong; check EGL context currency on the capture thread.",
            )
        }
        return Output(outTex, w, h)
    }

    /**
     * Grade [input] on the GPU and read the result back as packed `0xRRGGBB` into
     * [out] — the HYBRID path, for a frame that still needs CPU work afterwards.
     *
     * WHY. Measured on an HONOR BRP-NX1 with a preset applied (retouch on, so the
     * pure-GL path is refused): frame 590 ms, of which the CPU colour grade was
     * 487 ms and ALL the landmark overlay work — teeth, eyes, under-eye, blush —
     * was 11.5 ms. The expensive part is the per-pixel grade; the part that forces
     * the CPU is cheap and sparse. Splitting them keeps the grade where it belongs
     * and costs one readback.
     *
     * Returns false if the GL grade could not run, which leaves the caller on the
     * unchanged full-CPU path.
     */
    fun renderToPixels(input: VideoFrame.TextureBuffer, out: IntArray): Boolean {
        val w = input.width
        val h = input.height
        if (out.size < w * h) return false
        val res = try {
            render(input)
        } catch (e: Throwable) {
            android.util.Log.e(TAG, "GlGrade: hybrid render failed → CPU path", e)
            return false
        }
        return try {
            val n = w * h * 4
            var buf = readbackBuf
            if (buf == null || buf.capacity() < n) {
                buf = ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())
                readbackBuf = buf
            }
            bindTarget(res.textureId, w, h)
            buf.rewind()
            GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
            var bytes = readbackBytes
            if (bytes == null || bytes.size < n) {
                bytes = ByteArray(n)
                readbackBytes = bytes
            }
            buf.rewind()
            buf.get(bytes, 0, n)
            // glReadPixels origin is bottom-left; the CPU buffer is top-left, so the
            // rows are written back in reverse.
            var di = 0
            for (y in h - 1 downTo 0) {
                var si = y * w * 4
                val end = di + w
                while (di < end) {
                    out[di++] = ((bytes[si].toInt() and 0xFF) shl 16) or
                        ((bytes[si + 1].toInt() and 0xFF) shl 8) or
                        (bytes[si + 2].toInt() and 0xFF)
                    si += 4
                }
            }
            true
        } catch (e: Throwable) {
            android.util.Log.e(TAG, "GlGrade: readback failed → CPU path", e)
            false
        } finally {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
            releaseTexture(res.textureId)
        }
    }

    private var readbackBuf: ByteBuffer? = null
    private var readbackBytes: ByteArray? = null

    /** Releases an output texture. MUST run on the GL thread. */
    fun releaseTexture(textureId: Int) {
        if (textureId != 0) GLES20.glDeleteTextures(1, intArrayOf(textureId), 0)
    }

    private fun bindTarget(tex: Int, w: Int, h: Int) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, tex, 0
        )
        GLES20.glViewport(0, 0, w, h)
    }

    private fun drawQuad(shader: GlShader) {
        shader.setVertexAttribArray("aPos", 2, fullQuad)
        shader.setVertexAttribArray("aTex", 2, texQuad)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun bind2D(unit: Int, tex: Int, shader: GlShader, name: String) {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glUniform1i(shader.getUniformLocation(name), unit)
    }

    private fun ensureGl() {
        if (ready) return
        // GlShader compiles and links here, and THROWS on failure (no current EGL
        // context on this thread, or a driver that rejects the source). The throw
        // propagates to the caller, which falls back to the CPU path for the session.
        copyProgram = GlShader(VERTEX, COPY_OES_FRAGMENT)
        lowpassProgram = GlShader(VERTEX, LOWPASS_FRAGMENT)
        gradeProgram = GlShader(VERTEX, GRADE_FRAGMENT)
        val fb = IntArray(1); GLES20.glGenFramebuffers(1, fb, 0); fbo = fb[0]
        neutralTex = makeNeutralTexture()
        ready = true
        android.util.Log.i(TAG, "GlGrade: shaders compiled, FBO ready.")
    }

    private fun ensureTargets(w: Int, h: Int) {
        if (srcTex != 0 && texW == w && texH == h) return
        deleteTex(srcTex); deleteTex(lpTex)
        srcTex = allocTarget(w, h)
        lpTex = allocTarget(w, h)
        texW = w; texH = h
    }

    private fun allocTarget(w: Int, h: Int): Int {
        val t = GlUtil.generateTexture(GLES20.GL_TEXTURE_2D)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null
        )
        return t
    }

    private fun uploadPending() {
        if (clearLut) { deleteTex(lutTex); lutTex = 0; clearLut = false }
        if (clearSkin) {
            deleteTex(skinTex); deleteTex(bgTex); skinTex = 0; bgTex = 0; clearSkin = false
        }
        if (clearExcl) { deleteTex(exclTex); exclTex = 0; exclW = 0; exclH = 0; clearExcl = false }
        pendingLut?.let { deleteTex(lutTex); lutTex = uploadBitmap(it); pendingLut = null }
        pendingSkin?.let { deleteTex(skinTex); skinTex = uploadBitmap(it); pendingSkin = null }
        pendingBg?.let { deleteTex(bgTex); bgTex = uploadBitmap(it); pendingBg = null }
        pendingExcl?.let { m ->
            val mw = pendingExclW
            val mh = pendingExclH
            pendingExcl = null
            if (mw > 0 && mh > 0 && m.size >= mw * mh) uploadExcl(m, mw, mh)
        }
    }

    private fun uploadExcl(mask: ByteArray, w: Int, h: Int) {
        val reuse = exclTex != 0 && exclW == w && exclH == h
        if (!reuse) {
            deleteTex(exclTex)
            exclTex = GlUtil.generateTexture(GLES20.GL_TEXTURE_2D)
            exclW = w; exclH = h
        }
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, exclTex)
        // Single-channel rows are not 4-byte aligned; without this a mask whose width
        // is not a multiple of 4 uploads skewed.
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
        val buf = ByteBuffer.allocateDirect(w * h)
        buf.put(mask, 0, w * h)
        buf.position(0)
        if (reuse) {
            GLES20.glTexSubImage2D(
                GLES20.GL_TEXTURE_2D, 0, 0, 0, w, h,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, buf
            )
        } else {
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE, w, h, 0,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, buf
            )
        }
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4)
    }

    private fun deleteTex(tex: Int) {
        if (tex != 0) GLES20.glDeleteTextures(1, intArrayOf(tex), 0)
    }

    private fun uploadBitmap(bmp: Bitmap): Int {
        val t = GlUtil.generateTexture(GLES20.GL_TEXTURE_2D)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t)
        android.opengl.GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bmp, 0)
        return t
    }

    /** A 1x1 stand-in so a sampler is never left unbound. */
    private fun makeNeutralTexture(): Int {
        val t = GlUtil.generateTexture(GLES20.GL_TEXTURE_2D)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t)
        val px = ByteBuffer.allocateDirect(4)
        px.put(byteArrayOf(0, 0, 0, 0))
        px.position(0)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, 1, 1, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, px
        )
        return t
    }

    /** Frees every GL object. MUST run on the GL thread. */
    fun dispose() {
        copyProgram?.release(); lowpassProgram?.release(); gradeProgram?.release()
        copyProgram = null; lowpassProgram = null; gradeProgram = null
        deleteTex(srcTex); deleteTex(lpTex); deleteTex(lutTex)
        deleteTex(skinTex); deleteTex(bgTex); deleteTex(exclTex); deleteTex(neutralTex)
        srcTex = 0; lpTex = 0; lutTex = 0; skinTex = 0; bgTex = 0; exclTex = 0; neutralTex = 0
        if (fbo != 0) { GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0); fbo = 0 }
        texW = 0; texH = 0; exclW = 0; exclH = 0
        ready = false
    }

    companion object {
        private const val TAG = "UtdVideoFx"

        /** Frames to read pixels back on during bring-up. */
        /** Pixels apart for the "uneven skin" band — blotches and spots, not noise. */
        private const val MID_STRIDE = 8

        // MIRROR CpuEffects — see parity_color_math.dart for the shared contract.
        /** Luminance-edge hardness at slider 0 — the historical single fixed value. */
        private const val EDGE_HARD_MAX = 8.0f
        /**
         * Hardness at slider 100, per ring. Soft up close so the blur crosses freckles
         * and pore shadow; progressively harder further out so it does NOT drag the
         * beard, brows or eye sockets into the cheek. 2.0 on all three rings produced
         * exactly that smearing on device.
         */
        private const val EDGE_INNER_MIN = 2.0f
        private const val EDGE_MID_MIN = 3.5f
        // The outer ring keeps its full hardness. Softening it at all let the 39 px
        // ring average across the hairline and the ear, which showed up as a
        // translucent halo around the head — and it buys almost nothing, because a
        // blemish is nowhere near 39 px wide.
        private const val EDGE_OUTER_MIN = 5.0f
        /**
         * Extra bilateral reach at slider 100, as a fraction of the base radii.
         *
         * Raised from 0.6 on the owner's call after the structure gate landed: with
         * real edges protected by their own test, reaching further only costs
         * blemishes. The tap COUNT does not change, so this is free.
         */
        private const val RADIUS_REACH = 0.75f
        /**
         * Structure-gate tap distance, as a fraction of the face width.
         *
         * 0.045 (≈20 px on a 440 px face) was tried to stop the gate protecting
         * blemishes, and it broke the whole control: over 40 px, the ORDINARY shading
         * of a cheek or the side of a nose exceeds the gate threshold, so the gate
         * fired across most of the face and smoothing disappeared entirely.
         *
         * The gate has to measure a LOCAL step — a beard line against skin — not the
         * slow gradient of a curved surface. ~0.008 of the face is about 3 px, which
         * is the setting that was working.
         */
        private const val EDGE_STEP_FACE_FRAC = 0.008f
        /** Frames the last face width is held for after tracking drops (~1s at 30fps). */
        private const val COAST_FRAMES = 30
        /** EMA weight for the face width. Low: kernel size must not track jitter. */
        private const val FACE_W_EMA = 0.10f

        private const val RING_DROP3_BELOW = 0.25f
        private const val RING_DROP2_BELOW = 0.55f

        private val IDENTITY = floatArrayOf(
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
            0f, 0f, 1f, 0f,
            0f, 0f, 0f, 1f,
        )

        private const val VERTEX = """
            attribute vec4 aPos;
            attribute vec4 aTex;
            uniform mat4 uTexMatrix;
            varying vec2 vTex;
            void main() {
              gl_Position = aPos;
              vTex = (uTexMatrix * aTex).xy;
            }
        """

        private const val COPY_OES_FRAGMENT = """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 vTex;
            uniform samplerExternalOES sTex;
            void main() { gl_FragColor = texture2D(sTex, vTex); }
        """

        /**
         * Edge-preserving low-pass. MIRROR of `CpuEffects.lowpass` and the iOS
         * `skinLowpass` kernel: up to 3 rings of 8 compass neighbours at adaptive radii,
         * ring weights 1.0 / 0.6 / 0.35, and a luminance weight `exp(-|dLum| * 8)` that
         * stops the blur crossing an edge.
         */
        private const val LOWPASS_FRAGMENT = """
            precision highp float;
            varying vec2 vTex;
            uniform sampler2D sTex;
            uniform vec2 uTexel;
            uniform vec3 uRadii;
            uniform float uRings;
            // Luminance-edge hardness, PER RING (x = inner, y = mid, z = outer). High =
            // the blur refuses to cross a luminance step; low = it averages across it.
            // One value for all three rings cannot be right: see EDGE_HARD_* in Kotlin.
            uniform vec3 uEdge;

            const vec3 LUM = vec3(0.299, 0.587, 0.114);

            vec2 dirOf(int i) {
              if (i == 0) return vec2( 1.0,  0.0);
              if (i == 1) return vec2(-1.0,  0.0);
              if (i == 2) return vec2( 0.0,  1.0);
              if (i == 3) return vec2( 0.0, -1.0);
              if (i == 4) return vec2( 1.0,  1.0);
              if (i == 5) return vec2(-1.0,  1.0);
              if (i == 6) return vec2( 1.0, -1.0);
              return vec2(-1.0, -1.0);
            }

            void main() {
              vec3 c = texture2D(sTex, vTex).rgb;
              float lum = dot(c, LUM);
              vec3 sum = c;
              float wsum = 1.0;
              for (int i = 0; i < 8; i++) {
                vec2 d = dirOf(i);
                // Ring 1 always; the outer two are uniform-branched, so the whole draw
                // takes one path and the skipped taps are genuinely not fetched.
                vec3 s1 = texture2D(sTex, clamp(vTex + d * uTexel * uRadii.x, 0.0, 1.0)).rgb;
                float w1 = exp(-abs(dot(s1, LUM) - lum) * uEdge.x);
                sum += s1 * w1; wsum += w1;

                if (uRings > 1.5) {
                  vec3 s2 = texture2D(sTex, clamp(vTex + d * uTexel * uRadii.y, 0.0, 1.0)).rgb;
                  float w2 = exp(-abs(dot(s2, LUM) - lum) * uEdge.y) * 0.6;
                  sum += s2 * w2; wsum += w2;
                }
                if (uRings > 2.5) {
                  vec3 s3 = texture2D(sTex, clamp(vTex + d * uTexel * uRadii.z, 0.0, 1.0)).rgb;
                  float w3 = exp(-abs(dot(s3, LUM) - lum) * uEdge.z) * 0.35;
                  sum += s3 * w3; wsum += w3;
                }
              }
              gl_FragColor = vec4(sum / wsum, 1.0);
            }
        """

        /**
         * The grade, in `CpuEffects.gradeBand` order: frequency-separated smoothing ->
         * clarity -> skin dual-LUT -> skin-tone shift -> filter LUT -> whitening.
         */
        private const val GRADE_FRAGMENT = """
            precision highp float;
            varying vec2 vTex;
            uniform sampler2D sSrc;
            uniform sampler2D sLp;
            uniform sampler2D sLut;
            uniform sampler2D sSkinLut;
            uniform sampler2D sBgLut;
            uniform sampler2D sExcl;

            uniform float uLowpass;
            uniform float uSmoothing;
            uniform float uDetail;
            uniform float uClarity;
            uniform float uWhitening;
            uniform float uSkinAmount;
            uniform float uSkinShift;
            uniform float uLutMix;
            uniform float uHasExcl;
            uniform float uSkinAdaptive;
            /** One source texel, for the structure gate's gradient taps. */
            uniform vec2 uTexel;
            /** Structure-gate tap distance, in texels. Scaled to the face so that the
             *  gate measures large-scale structure and not a blemish's own edge. */
            uniform float uEdgeStep;
            /** Healing strength (spots + under-eye shadow), 0 = off. */
            uniform vec2 uSkinCbCr;
            uniform vec2 uSkinYBand;

            const vec3 LUM = vec3(0.299, 0.587, 0.114);
            // The exact rationals of Android's integer luma (77r + 150g + 29b) >> 8, so
            // the float and byte forms describe one curve. MIRROR whitenLum* in the
            // parity contract.
            const vec3 WLUM = vec3(0.30078125, 0.5859375, 0.11328125);
            const float WHITEN_COEFF = 0.6;
            const float SKIN_SHIFT_DEG = 12.0;
            const float SKIN_TOL_CB = 0.085;
            const float SKIN_TOL_CR = 0.075;
            const float SKIN_CB_FIXED = 0.425;
            const float SKIN_CR_FIXED = 0.415;
            const float SKIN_TOL_CB_FIXED = 0.095;
            const float SKIN_TOL_CR_FIXED = 0.085;
            const float LUMA_GATE_FLOOR = 0.6;
            const float LUMA_BAND_MARGIN = 0.12;
            const float LUMA_LOOSE_LO = 1.2;
            const float LUMA_LOOSE_HI = 1.9;
            // MIRROR CpuEffects.BLEMISH_FLOOR / DETAIL_CRUSH — the reasoning and the
            // device measurement that set them live there. Short version: at 0.22 the
            // blemish mask was a gate, not a bias, and capped the slider at a measured
            // 10% roughness reduction on flat skin.
            const float BLEMISH_FLOOR = 0.90;
            const float DETAIL_CRUSH = 0.35;
            const float BLEMISH_LO = 0.02;
            const float BLEMISH_HI = 0.12;

            /** Structure gate: the gradient window over which smoothing is handed
             *  back to the original. The tap distance is uEdgeStep (face-scaled). */
            /** Darkness guard band as fractions of the face's own 20th-percentile luma:
             *  fully skin at or above SKIN_DARK_HI of it, not skin at or below SKIN_DARK_LO.
             *  0.85 leaves the shadowed side of a face untouched; 0.55 sits well above any
             *  beard or brow. MIRROR CpuEffects + iOS. */
            const float SKIN_DARK_LO = 0.55;
            const float SKIN_DARK_HI = 0.85;
            const float EDGE_GATE_LO = 0.030;
            const float EDGE_GATE_HI = 0.110;

            // Healing bands, in luminance below the local neighbourhood (0..1).
            // SPOT: fades in over LO..FULL, and fades back OUT over KEEP..MAX so that
            // anything as dark as a brow, a lash or a nostril is left completely alone.
            const float SPOT_LO = 0.020;
            const float SPOT_FULL = 0.050;
            /** `med` radius as a fraction of `wide` — a few spot-widths out. */
            const float MED_FRAC = 0.30;
            /**
             * How dark the surrounding AREA may be before this stops being treated as
             * an isolated mark. Low, because a beard or a brow drags its whole
             * neighbourhood down and a mole does not move it at all.
             */
            const float AREA_LO = 0.015;
            const float AREA_HI = 0.055;
            /** Hard ceiling on the lift, so no single pixel can be pushed far. */
            const float LIFT_CAP = 0.14;
            // NOTE: under-eye shadow is deliberately NOT handled here. A version that
            // keyed on "darker than a wide neighbourhood" lifted the shaded half of a
            // side-lit face and left a bright seam across the nose — because that test
            // cannot tell an eye bag from ordinary directional lighting. The band has
            // to be identified by POSITION (a landmark mask under each eye), not by
            // contrast, so it belongs with the face mesh and not in this shader's
            // constants. A spot IS identifiable by contrast, which is why the block
            // above works and this one was removed rather than re-tuned.

            /** Compass directions for the wide reference. */
            vec2 dirOfW(int i) {
              if (i == 0) return vec2( 1.0,  0.0);
              if (i == 1) return vec2(-1.0,  0.0);
              if (i == 2) return vec2( 0.0,  1.0);
              if (i == 3) return vec2( 0.0, -1.0);
              if (i == 4) return vec2( 0.7,  0.7);
              if (i == 5) return vec2(-0.7,  0.7);
              if (i == 6) return vec2( 0.7, -0.7);
              return vec2(-0.7, -0.7);
            }

            // 8x8 tiles of 64 in a 512x512 strip. Hardware bilinear covers r,g inside a
            // tile and the mix covers b across tiles, which IS trilinear — the same
            // interpolation CpuEffects.sampleCube does with TETRA_LUT off.
            vec3 lut(vec3 c, sampler2D tex) {
              vec3 q = clamp(c, 0.0, 1.0);
              float blue = q.b * 63.0;
              vec2 t1; t1.y = floor(floor(blue) / 8.0); t1.x = floor(blue) - t1.y * 8.0;
              vec2 t2; t2.y = floor(ceil(blue)  / 8.0); t2.x = ceil(blue)  - t2.y * 8.0;
              float sx = 0.125 - 1.0 / 512.0;
              float ox = 0.5 / 512.0 + sx * q.r;
              float oy = 0.5 / 512.0 + sx * q.g;
              vec2 p1 = vec2(t1.x * 0.125 + ox, t1.y * 0.125 + oy);
              vec2 p2 = vec2(t2.x * 0.125 + ox, t2.y * 0.125 + oy);
              return mix(texture2D(tex, p1).rgb, texture2D(tex, p2).rgb, fract(blue));
            }

            // Soft skin membership in YCbCr. MIRROR CpuEffects.skinWeight.
            float skinWeight(vec3 c) {
              float y  = dot(c, LUM);
              float cb = (c.b - y) * 0.564 + 0.5;
              float cr = (c.r - y) * 0.713 + 0.5;
              if (uSkinAdaptive < 0.5) {
                // No face sampled yet: a FEATHERED fixed window. Feathered, not a hard
                // box, so a no-face frame has no visible skin edge cutting through it.
                vec2 dF = vec2((cb - SKIN_CB_FIXED) / SKIN_TOL_CB_FIXED,
                               (cr - SKIN_CR_FIXED) / SKIN_TOL_CR_FIXED);
                return 1.0 - smoothstep(0.72, 1.0, length(dF));
              }
              vec2 d = vec2((cb - uSkinCbCr.x) / SKIN_TOL_CB,
                            (cr - uSkinCbCr.y) / SKIN_TOL_CR);
              float dist = length(d);
              float wChroma = 1.0 - smoothstep(0.72, 1.0, dist);
              if (uSkinYBand.y <= uSkinYBand.x) return wChroma;
              // Per-face luma gate: floor coverage for pixels inside this face's own luma
              // band that are at least loosely chroma-plausible. max(), so it only ever
              // ADDS coverage — this is what recovers dark skin in low light, which the
              // tight chroma gate alone drops.
              float band = smoothstep(uSkinYBand.x - LUMA_BAND_MARGIN, uSkinYBand.x, y) *
                           (1.0 - smoothstep(uSkinYBand.y, uSkinYBand.y + LUMA_BAND_MARGIN, y));
              float loose = 1.0 - smoothstep(LUMA_LOOSE_LO, LUMA_LOOSE_HI, dist);
              // DARKNESS GUARD — beard, brows, lashes, nostrils and the hairline are all
              // far darker than the face's own skin, but their chroma is near-neutral and
              // therefore sits INSIDE the sampled skin window, so the chroma test passed
              // them as skin and the smoother flattened a beard into a brown patch (device
              // report 2026-09-11). The structure gate cannot save it: inside a dense beard
              // the low-pass is flat, so only the beard's OUTLINE reads as structure.
              // Anchored to a FRACTION of the face's own 20th-percentile luma rather than a
              // fixed offset, so it scales with the lighting instead of erasing itself in a
              // dim room. Multiplies the whole weight — no path may smuggle a dark pixel in.
              float skin = max(wChroma, LUMA_GATE_FLOOR * band * loose);
              return skin * smoothstep(SKIN_DARK_LO * uSkinYBand.x, SKIN_DARK_HI * uSkinYBand.x, y);
            }

            // Luminance-preserving hue rotation. MIRROR CpuEffects.hueShift.
            vec3 hueShift(vec3 c, float dh) {
              float mx = max(c.r, max(c.g, c.b));
              float mn = min(c.r, min(c.g, c.b));
              float dd = mx - mn;
              float v = mx;
              float s = mx <= 1e-6 ? 0.0 : dd / mx;
              float h = 0.0;
              if (dd > 1e-6) {
                if (mx == c.r)      h = mod((c.g - c.b) / dd, 6.0);
                else if (mx == c.g) h = (c.b - c.r) / dd + 2.0;
                else                h = (c.r - c.g) / dd + 4.0;
                h /= 6.0;
              }
              h = fract(h + dh);
              float hh = h * 6.0;
              float cc = v * s;
              float x = cc * (1.0 - abs(mod(hh, 2.0) - 1.0));
              float m = v - cc;
              vec3 o;
              if (hh < 1.0)      o = vec3(cc, x, 0.0);
              else if (hh < 2.0) o = vec3(x, cc, 0.0);
              else if (hh < 3.0) o = vec3(0.0, cc, x);
              else if (hh < 4.0) o = vec3(0.0, x, cc);
              else if (hh < 5.0) o = vec3(x, 0.0, cc);
              else               o = vec3(cc, 0.0, x);
              return clamp(o + m, 0.0, 1.0);
            }

            void main() {
              vec3 orig = texture2D(sSrc, vTex).rgb;
              vec3 c = orig;

              if (uLowpass > 0.5) {
                vec3 lp = texture2D(sLp, vTex).rgb;
                if (uSmoothing > 0.0) {
                  float s = uSmoothing * skinWeight(orig);
                  // Facial-feature exclusion: no smoothing on lips and brows, so their
                  // structure survives a high slider instead of melting into the cheek.
                  if (uHasExcl > 0.5) s *= 1.0 - texture2D(sExcl, vec2(vTex.x, 1.0 - vTex.y)).r;

                  // STRUCTURE GATE — the piece this shader was missing, and the reason
                  // every attempt to strengthen the blur smeared the beard instead.
                  //
                  // The reference beauty filter everyone builds on (GPUImage's
                  // BeautifyFilter) runs a SEPARATE edge detector and skips smoothing
                  // where it fires: `if (canny.r < 0.2 && <skin test>) smooth else
                  // origin`. That is what lets it blur hard without destroying a beard
                  // — the protection comes from a dedicated edge pass, not from the
                  // blur's own range term. We were asking one luminance threshold
                  // inside the bilateral to do both jobs, and it can only do one:
                  // tight enough to save the beard meant tight enough to save every
                  // freckle too.
                  //
                  // The edge is measured on the LOW-PASS, not the original, and that
                  // is the whole trick: the blur has already removed pore- and
                  // spot-scale detail, so what still has a gradient there is
                  // structural (beard line, brow, lip, nostril) and a blemish is not.
                  // Free, too — `lp` is already computed and bound.
                  // The tap distance decides WHAT counts as structure, and a fixed 2
                  // texels counted everything. A blemish has a gradient too, so at 2
                  // texels the gate fired on the owner's cheek mark and protected the
                  // very thing the slider is asked to remove.
                  //
                  // At a distance scaled to the face (uEdgeStep), the two taps of a
                  // small mark land OUTSIDE it and read the same skin, so it does not
                  // register; a beard line or a brow separates two genuinely different
                  // regions at any distance and still does. Size again, not contrast.
                  vec2 e = uTexel * uEdgeStep;
                  float l0 = dot(texture2D(sLp, vTex + vec2( e.x, 0.0)).rgb, LUM);
                  float l1 = dot(texture2D(sLp, vTex + vec2(-e.x, 0.0)).rgb, LUM);
                  float l2 = dot(texture2D(sLp, vTex + vec2(0.0,  e.y)).rgb, LUM);
                  float l3 = dot(texture2D(sLp, vTex + vec2(0.0, -e.y)).rgb, LUM);
                  float edge = abs(l0 - l1) + abs(l2 - l3);
                  s *= 1.0 - smoothstep(EDGE_GATE_LO, EDGE_GATE_HI, edge);
                  // Blemish mask: bias smoothing toward blotchy areas and SPARE flat skin
                  // and fine pores, so the result reads as retouched and not as plastic.
                  if (s > 0.0) {
                    vec3 hfv = abs(orig - lp);
                    float hf = (hfv.r + hfv.g + hfv.b) / 3.0;
                    s *= BLEMISH_FLOOR + (1.0 - BLEMISH_FLOOR) *
                         smoothstep(BLEMISH_LO, BLEMISH_HI, hf);
                  }
                  // Frequency separation: keep uDetail of the high-frequency band, so
                  // pore texture comes back on top of the smoothed base — less of it
                  // the higher the slider, or detail alone would cap the effect.
                  // Algebraically this whole line is `mix(orig, lp, s * (1-detailKeep))`
                  // — the "frequency separation" framing adds no expressive power over
                  // a plain lerp, because nothing non-linear sits between the split and
                  // the recombination. detailKeep is therefore a silent inverse GAIN on
                  // the slider, and with the shipped defaults (uDetail 0.5) it capped a
                  // slider at 100 to 67.5% of a full blend. The reference filters blend
                  // to 100%. That is a direct, quantified answer to "why is theirs
                  // stronger", and it is not a mask or an edge problem.
                  //
                  // detailKeep now falls to 0 as the slider reaches the top, so 100
                  // means 100 regardless of what textureDetail happens to hold — the UI
                  // drives it too, but a preset that sets only `smoothing` must not
                  // silently inherit a 32% haircut.
                  float detailKeep = uDetail * (1.0 - uSmoothing);
                  c = mix(c, lp + (orig - lp) * detailKeep, s);
                }
                // Spot/blemish HEALING was implemented here and removed (2026-09-11).
                //
                // Smoothing blurs a dark mark; erasing one means REPLACING it with the
                // skin around it. Three attempts at that shipped a white blob at the face
                // edge, a bright seam across the nose, and a flicker — each a different
                // reference (neighbourhood mean, low-pass, wide sample) recomputed per
                // frame with nothing holding it steady. The owner's verdict was to drop
                // the feature, so the code is gone rather than left switched off.
                //
                // Anything that returns here needs temporal stabilisation and a landmark
                // mask, validated offline on still frames the way the face mesh port was.
                // A beauty control that flickers is worse than one that does nothing.

                // Clarity: signed local contrast on the original high-frequency band.
                if (uClarity != 0.0) c += (orig - lp) * uClarity;
                c = clamp(c, 0.0, 1.0);
              }

              if (uSkinAmount > 0.0) {
                float sw = skinWeight(c);
                vec3 graded = mix(lut(c, sBgLut), lut(c, sSkinLut), sw);
                c = mix(c, graded, uSkinAmount);
              }

              if (uSkinShift != 0.0) {
                float sw = skinWeight(c);
                if (sw > 0.0) c = mix(c, hueShift(c, SKIN_SHIFT_DEG * uSkinShift / 360.0), sw);
              }

              if (uLutMix > 0.0) c = mix(c, lut(c, sLut), uLutMix);

              if (uWhitening > 0.0) {
                // A LUMINANCE lift: ONE value added to all three channels, so every
                // channel difference survives — and those differences ARE the skin's
                // colour. The old per-channel push toward white shrank them (a skin tone
                // 200,150,140 lost 60% of its red-green distance at full strength), which
                // is what read as washed out. Headroom falls off quadratically, so a lit
                // forehead barely moves while shadows lift hard.
                float lum = dot(c, WLUM);
                float head = clamp(1.0 - lum, 0.0, 1.0);
                c = clamp(c + uWhitening * WHITEN_COEFF * head * head, 0.0, 1.0);
              }

              gl_FragColor = vec4(c, 1.0);
            }
        """
    }
}
