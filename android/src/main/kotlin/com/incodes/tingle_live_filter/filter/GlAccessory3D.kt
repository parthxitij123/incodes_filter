package com.incodes.tingle_live_filter.filter

import android.opengl.GLES20
import org.webrtc.GlShader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * A real 3D model (an [ObjModel]) worn on the face, drawn on the GPU over the finished frame.
 *
 * WHY. A PNG sprite is flat: turn the head and it shears, the arms never appear, and the far
 * side never disappears behind the face. This draws the actual model — frame, arms, tinted
 * lenses — placed by a head pose measured from the 478 mesh points (which carry depth), and
 * hides whatever the head itself would hide.
 *
 * HOW.
 *   1. [fitPose] builds a head frame (right, down, back axes), an origin midway between the
 *      eyes and a scale, all from the landmarks' own (x, y, z), so yaw, pitch and roll come
 *      from one 3D point set. Depth is in the same units as x (normalised by the frame
 *      width), so it needs no calibration.
 *   2. A depth-only pass writes the face mesh (pushed back a few millimetres) and a skull
 *      ellipsoid behind it. This is the occluder: when the head turns, the far arm falls
 *      behind it and is cut away; the near arm stays outside it and shows.
 *   3. The frame and arms draw opaque against that depth, then the lenses blend over.
 *
 * Orthographic on purpose: the landmarks' x and y are already image positions, so the model
 * only needs a consistent depth for ordering, not a camera.
 *
 * Head space is millimetres: +x toward the image right, +y down, +z toward the back of the
 * head, origin midway between the eyes. The model is fitted into it once ([buildModel]).
 */
class GlAccessory3D(
    /** Head-top pieces only: width, and where the base centre sits in head space (up from the
     *  eyes, back toward the middle of the head), millimetres. */
    private val topWidthMm: Float = 118f,
    private val topYMm: Float = -70f,
    private val topZMm: Float = 65f,
    /** Head-top pieces only: drop the back of the model, keeping the front and both sides. */
    private val frontOnly: Boolean = false,
    /** Head-top pieces only: height as a fraction of the model's own proportions (below 1 is
     *  wider than tall, like a worn crown). */
    private val topHeightScale: Float = 1f,
) {

    private class Part(
        val idx: ShortBuffer, val count: Int, val base: Int,
        val r: Float, val g: Float, val b: Float, val a: Float,
        val shine: Float, val gloss: Float, val sheen: Float,
        val textured: Boolean = false,
    )

    private var ready = false
    private var failed = false
    private var modelProg: GlShader? = null
    private var depthProg: GlShader? = null
    private var fbo = 0
    private var depthRb = 0
    private var rbW = 0
    private var rbH = 0

    // The fitted model: one vertex stream, a Part per material.
    private var modelSource: ObjModel? = null
    private var posBuf: FloatBuffer? = null
    private var nrmBuf: FloatBuffer? = null
    private var uvBuf: FloatBuffer? = null
    private var skullUv: FloatBuffer? = null
    private var texId = 0

    /** A head-top piece (a crown): no lenses, so it is placed on the head and nothing hides it. */
    private var headTop = false

    /** Some part starts past vertex 0, so every part rebinds its own run. */
    private var chunked = false
    private var solid: List<Part> = emptyList()
    private var glass: List<Part> = emptyList()

    private var skullPos: FloatBuffer? = null
    private var skullNrm: FloatBuffer? = null
    private var skullIdx: ShortBuffer? = null
    private var skullCount = 0

    // Face mesh occluder: positions are rebuilt every frame in frame pixels.
    private var meshPos: FloatBuffer? = null
    private var meshIdx: ShortBuffer? = null
    private var meshSource: MakeupMesh? = null

    // Pose state, smoothed across frames.
    private val sx = FloatArray(3)
    private val sy = FloatArray(3)
    private var sScale = 0f
    private var zSign = 0f
    private var haveSmooth = false
    private var lastNs = 0L
    private var logCount = 0

    private val rot = FloatArray(9)
    private val ctr = FloatArray(3)
    private val tmpA = FloatArray(3)
    private val tmpB = FloatArray(3)

    /** Draws [model] onto [targetTex] in place. Returns false when nothing was drawn (no
     *  depth in the snapshot). Throws on a GL setup failure. GL thread only. */
    fun draw(
        targetTex: Int, w: Int, h: Int,
        xy: FloatArray, z: FloatArray?, mesh: MakeupMesh?, alpha: Float, model: ObjModel,
    ): Boolean {
        if (z == null || xy.size < 2 * LM_COUNT || z.size < LM_COUNT || alpha <= 0.01f) return false
        ensureGl()
        ensureTargets(w, h)
        buildModel(model)
        if (!fitPose(xy, z, w, h)) return false

        val modelP = modelProg!!
        val depthP = depthProg!!
        val zr = ZRANGE_MM * sScale

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, targetTex, 0,
        )
        GLES20.glFramebufferRenderbuffer(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_DEPTH_ATTACHMENT, GLES20.GL_RENDERBUFFER, depthRb,
        )
        GLES20.glViewport(0, 0, w, h)
        GLES20.glClearDepthf(1f)
        GLES20.glDepthMask(true)
        GLES20.glClear(GLES20.GL_DEPTH_BUFFER_BIT)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthFunc(GLES20.GL_LESS)
        GLES20.glDisable(GLES20.GL_CULL_FACE)
        GLES20.glDisable(GLES20.GL_BLEND)

        // 1. Occluders: depth only. A head-top piece sits above the face and skull, so none.
        setModelUniforms(modelP, w, h, zr, alpha)
        if (!headTop) {
            GLES20.glColorMask(false, false, false, false)
            if (mesh != null) drawFaceMesh(depthP, mesh, xy, z, w, h, zr)
            setModelUniforms(modelP, w, h, zr, alpha)
            bindStream(modelP, skullPos!!, skullNrm!!, skullUv!!)
            skullIdx!!.position(0)
            GLES20.glDrawElements(GLES20.GL_TRIANGLES, skullCount, GLES20.GL_UNSIGNED_SHORT, skullIdx)
            GLES20.glColorMask(true, true, true, true)
        }

        // 2. Frame and arms, opaque.
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFuncSeparate(
            GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA, GLES20.GL_ZERO, GLES20.GL_ONE,
        )
        GLES20.glDepthFunc(GLES20.GL_LEQUAL)
        bindStream(modelP, posBuf!!, nrmBuf!!, uvBuf!!)
        for (p in solid) drawPart(modelP, p)
        // 3. Lenses over it: translucent, no depth write.
        GLES20.glDepthMask(false)
        for (p in glass) drawPart(modelP, p)

        GLES20.glDepthMask(true)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ZERO)
        GLES20.glFramebufferRenderbuffer(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_DEPTH_ATTACHMENT, GLES20.GL_RENDERBUFFER, 0,
        )
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        // Same reason GlMakeup ends with one: this writes into a texture another context
        // reads next.
        GLES20.glFinish()
        val err = GLES20.glGetError()
        if (err != GLES20.GL_NO_ERROR && !loggedError) {
            loggedError = true
            android.util.Log.w(TAG, "GlAccessory3D: GL error 0x${Integer.toHexString(err)}")
        }
        return true
    }

    private var loggedError = false

    // ---------------------------------------------------------------- pose

    private fun load(xy: FloatArray, z: FloatArray, w: Int, h: Int, ids: IntArray, dst: FloatArray) {
        var ax = 0f; var ay = 0f; var az = 0f
        for (id in ids) {
            ax += xy[2 * id] * w
            ay += xy[2 * id + 1] * h
            az += z[id] * w
        }
        val k = 1f / ids.size
        dst[0] = ax * k; dst[1] = ay * k; dst[2] = az * k
    }

    private fun len(v: FloatArray) = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

    private fun norm(v: FloatArray) {
        val l = len(v)
        if (l > 1e-6f) { v[0] /= l; v[1] /= l; v[2] /= l }
    }

    /** Head frame from the mesh. Fills [rot] (columns right, down, back), [ctr], [sScale]. */
    private fun fitPose(xy: FloatArray, z: FloatArray, w: Int, h: Int): Boolean {
        val a = tmpA; val b = tmpB
        // Right axis: left cheek edge -> right cheek edge.
        load(xy, z, w, h, ID_LEFT_EDGE, a)
        load(xy, z, w, h, ID_RIGHT_EDGE, b)
        val ex = floatArrayOf(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        val faceW = len(ex)
        if (faceW < 8f) return false
        // Down axis: forehead -> chin, made perpendicular to the right axis.
        load(xy, z, w, h, ID_TOP, a)
        load(xy, z, w, h, ID_CHIN, b)
        val ey = floatArrayOf(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        val x = floatArrayOf(ex[0], ex[1], ex[2]); norm(x)
        val d = ey[0] * x[0] + ey[1] * x[1] + ey[2] * x[2]
        val y = floatArrayOf(ey[0] - d * x[0], ey[1] - d * x[1], ey[2] - d * x[2]); norm(y)
        // Origin: midway between the eyes.
        val eL = FloatArray(3); val eR = FloatArray(3)
        load(xy, z, w, h, ID_EYE_L, eL)
        load(xy, z, w, h, ID_EYE_R, eR)
        val c = floatArrayOf((eL[0] + eR[0]) * 0.5f, (eL[1] + eR[1]) * 0.5f, (eL[2] + eR[2]) * 0.5f)

        // Back axis. x cross y points away from the camera for an unmirrored image; the nose
        // sits toward the camera, so test against it and latch the sign (the test is
        // meaningless near a 90 degree turn, where the nose lies in the x-y plane).
        var zx = x[1] * y[2] - x[2] * y[1]
        var zy = x[2] * y[0] - x[0] * y[2]
        var zz = x[0] * y[1] - x[1] * y[0]
        load(xy, z, w, h, ID_NOSE, a)
        val nx = a[0] - c[0]; val ny = a[1] - c[1]; val nz = a[2] - c[2]
        val nl = max(1e-3f, sqrt(nx * nx + ny * ny + nz * nz))
        val facing = (zx * nx + zy * ny + zz * nz) / nl
        if (abs(facing) > 0.45f || zSign == 0f) zSign = if (facing > 0f) -1f else 1f

        val now = System.nanoTime()
        if (!haveSmooth || now - lastNs > 400_000_000L) {
            for (i in 0..2) { sx[i] = x[i]; sy[i] = y[i] }
            sScale = faceW / FACE_W_MM
            haveSmooth = true
        } else {
            for (i in 0..2) {
                sx[i] += (x[i] - sx[i]) * AXIS_ALPHA
                sy[i] += (y[i] - sy[i]) * AXIS_ALPHA
            }
            sScale += (faceW / FACE_W_MM - sScale) * 0.35f
        }
        lastNs = now
        // Re-orthonormalise the smoothed axes.
        val ox = floatArrayOf(sx[0], sx[1], sx[2]); norm(ox)
        val dd = sy[0] * ox[0] + sy[1] * ox[1] + sy[2] * ox[2]
        val oy = floatArrayOf(sy[0] - dd * ox[0], sy[1] - dd * ox[1], sy[2] - dd * ox[2]); norm(oy)
        val oz0 = (ox[1] * oy[2] - ox[2] * oy[1]) * zSign
        val oz1 = (ox[2] * oy[0] - ox[0] * oy[2]) * zSign
        val oz2 = (ox[0] * oy[1] - ox[1] * oy[0]) * zSign
        rot[0] = ox[0]; rot[1] = ox[1]; rot[2] = ox[2]
        rot[3] = oy[0]; rot[4] = oy[1]; rot[5] = oy[2]
        rot[6] = oz0; rot[7] = oz1; rot[8] = oz2
        ctr[0] = c[0]; ctr[1] = c[1]; ctr[2] = c[2]

        if (DEBUG_POSE && ++logCount % 90 == 1) {
            val yaw = Math.toDegrees(kotlin.math.asin(oz0.coerceIn(-1f, 1f).toDouble())).toFloat()
            val pitch = Math.toDegrees(kotlin.math.asin((-oz1).coerceIn(-1f, 1f).toDouble())).toFloat()
            val roll = Math.toDegrees(kotlin.math.atan2(ox[1].toDouble(), ox[0].toDouble())).toFloat()
            android.util.Log.i(
                TAG,
                "model3d pose yaw=%.0f pitch=%.0f roll=%.0f scale=%.2fpx/mm zSign=%.0f"
                    .format(java.util.Locale.ROOT, yaw, pitch, roll, sScale, zSign),
            )
        }
        return true
    }

    // ---------------------------------------------------------------- draw helpers

    private fun setModelUniforms(p: GlShader, w: Int, h: Int, zr: Float, alpha: Float) {
        p.useProgram()
        GLES20.glUniformMatrix3fv(p.getUniformLocation("uR"), 1, false, rot, 0)
        GLES20.glUniform3f(p.getUniformLocation("uO"), ctr[0], ctr[1], ctr[2])
        GLES20.glUniform1f(p.getUniformLocation("uS"), sScale)
        GLES20.glUniform2f(p.getUniformLocation("uWH"), w.toFloat(), h.toFloat())
        GLES20.glUniform2f(p.getUniformLocation("uZ"), ctr[2], zr)
        GLES20.glUniform1f(p.getUniformLocation("uAlpha"), alpha.coerceIn(0f, 1f))
        // The frame is in the camera's own orientation, which is not upright, so the light
        // is built from the head's axes: from the upper left of the face, toward the camera.
        // rot[0..2] is the head's right axis and rot[3..5] its down axis, in frame space.
        GLES20.glUniform3f(
            p.getUniformLocation("uLight"),
            -0.35f * rot[0] - 0.55f * rot[3], -0.35f * rot[1] - 0.55f * rot[4], -0.75f,
        )
        GLES20.glUniform3f(p.getUniformLocation("uDown"), rot[3], rot[4], rot[5])
        GLES20.glUniform4f(p.getUniformLocation("uColor"), 0f, 0f, 0f, 1f)
        GLES20.glUniform1f(p.getUniformLocation("uShine"), 1f)
        GLES20.glUniform1f(p.getUniformLocation("uGloss"), 0f)
        GLES20.glUniform1f(p.getUniformLocation("uSheen"), 0f)
        GLES20.glUniform1f(p.getUniformLocation("uUseTex"), 0f)
    }

    /** [base] is the first vertex of a chunk: indices are 16-bit, so a big model is drawn in
     *  runs of vertices, each reached by starting the attribute pointers at its first one. */
    private fun bindStream(
        p: GlShader, pos: FloatBuffer, nrm: FloatBuffer, uv: FloatBuffer, base: Int = 0,
    ) {
        pos.position(base * 3); nrm.position(base * 3); uv.position(base * 2)
        p.setVertexAttribArray("aPos", 3, pos)
        p.setVertexAttribArray("aNrm", 3, nrm)
        p.setVertexAttribArray("aUV", 2, uv)
    }

    private fun drawPart(p: GlShader, part: Part) {
        if (part.base != 0 || chunked) bindStream(p, posBuf!!, nrmBuf!!, uvBuf!!, part.base)
        GLES20.glUniform4f(p.getUniformLocation("uColor"), part.r, part.g, part.b, part.a)
        GLES20.glUniform1f(p.getUniformLocation("uShine"), part.shine)
        GLES20.glUniform1f(p.getUniformLocation("uGloss"), part.gloss)
        GLES20.glUniform1f(p.getUniformLocation("uSheen"), part.sheen)
        val tex = part.textured && texId != 0
        GLES20.glUniform1f(p.getUniformLocation("uUseTex"), if (tex) 1f else 0f)
        if (tex) {
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texId)
            GLES20.glUniform1i(p.getUniformLocation("uTex"), 0)
        }
        part.idx.position(0)
        GLES20.glDrawElements(GLES20.GL_TRIANGLES, part.count, GLES20.GL_UNSIGNED_SHORT, part.idx)
    }

    private fun drawFaceMesh(
        p: GlShader, mesh: MakeupMesh, xy: FloatArray, z: FloatArray, w: Int, h: Int, zr: Float,
    ) {
        if (meshSource !== mesh || meshPos == null) {
            meshPos = ByteBuffer.allocateDirect(MakeupMesh.LANDMARKS * 3 * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer()
            val tris = mesh.tris
            val idx = ByteBuffer.allocateDirect(tris.size * 2).order(ByteOrder.nativeOrder()).asShortBuffer()
            idx.put(tris); idx.position(0)
            meshIdx = idx
            meshSource = mesh
        }
        val pos = meshPos!!
        val bias = OCCLUDER_BIAS_MM * sScale
        pos.position(0)
        for (i in 0 until MakeupMesh.LANDMARKS) {
            pos.put(xy[2 * i] * w)
            pos.put(xy[2 * i + 1] * h)
            pos.put(z[i] * w + bias)
        }
        pos.position(0)
        p.useProgram()
        GLES20.glUniform2f(p.getUniformLocation("uWH"), w.toFloat(), h.toFloat())
        GLES20.glUniform2f(p.getUniformLocation("uZ"), ctr[2], zr)
        p.setVertexAttribArray("aPos", 3, pos)
        val idx = meshIdx!!
        idx.position(0)
        GLES20.glDrawElements(GLES20.GL_TRIANGLES, mesh.tris.size, GLES20.GL_UNSIGNED_SHORT, idx)
    }

    // ---------------------------------------------------------------- GL setup

    private fun ensureGl() {
        if (ready) return
        modelProg = GlShader(MODEL_VERTEX, MODEL_FRAGMENT)
        depthProg = GlShader(DEPTH_VERTEX, DEPTH_FRAGMENT)
        val f = IntArray(1)
        GLES20.glGenFramebuffers(1, f, 0)
        fbo = f[0]
        buildSkull()
        ready = true
        android.util.Log.i(TAG, "GlAccessory3D: shaders compiled.")
    }

    private fun ensureTargets(w: Int, h: Int) {
        if (depthRb != 0 && rbW == w && rbH == h) return
        if (depthRb != 0) GLES20.glDeleteRenderbuffers(1, intArrayOf(depthRb), 0)
        val rb = IntArray(1)
        GLES20.glGenRenderbuffers(1, rb, 0)
        depthRb = rb[0]
        GLES20.glBindRenderbuffer(GLES20.GL_RENDERBUFFER, depthRb)
        GLES20.glRenderbufferStorage(GLES20.GL_RENDERBUFFER, GLES20.GL_DEPTH_COMPONENT16, w, h)
        GLES20.glBindRenderbuffer(GLES20.GL_RENDERBUFFER, 0)
        rbW = w; rbH = h
        // Completeness check once per size, against a throwaway colour attachment.
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t[0])
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null,
        )
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, t[0], 0,
        )
        GLES20.glFramebufferRenderbuffer(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_DEPTH_ATTACHMENT, GLES20.GL_RENDERBUFFER, depthRb,
        )
        val st = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
        GLES20.glFramebufferRenderbuffer(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_DEPTH_ATTACHMENT, GLES20.GL_RENDERBUFFER, 0,
        )
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        GLES20.glDeleteTextures(1, t, 0)
        if (st != GLES20.GL_FRAMEBUFFER_COMPLETE) {
            throw IllegalStateException("GlAccessory3D: framebuffer+depth refused (0x${Integer.toHexString(st)})")
        }
    }

    /**
     * Fits [model] into head space, once per model.
     *
     * The glass group (any group named steklo / glass / lens) is the anchor: its box centre
     * is placed midway between the eyes, horizontally and vertically, and its plane sits
     * [LENS_Z_MM] in front of them. The whole model is scaled so its overall width is
     * [MODEL_WIDTH_MM]. The model is read as +x width, +y up, +z toward the front; that is a
     * half-turn about x into head space (y down, z back), so it stays a proper rotation.
     */
    private fun buildModel(model: ObjModel) {
        if (modelSource === model) return
        val p = model.positions
        val n = model.vertexCount
        // Model axes: width is x; `up` and `front` (depth toward the camera) depend on how the
        // file was exported. Head space is x right, y down, z back, so down = -up and
        // back = -front; both orientations below are proper rotations.
        val ori = model.orientation
        val zUp = ori != ObjModel.Orientation.Y_UP_Z_FRONT
        val upAxis = if (zUp) 2 else 1
        val depthAxis = if (zUp) 1 else 2
        var upSign = if (ori == ObjModel.Orientation.Z_DOWN_Y_FRONT) -1f else 1f
        // back = +y when the front faces -y (Z-up file), else back = -z.
        var backSign = if (ori == ObjModel.Orientation.Z_UP_NEG_Y_FRONT) 1f else -1f
        var minX = Float.MAX_VALUE; var maxX = -Float.MAX_VALUE
        for (i in 0 until n) { val v = p[3 * i]; if (v < minX) minX = v; if (v > maxX) maxX = v }

        // Anchor: the box centre of the glass group, across and up; its mean depth.
        val anchor = model.groups.firstOrNull { isGlass(it.name) }
        headTop = anchor == null
        if (headTop) {
            // A crown is wide at the band and narrow at the top, whatever axes the file was
            // exported with: if the top quarter is wider than the bottom quarter the model
            // is upside down, so half-turn it about x (up and depth flip together).
            var lo = Float.MAX_VALUE; var hi = -Float.MAX_VALUE
            for (i in 0 until n) { val u = upSign * p[3 * i + upAxis]; if (u < lo) lo = u; if (u > hi) hi = u }
            val q = (hi - lo) / 4f
            var wLow = 0f; var nLow = 0; var wHigh = 0f; var nHigh = 0
            for (i in 0 until n) {
                val u = upSign * p[3 * i + upAxis]
                if (u < lo + q) { wLow += abs(p[3 * i]); nLow++ } else if (u > hi - q) { wHigh += abs(p[3 * i]); nHigh++ }
            }
            if (nLow > 0 && nHigh > 0 && wHigh / nHigh > wLow / nLow) { upSign = -upSign; backSign = -backSign }
        }
        var cx = (minX + maxX) / 2f
        var cu = 0f; var cd = 0f
        var offY = LENS_Y_MM; var offZ = LENS_Z_MM
        var k = MODEL_WIDTH_MM / max(1e-3f, maxX - minX)
        // Model-depth units; triangles centred further back than this are dropped.
        var clipBack = Float.MAX_VALUE
        if (headTop) {
            // Crown: base ring on the head, centred across and in depth, scaled to its own width.
            var u0 = Float.MAX_VALUE; var d0 = Float.MAX_VALUE; var d1 = -Float.MAX_VALUE
            for (i in 0 until n) {
                val u = upSign * p[3 * i + upAxis]; val d = p[3 * i + depthAxis]
                if (u < u0) u0 = u; if (d < d0) d0 = d; if (d > d1) d1 = d
            }
            k = topWidthMm / max(1e-3f, maxX - minX)
            cu = u0; cd = (d0 + d1) / 2f
            // A half model (cut through its axis, e.g. a half cone) is much shallower than wide:
            // centre on the axis, which sits half a width behind the front-most point.
            if (d1 - d0 < 0.75f * (maxX - minX)) cd = d1 - (maxX - minX) / 2f
            offY = topYMm; offZ = topZMm
            if (frontOnly) clipBack = 0.12f * (d1 - d0)
        } else if (anchor != null) {
            var ax0 = Float.MAX_VALUE; var ax1 = -Float.MAX_VALUE
            var au0 = Float.MAX_VALUE; var au1 = -Float.MAX_VALUE
            var ad = 0f
            for (s in anchor.indices) {
                val i = anchor.base + (s.toInt() and 0xFFFF)
                val x = p[3 * i]; val u = upSign * p[3 * i + upAxis]
                if (x < ax0) ax0 = x; if (x > ax1) ax1 = x
                if (u < au0) au0 = u; if (u > au1) au1 = u
                ad += p[3 * i + depthAxis]
            }
            cx = (ax0 + ax1) / 2f; cu = (au0 + au1) / 2f
            cd = ad / anchor.indices.size
        }
        val pb = ByteBuffer.allocateDirect(p.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val nb = ByteBuffer.allocateDirect(p.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val nrm = model.smoothNormals()
        for (i in 0 until n) {
            val up = upSign * p[3 * i + upAxis] - cu
            val depth = p[3 * i + depthAxis] - cd
            pb.put((p[3 * i] - cx) * k)
            pb.put(-up * k * (if (headTop) topHeightScale else 1f) + offY)
            pb.put(backSign * depth * k + offZ)
            nb.put(nrm[3 * i]); nb.put(-upSign * nrm[3 * i + upAxis]); nb.put(backSign * nrm[3 * i + depthAxis])
        }
        pb.position(0); nb.position(0)
        posBuf = pb; nrmBuf = nb
        val ub = ByteBuffer.allocateDirect(n * 2 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        model.uvs?.let { ub.put(it, 0, n * 2) }
        ub.position(0)
        uvBuf = ub
        uploadTexture(model)

        val s = ArrayList<Part>(); val g = ArrayList<Part>()
        for (grp in model.groups) {
            val gIdx = if (clipBack == Float.MAX_VALUE) grp.indices
            else frontTriangles(grp, p, depthAxis, backSign, cd, clipBack)
            val ib = ByteBuffer.allocateDirect(gIdx.size * 2).order(ByteOrder.nativeOrder()).asShortBuffer()
            ib.put(gIdx); ib.position(0)
            val nm = grp.name.lowercase()
            val c = grp.color
            when {
                texId != 0 -> s.add(Part(ib, gIdx.size, grp.base, 1f, 1f, 1f, 1f, 40f, 0.45f, 0f, true))
                isGlass(nm) -> g.add(
                    if (c != null) Part(ib, gIdx.size, grp.base, c[0], c[1], c[2], c[3], 90f, 1.1f, 1f)
                    else Part(ib, gIdx.size, grp.base, 0.035f, 0.045f, 0.06f, LENS_ALPHA, 90f, 1.1f, 1f),
                )
                nm.contains("metal") -> s.add(
                    if (c != null) Part(ib, gIdx.size, grp.base, c[0], c[1], c[2], 1f, 48f, 1.2f, 0f)
                    else Part(ib, gIdx.size, grp.base, 0.62f, 0.60f, 0.56f, 1f, 48f, 1.2f, 0f),
                )
                else -> s.add(
                    if (c != null) {
                        val bright = c[0] + c[1] + c[2] > 1.2f
                        Part(ib, gIdx.size, grp.base, c[0], c[1], c[2], 1f, if (bright) 40f else 64f, if (bright) 1.1f else 0.6f, 0f)
                    }
                    else Part(ib, gIdx.size, grp.base, 0.045f, 0.045f, 0.05f, 1f, 64f, 0.6f, 0f),
                )
            }
        }
        chunked = model.groups.any { it.base != 0 }
        solid = s; glass = g
        modelSource = model
        android.util.Log.i(
            TAG,
            "GlAccessory3D: model fitted — %d verts, scale %.3f mm/unit, %d solid + %d glass parts"
                .format(java.util.Locale.ROOT, n, k, s.size, g.size),
        )
    }

    /** [grp]'s triangles whose centre is no further back than [limit] from the model centre [cd]. */
    private fun frontTriangles(
        grp: ObjModel.Group, p: FloatArray, depthAxis: Int, backSign: Float, cd: Float, limit: Float,
    ): ShortArray {
        val src = grp.indices
        val out = ShortArray(src.size)
        var n = 0
        var t = 0
        while (t + 2 < src.size) {
            var back = 0f
            for (e in 0..2) {
                val v = grp.base + (src[t + e].toInt() and 0xFFFF)
                back += backSign * (p[3 * v + depthAxis] - cd)
            }
            if (back / 3f <= limit) { out[n++] = src[t]; out[n++] = src[t + 1]; out[n++] = src[t + 2] }
            t += 3
        }
        return out.copyOf(n)
    }

    /** Decodes the model's colour texture into a GL texture (mipmapped), once. */
    private fun uploadTexture(model: ObjModel) {
        if (texId != 0) { GLES20.glDeleteTextures(1, intArrayOf(texId), 0); texId = 0 }
        val bytes = model.texture ?: return
        val bmp = android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t[0])
        android.opengl.GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bmp, 0)
        GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR_MIPMAP_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        bmp.recycle()
        texId = t[0]
    }

    private fun isGlass(name: String): Boolean {
        val n = name.lowercase()
        return n.contains("steklo") || n.contains("glass") || n.contains("lens")
    }

    /** The skull the arms slip behind: an ellipsoid just inside the arms' path. */
    private fun buildSkull() {
        val lat = 10; val lon = 16
        val pos = ArrayList<Float>(); val nrm = ArrayList<Float>(); val idx = ArrayList<Short>()
        for (a in 0..lat) {
            val th = PI * a / lat
            for (b in 0..lon) {
                val ph = 2.0 * PI * b / lon
                val ux = (sin(th) * cos(ph)).toFloat()
                val uy = cos(th).toFloat()
                val uz = (sin(th) * sin(ph)).toFloat()
                pos.add(SKULL_RX * ux); pos.add(SKULL_CY + SKULL_RY * uy); pos.add(SKULL_CZ + SKULL_RZ * uz)
                nrm.add(ux); nrm.add(uy); nrm.add(uz)
            }
        }
        for (a in 0 until lat) {
            for (b in 0 until lon) {
                val i0 = a * (lon + 1) + b
                val i1 = i0 + lon + 1
                idx.add(i0.toShort()); idx.add(i1.toShort()); idx.add((i0 + 1).toShort())
                idx.add((i0 + 1).toShort()); idx.add(i1.toShort()); idx.add((i1 + 1).toShort())
            }
        }
        val pb = ByteBuffer.allocateDirect(pos.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        for (v in pos) pb.put(v)
        val nb = ByteBuffer.allocateDirect(nrm.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        for (v in nrm) nb.put(v)
        val ib = ByteBuffer.allocateDirect(idx.size * 2).order(ByteOrder.nativeOrder()).asShortBuffer()
        for (v in idx) ib.put(v)
        pb.position(0); nb.position(0); ib.position(0)
        skullPos = pb; skullNrm = nb; skullIdx = ib; skullCount = idx.size
        skullUv = ByteBuffer.allocateDirect(pos.size / 3 * 2 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    }

    fun release() {
        modelProg?.release(); modelProg = null
        depthProg?.release(); depthProg = null
        if (depthRb != 0) { GLES20.glDeleteRenderbuffers(1, intArrayOf(depthRb), 0); depthRb = 0 }
        if (fbo != 0) { GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0); fbo = 0 }
        rbW = 0; rbH = 0
        if (texId != 0) { GLES20.glDeleteTextures(1, intArrayOf(texId), 0); texId = 0 }
        uvBuf = null; skullUv = null
        modelSource = null; posBuf = null; nrmBuf = null; solid = emptyList(); glass = emptyList()
        skullPos = null; skullNrm = null; skullIdx = null
        meshPos = null; meshIdx = null; meshSource = null
        haveSmooth = false; zSign = 0f
        ready = false
    }

    companion object {
        private const val TAG = "UtdVideoFx"

        /** Logs the measured pose about once a second. Tuning only. */
        const val DEBUG_POSE = true

        private const val LM_COUNT = 478

        // Landmark groups (MediaPipe 468 + iris numbering).
        private val ID_LEFT_EDGE = intArrayOf(234, 93)
        private val ID_RIGHT_EDGE = intArrayOf(454, 323)
        private val ID_TOP = intArrayOf(10)
        private val ID_CHIN = intArrayOf(152)
        private val ID_EYE_L = intArrayOf(33, 133)
        private val ID_EYE_R = intArrayOf(263, 362)
        private val ID_NOSE = intArrayOf(1)

        /** Mesh cheek-edge to cheek-edge width, millimetres: the one anchor from which every
         *  other dimension is scaled to the frame. */
        private const val FACE_W_MM = 140f
        private const val AXIS_ALPHA = 0.55f

        /** Depth range the orthographic projection maps onto clip z, millimetres. */
        private const val ZRANGE_MM = 320f

        /** The face-mesh occluder is pushed this far back so the frame clears the cheeks and
         *  the nose bridge instead of z-fighting with them. */
        private const val OCCLUDER_BIAS_MM = 7f

        /** Overall width of the fitted model, millimetres (temple to temple across the rims). */
        private const val MODEL_WIDTH_MM = 145f

        /** Where the lenses sit relative to the point midway between the eyes: this far
         *  in front (negative z is toward the camera) and this far down. */
        private const val LENS_Z_MM = -21f
        private const val LENS_Y_MM = 2f
        private const val LENS_ALPHA = 0.62f

        // Skull occluder, head space.
        private const val SKULL_CY = -18f
        private const val SKULL_CZ = 88f
        private const val SKULL_RX = 66f
        private const val SKULL_RY = 95f
        private const val SKULL_RZ = 82f

        private const val DEPTH_VERTEX = """
            attribute vec3 aPos;
            uniform vec2 uWH;
            uniform vec2 uZ;
            void main() {
              gl_Position = vec4(
                aPos.x / uWH.x * 2.0 - 1.0,
                1.0 - aPos.y / uWH.y * 2.0,
                clamp((aPos.z - uZ.x) / uZ.y, -1.0, 1.0) * 0.98,
                1.0);
            }
        """

        private const val DEPTH_FRAGMENT = """
            precision mediump float;
            void main() { gl_FragColor = vec4(0.0); }
        """

        private const val MODEL_VERTEX = """
            attribute vec3 aPos;
            attribute vec3 aNrm;
            attribute vec2 aUV;
            uniform mat3 uR;
            uniform vec3 uO;
            uniform float uS;
            uniform vec2 uWH;
            uniform vec2 uZ;
            varying vec3 vN;
            varying vec2 vUV;
            void main() {
              vUV = aUV;
              vec3 q = uR * (aPos * uS) + uO;
              gl_Position = vec4(
                q.x / uWH.x * 2.0 - 1.0,
                1.0 - q.y / uWH.y * 2.0,
                clamp((q.z - uZ.x) / uZ.y, -1.0, 1.0) * 0.98,
                1.0);
              vN = uR * aNrm;
            }
        """

        private const val MODEL_FRAGMENT = """
            precision mediump float;
            uniform vec4 uColor;
            uniform float uShine;
            uniform float uGloss;
            uniform float uSheen;
            uniform float uAlpha;
            uniform vec3 uLight;
            uniform vec3 uDown;
            uniform float uUseTex;
            uniform sampler2D uTex;
            varying vec3 vN;
            varying vec2 vUV;
            void main() {
              vec4 t = texture2D(uTex, vUV);
              if (uUseTex > 0.5 && t.a < 0.5) discard;
              vec3 base = uUseTex > 0.5 ? t.rgb : uColor.rgb;
              vec3 n = normalize(vN);
              // The camera looks along +z, so a surface that faces it has n.z < 0.
              if (n.z > 0.0) n = -n;
              vec3 L = normalize(uLight);
              vec3 V = vec3(0.0, 0.0, -1.0);
              float ndl = max(dot(n, L), 0.0);
              float sp = pow(max(dot(n, normalize(L + V)), 0.0), uShine) * uGloss;
              float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.18 * uGloss;
              vec3 c = base * (0.32 + 0.68 * ndl) + vec3(sp + rim);
              // Lenses: a soft sky-to-ground gradient reflection across the glass.
              c += uSheen * vec3(0.10, 0.12, 0.15) * clamp(0.5 - dot(n, uDown) * 0.9, 0.0, 1.0);
              float a = clamp(uColor.a + (sp + rim) * uSheen, 0.0, 1.0);
              gl_FragColor = vec4(c, a * uAlpha);
            }
        """
    }
}
