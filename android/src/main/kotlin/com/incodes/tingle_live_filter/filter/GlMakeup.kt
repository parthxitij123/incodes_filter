package com.incodes.tingle_live_filter.filter

import android.opengl.GLES20
import org.webrtc.GlShader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer

/**
 * The makeup overlay on the GPU.
 *
 * WHY THIS EXISTS. The colour grade moved to the GPU ([GlGrade]) but the makeup did not,
 * and that split cost far more than the makeup itself. A frame carrying any makeup was
 * refused by the full GL path and fell to the HYBRID path: grade on the GPU, drag the
 * whole frame back to the CPU, draw eleven effects there, convert it back. Measured on an
 * HONOR BRP-NX1 at 1280x720 (2026-09-11) the drag back was 19 ms and the conversion 20 ms
 * — 39 ms of pure transport, next to 23 ms of actual drawing. Neither number is about
 * makeup quality, and no degrade level could shed either. Drawing the makeup where the
 * frame already lives deletes all 62 ms, not just the 23.
 *
 * HOW. Not eleven passes. Every mesh-based effect (contour, highlight, eyeshadow, blush,
 * lips, brows) is painted from a texture authored in the SAME canonical UV space, and each
 * of those textures is empty outside its own region. So the mesh only has to be rasterized
 * ONCE, into a map that records — per screen pixel — where that pixel sits on the
 * canonical face. A single composite pass then samples every product at that coordinate
 * and blends them in order against the graded frame. Three passes total:
 *
 *   1. [renderUvMap]   base mesh → per-pixel canonical UV + coverage.
 *   2. [renderAux]     the apertures the face mesh deliberately has no triangles for
 *                      (eye openings, inner mouth) plus the eyeliner band.
 *   3. composite       one full-screen pass: every effect, in the canonical order.
 *
 * COORDINATES. Landmark space is y-DOWN with the origin at the image's top-left; the
 * framebuffer is y-UP. Getting this backwards is not a subtle bug — an earlier GL pass in
 * this kit shipped it and the owner's eyes came out grotesquely distorted on camera. The
 * flip lives in exactly one place, [MESH_VERTEX], and nowhere else.
 */
class GlMakeup {

    private var ready = false
    private var uvMapProgram: GlShader? = null
    private var auxProgram: GlShader? = null
    private var compositeProgram: GlShader? = null
    private var brightProgram: GlShader? = null
    private var blurProgram: GlShader? = null
    private var tailProgram: GlShader? = null
    private var probeProgram: GlShader? = null

    // Canonical mesh, uploaded once per MakeupMesh instance.
    private var meshSource: MakeupMesh? = null
    private var uvBuf: FloatBuffer? = null
    private var idxBuf: ShortBuffer? = null
    private var idxCount = 0

    // Per-frame landmark positions (normalized, y-down) — 2 floats per landmark.
    private var posBuf: FloatBuffer? = null
    // Per-frame landmark depth, remapped to clip-space z — 1 float per landmark.
    private var zBuf: FloatBuffer? = null

    // Depth attachment for pass 1 only (see [renderUvMap]). [depthState]: 0 = untested,
    // 1 = complete with depth, -1 = this driver refused it, draw without for the session.
    private var depthRb = 0
    private var depthState = 0

    /** Wall time of the last [draw] / [probe], ms — both end in a GPU sync, so this is the
     *  makeup's real GPU cost, not just command submission. Read by the latency report. */
    @Volatile var lastDrawMs = 0f
        private set
    @Volatile var lastProbeMs = 0f
        private set

    // Render targets, sized to the frame.
    private var uvMapTex = 0
    private var auxTex = 0
    private var midTex = 0
    private var bloomA = 0
    private var bloomB = 0
    private var bloomW = 0
    private var bloomH = 0
    private var texW = 0
    private var texH = 0
    private var fbo = 0

    /** GL texture ids for uploaded [MakeupTexture]s, keyed by instance identity. */
    private val texCache = HashMap<MakeupTexture, Int>()

    // Scratch geometry for the aperture/liner pass. Sized once for the largest shape any
    // of them needs (a fan over the 20-point inner-lip ring) and refilled per frame, so
    // the pass allocates nothing.
    private val auxPos = ByteBuffer.allocateDirect(AUX_MAX_VERTS * 2 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val auxChan = ByteBuffer.allocateDirect(AUX_MAX_VERTS * 4 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    private val fullQuad: FloatBuffer = org.webrtc.GlUtil.createFloatBuffer(
        floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
    )
    private val texQuad: FloatBuffer = org.webrtc.GlUtil.createFloatBuffer(
        floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f)
    )

    /** Compile + allocate. Throws (like [GlGrade.ensureGl]) when there is no current EGL
     *  context or the driver rejects the source; the caller falls back for the session. */
    private fun ensureGl() {
        if (ready) return
        uvMapProgram = GlShader(MESH_VERTEX, UVMAP_FRAGMENT)
        auxProgram = GlShader(AUX_VERTEX, AUX_FRAGMENT)
        compositeProgram = GlShader(QUAD_VERTEX, COMPOSITE_FRAGMENT)
        brightProgram = GlShader(QUAD_VERTEX, BRIGHT_FRAGMENT)
        blurProgram = GlShader(QUAD_VERTEX, BLUR_FRAGMENT)
        tailProgram = GlShader(QUAD_VERTEX, TAIL_FRAGMENT)
        probeProgram = GlShader(PROBE_VERTEX, PROBE_FRAGMENT)
        val fb = IntArray(1)
        GLES20.glGenFramebuffers(1, fb, 0)
        fbo = fb[0]
        ready = true
        android.util.Log.i(TAG, "GlMakeup: shaders compiled, FBO ready.")
    }

    /**
     * Uploads the canonical mesh once.
     *
     * The UV table and the triangle list are immutable for the life of the [MakeupMesh],
     * so they are buffered once and reused; only the vertex POSITIONS change per frame.
     */
    private fun ensureMesh(mesh: MakeupMesh) {
        if (meshSource === mesh) return
        val n = MakeupMesh.LANDMARKS
        val uvs = ByteBuffer.allocateDirect(2 * n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        uvs.put(mesh.uv, 0, 2 * n)
        uvs.position(0)
        uvBuf = uvs
        val tris = mesh.tris
        val idx = ByteBuffer.allocateDirect(tris.size * 2).order(ByteOrder.nativeOrder()).asShortBuffer()
        idx.put(tris)
        idx.position(0)
        idxBuf = idx
        idxCount = tris.size
        posBuf = ByteBuffer.allocateDirect(2 * n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        zBuf = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        meshSource = mesh
    }

    /**
     * GL texture for [tex], uploaded once and cached.
     *
     * [MakeupTexture] holds Bitmap-order ARGB ints; GL wants tightly packed RGBA bytes, so
     * the channels are reordered here — once per texture, never per frame.
     */
    private fun glTextureFor(tex: MakeupTexture): Int {
        texCache[tex]?.let { return it }
        val n = tex.width * tex.height
        val bytes = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder())
        val px = tex.argb
        var i = 0
        while (i < n) {
            val c = px[i]
            bytes.put(((c ushr 16) and 0xFF).toByte())
            bytes.put(((c ushr 8) and 0xFF).toByte())
            bytes.put((c and 0xFF).toByte())
            bytes.put(((c ushr 24) and 0xFF).toByte())
            i++
        }
        bytes.position(0)
        val id = IntArray(1)
        GLES20.glGenTextures(1, id, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id[0])
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, tex.width, tex.height, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, bytes,
        )
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        texCache[tex] = id[0]
        return id[0]
    }

    private fun ensureTargets(w: Int, h: Int) {
        if (uvMapTex != 0 && texW == w && texH == h) return
        deleteTex(uvMapTex); deleteTex(auxTex); deleteTex(midTex)
        deleteTex(bloomA); deleteTex(bloomB)
        fboChecked.clear()
        uvMapTex = makeTarget(w, h)
        auxTex = makeTarget(w, h)
        // The makeup lands here first. The tail reads it while writing the frame that
        // leaves, which is the only reason this is a separate texture: a pass cannot
        // sample the target it renders to.
        midTex = makeOutput(w, h)
        // Bloom works at a quarter of each axis - a sixteenth of the pixels - which is
        // what makes a wide soft glow affordable. MIRROR CpuEffects.bloom's `s = 4`.
        bloomW = (w + 3) / 4
        bloomH = (h + 3) / 4
        bloomA = makeOutput(bloomW, bloomH)
        bloomB = makeOutput(bloomW, bloomH)
        // Depth for the UV-map pass, same size as its colour target (GLES2 requires every
        // attachment of a complete framebuffer to match). 16-bit is the one format GLES2
        // guarantees and is far more than ordering ~900 triangles of one face needs.
        if (depthRb != 0) GLES20.glDeleteRenderbuffers(1, intArrayOf(depthRb), 0)
        val rb = IntArray(1)
        GLES20.glGenRenderbuffers(1, rb, 0)
        depthRb = rb[0]
        GLES20.glBindRenderbuffer(GLES20.GL_RENDERBUFFER, depthRb)
        GLES20.glRenderbufferStorage(GLES20.GL_RENDERBUFFER, GLES20.GL_DEPTH_COMPONENT16, w, h)
        GLES20.glBindRenderbuffer(GLES20.GL_RENDERBUFFER, 0)
        if (depthState == 1) depthState = 0 // re-verify completeness at the new size
        texW = w; texH = h
    }

    private fun makeTarget(w: Int, h: Int): Int {
        val id = IntArray(1)
        GLES20.glGenTextures(1, id, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id[0])
        // NEAREST: the UV map carries encoded coordinates, not colour. Interpolating
        // between two encoded values is meaningless — it invents a canonical position
        // that belongs to neither neighbour, which at a region edge lands a product
        // sample somewhere else entirely on the face.
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null,
        )
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        return id[0]
    }

    private fun deleteTex(id: Int) {
        if (id != 0) GLES20.glDeleteTextures(1, intArrayOf(id), 0)
    }

    /**
     * Pass 1: rasterize the base mesh into [uvMapTex].
     *
     * Every pixel the face covers records the canonical UV it maps to; everything else
     * stays cleared. Coverage is read from the encoded value itself rather than a separate
     * flag: [UVMAP_FRAGMENT] biases the UV away from zero so that an all-zero texel can
     * only mean "no triangle drew here", which a cleared target guarantees.
     *
     * Self-occlusion comes in two layers, and each needs its own test:
     *   - the far side of the nose turns AWAY from the camera — its triangles flip winding
     *     and face culling drops them, the same decision the CPU rasterizer makes with its
     *     fold parity prepass;
     *   - the far cheek and the far eye's inner corner stay FACING the camera but slide
     *     BEHIND the nose. Their winding never flips, so culling keeps them, and with no
     *     depth whichever triangle happens to come later in the index list wins: on a
     *     25-50 degree turn — before the pose fade starts at 50 — that put cheek contour
     *     and eyeshadow UVs on the side of the nose. The per-landmark depth [snapZ] settles
     *     it with an ordinary depth test.
     * Without depth (null [snapZ], or a driver that refuses the attachment) the pass draws
     * exactly as it did before.
     */
    private fun renderUvMap(snapXy: FloatArray, snapZ: FloatArray?, mesh: MakeupMesh, w: Int, h: Int) {
        val pos = posBuf ?: return
        val uvs = uvBuf ?: return
        val idx = idxBuf ?: return
        val zs = zBuf ?: return
        val n = MakeupMesh.LANDMARKS
        pos.position(0)
        pos.put(snapXy, 0, 2 * n)
        pos.position(0)

        // Remap this frame's depth range onto clip z. Only the ORDER matters, so the
        // engine's units (MediaPipe's width-relative z, or the bare mesh's pixels) never
        // need converting; the 0.9 keeps the nearest/farthest vertex off the clip planes.
        var useDepth = snapZ != null && snapZ.size >= n && depthState >= 0 && depthRb != 0
        zs.position(0)
        if (useDepth) {
            var zMin = Float.MAX_VALUE; var zMax = -Float.MAX_VALUE
            for (i in 0 until n) {
                val z = snapZ!![i]
                if (z < zMin) zMin = z
                if (z > zMax) zMax = z
            }
            val half = (zMax - zMin) * 0.5f
            if (half > 1e-6f && half < Float.MAX_VALUE) {
                val mid = (zMax + zMin) * 0.5f
                val k = 0.9f / half
                for (i in 0 until n) zs.put((snapZ!![i] - mid) * k)
            } else {
                useDepth = false
            }
        }
        if (!useDepth) for (i in 0 until n) zs.put(0f)
        zs.position(0)

        bindTarget(uvMapTex, w, h)
        if (useDepth) {
            GLES20.glFramebufferRenderbuffer(
                GLES20.GL_FRAMEBUFFER, GLES20.GL_DEPTH_ATTACHMENT, GLES20.GL_RENDERBUFFER, depthRb,
            )
            if (depthState == 0) {
                val st = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
                depthState = if (st == GLES20.GL_FRAMEBUFFER_COMPLETE) 1 else -1
                if (depthState < 0) {
                    android.util.Log.w(
                        TAG, "GlMakeup: depth attachment refused (0x${Integer.toHexString(st)}) " +
                            "— UV map drawn without the occlusion test.",
                    )
                    GLES20.glFramebufferRenderbuffer(
                        GLES20.GL_FRAMEBUFFER, GLES20.GL_DEPTH_ATTACHMENT, GLES20.GL_RENDERBUFFER, 0,
                    )
                    useDepth = false
                }
            }
        }
        GLES20.glClearColor(0f, 0f, 0f, 0f)
        if (useDepth) {
            GLES20.glClearDepthf(1f)
            GLES20.glDepthMask(true)
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            GLES20.glEnable(GLES20.GL_DEPTH_TEST)
            GLES20.glDepthFunc(GLES20.GL_LESS) // smaller z = nearer, the models' convention
        } else {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        }
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glEnable(GLES20.GL_CULL_FACE)
        // The vertex shader flips y, which reverses the winding of every triangle. The
        // mesh is authored so that a front-facing triangle in IMAGE space (y-down) is
        // clockwise; after the flip that is counter-clockwise, GL's default front face.
        // So the faces to drop — the folded-away ones — are GL_BACK.
        GLES20.glFrontFace(GLES20.GL_CCW)
        GLES20.glCullFace(GLES20.GL_BACK)

        val p = uvMapProgram!!
        p.useProgram()
        p.setVertexAttribArray("aPos", 2, pos)
        p.setVertexAttribArray("aUv", 2, uvs)
        p.setVertexAttribArray("aZ", 1, zs)
        idx.position(0)
        GLES20.glDrawElements(GLES20.GL_TRIANGLES, idxCount, GLES20.GL_UNSIGNED_SHORT, idx)

        GLES20.glDisable(GLES20.GL_CULL_FACE)
        if (useDepth) {
            GLES20.glDisable(GLES20.GL_DEPTH_TEST)
            // Detach: the same FBO later renders into quarter-size bloom targets, and a
            // full-size depth attachment would make those framebuffers incomplete.
            GLES20.glFramebufferRenderbuffer(
                GLES20.GL_FRAMEBUFFER, GLES20.GL_DEPTH_ATTACHMENT, GLES20.GL_RENDERBUFFER, 0,
            )
        }
    }

    /**
     * Pass 2: the apertures, into [auxTex].
     *
     * The canonical mesh deliberately carries NO triangles across the eye openings or the
     * inside of the mouth — that is what stops lipstick painting across an open mouth or
     * eyeshadow across a blink. The three effects that work INSIDE those apertures (sclera
     * brightening, iris colour, teeth whitening) therefore get nothing from the UV map and
     * need their own masks. The eyeliner band joins them here rather than being solved
     * analytically in the composite: its centreline is 37 points per eye, and GLES2 only
     * guarantees 16 fragment uniform vectors, so passing it as uniforms would work on the
     * developer's phone and fail on someone else's.
     *
     *   R — eye openings (both eyes)
     *   G — inner mouth
     *   B — eyeliner band
     *   A — unused
     *
     * Channels are additive and each shape writes exactly one, so overlapping shapes
     * cannot contaminate each other's mask.
     */
    private fun renderAux(snapXy: FloatArray, w: Int, h: Int, q: Params) {
        bindTarget(auxTex, w, h)
        GLES20.glClearColor(0f, 0f, 0f, 0f)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE)
        val p = auxProgram!!
        p.useProgram()
        fanInto(p, snapXy, EYE_RING_0, CH_EYE, w, h)
        fanInto(p, snapXy, EYE_RING_1, CH_EYE, w, h)
        fanInto(p, snapXy, INNER_LIPS, CH_MOUTH, w, h)
        // The liner writes blue through its own shader path (see AUX_FRAGMENT): the
        // channel selector doubles as the band parameters, so it cannot share fanInto.
        // Saturating blend for the stroke, not additive. The ribbon's quads overlap on
        // the inside of every bend and definitively at the wing tip; summing there pushes
        // alpha past 1, the composite clamps it, and the antialiased edge the SDF exists
        // to produce is destroyed exactly where the stroke is most visible. `dst + src·
        // (1−dst)` approaches 1 without ever crossing it. GLES2 has no MAX blend equation
        // to do this exactly, and this is the closest the core spec allows.
        GLES20.glBlendFunc(GLES20.GL_ONE_MINUS_DST_COLOR, GLES20.GL_ONE)
        GLES20.glUniform1f(p.getUniformLocation("uLiner"), 1f)
        linerInto(p, q.linerX0, q.linerY0, q.linerW0, q.linerCount0, q.linerGate0, w, h)
        linerInto(p, q.linerX1, q.linerY1, q.linerW1, q.linerCount1, q.linerGate1, w, h)
        GLES20.glUniform1f(p.getUniformLocation("uLiner"), 0f)
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE)
        GLES20.glDisable(GLES20.GL_BLEND)
    }

    /**
     * Lays the eyeliner stroke into the aux texture's blue channel.
     *
     * The CPU walks every pixel of the stroke's bounding box and measures its distance to
     * the centreline. A GPU does the same thing for free by rasterizing a ribbon: two
     * vertices per centreline point, offset along the normal by the local half-width plus
     * the antialias margin, carrying the normalized cross-stroke position as a varying.
     * The fragment then reconstructs the same distance the CPU computed, from
     * interpolation rather than from a search.
     *
     * Caps differ: the CPU's distance-to-segment gives round ends, this gives flat ones.
     * On a stroke that tapers to under a pixel at the inner corner and to a point at the
     * wing tip, that is not a visible distinction.
     */
    private fun linerInto(
        p: GlShader, x: FloatArray, y: FloatArray, hw: FloatArray, n: Int, gate: Float, w: Int, h: Int,
    ) {
        if (n < 2 || gate <= 0.003f) return
        if (2 * n > AUX_MAX_VERTS) return
        auxPos.position(0); auxChan.position(0)
        // The centreline arrives in FRAME PIXELS — FaceEffects builds it with pt(), like
        // everything else it draws — while the vertex stage wants 0..1. Treating one as
        // the other put the whole stroke hundreds of screen-widths away, which does not
        // look like a bug at all: the liner simply was not there, and a face with no
        // eyeliner drawn on it reads as a face with its own lashes (device report,
        // 2026-09-11). Converted once, here, with the half-widths staying in pixels
        // because that is the space the antialias margin is measured in.
        val sx = 1f / w.toFloat(); val sy = 1f / h.toFloat()
        for (i in 0 until n) {
            val i0 = if (i == 0) 0 else i - 1
            val i1 = if (i == n - 1) n - 1 else i + 1
            var tx = x[i1] - x[i0]
            var ty = y[i1] - y[i0]
            val tl = kotlin.math.max(1e-4f, kotlin.math.hypot(tx.toDouble(), ty.toDouble()).toFloat())
            tx /= tl; ty /= tl
            val nx = -ty; val ny = tx
            val reach = hw[i] + LINER_AA
            for (side in 0..1) {
                val sgn = if (side == 0) -1f else 1f
                auxPos.put((x[i] + nx * reach * sgn) * sx)
                auxPos.put((y[i] + ny * reach * sgn) * sy)
                // r = signed cross-stroke position scaled to pixels; g = half-width; the
                // fragment turns those into exactly the CPU's antialiased band alpha.
                auxChan.put(sgn * reach)
                auxChan.put(hw[i])
                auxChan.put(gate)
                auxChan.put(0f)
            }
        }
        auxPos.position(0); auxChan.position(0)
        p.setVertexAttribArray("aPos", 2, auxPos)
        p.setVertexAttribArray("aChan", 4, auxChan)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 2 * n)
    }

    /**
     * Fills the polygon [ring] as a triangle fan about its own centroid, writing 1.0 into
     * [channel].
     *
     * A fan about the centroid is only correct for a convex-ish ring, which every ring
     * here is (an eye opening, the inner lip line). The rings are also closed, so the fan
     * repeats the first vertex to seal it.
     */
    private fun fanInto(p: GlShader, snapXy: FloatArray, ring: IntArray, channel: Int, w: Int, h: Int) {
        val n = ring.size
        if (n < 3 || n + 2 > AUX_MAX_VERTS) return
        var cx = 0f; var cy = 0f
        for (id in ring) { cx += snapXy[2 * id]; cy += snapXy[2 * id + 1] }
        cx /= n; cy /= n
        auxPos.position(0); auxChan.position(0)
        auxPos.put(cx); auxPos.put(cy)
        putChannel(channel)
        for (k in 0..n) {
            val id = ring[k % n]
            auxPos.put(snapXy[2 * id]); auxPos.put(snapXy[2 * id + 1])
            putChannel(channel)
        }
        auxPos.position(0); auxChan.position(0)
        p.setVertexAttribArray("aPos", 2, auxPos)
        p.setVertexAttribArray("aChan", 4, auxChan)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_FAN, 0, n + 2)
    }

    private fun putChannel(channel: Int) {
        auxChan.put(if (channel == CH_EYE) 1f else 0f)
        auxChan.put(if (channel == CH_MOUTH) 1f else 0f)
        auxChan.put(if (channel == CH_LINER) 1f else 0f)
        auxChan.put(0f)
    }

    /**
     * Reads the graded frame at [n] arbitrary points, in one draw and one tiny readback.
     *
     * WHY. Three of the makeup gates are thresholds against the frame's own colour — the
     * lip region's mean, the gloss band, the brow hair/skin split. They have to be
     * measured in the SAME space the shader compares them against, and that space is the
     * GRADED frame. Measuring them before the grade instead is not a small error: the
     * grade lifts luma, so every lip pixel clears a gloss threshold set on the ungraded
     * image and takes the full screen-add. That shipped a solid white lower lip
     * (2026-09-11), and no amount of better sampling fixes it, because the numbers were
     * being compared across two different pictures.
     *
     * Reading the frame back to measure it would cost more than the whole path saves. So
     * only the points that matter are read: each is rendered as one pixel of a 96x1
     * strip, and the strip comes back in a single 384-byte glReadPixels. Ninety samples
     * of a 1280x720 frame, for less data than a thumbnail.
     */
    fun probe(gradedTex: Int, pts: FloatArray, n: Int, out: IntArray): Boolean {
        if (n <= 0 || n > PROBE_MAX) return false
        val t0 = System.nanoTime()
        ensureGl()
        if (probeTex == 0) probeTex = makeOutput(PROBE_MAX, 1)
        val buf = probePos ?: ByteBuffer.allocateDirect(PROBE_MAX * 2 * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer().also { probePos = it }
        val slot = probeSlot ?: ByteBuffer.allocateDirect(PROBE_MAX * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer().also { probeSlot = it }
        buf.position(0); slot.position(0)
        for (i in 0 until n) {
            buf.put(pts[2 * i]); buf.put(pts[2 * i + 1])
            slot.put(i.toFloat())
        }
        buf.position(0); slot.position(0)

        bindTarget(probeTex, PROBE_MAX, 1)
        GLES20.glDisable(GLES20.GL_BLEND)
        val p = probeProgram!!
        p.useProgram()
        bind2D(0, gradedTex, p, "sSrc")
        GLES20.glUniform1f(p.getUniformLocation("uCount"), PROBE_MAX.toFloat())
        p.setVertexAttribArray("aUv", 2, buf)
        p.setVertexAttribArray("aSlot", 1, slot)
        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, n)

        val px = probeBytes ?: ByteBuffer.allocateDirect(PROBE_MAX * 4)
            .order(ByteOrder.nativeOrder()).also { probeBytes = it }
        px.position(0)
        GLES20.glReadPixels(0, 0, PROBE_MAX, 1, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, px)
        px.position(0)
        for (i in 0 until n) {
            val o = i * 4
            out[i] = ((px.get(o).toInt() and 0xFF) shl 16) or
                ((px.get(o + 1).toInt() and 0xFF) shl 8) or
                (px.get(o + 2).toInt() and 0xFF)
        }
        restoreGlState()
        lastProbeMs = (System.nanoTime() - t0) / 1e6f
        return true
    }

    private var probeTex = 0
    private var probePos: FloatBuffer? = null
    private var probeSlot: FloatBuffer? = null
    private var probeBytes: ByteBuffer? = null

    private fun bindTarget(tex: Int, w: Int, h: Int) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, tex, 0,
        )
        GLES20.glViewport(0, 0, w, h)
        // An incomplete framebuffer does not raise a GL error — every draw into it is
        // simply discarded, and the target keeps whatever its allocation contained. That
        // reads exactly like a broken shader, which is how a whole day went the last time
        // this pipeline produced garbage. Checked once per target so the cost is nothing.
        if (!fboChecked.contains(tex)) {
            fboChecked.add(tex)
            val st = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
            if (st != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                throw IllegalStateException(
                    "GlMakeup: framebuffer incomplete (0x${Integer.toHexString(st)}) " +
                        "for a ${w}x$h target — the makeup passes would render nothing.",
                )
            }
        }
    }

    private val fboChecked = HashSet<Int>()

    /**
     * Everything the composite needs that is not a texture or a landmark.
     *
     * Assembled once per frame by the processor from the same [FaceEffects] fields the CPU
     * path reads, so the two can never drift into drawing different products. Strengths
     * arrive ALREADY multiplied by the global confidence fade, exactly as the CPU applies
     * it, so the shader never has to know about tracking health.
     */
    class Params {
        var contour = 0f
        var highlight = 0f
        var shadowOp = 0f
        var linerOp = 0f
        var browOp = 0f
        var blushOp = 0f
        var lipOp = 0f

        var shadow1 = 0; var shadow2 = 0
        var linerTint = 0; var browTint = 0; var blushTint = 0; var lipTint = 0

        var contourTex: MakeupTexture? = null
        var highlightTex: MakeupTexture? = null
        var shadowTex: MakeupTexture? = null
        var blushTex: MakeupTexture? = null
        var lipTex: MakeupTexture? = null
        var browTex: MakeupTexture? = null

        /** Skin-luma EMA, or 0.68 before a face has been sampled — the same fallback
         *  FaceEffects.skinRef uses. Decides eyeshadow's multiply-vs-soft-light. */
        var skinRef = 0.68f
        /** Mean lip colour, 0..1 per channel. The lipstick carries each pixel's deviation
         *  from this across to the new pigment, which is what keeps the lip's own shading
         *  instead of flooding it with flat colour. */
        var lipMuR = 0.5f; var lipMuG = 0.35f; var lipMuB = 0.35f
        /** Brow luma band (p40, p70 as 0..1) separating hair from the skin under it. */
        var browP40 = 0.25f; var browP70 = 0.45f
        var browMultiply = true

        /** Eyeliner centreline per eye, in normalized landmark space (y-down), with the
         *  per-point half-width in PIXELS. Built by FaceEffects.buildLinerCenterline so
         *  the CPU and GPU strokes are the same curve. */
        val linerX0 = FloatArray(64); val linerY0 = FloatArray(64); val linerW0 = FloatArray(64)
        val linerX1 = FloatArray(64); val linerY1 = FloatArray(64); val linerW1 = FloatArray(64)
        var linerCount0 = 0; var linerCount1 = 0
        var linerGate0 = 0f; var linerGate1 = 0f

        /** Iris discs, in PIXELS: centre x/y and limbus radius, per eye. */
        val iris = FloatArray(6)
        var eyeColorOp0 = 0f; var eyeColorOp1 = 0f
        var eyeColorTint = 0
        /** Sclera lift strength per eye (already gated by eye-open and visibility). */
        var scleraAmt0 = 0f; var scleraAmt1 = 0f
        /** Teeth whitening, already gated by mouth openness. */
        var teethAmt = 0f
        /** Under-eye ellipses, in PIXELS: cx, cy, rx, ry, cos, sin — per eye. */
        val underEye = FloatArray(12)
        var underEyeAmt = 0f

        /** Post tail: film grain and the radial vignette, composited over everything
         *  else exactly as the CPU tail does. Bloom is NOT here — see the shader. */
        /** Bloom amount. Unlike grain and vignette this is not a point operation — it
         *  needs the finished frame blurred, which is why the tail is its own pass. */
        var glow = 0f
        var grain = 0f
        var vignette = 0f
        var frameCounter = 0

        var lipMatteK = 1f
        var lipGlossK = 0.35f
        var lipGlossT0 = 0.55f
        var lipGlossT1 = 0.85f
    }

    /**
     * Draws the makeup over [gradedTex] and returns a NEW texture the caller owns.
     *
     * A new texture, not an in-place edit: the composite pass READS the graded frame while
     * it writes, and sampling the target you are rendering to is undefined in GL. The
     * caller releases the graded texture and passes this one on; [releaseTexture] frees it.
     *
     * Returns 0 when there is nothing to draw (no face, no mesh, no active effect), which
     * tells the caller to hand the graded texture straight on.
     *
     * [snapZ] is the snapshot's raw per-landmark depth ([FaceLandmarks.FaceSnapshot.z]);
     * null draws the UV map without the occlusion test, exactly as before.
     */
    fun draw(
        gradedTex: Int,
        w: Int,
        h: Int,
        snapXy: FloatArray?,
        mesh: MakeupMesh?,
        params: Params,
        drawMakeup: Boolean,
        snapZ: FloatArray? = null,
    ): Int {
        val doTail = params.glow > 0f || params.grain > 0f || params.vignette > 0f
        if (!drawMakeup && !doTail) { lastDrawMs = 0f; return 0 }
        val t0 = System.nanoTime()
        ensureGl()
        ensureTargets(w, h)
        frameW = w.toFloat(); frameH = h.toFloat()

        // The makeup passes are skipped entirely when there is nothing to draw — a lost
        // face, or a look that is only a vignette. The tail still runs, reading the
        // graded frame directly. Binding them together is what made the glow and the
        // grain blink on and off with the tracker: the post tail is a property of the
        // FRAME, not of the face.
        var tailSrc = gradedTex
        if (drawMakeup && mesh != null && snapXy != null) {
            ensureMesh(mesh)
            renderUvMap(snapXy, snapZ, mesh, w, h)
            renderAux(snapXy, w, h, params)

            bindTarget(midTex, w, h)
            GLES20.glDisable(GLES20.GL_BLEND)
            val p = compositeProgram!!
            p.useProgram()
            bind2D(0, gradedTex, p, "sSrc")
            bind2D(1, uvMapTex, p, "sUvMap")
            bind2D(2, auxTex, p, "sAux")
            pushParams(p, params)
            drawFullQuad(p)
            tailSrc = midTex
        }

        // Bloom, if any. It has to read the FINISHED face — the CPU order is
        // grade -> makeup -> post — so it cannot be folded into the composite above.
        val glow = params.glow
        if (glow > 0f) renderBloom(tailSrc, w, h, glow)

        val out = makeOutput(w, h)
        bindTarget(out, w, h)
        val t = tailProgram!!
        t.useProgram()
        bind2D(0, tailSrc, t, "sSrc")
        bind2D(1, if (glow > 0f) bloomA else neutralBloom(), t, "sBloom")
        GLES20.glUniform1f(t.getUniformLocation("uGlow"), glow)
        GLES20.glUniform1f(t.getUniformLocation("uGrain"), params.grain)
        GLES20.glUniform1f(t.getUniformLocation("uVignette"), params.vignette)
        GLES20.glUniform1f(t.getUniformLocation("uFrameNo"), (params.frameCounter % 4096).toFloat())
        GLES20.glUniform2f(t.getUniformLocation("uFrame"), w.toFloat(), h.toFloat())
        GLES20.glUniform1f(
            t.getUniformLocation("uCellPx"), if (minOf(w, h) >= 540) 2f else 1f,
        )
        drawFullQuad(t)

        restoreGlState()

        // Sync point. GlGrade.render ends with its own glFinish, but these passes run
        // AFTER that one, so without this the frame leaves the thread with the makeup
        // still in flight and whoever samples it next — the preview, the encoder, in
        // another context — reads memory the GPU has not written yet. It does not look
        // like a late frame; it looks like static, which reads as a broken shader and
        // sends you hunting the arithmetic. GlGrade shipped exactly this bug once and
        // its comment says so; the same mistake cannot be allowed a second entrance.
        GLES20.glFinish()
        val err = GLES20.glGetError()
        if (err != GLES20.GL_NO_ERROR && !loggedError) {
            loggedError = true
            android.util.Log.w(TAG, "GlMakeup: GL error 0x${Integer.toHexString(err)}")
        }
        lastDrawMs = (System.nanoTime() - t0) / 1e6f
        return out
    }

    private var loggedError = false

    /**
     * Bright-pass, then a separable box blur, at a quarter of each axis.
     *
     * Three small passes against the CPU's one big loop: the downsample throws away
     * fifteen sixteenths of the work before any blurring happens, and the blur itself is
     * separable, so the whole glow costs less than a single full-frame pass.
     */
    private fun renderBloom(srcTex: Int, w: Int, h: Int, amount: Float) {
        val bw = bloomW; val bh = bloomH
        val bright = brightProgram!!
        bindTarget(bloomA, bw, bh)
        bright.useProgram()
        bind2D(0, srcTex, bright, "sSrc")
        // The knee moves with the slider. A fixed one made the control a near-no-op on an
        // ordinary indoor face, whose skin sits right below it. MIRROR CpuEffects.
        GLES20.glUniform1f(bright.getUniformLocation("uThresh"), 0.72f - 0.30f * amount)
        GLES20.glUniform2f(bright.getUniformLocation("uTexel"), 1f / w, 1f / h)
        drawFullQuad(bright)

        val blur = blurProgram!!
        blur.useProgram()
        bindTarget(bloomB, bw, bh)
        bind2D(0, bloomA, blur, "sSrc")
        GLES20.glUniform2f(blur.getUniformLocation("uStep"), 1f / bw, 0f)
        drawFullQuad(blur)

        bindTarget(bloomA, bw, bh)
        bind2D(0, bloomB, blur, "sSrc")
        GLES20.glUniform2f(blur.getUniformLocation("uStep"), 0f, 1f / bh)
        drawFullQuad(blur)
    }

    /**
     * Puts the shared context back the way a caller is entitled to find it.
     *
     * This GL context belongs to WebRTC and is shared with its own renderer, its
     * YuvConverter and GlGrade. Everything these passes change is global: the blend
     * function, the active texture unit, the bound framebuffer, and — the one that bites
     * hardest — the VIEWPORT, which [probe] sets to 96x1 and which would otherwise be
     * handed to the next consumer to draw a whole frame through.
     */
    private fun restoreGlState() {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ZERO)
        GLES20.glDisable(GLES20.GL_CULL_FACE)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glViewport(0, 0, texW, texH)
    }

    /** A 1x1 black texture, so the tail can bind a bloom sampler even with glow off
     *  rather than leave one unbound — an unbound sampler reads unit 0, which here is the
     *  frame itself, and the tail would screen the picture over itself. */
    private fun neutralBloom(): Int {
        if (neutralTex == 0) {
            val id = IntArray(1)
            GLES20.glGenTextures(1, id, 0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id[0])
            val b = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
            b.put(0).put(0).put(0).put(255.toByte()); b.position(0)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, 1, 1, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, b,
            )
            neutralTex = id[0]
        }
        return neutralTex
    }

    private var neutralTex = 0

    private fun drawFullQuad(p: GlShader) {
        p.setVertexAttribArray("aPos", 2, fullQuad)
        p.setVertexAttribArray("aTex", 2, texQuad)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
    }

    /**
     * Binds every product map and uniform the composite reads.
     *
     * A product whose texture has not been decoded yet gets strength 0 rather than a
     * missing sampler: an unbound sampler in GLES2 reads as texture unit 0, which here is
     * the graded frame itself — the product would then paint the face with a copy of the
     * face. Every strength is therefore gated on its own texture being present.
     */
    private fun pushParams(p: GlShader, q: Params) {
        val contour = bindProduct(p, 3, "sContour", q.contourTex)
        val highlight = bindProduct(p, 4, "sHighlight", q.highlightTex)
        val shadow = bindProduct(p, 5, "sShadow", q.shadowTex)
        val blush = bindProduct(p, 6, "sBlush", q.blushTex)
        val lips = bindProduct(p, 7, "sLips", q.lipTex)
        val brow = bindProduct(p, 8, "sBrow", q.browTex)

        GLES20.glUniform1f(p.getUniformLocation("uContour"), if (contour) q.contour else 0f)
        GLES20.glUniform1f(p.getUniformLocation("uHighlight"), if (highlight) q.highlight else 0f)
        GLES20.glUniform1f(p.getUniformLocation("uShadowOp"), if (shadow) q.shadowOp else 0f)
        GLES20.glUniform1f(p.getUniformLocation("uBlushOp"), if (blush) q.blushOp else 0f)
        GLES20.glUniform1f(p.getUniformLocation("uLipOp"), if (lips) q.lipOp else 0f)
        GLES20.glUniform1f(p.getUniformLocation("uBrowOp"), if (brow) q.browOp else 0f)
        // The liner is vector geometry, not a product map, so it has no texture to gate on.
        GLES20.glUniform1f(p.getUniformLocation("uLinerOp"), q.linerOp)

        putColor(p, "uShadow1", q.shadow1)
        putColor(p, "uShadow2", if (q.shadow2 != 0) q.shadow2 else dim(q.shadow1, 0.65f))
        putColor(p, "uLinerTint", q.linerTint)
        putColor(p, "uBrowTint", q.browTint)
        putColor(p, "uBlushTint", q.blushTint)
        putColor(p, "uLipTint", q.lipTint)

        GLES20.glUniform1f(p.getUniformLocation("uSkinRef"), q.skinRef)
        GLES20.glUniform3f(p.getUniformLocation("uLipMu"), q.lipMuR, q.lipMuG, q.lipMuB)
        GLES20.glUniform2f(p.getUniformLocation("uBrowBand"), q.browP40, q.browP70)
        GLES20.glUniform1f(p.getUniformLocation("uBrowMul"), if (q.browMultiply) 1f else 0f)
        GLES20.glUniform3f(
            p.getUniformLocation("uLipStyle"), q.lipMatteK, q.lipGlossK, q.lipGlossT0,
        )
        GLES20.glUniform1f(p.getUniformLocation("uLipT1"), q.lipGlossT1)
        GLES20.glUniform1f(p.getUniformLocation("uDebugUv"), if (DEBUG_UV) 1f else 0f)

        // Aperture effects. All of these live INSIDE the eye opening or the mouth, where
        // the canonical mesh deliberately has no triangles, so they are described by plain
        // geometry rather than by a product map.
        GLES20.glUniform3f(p.getUniformLocation("uIris0"), q.iris[0], q.iris[1], q.iris[2])
        GLES20.glUniform3f(p.getUniformLocation("uIris1"), q.iris[3], q.iris[4], q.iris[5])
        GLES20.glUniform2f(p.getUniformLocation("uEyeColorOp"), q.eyeColorOp0, q.eyeColorOp1)
        putColor(p, "uEyeColorTint", q.eyeColorTint)
        GLES20.glUniform2f(p.getUniformLocation("uScleraAmt"), q.scleraAmt0, q.scleraAmt1)
        GLES20.glUniform1f(p.getUniformLocation("uTeethAmt"), q.teethAmt)
        GLES20.glUniform1f(p.getUniformLocation("uUnderEye"), q.underEyeAmt)
        val u = q.underEye
        GLES20.glUniform4f(p.getUniformLocation("uUnder0A"), u[0], u[1], u[2], u[3])
        GLES20.glUniform2f(p.getUniformLocation("uUnder0B"), u[4], u[5])
        GLES20.glUniform4f(p.getUniformLocation("uUnder1A"), u[6], u[7], u[8], u[9])
        GLES20.glUniform2f(p.getUniformLocation("uUnder1B"), u[10], u[11])
        GLES20.glUniform2f(p.getUniformLocation("uFrame"), frameW, frameH)

    }

    private var frameW = 1f
    private var frameH = 1f

    /** Binds [tex] to [unit] and reports whether there was anything to bind. */
    private fun bindProduct(p: GlShader, unit: Int, name: String, tex: MakeupTexture?): Boolean {
        val id = if (tex != null) glTextureFor(tex) else 0
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id)
        GLES20.glUniform1i(p.getUniformLocation(name), unit)
        return id != 0
    }

    private fun putColor(p: GlShader, name: String, argb: Int) {
        GLES20.glUniform3f(
            p.getUniformLocation(name),
            ((argb ushr 16) and 0xFF) / 255f,
            ((argb ushr 8) and 0xFF) / 255f,
            (argb and 0xFF) / 255f,
        )
    }

    /** FaceEffects' fallback second eyeshadow tint: the first one, darkened. */
    private fun dim(argb: Int, k: Float): Int {
        val r = (((argb ushr 16) and 0xFF) * k).toInt().coerceIn(0, 255)
        val g = (((argb ushr 8) and 0xFF) * k).toInt().coerceIn(0, 255)
        val b = ((argb and 0xFF) * k).toInt().coerceIn(0, 255)
        return (r shl 16) or (g shl 8) or b
    }

    /** Output textures are LINEAR-filtered: unlike the UV map these carry real colour, and
     *  whoever samples them downstream may do so at a different scale. */
    private fun makeOutput(w: Int, h: Int): Int {
        val id = IntArray(1)
        GLES20.glGenTextures(1, id, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id[0])
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null,
        )
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        return id[0]
    }

    private fun bind2D(unit: Int, tex: Int, shader: GlShader, name: String) {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glUniform1i(shader.getUniformLocation(name), unit)
    }

    /** Releases a texture returned by [draw]. MUST run on the GL thread. */
    fun releaseTexture(textureId: Int) {
        if (textureId != 0) GLES20.glDeleteTextures(1, intArrayOf(textureId), 0)
    }

    /** Releases every GL object. MUST run on the GL thread. */
    fun release() {
        uvMapProgram?.release(); uvMapProgram = null
        auxProgram?.release(); auxProgram = null
        compositeProgram?.release(); compositeProgram = null
        brightProgram?.release(); brightProgram = null
        blurProgram?.release(); blurProgram = null
        tailProgram?.release(); tailProgram = null
        probeProgram?.release(); probeProgram = null
        deleteTex(uvMapTex); deleteTex(auxTex); deleteTex(midTex)
        deleteTex(bloomA); deleteTex(bloomB)
        uvMapTex = 0; auxTex = 0; midTex = 0; bloomA = 0; bloomB = 0
        if (depthRb != 0) { GLES20.glDeleteRenderbuffers(1, intArrayOf(depthRb), 0); depthRb = 0 }
        depthState = 0
        texW = 0; texH = 0
        deleteTex(neutralTex); neutralTex = 0
        deleteTex(probeTex); probeTex = 0
        for (id in texCache.values) deleteTex(id)
        texCache.clear()
        if (fbo != 0) { GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0); fbo = 0 }
        meshSource = null
        ready = false
    }

    companion object {
        private const val TAG = "UtdVideoFx"

        /** Widest shape either sub-pass draws: the eyeliner ribbon, two vertices per
         *  densified centreline point (41 of them for a winged stroke). */
        private const val AUX_MAX_VERTS = 96
        private const val CH_EYE = 0
        private const val CH_MOUTH = 1
        private const val CH_LINER = 2
        /** Antialias margin on the liner band, in pixels. MIRROR FaceEffects `aa`. */
        private const val LINER_AA = 0.75f

        /** Width of the probe strip, and so the most samples one frame can take. */
        const val PROBE_MAX = 96

        /** One vertex per sample: land it on its own pixel of the strip, carry its
         *  source coordinate across. gl_PointSize is 1 — each sample is one texel. */
        private const val PROBE_VERTEX = """
            attribute vec2 aUv;
            attribute float aSlot;
            uniform float uCount;
            varying vec2 vUv;
            void main() {
              gl_Position = vec4((aSlot + 0.5) / uCount * 2.0 - 1.0, 0.0, 0.0, 1.0);
              gl_PointSize = 1.0;
              // Landmarks are y-down; the graded frame is sampled y-up, the same flip
              // the mesh vertex stage makes. See MESH_VERTEX.
              vUv = vec2(aUv.x, 1.0 - aUv.y);
            }
        """

        private const val PROBE_FRAGMENT = """
            precision mediump float;
            varying vec2 vUv;
            uniform sampler2D sSrc;
            void main() { gl_FragColor = vec4(texture2D(sSrc, vUv).rgb, 1.0); }
        """

        /** Bring-up: render the canonical UV map instead of the makeup. */
        @Volatile var DEBUG_UV = false

        // Aperture rings, in the landmark indices FaceEffects already uses for the same
        // regions on the CPU. Kept identical so the two paths mask the same pixels.
        private val EYE_RING_0 = intArrayOf(33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)
        private val EYE_RING_1 = intArrayOf(362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)
        private val INNER_LIPS = intArrayOf(
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
        )

        /** Aperture vertex stage. Same y-flip as [MESH_VERTEX] — see its comment. */
        private const val AUX_VERTEX = """
            attribute vec2 aPos;
            attribute vec4 aChan;
            varying vec4 vChan;
            void main() {
              gl_Position = vec4(aPos.x * 2.0 - 1.0, 1.0 - aPos.y * 2.0, 0.0, 1.0);
              vChan = aChan;
            }
        """

        /**
         * Two shapes in one program: a flat aperture fill, and the eyeliner ribbon.
         *
         * For an aperture, `vChan` is the channel selector itself. For the liner
         * (`uLiner`), it carries the signed cross-stroke position, the local half-width
         * and the stroke strength, and the same antialiased band the CPU computes from a
         * distance search falls out of the interpolation.
         */
        private const val AUX_FRAGMENT = """
            precision mediump float;
            varying vec4 vChan;
            uniform float uLiner;
            void main() {
              if (uLiner > 0.5) {
                float d = abs(vChan.x);
                float hw = vChan.y;
                float t = clamp((d - (hw - 0.75)) / 1.5, 0.0, 1.0);
                float a = (1.0 - t * t * (3.0 - 2.0 * t)) * vChan.z;
                gl_FragColor = vec4(0.0, 0.0, a, 0.0);
              } else {
                gl_FragColor = vChan;
              }
            }
        """

        /** Full-screen stage for the composite. No flip: this quad's tex coords and the
         *  graded texture were written in the same space, so they line up as-is. */
        private const val QUAD_VERTEX = """
            attribute vec4 aPos;
            attribute vec2 aTex;
            varying vec2 vTex;
            void main() { gl_Position = aPos; vTex = aTex; }
        """

        /**
         * Bright-pass downsample for the bloom.
         *
         * The selection weight is computed on sRGB luma — which pixels glow is a
         * perceptual question — but the colour it carries forward is LINEAR, because the
         * blur that follows is an average of light and averaging gamma-encoded values is
         * what gives blurred highlights their dark halo.
         */
        private const val BRIGHT_FRAGMENT = """
            precision mediump float;
            varying vec2 vTex;
            uniform sampler2D sSrc;
            uniform float uThresh;
            uniform vec2 uTexel;
            float s2lf(float c) {
              return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
            }
            void main() {
              // Four taps rather than one: a 1-3 px catchlight then contributes a
              // fraction of the block's glow steadily, instead of popping the whole
              // block on and off as it crosses the sampling grid.
              vec3 c = (texture2D(sSrc, vTex).rgb
                      + texture2D(sSrc, vTex + vec2(uTexel.x * 2.0, 0.0)).rgb
                      + texture2D(sSrc, vTex + vec2(0.0, uTexel.y * 2.0)).rgb
                      + texture2D(sSrc, vTex + uTexel * 2.0).rgb) * 0.25;
              float lum = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
              float hw = lum > uThresh ? (lum - uThresh) / (1.0 - uThresh) : 0.0;
              gl_FragColor = vec4(vec3(s2lf(c.r), s2lf(c.g), s2lf(c.b)) * hw, 1.0);
            }
        """

        /** One axis of the box blur. Radius 3 in quarter-res pixels, i.e. a 12 px reach
         *  at full resolution — the wide, soft diffusion a glow is. MIRROR CpuEffects. */
        private const val BLUR_FRAGMENT = """
            precision mediump float;
            varying vec2 vTex;
            uniform sampler2D sSrc;
            uniform vec2 uStep;
            void main() {
              vec3 sum = vec3(0.0);
              for (int i = -3; i <= 3; i++) {
                sum += texture2D(sSrc, vTex + uStep * float(i)).rgb;
              }
              gl_FragColor = vec4(sum / 7.0, 1.0);
            }
        """

        /**
         * The post tail: bloom, then grain, then vignette, over the finished face.
         *
         * Its own pass because bloom needs the composited frame as input, and a pass
         * cannot sample the target it is writing.
         */
        private const val TAIL_FRAGMENT = """
            precision mediump float;
            varying vec2 vTex;
            uniform sampler2D sSrc;
            uniform sampler2D sBloom;
            uniform float uGlow;
            uniform float uGrain;
            uniform float uVignette;
            uniform float uFrameNo;
            uniform float uCellPx;
            uniform vec2 uFrame;
            float s2lf(float c) {
              c = clamp(c, 0.0, 1.0);
              return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
            }
            float l2sf(float c) {
              c = clamp(c, 0.0, 1.0);
              return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
            }
            float ssf(float e0, float e1, float x) {
              float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
              return t * t * (3.0 - 2.0 * t);
            }
            void main() {
              vec3 c = texture2D(sSrc, vTex).rgb;
              if (uGlow > 0.0) {
                // Screen-blend in linear light, exactly as the CPU tail does.
                vec3 b = texture2D(sBloom, vTex).rgb * uGlow;
                vec3 lb = vec3(s2lf(c.r), s2lf(c.g), s2lf(c.b));
                vec3 n = 1.0 - (1.0 - lb) * (1.0 - b);
                c = vec3(l2sf(n.r), l2sf(n.g), l2sf(n.b));
              }
              vec2 px = vTex * uFrame;
              if (uGrain > 0.0) {
                // The CPU hash is 32-bit integer arithmetic with shifts and xor. GLSL ES
                // 1.00 has neither, so this is a different hash with the same character:
                // stable per cell, uncorrelated between cells, uniform over [-1, 1).
                // Grain IS noise, so a different sequence is not a different look — but
                // the two paths will not produce identical frames here, and that is a
                // deliberate trade rather than an oversight.
                vec2 cell = floor(px / uCellPx);
                float n = fract(sin(dot(cell, vec2(12.9898, 78.233)) + uFrameNo * 0.7391) * 43758.5453);
                float f = n * 2.0 - 1.0;
                // Real grain peaks in the midtones and fades out of deep shadow and blown
                // highlight; flat noise everywhere reads as a dirty sensor.
                float y01 = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
                float resp = 0.25 + 0.75 * (1.0 - abs(2.0 * y01 - 1.0));
                c = clamp(c + vec3(f * uGrain * (26.0 / 255.0) * resp), 0.0, 1.0);
              }
              if (uVignette > 0.0) {
                vec2 d = px - uFrame * 0.5;
                c *= 1.0 - uVignette * ssf(0.55, 1.0, length(d) / length(uFrame * 0.5));
              }
              gl_FragColor = vec4(c, 1.0);
            }
        """

        /**
         * The composite: every effect, in the canonical order, in one pass.
         *
         * ONE pass is not an approximation of the eleven CPU passes - it is exactly
         * equivalent. Every effect in the CPU chain is a POINT operation: it reads the
         * accumulated value of the pixel it is writing and nothing else. So running them
         * in sequence on a local variable produces the same arithmetic as writing the
         * buffer eleven times, minus ten framebuffer round trips and the 8-bit rounding
         * the CPU pays at every one of them.
         *
         * The parts that are NOT point operations arrive as uniforms, measured CPU-side:
         * the skin-luma EMA, the lip region's mean colour, and the brow luma band.
         *
         * All arithmetic mirrors FaceEffects, and each CPU helper reproduced here keeps
         * its name so the two can be diffed by eye.
         */
        private const val COMPOSITE_FRAGMENT = """
            precision highp float;
            varying vec2 vTex;

            uniform sampler2D sSrc;      // the graded frame
            uniform sampler2D sUvMap;    // canonical UV + coverage (pass 1)
            uniform sampler2D sAux;      // apertures + liner band (pass 2)
            uniform sampler2D sContour;
            uniform sampler2D sHighlight;
            uniform sampler2D sShadow;   // eyeshadow zones
            uniform sampler2D sBlush;
            uniform sampler2D sLips;
            uniform sampler2D sBrow;

            // Strengths, each already multiplied by the global confidence fade CPU-side.
            uniform float uContour;
            uniform float uHighlight;
            uniform float uShadowOp;
            uniform float uLinerOp;
            uniform float uBrowOp;
            uniform float uBlushOp;
            uniform float uLipOp;

            uniform vec3 uShadow1;       // lid tint
            uniform vec3 uShadow2;       // outer-V tint
            uniform vec3 uLinerTint;
            uniform vec3 uBrowTint;
            uniform vec3 uBlushTint;
            uniform vec3 uLipTint;

            // Region statistics, measured CPU-side (see GlMakeup.Stats).
            uniform float uSkinRef;      // skin luma EMA, or 0.68 before a face is sampled
            uniform vec3  uLipMu;        // mean lip colour, 0..1
            uniform vec2  uBrowBand;     // p40, p70 as 0..1 luma
            uniform float uBrowMul;      // 1 = Multiply, 0 = Soft-Light
            uniform vec3  uLipStyle;     // x = matteK, y = glossK, z = gloss t0
            uniform float uLipT1;
            uniform float uDebugUv;

            // Aperture geometry, in PIXELS.
            uniform vec3  uIris0;        // cx, cy, limbus radius
            uniform vec3  uIris1;
            uniform vec2  uEyeColorOp;
            uniform vec3  uEyeColorTint;
            uniform vec2  uScleraAmt;
            uniform float uTeethAmt;
            uniform float uUnderEye;
            uniform vec4  uUnder0A;      // cx, cy, rx, ry
            uniform vec2  uUnder0B;      // cos, sin of the face angle
            uniform vec4  uUnder1A;
            uniform vec2  uUnder1B;
            uniform vec2  uFrame;        // frame size in pixels


            const float TEX_N = 1024.0;

            // ---- helpers, mirroring FaceEffects -------------------------------------
            float ss(float e0, float e1, float x) {
              // FaceEffects.smoothstep accepts a DECREASING range (e0 > e1); the GLSL
              // built-in does not, and several gates here rely on that.
              if (e0 == e1) return x < e0 ? 0.0 : 1.0;
              float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
              return t * t * (3.0 - 2.0 * t);
            }
            float s2l(float c) {
              c = clamp(c, 0.0, 1.0);
              return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
            }
            float l2s(float c) {
              c = clamp(c, 0.0, 1.0);
              return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
            }
            vec3 s2l3(vec3 c) { return vec3(s2l(c.r), s2l(c.g), s2l(c.b)); }
            vec3 l2s3(vec3 c) { return vec3(l2s(c.r), l2s(c.g), l2s(c.b)); }
            float lum601(vec3 c) { return 0.30 * c.r + 0.59 * c.g + 0.11 * c.b; }

            // W3C soft-light. NOTE the argument order: a = base, b = pigment.
            float softLight(float a, float b) {
              return b < 0.5 ? 2.0 * a * b + a * a * (1.0 - 2.0 * b)
                             : sqrt(a) * (2.0 * b - 1.0) + 2.0 * a * (1.0 - b);
            }
            vec3 cMultiply3(vec3 b, vec3 p, float a) {
              vec3 lb = s2l3(b);
              return l2s3(lb + (lb * s2l3(p) - lb) * a);
            }
            vec3 cSoftLight3(vec3 b, vec3 p, float a) {
              vec3 lb = s2l3(b); vec3 lp = s2l3(p);
              vec3 sl = vec3(softLight(lb.r, lp.r), softLight(lb.g, lp.g), softLight(lb.b, lp.b));
              return l2s3(lb + (sl - lb) * a);
            }
            vec3 cScreenAdd3(vec3 b, float g) {
              vec3 lb = s2l3(b);
              return l2s3(lb + g * (1.0 - lb));
            }

            /**
             * Samples a product map the way the CPU bilinear does.
             *
             * MeshRaster maps u=0 to the CENTRE of texel 0 and u=1 to the centre of the
             * last texel; GL maps u to u*N - 0.5. The half texel between those two
             * conventions is invisible on a soft blush and obvious on a lip edge, so the
             * coordinate is converted rather than left to chance.
             */
            vec4 product(sampler2D t, vec2 uv) {
              return texture2D(t, (uv * (TEX_N - 1.0) + 0.5) / TEX_N);
            }

            /**
             * W3C "Color" blend, luminance-preserving: take the target's hue and
             * saturation, keep the base's luminance, then pull the result back inside the
             * cube by scaling toward its own luma rather than clamping a channel — which
             * is what stops a saturated lens turning grey at the catch-light.
             */
            vec3 setLum(vec3 c, float l) {
              c += vec3(l - (0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b));
              float cl = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
              float n = min(c.r, min(c.g, c.b));
              float x = max(c.r, max(c.g, c.b));
              if (n < 0.0 && cl - n > 1e-6) c = cl + (c - cl) * cl / (cl - n);
              if (x > 1.0 && x - cl > 1e-6) c = cl + (c - cl) * (1.0 - cl) / (x - cl);
              return c;
            }

            /**
             * Restores the chroma that setLum's clip crushed — iris only, and only ever
             * upward, so it can never desaturate an eye that was already right.
             */
            vec3 reanchorSat(vec3 c, vec3 t, float y) {
              vec3 tc = t - (0.2126 * t.r + 0.7152 * t.g + 0.0722 * t.b);
              vec3 cc = c - y;
              float tl = length(tc);
              float cl = length(cc);
              if (tl < 1e-4 || cl < 1e-5) return c;
              float k = tl / cl;
              if (k < 1.0) return c;
              k = min(k, 1.6);
              float cmax = max(cc.r, max(cc.g, cc.b));
              float cmin = min(cc.r, min(cc.g, cc.b));
              if (cmax > 0.0) k = min(k, (1.0 - y) / cmax);
              if (cmin < 0.0) k = min(k, y / -cmin);
              return c + cc * (max(k, 1.0) - 1.0);
            }

            // ---- UV map decode -------------------------------------------------------
            const float UV_BIAS = 0.002;
            float dec16(vec2 e) {
              float v = e.x + e.y / 255.0;
              return clamp((v - UV_BIAS) / (1.0 - 2.0 * UV_BIAS), 0.0, 1.0);
            }

            void main() {
              vec3 c = texture2D(sSrc, vTex).rgb;
              vec4 m = texture2D(sUvMap, vTex);
              vec4 aux = texture2D(sAux, vTex);
              bool onFace = any(greaterThan(m, vec4(0.0)));

              if (onFace) {
                vec2 uv = vec2(dec16(m.rg), dec16(m.ba));
                // Bring-up: paint the canonical coordinate itself. Red rises left to
                // right across the face, green top to bottom, and the eye and mouth
                // apertures must read as HOLES — the base mesh carries no triangles
                // there, which is the structural reason lipstick cannot cross an open
                // mouth. Anything that looks wrong in the makeup is either visible here
                // or is not a mapping problem at all.
                if (uDebugUv > 0.5) { gl_FragColor = vec4(uv.x, uv.y, 0.0, 1.0); return; }

                // 1 - contour: warm-neutral multiply, density from the map's red.
                if (uContour > 0.0) {
                  vec4 t = product(sContour, uv);
                  float aC = t.a * t.r * uContour * 0.8;
                  if (aC > 0.002) c = cMultiply3(c, vec3(0.545, 0.439, 0.376), aC);
                }

                // 2 - highlight: neutral screen-add, a third the contour's gain.
                if (uHighlight > 0.0) {
                  vec4 t = product(sHighlight, uv);
                  float gH = t.a * t.r * uHighlight * 0.30;
                  if (gH > 0.002) c = cScreenAdd3(c, gH);
                }

                // 3 - eyeshadow: three zones out of one map (R lid, G crease, B outer-V),
                // each blended with the operator its own tint earns against the skin.
                if (uShadowOp > 0.0) {
                  vec4 t = product(sShadow, uv);
                  float zsum = t.r + t.g + t.b;
                  if (t.a > 0.004 && zsum > 0.004) {
                    vec3 tc = (uShadow1 + uShadow2) * 0.5;
                    float a = t.a * min(1.0, zsum) * uShadowOp;
                    float a1 = a * t.r / zsum;
                    float aC = a * t.g / zsum;
                    float a2 = a * t.b / zsum;
                    // A pigment DARKER than the face multiplies; a lighter one soft-lights.
                    // Choosing per tint is what stops a pale shimmer turning muddy.
                    if (a1 > 0.002) c = lum601(uShadow1) < uSkinRef
                        ? cMultiply3(c, uShadow1, a1) : cSoftLight3(c, uShadow1, a1);
                    if (aC > 0.002) c = lum601(tc) < uSkinRef
                        ? cMultiply3(c, tc, aC) : cSoftLight3(c, tc, aC);
                    if (a2 > 0.002) c = lum601(uShadow2) < uSkinRef
                        ? cMultiply3(c, uShadow2, a2) : cSoftLight3(c, uShadow2, a2);
                  }
                }

                // 5 - brows: gated to the HAIR, not the skin under it. The band comes
                // from the region's own luma percentiles, measured CPU-side.
                if (uBrowOp > 0.0) {
                  float cov = product(sBrow, uv).a;
                  if (cov > 0.004) {
                    float gate = 1.0 - ss(uBrowBand.x, uBrowBand.y, lum601(c));
                    float a = cov * uBrowOp * gate;
                    if (a > 0.003) c = uBrowMul > 0.5
                        ? cMultiply3(c, uBrowTint, a) : cSoftLight3(c, uBrowTint, a);
                  }
                }

                // 6 - blush: soft-saturating, so the core reads as flush and not as a disc.
                if (uBlushOp > 0.0) {
                  vec4 t = product(sBlush, uv);
                  if (t.a > 0.004) {
                    float x = t.a * t.r * 1.75;
                    float e = exp(2.0 * x);
                    float a = ((e - 1.0) / (e + 1.0)) * uBlushOp;
                    if (a > 0.002) c = cMultiply3(c, uBlushTint, a);
                  }
                }

                // 7 - lipstick: transfer the pigment while KEEPING the lip's own shading,
                // by carrying the pixel's deviation from the region mean across with it.
                if (uLipOp > 0.0) {
                  vec4 t = product(sLips, uv);
                  if (t.a > 0.004) {
                    vec3 o = c;
                    float alpha = min(t.a * t.r * uLipOp, 0.75);
                    vec3 n = alpha * (uLipTint + (o - uLipMu)) + (1.0 - alpha) * o;
                    // Hue-preserving headroom clip: scale the WHOLE delta rather than
                    // clamping one channel, which would shift the hue on a saturated red.
                    float sc = 1.0;
                    float d;
                    d = n.r - o.r;
                    if (n.r > 1.0 && d > 0.0) sc = min(sc, (1.0 - o.r) / d);
                    if (n.r < 0.0 && d < 0.0) sc = min(sc, -o.r / d);
                    d = n.g - o.g;
                    if (n.g > 1.0 && d > 0.0) sc = min(sc, (1.0 - o.g) / d);
                    if (n.g < 0.0 && d < 0.0) sc = min(sc, -o.g / d);
                    d = n.b - o.b;
                    if (n.b > 1.0 && d > 0.0) sc = min(sc, (1.0 - o.b) / d);
                    if (n.b < 0.0 && d < 0.0) sc = min(sc, -o.b / d);
                    if (sc < 1.0) n = o + (n - o) * max(sc, 0.0);
                    if (uLipStyle.x < 1.0) {
                      float anchor = alpha * lum601(uLipTint) + (1.0 - alpha) * lum601(uLipMu);
                      n += vec3((uLipStyle.x - 1.0) * (lum601(n) - anchor));
                    }
                    if (uLipStyle.y > 0.0) {
                      float gAmt = ss(uLipStyle.z, uLipT1, lum601(o)) * uLipStyle.y * t.a * uLipOp;
                      if (gAmt > 0.002) n = cScreenAdd3(n, gAmt);
                    }
                    // Teeth guard: a styled result far DARKER than the pixel was may be a
                    // tooth showing through the vermilion feather — but only if the pixel
                    // LOOKS like a tooth (bright, near-neutral). Darkening alone also
                    // describes every deep shade on lighter lips, and the unweighted guard
                    // cancelled those across the whole lip, leaving colour only on the
                    // soft edge: a thin lipstick OUTLINE (vivo V2153, 2026-10-19).
                    float minRatio = 1.0;
                    if (o.r > 0.001) minRatio = min(minRatio, n.r / o.r);
                    if (o.g > 0.001) minRatio = min(minRatio, n.g / o.g);
                    if (o.b > 0.001) minRatio = min(minRatio, n.b / o.b);
                    float oMax = max(o.r, max(o.g, o.b));
                    float oSat = oMax > 1e-3 ? (oMax - min(o.r, min(o.g, o.b))) / oMax : 0.0;
                    float toothLike = ss(0.40, 0.55, lum601(o)) * (1.0 - ss(0.12, 0.25, oSat));
                    c = o + (n - o) * mix(1.0, ss(0.5, 0.65, minRatio), toothLike);
                  }
                }
              }

              // 4 - eyeliner. Drawn from the aux band rather than the mesh: the lash line
              // is a stroke, not a region, and the mesh carries no triangles along it.
              if (uLinerOp > 0.0 && aux.b > 0.003) {
                c = cMultiply3(c, uLinerTint, min(aux.b, 1.0));
              }

              // Pixel position, and the same position with y measured DOWN from the top
              // the way landmarks are. Both are needed: the aperture geometry comes from
              // landmarks, the vignette and grain are framebuffer-symmetric.
              vec2 px = vTex * uFrame;
              // The aux eye mask is written in framebuffer space like everything else, but
              // these geometric shapes come from landmarks, which are y-DOWN. One flip,
              // here, for every pixel position the aperture effects measure against.
              vec2 pxL = vec2(px.x, uFrame.y - px.y);

              // 8 - eye colour. Recolour the iris while keeping its own light: the fibres,
              // the pupil and the catch-light all survive because only hue and saturation
              // are replaced.
              if (aux.r > 0.0) {
                for (int e = 0; e < 2; e++) {
                  vec3 ir = e == 0 ? uIris0 : uIris1;
                  float opE = e == 0 ? uEyeColorOp.x : uEyeColorOp.y;
                  if (opE <= 0.0 || ir.z < 2.0) continue;
                  float d = distance(pxL, ir.xy);
                  float irisM = ss(ir.z, 0.92 * ir.z, d);
                  if (irisM <= 0.0) continue;
                  float pupilR = 0.42 * ir.z;
                  float pupilM = ss(0.8 * pupilR, pupilR, d);
                  float y601 = lum601(c);
                  float specM = 1.0 - ss(0.80, 0.92, y601);
                  float mm = irisM * pupilM * specM * min(aux.r, 1.0) * opE;
                  if (mm <= 0.0) continue;
                  vec3 lb = s2l3(c);
                  float ly = 0.2126 * lb.r + 0.7152 * lb.g + 0.0722 * lb.b;
                  vec3 tgt = s2l3(uEyeColorTint);
                  vec3 col = reanchorSat(setLum(tgt, ly), tgt, ly);
                  c = l2s3(lb + (col - lb) * mm);
                }
              }

              // 9 - teeth. Lift and de-yellow inside the mouth only, and only on pixels
              // that are both bright and unsaturated - a tooth, not a gum or a tongue.
              if (uTeethAmt > 0.0 && aux.g > 0.0) {
                float y601 = lum601(c);
                float bright = ss(0.25, 0.5, y601);
                if (bright > 0.0) {
                  float mx = max(c.r, max(c.g, c.b));
                  float mn = min(c.r, min(c.g, c.b));
                  float sat = mx > 1e-3 ? (mx - mn) / mx : 0.0;
                  float a = min(aux.g, 1.0) * uTeethAmt * bright * (1.0 - ss(0.35, 0.6, sat));
                  if (a > 0.0) {
                    float rg = (c.r + c.g) * 0.5;
                    vec3 n = c;
                    n.b += (rg - c.b) * 0.75 * ss(0.02, 0.12, max(rg - c.b, 0.0));
                    n += (vec3(1.0) - n) * 0.18;
                    c += (n - c) * a;
                  }
                }
              }

              // 10 - sclera. Outside the limbus, inside the eye opening, and bright: the
              // white of the eye and nothing else.
              if (aux.r > 0.0) {
                for (int e = 0; e < 2; e++) {
                  vec3 ir = e == 0 ? uIris0 : uIris1;
                  float amt = e == 0 ? uScleraAmt.x : uScleraAmt.y;
                  if (amt <= 0.0 || ir.z < 2.0) continue;
                  float d = distance(pxL, ir.xy);
                  float scleraM = ss(0.95 * ir.z, 1.05 * ir.z, d);
                  if (scleraM <= 0.0) continue;
                  float a = min(aux.r, 1.0) * amt * scleraM * ss(0.35, 0.6, lum601(c));
                  if (a <= 0.0) continue;
                  vec3 n = c;
                  n.r -= max(c.r - (c.g + c.b) * 0.5, 0.0) * 0.55;
                  n += (vec3(1.0) - n) * 0.30;
                  c += (n - c) * a;
                }
              }

              // 11 - under-eye. A soft, warm-biased ellipse below each eye, held to skin
              // by the face's own luma so it cannot lift a nostril or a hair.
              if (uUnderEye > 0.0) {
                for (int e = 0; e < 2; e++) {
                  vec4 ea = e == 0 ? uUnder0A : uUnder1A;
                  vec2 eb = e == 0 ? uUnder0B : uUnder1B;
                  if (ea.z < 1.0) continue;
                  vec2 o = pxL - ea.xy;
                  float dxr = o.x * eb.x + o.y * eb.y;
                  float dyr = -o.x * eb.y + o.y * eb.x;
                  float nd = length(vec2(dxr / ea.z, dyr / ea.w));
                  if (nd >= 1.0) continue;
                  float t = ss(1.0, 0.0, nd);
                  float skinish = ss(0.22 * uSkinRef, 0.59 * uSkinRef, lum601(c));
                  float a = t * t * uUnderEye * skinish * 0.7;
                  if (a <= 0.0) continue;
                  vec3 n = c + (vec3(1.0) - c) * vec3(0.12, 0.10, 0.07);
                  c += (n - c) * a;
                }
              }

              gl_FragColor = vec4(c, 1.0);
            }
        """

        /**
         * Mesh vertex stage — and the ONE place landmark space meets framebuffer space.
         *
         * `aPos` is a normalized landmark: origin top-left, y increasing DOWNWARD, which
         * is how every landmark in this kit is stored and how FaceEffects draws on the
         * CPU. Clip space is y-UP. So x maps straight through and y is mirrored. An
         * earlier GL pass in this kit shipped without the mirror and put the effect on
         * the wrong half of the face; the mirror belongs here and only here.
         */
        // `aZ`: landmark depth remapped CPU-side to [-0.9, 0.9] (all 0 without depth). It
        // only orders overlapping triangles for the depth test; it never moves a vertex.
        private const val MESH_VERTEX = """
            attribute vec2 aPos;
            attribute vec2 aUv;
            attribute float aZ;
            varying vec2 vUv;
            void main() {
              gl_Position = vec4(aPos.x * 2.0 - 1.0, 1.0 - aPos.y * 2.0, aZ, 1.0);
              vUv = aUv;
            }
        """

        /**
         * Writes the canonical UV as two 16-bit values: u in RG, v in BA.
         *
         * Eight bits per channel would quantize u to 1/256, which on a 1024-wide product
         * map is four texels — visible as stair-stepping along a lip line. Sixteen bits
         * puts the quantization far below one texel.
         *
         * UV_BIAS keeps the encoding away from all-zero so a cleared texel is
         * unambiguously "not covered". Without it the single point u=v=0 would encode
         * exactly like bare background.
         */
        private const val UVMAP_FRAGMENT = """
            precision highp float;
            varying vec2 vUv;
            const float UV_BIAS = 0.002;
            vec2 enc16(float v) {
              float s = v * (1.0 - 2.0 * UV_BIAS) + UV_BIAS;
              float hi = floor(s * 255.0);
              float lo = (s * 255.0 - hi) * 255.0;
              return vec2(hi / 255.0, floor(lo) / 255.0);
            }
            void main() {
              gl_FragColor = vec4(enc16(vUv.x), enc16(vUv.y));
            }
        """
    }
}
