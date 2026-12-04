package com.incodes.tingle_live_filter.filter

import android.content.Context
import android.graphics.Bitmap
import com.cloudwebrtc.webrtc.video.LocalVideoTrack
import com.incodes.tingle_live_filter.license.LicenseVerifier
import org.webrtc.VideoFrame
import kotlin.math.max

/**
 * Video-effects processor: a CPU pipeline that covers everything, plus a GL fast path
 * for the colour-only frames.
 *
 * CPU path (the general case, and the fallback for every frame the fast path cannot
 * take): the frame is converted to I420 via [VideoFrame.Buffer.toI420] (works for BOTH
 * texture and software capture), decoded to RGB once, then run through:
 *   color grade ([CpuEffects]) → background blur ([BackgroundBlur]) → face overlays
 *   ([FaceEffects]) → re-encode to I420.
 *
 * GL fast path ([GlGrade], gated by [glEligible]): when the frame arrives as an OES
 * texture and its whole workload is the colour chain, the grade runs as three fragment
 * passes on the texture the GPU already holds and the result is handed back downstream
 * as a texture. No readback, no decode, no re-encode. Any frame the GL grade does not
 * cover — face overlays, warp, background, the post tail, the segmentation skin gate —
 * takes the CPU path unchanged, per frame. A GL failure latches the session back to the
 * CPU for good, so a hostile driver costs correctness nothing.
 *
 * [onFrame] runs on the capture thread, **inside the lock that also gates frame
 * delivery to the preview + encoder** — so MediaPipe detection is never run here
 * synchronously. Instead a downscaled copy is handed to the async [FaceLandmarks]
 * / [SelfieSegmenter] providers ([detectAsync]-style), which publish their results
 * to a volatile snapshot the draw pass reads (≈1 frame of lag). On any error the
 * input frame is returned unchanged — video never breaks.
 */
class EffectsVideoProcessor(context: Context) : LocalVideoTrack.ExternalVideoFrameProcessing {

    @Volatile var enabled: Boolean = false

    /** Pre-warm run: frames are processed but the original frame is handed on (see [onFrame]). */
    @Volatile var warmupOnly: Boolean = false

    /** Keys of currently-loaded LUT / skin assets (so the plugin skips reloads). */
    @Volatile var lutAssetKey: String? = null
    @Volatile var skinAssetKey: String? = null

    private val cpu = CpuEffects()

    // The colour grade on the GPU. Constructed eagerly (it allocates no GL objects until
    // its first render, which must happen on the GL thread); [glEligible] decides per
    // frame whether it takes the frame at all.
    private val gl = GlGrade()
    private val glMakeup = GlMakeup()
    private val glAccessory = GlAccessory3D()
    private val glCrown = GlAccessory3D(topWidthMm = 230f, topYMm = -42f, topZMm = 70f, frontOnly = true, topHeightScale = 0.6f)
    private val glHat = GlAccessory3D(topWidthMm = 125f, topYMm = -72f, topZMm = 75f)
    private val glWatermark = GlWatermark()
        // The face detector's input built on the GPU (GL path only) — see [GlDetectInput].
    // [gpuDetectState]: 0 = not yet verified against the I420 route, 1 = verified,
    // -1 = off for the session (mismatch or GL failure → the I420 route as before).
    private val glDetect = GlDetectInput()
    private var gpuDetectState = 0
    private var gpuDetectFrame = -1L // frameCount the GPU input was last rendered for
    private val detDims = IntArray(3)

    /** Reused every frame: the makeup state the GPU path draws from. Filled by
     *  [FaceEffects.fillGlParams] so the CPU and GPU paths can never draw different
     *  products, only draw the same ones at different cost. */
    private val glParams = GlMakeup.Params()
    private val probePts = FloatArray(GlMakeup.PROBE_MAX * 2)
    private val probeArgb = IntArray(GlMakeup.PROBE_MAX)
    /** Latched on the first GL failure — the session finishes on the CPU path. */
    private var glFailed = false
    /** The thread GlGrade's GL objects live on (the frame's own toI420 handler), kept so
     *  [dispose] can free them there. @Volatile: written on capture, read on platform. */
    @Volatile private var glHandler: android.os.Handler? = null
    private var loggedGlPath = false

    // ---- Delayed render (see [DELAYED_SYNC]) -------------------------------------------
    // A graded frame held back until the landmarks AFTER it exist, so its makeup is
    // interpolated between two real detections instead of extrapolated past the last one.
    private class Pending(val tex: GlGrade.Output, val tsMs: Long)
    /** Oldest first. GL thread only — the textures are freed where their context lives. */
    private val delayQueue = ArrayDeque<Pending>()
    /** Written on the capture thread, read inside the GL body (same thread in the texture-
     *  capture case, a blocking hop otherwise) — volatile either way. */
    @Volatile private var delayMode = false
    private var delayTarget = 2
    /** Set by [renderGlFrame] when the delay line is still filling: the caller hands the
     *  untouched camera frame on instead of a processed one. Capture thread only. */
    private var glPassthrough = false
    val faceEffects = FaceEffects().also {
        // Batch E: makeup draws after gradeRgb, so product
        // tints are graded
        // through the active LUT (+filterIntensity) to harmonize with the scene.
        it.tintGrader = cpu::gradeTint
    }
    val bgBlur = BackgroundBlur()

    /** (F.7) Path of the currently-decoded background image (plugin dedupe key,
     *  platform thread only — mirrors [lutAssetKey]'s reload-skip pattern). */
    @Volatile var bgImagePath: String? = null
    val face = FaceLandmarks(context)
    // B.2 makeup-mesh asset keys (stashed by every applyState push; the plugin
    // lazy-loads mesh/textures from them when a consumer turns on).
    @Volatile var makeupMeshAssetKey: String? = null
    @Volatile var makeupDebugGridAssetKey: String? = null
    val seg = SelfieSegmenter(context)
    // (WS3.2) Optional body-pose provider — dispatched only when [poseTracking] is on.
    val pose = PoseLandmarks(context)

    /** (WS3.2) Body-pose tracking gate (EffectsState.poseTracking, default off). */
    @Volatile var poseTracking = false

    private val detBmp = arrayOfNulls<Bitmap>(3)
    private val detW = IntArray(3)
    private val detH = IntArray(3)
    private var lastDetectTs = 0L

    // (#77) One shared downscale sample per frame: every slot reads the same source at
    // the same scale, so the O(dw·dh) sampling loop runs ONCE (frame-stamped) and each
    // non-busy slot just setPixels from it. Only the per-slot Bitmaps must stay isolated
    // (MediaPipe holds them async); the staging IntArray never leaves the capture thread.
    private var sharedDetArgb = IntArray(0)
    private var sharedDetXMap = IntArray(0)
    private var sharedDetW = 0
    private var sharedDetH = 0
    private var sharedDetFrame = -1L

    // (G.b) Facial-feature smoothing-exclusion scratch (capture thread only): a reused
    // quarter-res byte mask + projected mesh coords. Rebuilt per frame while smoothing is
    // active and the makeup mesh is loaded; handed to CpuEffects.smoothExclMask (null =
    // today's behavior). The 4x downscale itself is the dilation margin.
    private var exclScratch = ByteArray(0)
    private val exclXy = FloatArray(2 * MakeupMesh.LANDMARKS)

    // (#1) The output I420 buffer returned by the PREVIOUS onFrame. encodeI420's
    // JavaI420Buffer is born at refcount 1 and the verified consumer chain never
    // releases it (flutter_webrtc's LocalVideoTrack swaps its frame in; the native
    // sink takes its OWN retain/release pair) — so the creation reference must be
    // dropped here, one frame later. Safe because sink.onFrame() delivery is
    // synchronous and frames are serialized on the capture thread. Also released in
    // [dispose] (called after detach quiesces the capture path).
    private var prevOutBuffer: VideoFrame.Buffer? = null

    // (#10) Mutual exclusion between the live frame body and [renderTestFrame]: both
    // touch CpuEffects' shared grade scratch, and the WS2.5 `enabled` check alone is
    // TOCTOU (a frame already past onFrame's `!enabled` early-out keeps grading after
    // the flag flips). Uncontended on the hot path — a test render only runs while
    // disabled — so the per-frame cost is a thin-lock acquire.
    private val frameLock = Any()

    // Diagnostics.
    private var frameCount = 0L
    private var loggedFirstFrame = false
    private var loggedToI420Null = false
    private var loggedOk = false
    // (#61) Render-error log throttle: first failure logs the stack trace, then a
    // rate-limited summary — a persistent per-frame failure otherwise floods logcat
    // with ~30 stack traces/sec on the capture thread.
    private var renderErrorCount = 0L
    private var firstRenderErrorFrame = 0L

    // Adaptive frame-budget degradation (3.1). All capture-thread state. The level
    // gates THIS frame; it is recomputed from the PREVIOUS frame's onFrame duration
    // (you can't reclaim time already spent). Skip order by level: 1 shimmer,
    // 2 +bloom/grain, 3 +bilateral smoothing, 4 +warp. Fast attack, slow release.
    private var degradeLevel = 0
    private var overStreak = 0
    // Consecutive frames comfortably under budget while degraded — the mirror of
    // [overStreak], and what lets the ladder come back DOWN (see updateDegrade).
    private var underStreak = 0
    private var lastEmittedLevel = 0
    /** Fired on the capture thread when [degradeLevel] changes — wired by the plugin
     *  to push (budgetExceeded, level) to Dart (the plugin hops to the main thread).
     *  @Volatile: written on the platform thread (attach/detach), read on capture. */
    @Volatile var onBudgetChange: ((Boolean, Int) -> Unit)? = null

    /** Fired on the capture thread when face-tracking health flips — wired by the plugin
     *  to push (tracking, ageMs) to Dart, exactly like [onBudgetChange].
     *
     *  WHY a pushed signal and not the existing `debugInfo()` pull. Every face effect —
     *  smoothing, teeth whitening, eye brightening, makeup, reshape — sits behind ONE
     *  gate: a face snapshot must exist this frame. When that gate closes the whole
     *  beauty section silently does nothing, and the sliders keep moving. That was
     *  reported twice as "the effects are half working", and both times the user read
     *  it as their own mistake. A UI cannot tell the truth about a signal it has to
     *  poll for; it needs to be told.
     *
     *  @Volatile: written on the platform thread (attach/detach), read on capture. */
    @Volatile var onTrackingChange: ((Boolean, Int) -> Unit)? = null

    // Debounced tracking state. Face detection legitimately drops a frame here and there
    // (a blink, a turn, a stride skip), so a raw per-frame flip would strobe the UI. Only
    // a sustained change is reported: LOST after a run without a snapshot longer than the
    // coast window, FOUND on the first frame that draws again.
    // (Degrade settle) Warm-up measurement, then the level is latched for the session.
    private var degradeLatched = false
    private var settleFrames = 0
    private var settleCounted = 0
    private var settleSumMs = 0.0


    private val settleSamples = DoubleArray(SETTLE_FRAMES)


    private var trackingReported = true
    private var noSnapFrames = 0


    private var perfTextureFrames = 0L    // buffer is a TextureBuffer at all
    private var perfTextureImplFrames = 0L // ...and a TextureBufferImpl (carries the GL
                                           // handler + YuvConverter, so a graded texture
                                           // can be handed back downstream)
    private var perfOesFrames = 0L        // ...and an OES external texture
    private var perfGpuEligibleFrames = 0L // ...on a frame [glEligible] accepts
    private var perfGlFrames = 0L          // ...and that the GL grade actually rendered
    private var perfReadbackSumMs = 0.0   // cumulative toI420() wall time
    // detFill is the largest remaining stage (34-45 ms) and it is three different
    // things in a trench coat: the YUV->ARGB sample loop, the Bitmap.setPixels push,
    // and the number of slots asking for a bitmap. Split before rebuilding any of it.
    private var detSampleMs = 0.0
    private var detPushMs = 0.0
    private var detFillCalls = 0L

    private var loggedBufferKind = false
    private val perfLock = Any()
    private var perfFrames = 0L              // total frames timed
    private var perfOverBudget = 0L          // frames slower than BUDGET_MS (the degrade trigger)
    private var perfOverFrame = 0L           // frames slower than FRAME_MS (dropped a 30fps frame)
    private var perfRaiseEvents = 0L         // times the degrade level was raised (trigger fired)
    private var perfLowerEvents = 0L         // times it eased a level back (recovered)
    private var perfSumMs = 0.0              // running sum for the mean
    private var perfMaxMs = 0.0             // exact worst frame, whole session
    private var perfWindowMaxMs = 0.0       // exact worst frame since the last snapshot
    private val perfLevelFrames = LongArray(MAX_LEVEL + 1) // frames per EFFECTIVE degrade level
    private val perfBins = LongArray(PERF_BINS)            // 1ms histogram, last bin = overflow

    private var perfRenderSumMs = 0.0
    private var perfRenderMaxMs = 0.0
    private var perfSyncSumMs = 0.0
    private val perfRenderBins = LongArray(PERF_BINS)      // 1ms histogram of renderMs

    private val stageScratchMs = DoubleArray(STAGE_COUNT)
    private val stageEmaMs = DoubleArray(STAGE_COUNT)

    private var latFrameEmaMs = 0.0

    private var captureEmaMs = FRAME_MS
    private var lastCaptureTsMs = 0L
    private var dynFrameMs = FRAME_MS
    private var dynBudgetMs = BUDGET_MS
    private var dynRecoverMs = RECOVER_MS

    val deviceTier: Int = run {
        val cores = Runtime.getRuntime().availableProcessors()
        val is64 = android.os.Build.SUPPORTED_64_BIT_ABIS?.isNotEmpty() == true
        val ramMb = try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
            val mi = android.app.ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            mi.totalMem / (1024L * 1024L)
        } catch (e: Throwable) {
            8192L // unknown RAM -> don't misclassify a capable device as budget
        }
        tierFor(cores, ramMb, is64)
    }
    private val tierFloorLevel = floorForTier(deviceTier)
    private val tierStride = strideForTier(deviceTier)

    init {

        face.syncAllowed = deviceTier >= 1
    }

    var smoothing: Float
        get() = cpu.smoothing
        set(v) { cpu.smoothing = v }
    var whitening: Float
        get() = cpu.whitening
        set(v) { cpu.whitening = v }
    var skinAmount: Float
        get() = cpu.skinAmount
        set(v) { cpu.skinAmount = v }
    var skinToneShift: Float
        get() = cpu.skinToneShift
        set(v) { cpu.skinToneShift = v }
    var segSkin: Boolean
        get() = cpu.segSkinEnabled
        set(v) { cpu.segSkinEnabled = v }
    var filterIntensity: Float
        get() = cpu.filterIntensity
        set(v) { cpu.filterIntensity = v }
    var textureDetail: Float
        get() = cpu.textureDetail
        set(v) { cpu.textureDetail = v }
    var clarity: Float
        get() = cpu.clarity
        set(v) { cpu.clarity = v }
    var glow: Float
        get() = cpu.glow
        set(v) { cpu.glow = v }
    var grain: Float
        get() = cpu.grain
        set(v) { cpu.grain = v }
    var vignette: Float
        get() = cpu.vignette
        set(v) { cpu.vignette = v }

    fun setLutBitmap(bmp: Bitmap?) {
        gl.setLutBitmap(bmp?.copy(Bitmap.Config.ARGB_8888, false))
        cpu.setLutBitmap(bmp)
    }

    fun setSkinBitmaps(skin: Bitmap?, bg: Bitmap?) {
        gl.setSkinBitmaps(
            skin?.copy(Bitmap.Config.ARGB_8888, false),
            bg?.copy(Bitmap.Config.ARGB_8888, false),
        )
        cpu.setSkinBitmaps(skin, bg)
    }

    /** 4.2 — run an RGBA8888 test frame through the real color grade for CPU-vs-GPU pixel-parity
     *  measurement. Delegates to [CpuEffects.renderTestFrame] (color grade only, no grain).
     *  Off the hot path. [argb] is packed 0xRRGGBB; returns the graded 0xRRGGBB.
     *
     *  (4.2 face path) [faceXy] — optional normalized interleaved landmarks (length ≥ 2·478):
     *  builds a synthetic frame-exact [FaceLandmarks.FaceSnapshot] (confidence 1, no pose)
     *  and runs the REAL makeup draw between grade and post, so the harness can exercise the
     *  mesh-makeup path. null → the color-only render, byte-identical to before (the
     *  CPU-vs-GPU FrameDiff contract). MIRROR iOS renderTestFrame.
     *
     *  (WS2.5) ENFORCED: refuses (returns an empty array) while [enabled] — the grade shares
     *  the capture-thread scratch buffers, so a test render racing a live frame would corrupt
     *  both. Callers must `setEnabled(false)` first (this was previously only documented). */
    fun renderTestFrame(argb: IntArray, w: Int, h: Int, faceXy: FloatArray? = null): IntArray {
        if (enabled) {
            android.util.Log.w(TAG, "renderTestFrame refused: session still enabled (call setEnabled(false) first)")
            return IntArray(0)
        }
        // (#10) The flag check alone is TOCTOU: a frame that passed onFrame's `!enabled`
        // early-out before the flip is still inside the grade. Take the same lock the
        // frame body holds (blocks at most ~one frame time) and re-check under it so an
        // enable racing in still refuses instead of corrupting the shared scratch.
        synchronized(frameLock) {
            if (enabled) {
                android.util.Log.w(TAG, "renderTestFrame refused: session re-enabled while waiting for the frame lock")
                return IntArray(0)
            }
            var overlay: ((IntArray, Int, Int) -> Unit)? = null
            if (faceXy != null && faceXy.size >= 2 * 478) {
                // Synthetic frame-exact snapshot: confidence 1, no pose/blendshapes — the
                // draw pass runs full-strength with landmark-EAR gating only.
                val snap = FaceLandmarks.FaceSnapshot(faceXy, 478, 0)
                overlay = { buf, ww, hh ->
                    // Deterministic full quality — mirror cpu.renderTestFrame's reset above;
                    // trackingSync=true disables the temporal mask EMA (single frame ==
                    // frame-exact semantics). frameLock is held (see #10), so these writes
                    // can't interleave with a live frame's levers.
                    faceEffects.suppressShimmer = false
                    faceEffects.softStep = 1
                    faceEffects.meshLowFx = false
                    faceEffects.trackingSync = true
                    faceEffects.draw(buf, ww, hh, snap)
                }
            }
            return cpu.renderTestFrame(argb, w, h, overlay)
        }
    }

    /**
     * Entry point. The effects run in [processFrame]. While the license is not valid, every frame the effects
     * actually produced gets the scrolling license ticker ([Watermark]) on its way out (GL texture or I420 planes). A frame
     * handed back untouched (no effect on, or a render error → passthrough) is not ours to mark. The license
     * decision is made natively in [LicenseVerifier]; a watermark failure is logged and never breaks the video.
     */
    override fun onFrame(frame: VideoFrame): VideoFrame {
        val warming = warmupOnly // read first: the flag may be cleared while this frame is being processed
        val out = processFrame(frame)
        // The processed buffer of a warm-up frame is dropped here (released with the next frame, like any other).
        if (warming || warmupOnly) return frame
        if (out === frame || LicenseVerifier.isValid()) return out
        try {
            synchronized(frameLock) { if (prevOutBuffer === out.buffer) applyWatermark(out) } // not if dispose() already released it
        } catch (e: Throwable) {
            if (watermarkErrors++ == 0L) android.util.Log.e(TAG, "watermark failed (frame left unmarked)", e)
        }
        return out
    }

    private var watermarkErrors = 0L

    private fun applyWatermark(out: VideoFrame) {
        val buf = out.buffer
        when {
            buf is org.webrtc.TextureBufferImpl && buf.type == VideoFrame.TextureBuffer.Type.RGB -> {
                val handler = buf.toI420Handler
                onGlThread(handler) { glWatermark.draw(buf.textureId, buf.width, buf.height, out.rotation) }
                glHandler = handler // dispose() frees the GL objects on this thread
            }
            buf is VideoFrame.I420Buffer -> Watermark.applyToI420(buf, out.rotation)
            else -> if (watermarkErrors++ == 0L) android.util.Log.e(TAG, "watermark: unsupported buffer ${buf.javaClass.simpleName}")
        }
    }

    private fun processFrame(frame: VideoFrame): VideoFrame {
        // (#1) Deferred release of the previous frame's output buffer — by now the sink
        // has synchronously consumed it and native holds its own reference, so dropping
        // the creation reference here frees ~w*h*1.5 bytes/frame that otherwise leak.
        // Swap under frameLock: dispose() can race this from the platform thread (sink
        // delivery happens after flutter_webrtc's processor monitor is released, so
        // detach does NOT quiesce us) — the lock makes release-exactly-once guaranteed.
        val staleOut: VideoFrame.Buffer?
        synchronized(frameLock) {
            staleOut = prevOutBuffer
            prevOutBuffer = null
        }
        staleOut?.release()
        frameCount++
        if (!loggedFirstFrame) {
            loggedFirstFrame = true
            android.util.Log.i(
                TAG,
                "onFrame: FIRST frame — enabled=$enabled, buffer=${frame.buffer.javaClass.simpleName}, " +
                    "${frame.buffer.width}x${frame.buffer.height}, smoothing=${cpu.smoothing}, " +
                    "lut=${lutAssetKey ?: "none"} (CPU path)",
            )
        }
        if (!enabled) return frame

        val doColor = cpu.hasColorEffect()
        val doFace = faceEffects.hasActiveEffect()
        // (F.6/F.7) The background composite also runs blur-less for dim / a
        // virtual background image — hasEffect() covers all three.
        val doBlur = bgBlur.hasEffect()
        // 3.2: the segmenter also runs when the (default-off) face-skin region gate is on AND a
        // skin effect is active to gate (seg alone does nothing). Uses the multiclass model
        // selected by the plugin; the same mask still drives bg-blur via its !=0 person test.
        val doSeg = doBlur || (cpu.segSkinEnabled && doColor)
        val doPost = cpu.hasPostEffect()
        // (WS3.2) Pose tracking has no pixel effect of its own, but needs the frame
        // decoded to feed the detector — so it keeps the pipeline active on its own.
        val doPose = poseTracking
        // (#33) The color grade itself consumes face data (face-box bilateral crop,
        // faceW-scaled radii, adaptive skin chroma) — so a color-only session (e.g.
        // smoothing with makeup off) must still dispatch face detection, WITHOUT
        // enabling overlay drawing (doFace keeps gating that). This also keeps
        // the snapshot fresh, so the doColor consumer below can't crop/sample against
        // a permanently stale pose after face effects are switched off.
        val doColorFace = doColor && (cpu.needsSkinMask() || cpu.smoothing > 0f)
        // Demand-driven landmarker extras (2026-09-11 device report). The blendshapes
        // graph and the face-geometry solve behind the transformation matrix are CPU
        // post-processing that runs inside every detectForVideo call, and EVERY consumer
        // of their output — the blink gates, the jaw-open teeth gate, the head-pose
        // gates — lives in FaceEffects, i.e. exactly [doFace]. Face RESHAPE reads
        // `snapshot.xy` and nothing else, and so does the colour grade's face feed. So a
        // sculpting-only or smoothing-only session was paying per frame for two graphs
        // it never read. The provider rebuilds on the capture thread when this flips.
        face.extrasWanted = doFace
        if (!doColor && !doFace && !doBlur && !doPost && !doPose) return frame

        // Decay the warp slider EMAs once per frame regardless of face/degrade state, so a
        // released slider always reaches 0 and stops the warp + detection (4.3 hardening).

        val buf = frame.buffer
        val isTex = buf is VideoFrame.TextureBuffer
        if (!loggedBufferKind) {
            loggedBufferKind = true
            android.util.Log.i(
                TAG,
                "onFrame: first buffer is " + buf.javaClass.name +
                    (if (isTex) " type=" + (buf as VideoFrame.TextureBuffer).type else "") +
                    " — a TextureBufferImpl here means the GL grade path is reachable.",
            )
        }

        // Can the GL grade take THIS frame, whole? Decided before anything is consumed, so
        // a "no" costs exactly the CPU path that ran before it existed.
        val glPath = glEligible(buf, doColor, doFace, doBlur, doPost, doPose)
        // The 3D sunglasses are drawn by the GL path only; any other path draws the sprite.
        faceEffects.glFrame = glPath        // The readback survives on the GL path ONLY while the frame's face data is sampled
        // from pixels (skin chroma + the detector downscale) — 4.3 ms measured, 1% of the
        // old frame, against the 96.5 ms decode and 60.4 ms encode it replaces. A
        // colour-only frame with no face consumer never touches the CPU at all.
        // Hybrid: the grade runs on the GPU and the result is read back for the CPU
        // tail (landmark overlays, post). Only when the pure path is refused AND the
        // grade is actually worth moving.
        val hybridPath = !glPath && doColor && glGradeCapable(buf)
        // GPU-built detector input (see [GlDetectInput]): on the GL path the face detector
        // and the skin-chroma sampler are the ONLY pixel consumers (blur and pose are
        // refused by [glEligible]; the segmenter still needs I420, so it opts out), so the
        // whole-frame readback can go. The first frames still read back once, to verify
        // the GPU image against the I420 one before it is trusted.
        val useGpuDetect = GPU_DETECT_INPUT && glPath && gpuDetectState >= 0 && !doSeg &&
            buf is org.webrtc.TextureBufferImpl
        // `doFace` too: the makeup path needs the landmark detector fed, and the
        // detector's input is built from these pixels. Without it a GL frame carrying
        // makeup never decodes, never detects, and draws nothing.
        val needPixels = !glPath ||
            ((doColorFace || doFace) && (!useGpuDetect || gpuDetectState == 0))
        var readbackMs = 0.0
        var i420: VideoFrame.I420Buffer? = null
        if (needPixels) {
            val readbackStart = System.nanoTime()
            i420 = frame.buffer.toI420() ?: run {
                if (!loggedToI420Null) {
                    loggedToI420Null = true
                    android.util.Log.w(TAG, "onFrame: PASSTHROUGH — buffer.toI420() returned null.")
                }
                return frame
            }
            readbackMs = (System.nanoTime() - readbackStart) / 1_000_000.0
            // One bulk copy of the three planes, so every per-pixel consumer below
            // (the detector downscale above all) reads heap arrays instead of making
            // three native reads per pixel. See [CpuEffects.cacheI420Planes].
            cpu.cacheI420Planes(i420)
        }
        synchronized(perfLock) {
            perfReadbackSumMs += readbackMs
            if (isTex) {
                perfTextureFrames++
                if (buf is org.webrtc.TextureBufferImpl) perfTextureImplFrames++
                if ((buf as VideoFrame.TextureBuffer).type ==
                    VideoFrame.TextureBuffer.Type.OES
                ) perfOesFrames++
                if (glPath) perfGpuEligibleFrames++
            }
        }
        val frameStart = System.nanoTime()
        // (H.b) fps-relative budgets: EMA the real capture cadence from successive frame
        // timestamps (delta clamped 10..100ms so a camera stall/gap can't fling the EMA),
        // then derive this frame's dynamic budget/recover from the 30fps const ratios.
        val capTsMs = frame.timestampNs / 1_000_000L
        if (lastCaptureTsMs != 0L) {
            val d = (capTsMs - lastCaptureTsMs).toDouble()
                .coerceIn(CAPTURE_DELTA_MIN_MS, CAPTURE_DELTA_MAX_MS)
            captureEmaMs += (d - captureEmaMs) * CAPTURE_EMA_ALPHA
        }
        lastCaptureTsMs = capTsMs
        synchronized(perfLock) { // published: perfSnapshot reads dyn* on the platform thread
            dynFrameMs = captureEmaMs.coerceIn(DYN_FRAME_MIN_MS, DYN_FRAME_MAX_MS)
            dynBudgetMs = dynFrameMs * (BUDGET_MS / FRAME_MS)
            dynRecoverMs = dynFrameMs * (RECOVER_MS / FRAME_MS)
        }
        // (H.c) per-stage timing scratch: zeroed so stages skipped this frame fold 0.
        java.util.Arrays.fill(stageScratchMs, 0.0)
        // (#10) Hold [frameLock] across the whole processing body so renderTestFrame
        // can never interleave with an in-flight frame on the shared grade scratch.
        synchronized(frameLock) {
        try {
            // Apply the degrade level the previous frame computed, floored by the static
            // device tier (3.3), shedding the least-important work first when over budget
            // (effective level 0 = full quality).
            val lvl = maxOf(degradeLevel, tierFloorLevel)
            // (2026-07-05) Shimmer shed moved L1 → L2: L1 fired on the mildest pressure
            // and every mid device lost eyeshadow sparkle permanently (makeup read flat).
            faceEffects.suppressShimmer = lvl >= 2                  // L2
            // A.3: frame-exact landmarks make the mask-stability EMA pure harm — gate it.
            faceEffects.trackingSync = face.syncActive()
            // R2/E mesh-makeup degrade levers: soft layers get COARSER under load
            // (2×2 blocks on any pressure or Budget/Low tiers, 3×3 at the top
            // level) but NEVER disappear — shedding whole products at L4 was the
            // "blush and eyeshadow vanished" device report. Nearest-fetch +
            // gloss/liner off at L3.
            faceEffects.softStep = if (lvl >= 4) 3 else if (lvl >= 1 || deviceTier <= 1) 2 else 1
            faceEffects.meshLowFx = lvl >= 3
            cpu.suppressBloomGrain = lvl >= 2                       // L2 (vignette kept)
            // Smoothing COARSENS under load, never deletes (the ladder must never
            // delete the look): 2 rings at L2, 1 ring (8 taps, face-cropped) at L3+.
            // The old L3 suppressSmoothing made the beauty retouch vanish on exactly
            // the devices that live at L3/L4 — same failure class as the vanished
            // blush/eyeshadow shed this branch removed twice. MIRROR iOS ringCap.
            cpu.smoothingRingCap = if (lvl >= 3) 1 else if (lvl >= 2) 2 else 3
            // Detection cadence (3.2): throttle MediaPipe dispatch under pressure (the
            // tier stride floors it). predicted() hides the extra staleness. Stride 1 at
            // effective level 0 = byte-identical to before.
            val detectStride = maxOf(tierStride, strideForLevel(lvl))

            val w = i420?.width ?: buf.width
            val h = i420?.height ?: buf.height
            var stageT = System.nanoTime() // (H.c) stage bracket cursor

            var usedHybrid = false
            val rgb: IntArray? = when {
                glPath -> null
                hybridPath -> {
                    // Grade on the GPU straight into the CPU buffer. A failure here
                    // falls through to the decode below, so a hostile driver costs
                    // correctness nothing.
                    val dst = cpu.rgbBuffer(w, h)
                    usedHybrid = onGlThread((buf as org.webrtc.TextureBufferImpl).toI420Handler) {
                        pushGlParams()
                        gl.renderToPixels(buf, dst)
                    }
                    if (usedHybrid) dst else (cpu.decodeToRgb(i420!!) ?: return frame)
                }
                else -> cpu.decodeToRgb(i420!!) ?: return frame
            }
            stageScratchMs[STAGE_DECODE] = (System.nanoTime() - stageT) / 1_000_000.0

            // Hand a downscaled copy of the (pre-grade) frame to the async detectors.
            // Only fill+dispatch a detector that is NOT busy — its buffer is still
            // being read by MediaPipe until then, so mutating it would corrupt the
            // in-flight detection. Each detector owns a distinct buffer.
            face.lastSyncMs = 0f // per-frame: set by detectSync when sync ran this frame
            var faceDetectTs = -1L // this frame's face dispatch stamp, for the worker join
            stageT = System.nanoTime() // (H.c) detectFill: bitmap fill + dispatch (incl. sync inference)
            if (doFace || doBlur || doPose || doSeg || doColorFace) {
                val ts = max(lastDetectTs + 1, frame.timestampNs / 1_000_000L)
                lastDetectTs = ts
                val rotDeg = ((frame.rotation % 360) + 360) % 360

                val faceDue = !FACE_SYNC_STRIDE_ON || face.workerMode || face.motionHot() ||
                    frameCount % FACE_SYNC_STRIDE == 0L
                if ((doFace || doColorFace) && faceDue && !face.isBusy()) {

                    val faceLong = if (face.syncDesired()) face.syncDetectLong else 384
                    val faceShort = if (face.syncDesired()) face.syncDetectMinShort else 256
                    val bmp = if (useGpuDetect) {
                        gpuFaceBitmap(buf as org.webrtc.TextureBufferImpl, rgb, i420, w, h, faceLong, faceShort)
                    } else {
                        fillDetectBitmap(FACE_SLOT, rgb, i420, w, h, faceLong, faceShort)
                    }

                    if (bmp != null && (!face.syncDesired() || !face.detectSync(bmp, ts, rotDeg))) {
                        face.detect(bmp, ts, rotDeg)
                        faceDetectTs = ts
                    }
                } else if (doFace || doColorFace) {

                    face.noteBusyDrop()
                }
                if (detectStride <= 1 || frameCount % detectStride == 0L) {
                    if (doSeg && !seg.isBusy()) {
                        // (WS3.1) Pass the frame rotation so sideways (portrait) frames are
                        // segmented upright; the snapshot carries it for consumer inverse-mapping.
                        seg.detect(fillDetectBitmap(SEG_SLOT, rgb, i420, w, h), ts, rotDeg)
                    }
                    // (WS3.2) Pose is the least-critical detector: shed entirely at the top
                    // degrade level (it shares the stride throttle with seg below that).
                    if (doPose && lvl < 4 && !pose.isBusy()) {
                        pose.detect(fillDetectBitmap(POSE_SLOT, rgb, i420, w, h), ts, rotDeg)
                    }
                }
            }
            stageScratchMs[STAGE_DETECT_FILL] = (System.nanoTime() - stageT) / 1_000_000.0

            // Feed the grade per-face data from the latest landmarks (sampled against
            // the decoded, pre-grade frame): center the adaptive skin mask on the
            // actual skin tone (de-bias), and set the face width that scales the
            // edge-preserving low-pass radius (distance/resolution-invariant smoothing).
            stageT = System.nanoTime() // (H.c) grade: per-face feed + the color grade itself
            if (doColor) {
                val skinSnap = face.snapshot()
                if (skinSnap != null && skinSnap.count >= 478) {
                    // needsSkinMask() is re-read here, and the sliders behind it are
                    // written from the platform thread — so it can turn true AFTER
                    // [needPixels] was decided and left us with no pixels at all. Sample
                    // what is available; the next frame decides again with the new state.
                    if (cpu.needsSkinMask()) {
                        if (rgb != null) cpu.updateSkinChroma(rgb, w, h, skinSnap.xy)
                        else if (i420 != null) cpu.updateSkinChromaI420(i420, skinSnap.xy)
                        // No readback this frame: sample the GPU-built input instead, but
                        // only if it IS this frame (on a frame the detector skipped it holds
                        // an older picture, and the EMA simply holds).
                        else if (gpuDetectFrame == frameCount) cpu.updateSkinChromaFrom(glDetect, skinSnap.xy)
                    }
                    cpu.faceWidthPx = faceWidthPx(skinSnap.xy, w, h)
                    // Face detection is stride-exempt now (see the dispatch block), so its
                    // effective staleness is ~1 detector interval — the box margin no longer
                    // needs the stride-scaled inflation (which cost ~2x bilateral area on
                    // strided tiers for staleness that no longer exists).
                    setFaceBox(skinSnap.xy, w, h, 1) // crop the bilateral low-pass to the face (1d)
                    // (G.b) Facial-feature smoothing exclusion: rasterize lips+brows at quarter
                    // res so high smoothing can't soften lip edges / brow hairs (the chroma+luma
                    // gates alone don't protect them). Unconditional when data is available —
                    // product on or off, smoothing must not eat facial structure. MIRROR iOS.
                    if (cpu.smoothing > 0f) buildSmoothExclMask(skinSnap, w, h)
                    else cpu.smoothExclMask = null
                } else {
                    cpu.clearSkinChroma()
                    cpu.faceWidthPx = 0f
                    cpu.clearFaceBox()
                    cpu.smoothExclMask = null // (G.b) no face → today's behavior
                }
                // 3.2 face-skin region gate: hand the latest (multiclass) mask to the grade.
                if (cpu.segSkinEnabled) {
                    val ms = seg.snapshot()
                    cpu.setSegSkinMask(
                        ms?.mask, ms?.width ?: 0, ms?.height ?: 0, ms?.rotationDegrees ?: 0,
                    )
                }
            }

            // ---- GL fast path. Three fragment passes on the texture the GPU already
            // holds, handed straight back downstream as a texture: no decode, no
            // re-encode, and the arithmetic (62% of the old frame) on the GPU. Everything
            // this path does not cover was already excluded by [glEligible] above.
            if (glPath) {
                pushGlParams()
                // Reshape anchors for the GL warp pass, from the SAME snapshot and the
                // same derivation the CPU path uses. Null when no reshape is active or
                // no face is tracked, which skips the pass.
                val nowMs = frame.timestampNs / 1_000_000L
                // `doColorFace` is the COLOUR GRADE's face requirement — it has nothing
                // to do with makeup. Gating the snapshot on it alone meant a frame the
                // fast path had accepted BECAUSE of makeup arrived here with no face at
                // all: a LUT filter plus lipstick with the smoothing slider at zero drew
                // no lipstick for the entire session, silently, and reported tracking
                // LOST so the sheet greyed its own sliders out.
                val faceWanted = doColorFace || doFace
                // Fetched inside the GL block, after the grade and right before the makeup
                // pass: a frame-exact worker join waits there, so the mesh inference runs
                // in parallel with the grade instead of in front of it.
                var faceSnap: FaceLandmarks.FaceSnapshot? = null
                updateDelayMode(doFace)
                glPassthrough = false
                if (FaceLandmarks.DEBUG_LATENCY && frameCount % LATENCY_LOG_EVERY == 0L) {
                    android.util.Log.i(
                        TAG,
                        "delayline mode=%s target=%d | workerMode=%s syncActive=%s workerLat=%.1fms interval=%.1fms | cap~%.1fms"
                            .format(
                                java.util.Locale.ROOT, delayMode, delayTarget, face.workerMode,
                                face.syncActive(), face.workerLatencyMs(), face.detectIntervalMs(),
                                captureEmaMs,
                            ),
                    )
                }
                val glFrame = renderGlFrame(frame, buf as org.webrtc.TextureBufferImpl) { ts ->
                    (if (!faceWanted) null
                    else if (delayMode) delayedFaceSnap(ts)
                    else frameFaceSnap(nowMs, faceDetectTs)).also { faceSnap = it }
                }
                if (glPassthrough) {
                    // Delay line still filling: this frame goes out as the camera made it.
                    stageScratchMs[STAGE_GRADE] = (System.nanoTime() - stageT) / 1_000_000.0
                    return frame
                }
                // Tracking health MUST be reported from this path too.
                //
                // It used to be raised only in the CPU tail, which was harmless while
                // every face-shaped frame went there. Moving reshape onto the GL path
                // made this path return before the report ever ran, so the sheet kept
                // believing there was no face — and the reshape page renders INERT
                // sliders in that state.
                //
                // Only when a consumer actually asked for a face: on a colour-only
                // frame the snapshot is null by construction, and feeding that in
                // would report tracking LOST and grey the beauty section on a
                // filter-only session. The CPU path's call is guarded the same way.
                if (faceWanted) reportTracking(faceSnap, nowMs)
                stageScratchMs[STAGE_GRADE] = (System.nanoTime() - stageT) / 1_000_000.0
                if (glFrame == null) {
                    // The GL grade just latched itself off (no EGL context on this thread,
                    // or a driver that rejected the shaders). THIS frame passes through
                    // ungraded — the same policy as any other render failure — and every
                    // frame after it takes the CPU path from the top, because [glFailed]
                    // now closes [glEligible]. Deliberately not re-graded inline: doing so
                    // would mean decoding mid-frame after the detectors had already been
                    // fed, for a case that happens at most once per session.
                    return frame
                }
                if (!loggedGlPath) {
                    loggedGlPath = true
                    android.util.Log.i(TAG, "onFrame: GL grade path active (${w}x$h).")
                }
                loggedOk = true
                val glWallMs = (System.nanoTime() - frameStart) / 1_000_000.0
                // (Latency probe) The GL branch returns before the CPU path's pipeline
                // report, so until now this path logged NOTHING about where its frame
                // goes — and it is the path that runs whenever the workload is the
                // colour chain, i.e. plain skin smoothing. A frame wall of 224 ms with
                // a 20 ms face mesh and a shader grade has to be split before anything
                // is blamed.
                if (FaceLandmarks.DEBUG_LATENCY) {
                    latFrameEmaMs = if (latFrameEmaMs <= 0.0) glWallMs
                    else latFrameEmaMs + (glWallMs - latFrameEmaMs) * STAGE_EMA_ALPHA
                    if (frameCount % LATENCY_LOG_EVERY == 0L) {
                        android.util.Log.i(
                            TAG,
                            ("latency GLPATH %dx%d cap~%.1fms frame~%.1fms lvl=%d " +
                                "| detFill=%.1f (sample %.1f push %.1f readback %.1f " +
                                "calls %d gpuIn %.1f state %d) glRender=%.1f (makeup %.1f probe %.1f depth=%s) " +
                                "faceMesh=%.1f sync=%s")
                                .format(
                        java.util.Locale.ROOT,
                                    w, h, captureEmaMs, latFrameEmaMs,
                                    maxOf(degradeLevel, tierFloorLevel),
                                    stageScratchMs[STAGE_DETECT_FILL],
                                    detSampleMs / maxOf(1L, frameCount),
                                    detPushMs / maxOf(1L, frameCount),
                                    readbackMs,
                                    detFillCalls,
                                    glDetect.lastMs,
                                    gpuDetectState,
                                    stageScratchMs[STAGE_GRADE],
                                    glMakeup.lastDrawMs,
                                    glMakeup.lastProbeMs,
                                    if (faceSnap?.z != null) "on" else "off",
                                    face.lastSyncMs,
                                    if (face.syncActive()) "on" else "off",
                                ),
                        )
                    }
                }
                // 🔴 Forgive the face inference only up to its OWN budget, not whatever
                // it actually cost. Subtracting the full measurement made the ladder
                // blind by construction: an 84 ms inference inside a 112 ms frame left
                // renderMs at 28 ms — under the ~33 ms budget — so the ladder sat at
                // level 0 with `raises: 0` while the device streamed 9 fps (field
                // measurement 2026-09-22). The inference is sheddable (its own guard
                // latches it to async), so the part that overruns the budget is exactly
                // the part the ladder must see and act on.
                updateDegrade(
                    glWallMs,
                    minOf(face.lastSyncMs.toDouble(), FaceLandmarks.SYNC_MAX_MS.toDouble()),
                )
                synchronized(perfLock) { perfGlFrames++ }
                prevOutBuffer = glFrame.buffer // (#1) released at the top of the NEXT onFrame
                return glFrame
            }

            // Color grade (or pass the decoded RGB straight through).
            // usedHybrid: the GPU already applied the whole colour chain into `rgb`.
            val work = if (doColor && !usedHybrid) cpu.gradeRgb(w, h) else rgb!!
            stageScratchMs[STAGE_GRADE] = (System.nanoTime() - stageT) / 1_000_000.0

            // Post-RGB pipeline: background composite first, then face overlays on
            // top. A null snapshot is passed through — the F.5 no-person policy
            // decides sharp vs whole-frame background inside apply(). The frame
            // rotation places the F.7 background image upright in view space.
            stageT = System.nanoTime() // (H.c) blur
            if (doBlur) {
                bgBlur.apply(work, w, h, seg.snapshot(), ((frame.rotation % 360) + 360) % 360)
            }
            stageScratchMs[STAGE_BLUR] = (System.nanoTime() - stageT) / 1_000_000.0
            stageT = System.nanoTime() // (H.c) overlay: face draw incl. warp
            if (doFace) {
                // Extrapolate the (stale) landmark snapshot forward to this frame's
                // timestamp so overlays track the live face instead of trailing it.
                val nowMs = frame.timestampNs / 1_000_000L
                val snap = frameFaceSnap(nowMs, faceDetectTs)
                // Tracking health, debounced (see [onTrackingChange]). This is the single
                // gate the entire beauty section hangs off, so it is also the only honest
                // thing the UI can show when that section does nothing.
                reportTracking(snap, nowMs)
                if (snap != null) {
                    // A.4 telemetry: snapshot age at draw (0 in sync mode ⇒ frame-exact).
                    face.lastDrawAgeMs = (nowMs - snap.detectTsMs).toFloat()
                    if (doFace) faceEffects.draw(work, w, h, snap)
                            } else if (FaceLandmarks.DEBUG_LATENCY) {
                    // (Latency probe) no draw this frame (face lost / coast expired):
                    // -1 the age so the report can't freeze at a stale plausible value.
                    face.lastDrawAgeMs = -1f
                }
            } else if (FaceLandmarks.DEBUG_LATENCY) {
                face.lastDrawAgeMs = -1f // (Latency probe) face overlays off ⇒ no draw age
            }
            stageScratchMs[STAGE_OVERLAY] = (System.nanoTime() - stageT) / 1_000_000.0
            // Color-post tail (glow/grain/vignette) over the fully-composed frame.
            // (#48) CANONICAL ORDER (Android is the reference): grade → bgBlur → makeup
            // → warp → post — the post tail composites OVER makeup and the warped face.
            // iOS mirrors this exact order in LutVideoProcessor.
            stageT = System.nanoTime() // (H.c) post
            if (doPost) cpu.post(work, w, h)
            stageScratchMs[STAGE_POST] = (System.nanoTime() - stageT) / 1_000_000.0

            stageT = System.nanoTime() // (H.c) encode
            val out = cpu.encodeI420(work, w, h)
            stageScratchMs[STAGE_ENCODE] = (System.nanoTime() - stageT) / 1_000_000.0
            if (!loggedOk) {
                loggedOk = true
                android.util.Log.i(TAG, "onFrame: render OK — effect applied (${w}x$h).")
            }
            // Update the degrade ladder + perf telemetry ONLY on the success path, so a
            // decode-null/exception passthrough frame (whose timing isn't grade cost) is
            // neither counted nor allowed to drive the ladder. MIRROR iOS, which calls
            // updateDegrade only before the successful return (its failure guards return
            // without it). i420.release() stays in finally (must always run).
            val frameWallMs = (System.nanoTime() - frameStart) / 1_000_000.0
            // Format conversion joins sync inference as UNSHEDDABLE. Decoding the camera's
            // I420 into RGB and packing the result back are the price of touching a frame
            // at all: no degrade level removes them, shrinks them, or makes them cheaper.
            //
            // Measured on an HONOR BRP-NX1 at 1280x720 (2026-09-11): decode 19 ms, encode
            // 20 ms, against a 33 ms budget. Charging those to the ladder meant the device
            // was over budget before a single effect ran, so it settled at the TOP level
            // and stayed — permanently telling its owner "your device can't keep up with
            // skin smoothing" and permanently capping the smoothing to 8 taps, to save 3-4
            // ms of a 27 ms overage that was never the effects' to give back. The ladder's
            // whole premise (stated below) is that it governs work it can actually shed;
            // this is that premise applied to the two stages that provably qualify.
            //
            // detFill is deliberately NOT included: its input size steps 384→320→256 under
            // pressure, so it IS sheddable — by its own budget guard, which the ladder must
            // keep being able to see.
            val fixedMs = face.lastSyncMs.toDouble() +
                stageScratchMs[STAGE_DECODE] + stageScratchMs[STAGE_ENCODE]
            updateDegrade(frameWallMs, fixedMs)
            // (Latency probe) periodic whole-pipeline report under the same
            // DEBUG_LATENCY gate as the landmarker lines: capture cadence vs frame
            // wall vs the per-stage EMAs — separates "the landmarker is slow" from
            // "the frame pipeline starves the capture thread" straight from logcat,
            // no perfStats channel pull needed. Capture-thread-only reads.
            if (FaceLandmarks.DEBUG_LATENCY) {
                // Seed on first sample (mirror of avgLatencyMs/syncInferMs): the flag
                // flips on mid-session, and a 0-seeded EMA would understate frame~
                // for the first ~2s of every investigation window.
                latFrameEmaMs = if (latFrameEmaMs <= 0.0) frameWallMs
                else latFrameEmaMs + (frameWallMs - latFrameEmaMs) * STAGE_EMA_ALPHA
                if (frameCount % LATENCY_LOG_EVERY == 0L) {
                    if (doFace) android.util.Log.i(TAG, "overlay split: ${faceEffects.effectReport()}")
                    android.util.Log.i(
                        TAG,
                        ("latency pipeline %dx%d cap~%.1fms frame~%.1fms lvl=%d tier=%d " +
                            "stride=%d sync=%s age@draw~%.0fms | decode=%.1f detFill=%.1f " +
                            "grade=%.1f blur=%.1f overlay=%.1f post=%.1f(bloom %.1f gv %.1f) encode=%.1f")
                            .format(
                        java.util.Locale.ROOT,
                                w, h, captureEmaMs, latFrameEmaMs, lvl, deviceTier, detectStride,
                                if (face.syncActive()) "on" else "off", face.lastDrawAgeMs,
                                stageEmaMs[STAGE_DECODE], stageEmaMs[STAGE_DETECT_FILL],
                                stageEmaMs[STAGE_GRADE], stageEmaMs[STAGE_BLUR],
                                stageEmaMs[STAGE_OVERLAY], stageEmaMs[STAGE_POST],
                                cpu.postBloomMs, cpu.postGrainVigMs,
                                stageEmaMs[STAGE_ENCODE],
                            ),
                    )
                }
            }
            prevOutBuffer = out // (#1) released at the top of the NEXT onFrame
            return VideoFrame(out, frame.rotation, frame.timestampNs)
        } catch (e: Throwable) {
            // (#61) Throttled like the sibling one-shot log guards: full stack trace on
            // the first failure, then a rate-limited summary every RENDER_ERROR_LOG_EVERY.
            renderErrorCount++
            if (renderErrorCount == 1L) {
                firstRenderErrorFrame = frameCount
                android.util.Log.e(TAG, "onFrame: render error → passthrough (frame=$frameCount)", e)
            } else if (renderErrorCount % RENDER_ERROR_LOG_EVERY == 0L) {
                android.util.Log.e(
                    TAG,
                    "onFrame: render error → passthrough x$renderErrorCount since " +
                        "frame=$firstRenderErrorFrame (latest frame=$frameCount: $e)",
                )
            }
            return frame
        } finally {
            i420?.release()
        }
        } // synchronized(frameLock) (#10)
    }

    /**
     * Can the GL grade take THIS frame, whole?
     *
     * The rule this gate exists to keep: the fast path is a fast path, never a
     * replacement. A frame whose work [GlGrade] does not cover exactly must go to the
     * CPU, because shipping a GPU path that quietly loses an effect is worse than the
     * slowness the GPU path exists to fix — a slow stream is visible and gets reported, a
     * missing effect reads to the user as their own mistake (that is how "skin smoothing
     * does nothing" reached us twice already).
     *
     * So every clause below names something [GlGrade] genuinely cannot do. Adding an
     * effect to the colour chain WITHOUT teaching the shader about it means adding a
     * clause here; `gl_path_coverage_test.dart` fails the build if the two drift.
     */
    /**
     * Can the GL grade produce this frame's colour, regardless of what has to happen
     * to it afterwards? This is [glEligible] minus the CPU-consumer clauses.
     *
     * Splitting the two is what lets a frame that needs landmark overlays still have
     * its GRADE done on the GPU (see [GlGrade.renderToPixels]): measured with a
     * preset applied, the grade was 487 ms of a 590 ms frame and every overlay
     * together was 11.5 ms, so refusing the whole frame over the cheap half was
     * costing forty times what it saved.
     */
    private fun glGradeCapable(buf: VideoFrame.Buffer): Boolean {
        if (glFailed || !GL_GRADE) return false
        if (buf !is org.webrtc.TextureBufferImpl) return false
        if (buf.type != VideoFrame.TextureBuffer.Type.OES) return false
        if (cpu.segSkinEnabled) return false
        if (CpuEffects.TETRA_LUT) return false
        return true
    }


    /**
     * Records WHY a frame was refused the GL path, once per distinct reason.
     *
     * The fast path failing is silent by construction — the frame still renders, just
     * slowly — so a single unexamined clause can keep an entire session on the CPU while
     * every log says the shaders came up fine. That is exactly what happened on
     * 2026-09-11: the makeup moved to the GPU, and every frame still went to the CPU
     * because the preset carried a vignette.
     */
    private fun glNo(reason: String): Boolean {
        // Repeat rather than log once: the first reason a session hits is rarely the last
        // one standing, and a single line from three minutes ago is worse than silence —
        // it answers a question nobody is asking any more.
        val now = System.currentTimeMillis()
        if (reason != lastRefusal || now - lastRefusalMs > 5000L) {
            lastRefusal = reason
            lastRefusalMs = now
            android.util.Log.i(TAG, "GL path refused: $reason")
        }
        return false
    }

    @Volatile private var lastRefusal = ""
    @Volatile private var lastRefusalMs = 0L

    private fun glEligible(
        buf: VideoFrame.Buffer,
        doColor: Boolean,
        doFace: Boolean,
        doBlur: Boolean,
        doPost: Boolean,
        doPose: Boolean,
    ): Boolean {
        if (glFailed || !GL_GRADE) return glNo("glFailed/GL_GRADE")
        // TextureBufferImpl specifically, not merely TextureBuffer: it carries the GL
        // handler + YuvConverter that the graded output texture must be handed back with.
        if (buf !is org.webrtc.TextureBufferImpl) return glNo("not a TextureBufferImpl")
        // GlGrade's copy pass declares samplerExternalOES. Binding a GL_TEXTURE_2D to it
        // is undefined, so a non-OES texture is not ours to grade. (Measured 522/522 OES
        // on device — this clause is the guard, not the expectation.)
        if (buf.type != VideoFrame.TextureBuffer.Type.OES) return glNo("texture is not OES")
        // A reshape-only frame qualifies too, now that the warp has a GL pass. Requiring
        // a colour effect was right while this path WAS the colour grade; left as it
        // was, eye-enlarge with the smoothing slider at zero still fell to the CPU and
        // still cost 110 ms and level 4 — the feature worked only if you happened to
        // have smoothing on as well.
        // A makeup-only frame (lipstick with no LUT / smoothing) is exactly as GPU-able as a graded one: the grade pass
        // runs with identity parameters and GlMakeup draws on top. Refusing it here sent it through the CPU round trip,
        // which measured 30 fps -> ~9.5 fps on a Pixel 3 as soon as lipstick was applied.
        if (!doColor && !doFace) return glNo("no colour or face effect")
        // Each of these reads or writes CPU pixels the GL path never produces.
        //
        // doFace is the exception once [GL_MAKEUP] is on: the makeup then draws on the
        // GPU too ([GlMakeup]), so a made-up frame no longer needs the CPU at all. This
        // clause was the single reason every makeup frame paid a 39 ms round trip to
        // system memory and back — far more than the 23 ms of drawing it went there for.
        if (doFace && !GL_MAKEUP) return glNo("makeup, and GL_MAKEUP is off")
        // GlMakeup draws products, not bitmaps. `doFace` is true for glasses, a crown,
        // cat ears and the debug grid as well, and none of those has a GPU pass — letting
        // them through means the accessory simply never appears.
        if (faceEffects.hasAccessory()) return glNo("a bitmap accessory has no GPU pass")
        if (doBlur || doPose) return glNo("background blur or pose")
        // The whole post tail — bloom, grain, vignette — now runs on the GPU alongside
        // the makeup, so it no longer forces anything to the CPU. It was worth chasing:
        // a preset carrying nothing but a vignette was enough to send every made-up frame
        // back through the 39 ms round trip this entire path exists to avoid.
        if (doPost && !GL_MAKEUP) return glNo("post tail, and GL_MAKEUP is off")
        // (3.2) The GLSL skinWeight has no segmentation input, so the face-skin region
        // gate would silently widen the mask back to chroma+luma only.
        if (cpu.segSkinEnabled) return glNo("segmentation skin gate")
        // GLSL lut() is trilinear; it mirrors sampleCube only while tetrahedral is off.
        if (CpuEffects.TETRA_LUT) return glNo("tetrahedral LUT")
        return true
    }

    /**
     * Mirror the ENTIRE grade state into [GlGrade], from [CpuEffects] as the one source of
     * truth — every frame, unconditionally.
     *
     * Not an optimisation target. A parameter left unpushed here is an effect that works
     * on the CPU path and silently does nothing on the fast path, i.e. exactly the
     * failure [glEligible] is written to prevent, arriving through the back door.
     * `gl_path_coverage_test.dart` asserts every one of GlGrade's inputs is assigned here.
     */
    /**
     * Raise / clear the "we can see a face" signal, debounced.
     *
     * Called from BOTH render paths. The reshape and beauty pages render inert
     * sliders when this is false, so a path that forgets to report it does not
     * degrade the UI — it silently disables it, which is indistinguishable from a
     * broken effect and is exactly how it was reported.
     */
    private fun reportTracking(snap: FaceLandmarks.FaceSnapshot?, nowMs: Long) {
        if (snap != null) {
            noSnapFrames = 0
            if (!trackingReported) {
                trackingReported = true
                onTrackingChange?.invoke(true, (nowMs - snap.detectTsMs).toInt())
            }
        } else if (++noSnapFrames >= TRACKING_LOST_FRAMES && trackingReported) {
            trackingReported = false
            onTrackingChange?.invoke(false, -1)
        }
    }

    private fun pushGlParams() {
        gl.smoothing = cpu.smoothing
        gl.textureDetail = cpu.textureDetail
        gl.clarity = cpu.clarity
        gl.whitening = cpu.whitening
        gl.skinAmount = cpu.skinAmount
        gl.skinToneShift = cpu.skinToneShift
        gl.filterIntensity = cpu.filterIntensity
        // The degrade ladder's ring cap governs the GPU bilateral exactly as it governs
        // the CPU one, so a device that still cannot keep up sheds the same taps.
        gl.smoothingRingCap = cpu.smoothingRingCap
        gl.skinAdaptive = cpu.skinAdaptiveSampled
        gl.skinCb = cpu.skinCenterCb
        gl.skinCr = cpu.skinCenterCr
        gl.skinYLo = cpu.skinBandLo
        gl.skinYHi = cpu.skinBandHi
        gl.faceWidthPx = cpu.faceWidthPx
        gl.faceBoxCx = cpu.faceBoxCenterX
        gl.faceBoxCy = cpu.faceBoxCenterY
        gl.faceBoxHalfW = cpu.faceBoxHalfWidth
        gl.faceBoxHalfH = cpu.faceBoxHalfHeight
        gl.setExclusionMask(cpu.smoothExclMask, cpu.smoothExclW, cpu.smoothExclH)
    }

    /**
     * Runs the GL grade for [frame] and wraps the result as a texture frame, or returns
     * null after latching the session back to the CPU.
     *
     * The output is a FRESH texture wrapped in a TextureBufferImpl carrying the input's
     * own handler + YuvConverter, so anything downstream that wants I420 (a software
     * encoder, say) can still get it, on the thread WebRTC would have used anyway. Its
     * release callback deletes the texture back on the GL thread — a GL object may only
     * be deleted where its context is current, and the last reference is dropped by
     * whichever thread finishes with the frame.
     */

    /**
     * Resolves this frame's makeup state for the GPU path, and says whether anything
     * would be drawn.
     *
     * The three gates that key off the frame's own colour — the lip region's mean, the
     * gloss band, the brow hair/skin split — are read out of the GRADED texture, because
     * that is the picture the shader compares them against. Reading them from the camera
     * frame instead compares two different images: the grade lifts luma, so every lip
     * pixel clears a gloss threshold measured before it and takes the full screen-add.
     * That shipped a solid white lower lip (2026-09-11).
     *
     * Ninety points come back in one 384-byte readback — see [GlMakeup.probe].
     */
    private fun fillMakeupParams(
        snap: FaceLandmarks.FaceSnapshot,
        mkp: GlMakeup,
        graded: GlGrade.Output,
    ): Boolean {
        val n = faceEffects.glProbePoints(snap, probePts)
        val ok = mkp.probe(graded.textureId, probePts, n, probeArgb)
        return faceEffects.fillGlParams(
            glParams, graded.width, graded.height, snap,
            if (ok) probeArgb else null, if (ok) n else 0,
        )
    }

    /**
     * This frame's face for drawing: its OWN landmarks when the worker delivers them within
     * [FaceLandmarks.WORKER_JOIN_MAX_MS] (frame-exact — what keeps makeup on a shaking
     * head), otherwise the snapshot extrapolated to [nowMs] as before. [detectTs] is the
     * stamp this frame's face detection was dispatched with, -1 when none was.
     */
    private fun frameFaceSnap(nowMs: Long, detectTs: Long): FaceLandmarks.FaceSnapshot? {
        if (detectTs >= 0L && face.awaitWorkerFrame(detectTs, FaceLandmarks.WORKER_JOIN_MAX_MS)) {
            faceEffects.trackingSync = true // frame-exact: the mask EMA would only add trail
        }
        return face.predicted(nowMs)
    }

    /**
     * Decide whether this frame goes through the delay line, and how deep it is.
     *
     * The line is for a worker too slow to join: waiting on it stalls the capture thread (a
     * 50 ms CPU mesh made onFrame ~100 ms, 8.5 fps out), and not waiting leaves the makeup
     * on extrapolated landmarks that a head shake outruns. Holding the FRAME back instead
     * costs latency, not frame rate, and every held frame ends up with real landmarks on
     * both sides of it.
     *
     * Depth: the landmarks AFTER a frame exist once the next dispatch has been made (one
     * detection interval) and has come back (one worker latency). Hysteresis on entry/exit
     * so a worker hovering around the join threshold cannot flap the line and flush it.
     */
    private fun updateDelayMode(doFace: Boolean) {
        val lat = face.workerLatencyMs()
        val slow = face.workerMode && lat > FaceLandmarks.JOIN_MAX_WORKER_MS
        val fast = !face.workerMode || lat < FaceLandmarks.JOIN_MAX_WORKER_MS * DELAY_EXIT_FRAC
        delayMode = DELAYED_SYNC && doFace && (if (delayMode) !fast else slow)
        if (delayMode) {
            val periodMs = dynFrameMs.coerceIn(DYN_FRAME_MIN_MS, DYN_FRAME_MAX_MS)
            delayTarget = Math.ceil(
                ((lat + face.detectIntervalMs()) / periodMs).toDouble(),
            ).toInt().coerceIn(1, MAX_DELAY_FRAMES)
        }
    }

    /** The face for a frame captured at [tsMs]: interpolated between the two detections
     *  around it, or — when the worker has not delivered the later one — extrapolated. */
    private fun delayedFaceSnap(tsMs: Long): FaceLandmarks.FaceSnapshot? {
        val exact = face.snapshotAt(tsMs)
        if (exact != null) {
            faceEffects.trackingSync = true // between two measurements: no mask EMA trail
            return exact
        }
        faceEffects.trackingSync = false
        return face.predicted(tsMs)
    }

    /** Free every held frame. GL thread only. */
    private fun drainDelayQueue() {
        while (delayQueue.isNotEmpty()) gl.releaseTexture(delayQueue.removeFirst().tex.textureId)
    }

    /**
     * Makeup + post tail over [graded], on the GL thread. Consumes [graded] and returns the
     * texture that leaves: the composite reads the graded frame and writes a new one, so the
     * graded texture is released here and only the final one is returned — the caller must
     * never see both.
     */
    private fun composeFrame(
        graded: GlGrade.Output,
        faceSnap: FaceLandmarks.FaceSnapshot?,
        mkp: GlMakeup,
    ): GlGrade.Output {
        val mesh = faceEffects.makeupMesh
        val drawMakeup = GL_MAKEUP && mesh != null && faceSnap != null &&
            fillMakeupParams(faceSnap, mkp, graded)
        // The post tail belongs to CpuEffects, not to the makeup, and it is a
        // property of the FRAME — so it is pushed unconditionally. Filling it
        // only when makeup drew is what made a vignette-only look do nothing at
        // all, and made the glow and grain blink off every time the tracker
        // dropped the face for a frame.
        glParams.glow = if (cpu.suppressBloomGrain) 0f else cpu.glow.coerceIn(0f, 1f)
        glParams.grain = if (cpu.suppressBloomGrain) 0f else cpu.grain.coerceIn(0f, 1f)
        glParams.vignette = cpu.vignette.coerceIn(0f, 1f)
        glParams.frameCounter = (frameCount and 0xFFF).toInt()
        // try/finally: the graded texture is 3.7 MB at 720p and is owned here
        // until the makeup pass takes over. Anything that throws in between —
        // a shader that failed to link, an index slipping out of a landmark
        // table — must not take it with it.
        var replaced = 0
        try {
            replaced = mkp.draw(
                graded.textureId, graded.width, graded.height,
                faceSnap?.xy, mesh, glParams, drawMakeup, faceSnap?.z,
            )
        } catch (e: Throwable) {
            gl.releaseTexture(graded.textureId)
            throw e
        }
        val result = if (replaced != 0) {
            gl.releaseTexture(graded.textureId)
            GlGrade.Output(replaced, graded.width, graded.height)
        } else {
            graded
        }
        val model = faceEffects.sunglassesModel
        if (model != null && faceEffects.goggles3dOn() && faceSnap != null && faceSnap.count >= 478) {
            try {
                glAccessory.draw(
                    result.textureId, result.width, result.height,
                    faceSnap.xy, faceSnap.z, mesh, faceSnap.confidence, model,
                )
            } catch (e: Throwable) {
                // Never take the frame with it: hand the sunglasses back to the sprite.
                faceEffects.gogglesGlOk = false
                android.util.Log.e(TAG, "3D sunglasses failed → sprite fallback.", e)
            }
        }
        val crown = faceEffects.crownModel
        if (crown != null && faceEffects.crown3dOn() && faceSnap != null && faceSnap.count >= 478) {
            try {
                glCrown.draw(
                    result.textureId, result.width, result.height,
                    faceSnap.xy, faceSnap.z, mesh, faceSnap.confidence, crown,
                )
            } catch (e: Throwable) {
                faceEffects.crownGlOk = false
                android.util.Log.e(TAG, "3D crown failed → sprite fallback.", e)
            }
        }
        val hat = faceEffects.partyHatModel
        if (hat != null && faceEffects.partyHat3dOn() && faceSnap != null && faceSnap.count >= 478) {
            try {
                glHat.draw(
                    result.textureId, result.width, result.height,
                    faceSnap.xy, faceSnap.z, mesh, faceSnap.confidence, hat,
                )
            } catch (e: Throwable) {
                faceEffects.partyHatGlOk = false
                android.util.Log.e(TAG, "3D party hat failed → sprite fallback.", e)
            }
        }
        return result
    }

    /** [faceSnapAt] is called on the GL thread after the grade, before the makeup pass, with
     *  the capture time of the frame the makeup is being drawn on (the delayed frame's own
     *  time on the delay line, this frame's otherwise). Returns null — with [glPassthrough]
     *  set — while the delay line is still filling, and null alone when the GL grade failed. */
    private fun renderGlFrame(
        frame: VideoFrame,
        buf: org.webrtc.TextureBufferImpl,
        faceSnapAt: (Long) -> FaceLandmarks.FaceSnapshot?,
    ): VideoFrame? {
        val handler = buf.toI420Handler
        return try {
            val mkp = glMakeup
            val out: GlGrade.Output? = onGlThread(handler) {
                val graded = gl.render(buf)
                val nowTs = frame.timestampNs / 1_000_000L
                if (!delayMode) {
                    drainDelayQueue() // left the delay line: nothing may stay held back
                    composeFrame(graded, faceSnapAt(nowTs), mkp)
                } else {
                    delayQueue.addLast(Pending(graded, nowTs))
                    if (delayQueue.size <= delayTarget) {
                        null // still filling
                    } else {
                        // The line got shallower: drop the surplus oldest frames.
                        while (delayQueue.size > delayTarget + 1) {
                            gl.releaseTexture(delayQueue.removeFirst().tex.textureId)
                        }
                        val held = delayQueue.removeFirst()
                        composeFrame(held.tex, faceSnapAt(held.tsMs), mkp)
                    }
                }
            }
            glHandler = handler
            if (out == null) {
                glPassthrough = true
                return null
            }
            val grade = gl
            val texId = out.textureId
            val outBuf = org.webrtc.TextureBufferImpl(
                out.width,
                out.height,
                VideoFrame.TextureBuffer.Type.RGB,
                texId,
                // Identity: GlGrade's first pass already resolved the camera transform
                // into its own render target, so the graded texture is upright.
                android.graphics.Matrix(),
                handler,
                buf.yuvConverter,
                // Both GlGrade and GlMakeup hand back a plain GL texture they no longer
                // track, and releasing one is a glDeleteTextures either way — so a single
                // release path is correct for both and cannot free the wrong object.
                Runnable { handler.post { grade.releaseTexture(texId) } },
            )
            VideoFrame(outBuf, frame.rotation, frame.timestampNs)
        } catch (e: Throwable) {
            glFailed = true
            android.util.Log.e(
                TAG,
                "GL grade unavailable → CPU path for the rest of this session " +
                    "(shader link or EGL context failure).",
                e,
            )
            null
        }
    }

    /** Runs [body] where GlGrade's objects live: the buffer's own toI420 handler, the one
     *  thread WebRTC guarantees has this frame's EGL context current. Inline when we are
     *  already on it (the texture-capture case); otherwise the same blocking hop
     *  `TextureBufferImpl.toI420` itself takes — never a guess about context currency. */
    private fun <T> onGlThread(handler: android.os.Handler, body: () -> T): T =
        if (android.os.Looper.myLooper() === handler.looper) {
            body()
        } else {
            org.webrtc.ThreadUtils.invokeAtFrontUninterruptibly(
                handler, java.util.concurrent.Callable { body() },
            )
        }

    /** Recompute [degradeLevel] from the just-finished frame's duration. Fast attack
     *  (raise on the first over-budget frame), slow release (drop one level only after
     *  a sustained run under [RECOVER_MS]); a dead-band between avoids flapping. */
    private fun updateDegrade(elapsedMs: Double, unsheddableMs: Double = 0.0) {
        // (R2 device-report fix) The ladder governs SHEDDABLE render work only.
        // Sync landmark inference (A.1) runs inside the frame and cannot be shed
        // by levels 1–3 — feeding it into the ladder made mid devices climb to L4
        // and SIT there: blush/eyeshadow shed + face detect strided onto stale
        // landmarks = the "makeup disappears / trails then snaps back" report.
        // perfStats above keeps the honest wall time; the ladder sees render-only.
        // Inference itself is policed by the sync budget guard (SYNC_MAX_MS).
        val renderMs = (elapsedMs - unsheddableMs).coerceAtLeast(0.0)
        // Record the just-finished frame BEFORE mutating the level: it ran at the
        // current effective level (degradeLevel floored by the device tier) (5.1).
        // (H.a) The render/sync split is recorded alongside the composed wall time.
        recordFrame(elapsedMs, renderMs, unsheddableMs, maxOf(degradeLevel, tierFloorLevel))
        // Guard the COMPOSED total too (review finding): render ≤22 + sync ≤14 can
        // still exceed the frame period with neither governor firing — a wall-time
        // overrun raises the ladder regardless of the split. (H.b) All three
        // thresholds are the fps-relative dynamic values now.
        // ---- Settle once, then hold. ----
        //
        // This used to hunt every frame: raise after 3 over-budget frames, lower only
        // after 30 consecutive frames under a threshold the device could rarely reach.
        // On a phone that sits near the budget that is not adaptation, it is
        // oscillation — and the user sees it as a warning banner that appears and
        // disappears while nothing about their setup changed. The owner reported
        // exactly that, repeatedly, over a whole day.
        //
        // ZEGOCLOUD's AI Effects SDK does not do this either: it exposes three device
        // performance levels, picks one from the device (getDeviceLevel) and holds it
        // for the session. The tier is a property of the phone, not of the frame.
        //
        // So: measure a warm-up window, choose a level from what the device actually
        // delivered, and LATCH it. After that the only movement allowed is upward, and
        // only for a sustained collapse (thermal throttling, another app taking the
        // GPU) — never the frame-to-frame chatter.
        if (!degradeLatched) {
            settleFrames++
            if (settleFrames > SETTLE_SKIP_FRAMES) {
                if (settleCounted < SETTLE_FRAMES) settleSamples[settleCounted] = renderMs
                settleSumMs += renderMs
                settleCounted++
                if (settleCounted >= SETTLE_FRAMES) {
                    val sorted = settleSamples.copyOf(SETTLE_FRAMES).apply { sort() }
                    val typical = sorted[SETTLE_FRAMES / 2]
                    degradeLevel = when {
                        typical <= dynBudgetMs -> 0
                        typical <= dynBudgetMs * 1.5 -> 1
                        typical <= dynBudgetMs * 2.5 -> 2
                        typical <= dynBudgetMs * 4.0 -> 3
                        else -> MAX_LEVEL
                    }
                    degradeLatched = true
                    android.util.Log.i(
                        TAG,
                        ("degrade: settled at level %d (warm-up median %.1fms, mean %.1fms, " +
                            "worst %.1fms vs budget %.1fms)")
                            .format(
                                java.util.Locale.ROOT,
                                degradeLevel,
                                typical,
                                settleSumMs / settleCounted,
                                sorted[SETTLE_FRAMES - 1],
                                dynBudgetMs,
                            ),
                    )
                }
            }
        } else if (renderMs > dynBudgetMs * COLLAPSE_FACTOR) {
            // A sustained collapse, not a spike: raises the latch.
            overStreak++
            underStreak = 0
            if (overStreak >= COLLAPSE_FRAMES && degradeLevel < MAX_LEVEL) {
                degradeLevel++; overStreak = 0
                synchronized(perfLock) { perfRaiseEvents++ }
                android.util.Log.i(TAG, "degrade: raised to $degradeLevel after a sustained collapse")
            }
        } else if (degradeLevel > 0 && renderMs < dynBudgetMs * RECOVER_FACTOR) {
            // ...and the way back DOWN, which did not exist.
            //
            // The latch was one-way: once set it could only climb. A device that
            // degraded because of a thermal spike, a cold start or another app
            // holding the GPU stayed degraded for the whole session no matter how
            // much headroom it later had — field telemetry showed `raises: 0` beside
            // 37,148 frames pinned at MAX_LEVEL on a device running at half its
            // budget, which is the shape of a ladder with no descent.
            //
            // Deliberately NOT symmetric with the raise: recovery demands a longer
            // quiet stretch (RECOVER_FRAMES) at a stricter threshold (0.6x, against
            // the raise's 2.0x). That hysteresis is what keeps this from becoming the
            // per-frame hunting the latch was introduced to stop — one step down per
            // ten calm seconds is adaptation, not oscillation.
            overStreak = 0
            underStreak++
            if (underStreak >= RECOVER_FRAMES) {
                degradeLevel--; underStreak = 0
                synchronized(perfLock) { perfLowerEvents++ }
                android.util.Log.i(TAG, "degrade: lowered to $degradeLevel after sustained headroom")
            }
        } else {
            overStreak = 0
            underStreak = 0
        }
        if (degradeLevel != lastEmittedLevel) {
            // (#59) Advance the latch ONLY when a callback actually consumed the event:
            // attach wires [onBudgetChange] after track.addProcessor, so the very first
            // degrade can fire while the callback is still null — latching then would
            // suppress that level transition permanently (a floor-degraded budget-tier
            // device may never change level again). With no callback the event stays
            // pending and re-fires once one is wired.
            onBudgetChange?.let { cb ->
                cb(degradeLevel > 0, degradeLevel)
                lastEmittedLevel = degradeLevel
            }
        }
    }

    /** Record one finished frame's wall time + (H.a) its render/sync split + the effective
     *  degrade level it ran at (5.1). O(1), no allocation; the [perfLock] monitor is
     *  uncontended on the capture thread so the hot-path cost is a handful of ns. */
    private fun recordFrame(
        elapsedMs: Double,
        renderMs: Double,
        syncMs: Double,
        effectiveLevel: Int,
    ) = synchronized(perfLock) {
        perfFrames++
        perfSumMs += elapsedMs
        if (elapsedMs > perfMaxMs) perfMaxMs = elapsedMs
        if (elapsedMs > perfWindowMaxMs) perfWindowMaxMs = elapsedMs
        if (elapsedMs > dynBudgetMs) perfOverBudget++ // (H.b) fps-relative thresholds
        if (elapsedMs > dynFrameMs) perfOverFrame++
        perfLevelFrames[effectiveLevel.coerceIn(0, MAX_LEVEL)]++
        perfBins[perfBinIndex(elapsedMs)]++
        // (H.a) sheddable-render-only distribution + sync mean (5.2 gate decontamination).
        perfRenderSumMs += renderMs
        if (renderMs > perfRenderMaxMs) perfRenderMaxMs = renderMs
        perfSyncSumMs += syncMs
        perfRenderBins[perfBinIndex(renderMs)]++
        // (H.c) fold this frame's stage brackets into the EMAs (alpha 0.1).
        for (i in stageEmaMs.indices) {
            stageEmaMs[i] += (stageScratchMs[i] - stageEmaMs[i]) * STAGE_EMA_ALPHA
        }
    }

    /** Atomically snapshot the perf counters as a channel-serializable map (5.1); when
     *  [reset] is true, also clear them so the next read measures a fresh window. Read on
     *  the platform thread. The histogram + level-frame arrays are copied as Long lists. */
    fun perfSnapshot(reset: Boolean): Map<String, Any> = synchronized(perfLock) {
        val frames = perfFrames
        val bins = ArrayList<Long>(PERF_BINS).apply { for (b in perfBins) add(b) }
        val levels = ArrayList<Long>(perfLevelFrames.size).apply { for (l in perfLevelFrames) add(l) }
        val map = hashMapOf<String, Any>(
            "frames" to frames,
            "overBudget" to perfOverBudget,
            "overFrame" to perfOverFrame,
            "raiseEvents" to perfRaiseEvents,
            "lowerEvents" to perfLowerEvents,
            "levelFrames" to levels,
            "meanMs" to if (frames > 0L) perfSumMs / frames else 0.0,
            "maxMs" to perfMaxMs,
            // The worst frame SINCE THE LAST READ, always — unlike every other counter
            // here, which only clears when [reset] is true. `reset` defaults to false on
            // both the Dart API and the channel, so a caller polling with the defaults
            // gets a `maxMs` that is the worst frame since the session STARTED and never
            // moves again. An integrator read the same 4998.0 ms in window after window
            // and concluded we had a 5-second timeout on the frame path; there is no such
            // timeout — they were reading one cold-start frame, forever (2026-09-22).
            "windowMaxMs" to perfWindowMaxMs,
            "p50Ms" to perfPercentileMs(perfBins, 0.50),
            "p95Ms" to perfPercentileMs(perfBins, 0.95),
            "p99Ms" to perfPercentileMs(perfBins, 0.99),
            "binMs" to PERF_BIN_MS,
            "bins" to bins,
            // Frames that landed in the final (overflow) bin. When this is a large share
            // of [frames], every percentile at or above that share is pinned to the top
            // bin and means nothing — which is how p50/p95/p99 once reported an identical
            // 64.5 ms on a device running at a 110 ms mean. Read this before the
            // percentiles, not after.
            "overflowFrames" to perfBins[PERF_BINS - 1],
            "tier" to deviceTier,
            // (H.b) the DYNAMIC fps-relative thresholds the window actually ran under.
            "budgetMs" to dynBudgetMs,
            "frameMs" to dynFrameMs,
            // (H.a) render/sync split — the composed-wall keys above keep their meaning.
            "renderMeanMs" to if (frames > 0L) perfRenderSumMs / frames else 0.0,
            "renderMaxMs" to perfRenderMaxMs,
            "renderP50Ms" to perfPercentileMs(perfRenderBins, 0.50),
            "renderP95Ms" to perfPercentileMs(perfRenderBins, 0.95),
            "renderP99Ms" to perfPercentileMs(perfRenderBins, 0.99),
            "syncMeanMs" to if (frames > 0L) perfSyncSumMs / frames else 0.0,
            // 🔴 Which compute backend the face mesh is ACTUALLY on, and whether its
            // budget guard has latched. The delegate falls back GPU→CPU on init
            // failure with only a logcat warning, so an integrator holding a
            // "video effects are GPU-only" rule had no way to verify it from the app
            // (field request 2026-09-22). "CPU" here with no user-visible change is
            // exactly the silent regression that rule exists to catch.
            "faceDelegate" to face.delegateName(),
            "faceSyncLatchedOff" to face.isSyncLatchedOff(),
            "faceStages" to face.stageReport(),
            // (5.2) GPU-grade feasibility. `textureImplFrames` == `frames` means every
            // frame could have skipped the readback; `readbackMeanMs` is what skipping it
            // would have saved.
            "textureFrames" to perfTextureFrames,
            "textureImplFrames" to perfTextureImplFrames,
            "oesFrames" to perfOesFrames,
            "gpuEligibleFrames" to perfGpuEligibleFrames,
            // Frames the GL grade actually rendered. `glFrames` == `gpuEligibleFrames`
            // means the fast path is live; a large gap means it latched off (check logcat
            // for the shader/EGL error) and the session is paying the CPU grade again.
            "glFrames" to perfGlFrames,
            "readbackMeanMs" to if (frames > 0L) perfReadbackSumMs / frames else 0.0,
            // (H.c) per-stage EMA (ms) — a flat sub-map (stage set differs per platform).
            "stageMs" to hashMapOf<String, Any>(
                "decode" to stageEmaMs[STAGE_DECODE],
                "detectFill" to stageEmaMs[STAGE_DETECT_FILL],
                "grade" to stageEmaMs[STAGE_GRADE],
                "overlay" to stageEmaMs[STAGE_OVERLAY],
                "blur" to stageEmaMs[STAGE_BLUR],
                "post" to stageEmaMs[STAGE_POST],
                "encode" to stageEmaMs[STAGE_ENCODE],
            ),
        )
        if (reset) {
            perfFrames = 0L; perfOverBudget = 0L; perfOverFrame = 0L
            perfRaiseEvents = 0L; perfLowerEvents = 0L
            perfSumMs = 0.0; perfMaxMs = 0.0
            perfRenderSumMs = 0.0; perfRenderMaxMs = 0.0; perfSyncSumMs = 0.0
            perfTextureFrames = 0L; perfTextureImplFrames = 0L; perfOesFrames = 0L
            perfGpuEligibleFrames = 0L; perfGlFrames = 0L; perfReadbackSumMs = 0.0
            for (i in perfLevelFrames.indices) perfLevelFrames[i] = 0L
            for (i in perfBins.indices) perfBins[i] = 0L
            for (i in perfRenderBins.indices) perfRenderBins[i] = 0L
            // stageEmaMs deliberately survives a reset: an EMA is self-windowing, and
            // zeroing it would fabricate a ramp-from-0 artifact in the next window.
        }
        // Cleared on EVERY read, reset or not — that is the whole point of it. A
        // caller polling with the defaults gets a real per-window worst frame here
        // while `maxMs` keeps its session-wide meaning.
        perfWindowMaxMs = 0.0
        map
    }

    /** Box-samples the decoded RGB into the [slot]'s reused ARGB bitmap (~max
     *  [longSide]px, default 384) for the detector — smaller input is much faster
     *  and landmarks/masks are normalized. Only call for a detector that is NOT
     *  busy (the bitmap is still held by MediaPipe otherwise). [longSide] stays a
     *  parameter for future precision experiments, but every caller uses the 384
     *  default — the 512 flagship experiment ate the sync budget and was reverted.
     *  [minShort] is the short-side floor: at the default 256 the fill is the legacy
     *  integer box-decimation (bit-exact with every pre-rescue caller); the deeper
     *  sync-rescue rungs lower the floor AND switch to rational nearest sampling —
     *  with integer decimation the 384→320→256 ladder collapsed to the SAME bitmap
     *  at every common capture size (720p: 640×360 at all three rungs; VGA: the
     *  full frame), i.e. the rescue was inert. */
    private fun fillDetectBitmap(
        slot: Int,
        rgb: IntArray?,
        i420: VideoFrame.I420Buffer?,
        w: Int,
        h: Int,
        longSide: Int = 384,
        minShort: Int = 256,
    ): Bitmap {
        detectDims(w, h, longSide, minShort, detDims)
        val dw = detDims[0]
        val dh = detDims[1]
        val intScale = detDims[2] // 0 → rational path
        ensureDetBitmap(slot, dw, dh)
        // (#77) Sample the frame ONCE per (frame, dims) into the shared staging array;
        // face/seg/pose dispatched on the same frame reuse it (the loops were byte-
        // identical). Ownership rule preserved: only the per-slot Bitmap is handed to
        // MediaPipe, and it is only written here — i.e. when the slot is not busy.
        // Grow-only staging: when the sync face rung shrinks below the seg/pose dims,
        // face and seg/pose alternate staging sizes within a frame window — growing
        // instead of exact-sizing avoids re-allocating ~1MB arrays on every strided
        // frame on exactly the devices that are already struggling.
        val tSample = System.nanoTime()
        if (sharedDetFrame != frameCount || sharedDetW != dw || sharedDetH != dh) {
            if (sharedDetArgb.size < dw * dh) sharedDetArgb = IntArray(dw * dh)
            val argb = sharedDetArgb
            var di = 0
            // The GL fast path never decodes the frame, so there is no [rgb] to sample —
            // the same pixels come off the I420 planes through the SAME transfer
            // ([CpuEffects.i420Pixel] is decodeToRgb's per-pixel body), which makes the
            // detector input byte-identical either way. It is O(dw*dh) here instead of
            // O(w*h) for the whole frame: ~11x fewer conversions at 720p -> 384.
            if (intScale > 0) {
                for (y in 0 until dh) {
                    val sy = y * intScale
                    val srcRow = sy * w
                    for (x in 0 until dw) {
                        val sx = x * intScale
                        val px = if (rgb != null) rgb[srcRow + sx] else cpu.i420PixelCached(sx, sy)
                        argb[di++] = px or 0xFF000000.toInt()
                    }
                }
            } else {
                // Rational nearest sampling (src = x·w/dw, y·h/dh) — exact fractional
                // rungs without float per-pixel math; the x map is precomputed.
                if (sharedDetXMap.size < dw) sharedDetXMap = IntArray(dw)
                val xMap = sharedDetXMap
                for (x in 0 until dw) xMap[x] = x * w / dw
                for (y in 0 until dh) {
                    val sy = y * h / dh
                    val srcRow = sy * w
                    for (x in 0 until dw) {
                        val px = if (rgb != null) rgb[srcRow + xMap[x]]
                        else cpu.i420PixelCached(xMap[x], sy)
                        argb[di++] = px or 0xFF000000.toInt()
                    }
                }
            }
            sharedDetFrame = frameCount; sharedDetW = dw; sharedDetH = dh
            detSampleMs += (System.nanoTime() - tSample) / 1e6
        }
        val tPush = System.nanoTime()
        val bmp = detBmp[slot]!!
        bmp.setPixels(sharedDetArgb, 0, dw, 0, 0, dw, dh)
        detPushMs += (System.nanoTime() - tPush) / 1e6
        detFillCalls++
        return bmp
    }

    /** Detector input size for a [w]x[h] frame: ~[longSide] px on the long side, but the
     *  short side never resampled below ~[minShort] px (256 = parity with the iOS
     *  detectionBuffer downscale). Writes [dw, dh, intScale] into [out]; intScale 0 means
     *  the rational (non-integer) rung. Shared by the I420 and GPU routes so both always
     *  hand the detector the same geometry. */
    private fun detectDims(w: Int, h: Int, longSide: Int, minShort: Int, out: IntArray) {
        if (minShort >= 256) {
            val longScale = max(1, max(w, h) / longSide)
            val shortCap = max(1, minOf(w, h) / minShort)
            val intScale = max(1, minOf(longScale, shortCap))
            out[0] = w / intScale
            out[1] = h / intScale
            out[2] = intScale
        } else {
            val scale = max(
                1f,
                minOf(max(w, h).toFloat() / longSide, minOf(w, h).toFloat() / minShort),
            )
            out[0] = max(1, (w / scale).toInt())
            out[1] = max(1, (h / scale).toInt())
            out[2] = 0
        }
    }

    private fun ensureDetBitmap(slot: Int, dw: Int, dh: Int): Bitmap {
        if (detBmp[slot] == null || detW[slot] != dw || detH[slot] != dh) {
            // No recycle(): a detector worker may still hold the old bitmap (see dispose()).
            detBmp[slot] = Bitmap.createBitmap(dw, dh, Bitmap.Config.ARGB_8888)
            detW[slot] = dw; detH[slot] = dh
        }
        return detBmp[slot]!!
    }

    /**
     * The face detector's input, built on the GPU ([GlDetectInput]) — same size and
     * orientation as [fillDetectBitmap] would give, without the whole-frame readback.
     *
     * Trust is earned once per session: while [gpuDetectState] is 0 the frame was also
     * read back, so the I420 picture is built first and the two are compared on a coarse
     * luma grid. A match (and a clearly worse match for either mirror image, so a flat
     * wall cannot pass by accident) switches the readback off from the next frame; a
     * mismatch switches the GPU route off for the session. Either way THIS frame detects
     * on the I420 picture — the verification frame never risks a wrong input.
     *
     * Returns null only when the GPU draw failed on a frame with no readback to fall back
     * on; the caller skips one detection and the next frame reads back.
     */
    private fun gpuFaceBitmap(
        buf: org.webrtc.TextureBufferImpl,
        rgb: IntArray?,
        i420: VideoFrame.I420Buffer?,
        w: Int,
        h: Int,
        longSide: Int,
        minShort: Int,
    ): Bitmap? {
        val verifying = gpuDetectState == 0 && (rgb != null || i420 != null)
        val cpuBmp = if (verifying) fillDetectBitmap(FACE_SLOT, rgb, i420, w, h, longSide, minShort) else null
        detectDims(w, h, longSide, minShort, detDims)
        val dw = detDims[0]
        val dh = detDims[1]
        val bmp = ensureDetBitmap(FACE_SLOT, dw, dh)
        val ok = try {
            onGlThread(buf.toI420Handler) { glDetect.render(buf, bmp) }
            glHandler = buf.toI420Handler
            true
        } catch (e: Throwable) {
            gpuDetectState = -1
            android.util.Log.e(TAG, "GPU detector input failed → I420 readback for this session", e)
            false
        }
        if (!ok) {
            if (cpuBmp != null) bmp.setPixels(sharedDetArgb, 0, dw, 0, 0, dw, dh)
            return cpuBmp
        }
        gpuDetectFrame = frameCount
        if (!verifying) return bmp

        // Coarse luma grid, CPU picture vs GPU picture (and its two mirror images).
        val gx = 32; val gy = 18
        var dSame = 0f; var dFlipV = 0f; var dFlipH = 0f
        for (j in 0 until gy) {
            val y = ((j + 0.5f) * dh / gy).toInt()
            for (i in 0 until gx) {
                val x = ((i + 0.5f) * dw / gx).toInt()
                val ref = luma(sharedDetArgb[y * dw + x])
                dSame += kotlin.math.abs(ref - luma(bmp.getPixel(x, y)))
                dFlipV += kotlin.math.abs(ref - luma(bmp.getPixel(x, dh - 1 - y)))
                dFlipH += kotlin.math.abs(ref - luma(bmp.getPixel(dw - 1 - x, y)))
            }
        }
        val n = (gx * gy).toFloat()
        dSame /= n; dFlipV /= n; dFlipH /= n
        val worstMirror = minOf(dFlipV, dFlipH)
        when {
            dSame < GPU_DETECT_MATCH && dSame < 0.6f * worstMirror -> {
                gpuDetectState = 1
                android.util.Log.i(
                    TAG,
                    "GPU detector input verified (diff %.3f vs mirrored %.3f/%.3f, %dx%d) — readback off."
                        .format(java.util.Locale.ROOT, dSame, dFlipV, dFlipH, dw, dh),
                )
            }
            dSame >= GPU_DETECT_MATCH -> {
                gpuDetectState = -1
                android.util.Log.w(
                    TAG,
                    ("GPU detector input does NOT match the I420 route (diff %.3f, mirrored %.3f/%.3f) " +
                        "— readback kept for this session.").format(java.util.Locale.ROOT, dSame, dFlipV, dFlipH),
                )
            }
            // else: a scene too flat to tell orientation apart — ask again next frame.
        }
        // Detect on the I420 picture this frame regardless (see the doc comment).
        bmp.setPixels(sharedDetArgb, 0, dw, 0, 0, dw, dh)
        return bmp
    }

    private fun luma(c: Int): Float =
        (0.299f * ((c ushr 16) and 0xFF) + 0.587f * ((c ushr 8) and 0xFF) + 0.114f * (c and 0xFF)) / 255f

    /** Cheek-to-cheek (landmarks 234↔454) face width in pixels from a normalized
     *  landmark snapshot — drives the face-width-scaled skin-smoothing radius. */
    private fun faceWidthPx(xy: FloatArray, w: Int, h: Int): Float {
        if (xy.size < 2 * 454 + 2) return 0f
        val dx = (xy[2 * 454] - xy[2 * 234]) * w
        val dy = (xy[2 * 454 + 1] - xy[2 * 234 + 1]) * h
        return Math.hypot(dx.toDouble(), dy.toDouble()).toFloat()
    }

    /** Compute the face bounding box (min/max over all landmarks) and hand it to
     *  [CpuEffects] so the bilateral low-pass is cropped to the face (1d). Falls back
     *  to a whole-frame pass if the box is degenerate. */
    private fun setFaceBox(xy: FloatArray, w: Int, h: Int, detectStride: Int) {
        var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
        val n = xy.size / 2
        var i = 0
        while (i < n) {
            val x = xy[2 * i]; val y = xy[2 * i + 1]
            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
            i++
        }
        if (n < 1 || maxX <= minX || maxY <= minY) { cpu.clearFaceBox(); return }
        val cx = (minX + maxX) * 0.5f * w
        val cy = (minY + maxY) * 0.5f * h
        // Widen the box as detection staleness grows under throttle (3.2): the box is
        // built from the stale snapshot, so a strided detector means a faster-moving face
        // could otherwise outrun it and lose smoothing at the leading edge.
        val k = 1f + 0.2f * (detectStride - 1).coerceAtLeast(0)
        val halfW = (maxX - minX) * 0.5f * w * k
        val halfH = (maxY - minY) * 0.5f * h * k
        cpu.setFaceBox(cx, cy, halfW, halfH)
    }

    /** (G.b) Rasterize the LIPS + BROW_L/R mesh subsets into a reused quarter-res byte
     *  mask (255 = exclude from smoothing) and hand it to [CpuEffects.smoothExclMask].
     *  Landmarks are projected straight to the quarter-res dims, so the coarse coverage
     *  decision + the 4x sampling in gradeRgb give a cheap ~2px dilation margin.
     *  No mesh / no feature subsets → null (behavior = today). MIRROR iOS
     *  buildSmoothExclMask. Capture thread only. */
    private fun buildSmoothExclMask(snap: FaceLandmarks.FaceSnapshot, w: Int, h: Int) {
        val mesh = faceEffects.makeupMesh
        val lips = mesh?.feature(MakeupMesh.FEATURE_LIPS)
        val browL = mesh?.feature(MakeupMesh.FEATURE_BROW_L)
        val browR = mesh?.feature(MakeupMesh.FEATURE_BROW_R)
        if (mesh == null || (lips == null && browL == null && browR == null)) {
            cpu.smoothExclMask = null
            return
        }
        val qw = (w + 3) / 4
        val qh = (h + 3) / 4
        if (exclScratch.size < qw * qh) exclScratch = ByteArray(qw * qh)
        val m = exclScratch
        java.util.Arrays.fill(m, 0, qw * qh, 0)
        MeshRaster.project(snap.xy, qw, qh, exclXy)
        val plot = { px: Int, py: Int, _: Float, _: Float -> m[py * qw + px] = 255.toByte() }
        if (lips != null) MeshRaster.rasterize(exclXy, mesh.uv, mesh.tris, lips, qw, qh, 1, plot)
        if (browL != null) MeshRaster.rasterize(exclXy, mesh.uv, mesh.tris, browL, qw, qh, 1, plot)
        if (browR != null) MeshRaster.rasterize(exclXy, mesh.uv, mesh.tris, browR, qw, qh, 1, plot)
        cpu.smoothExclW = qw
        cpu.smoothExclH = qh
        cpu.smoothExclMask = m
    }

    fun dispose() {
        // (#1) Drop the last deferred output buffer — no further onFrame will run to
        // release it. Swapped under frameLock because a frame can still be finishing
        // delivery when dispose() lands (removeProcessor's monitor is released before
        // sink.onFrame runs); the lock gives release-exactly-once vs onFrame's swap.
        val lastOut: VideoFrame.Buffer?
        synchronized(frameLock) {
            lastOut = prevOutBuffer
            prevOutBuffer = null
        }
        lastOut?.release()
        // GL objects may only be freed where their context is current, and that is the
        // capture/GL thread, not this one. No handler means no frame ever reached the GL
        // path, so there is nothing to free.
        // Both GL owners are freed on the same thread that created their objects. GlMakeup
        // holds uploaded product textures (several MB) as well as its targets, so skipping
        // it would leak them for the life of the process, not just the session.
        glHandler?.let { h ->
            h.post { drainDelayQueue(); gl.dispose(); glMakeup.release(); glAccessory.release(); glCrown.release(); glHat.release(); glWatermark.release(); glDetect.release() }
        }
        glHandler = null
        // Take the frame lock: these free bitmaps the capture thread draws with, and a
        // frame can still be mid-draw when dispose() lands (see the lastOut note above).
        synchronized(frameLock) {
            cpu.dispose()
            faceEffects.dispose()
        }
        face.close()
        seg.close()
        pose.close()
        // Do NOT recycle() these. The FaceMeshTflite worker (and the MediaPipe async
        // detectors) may still be mid-inference on one of these bitmaps when the session
        // is torn down; recycling it frees the native pixels under their feet and
        // libhwui aborts the whole process ("cannot access an invalid/free'd bitmap
        // here!", SIGABRT on thread FaceMeshTflite). Dropping the reference is enough:
        // the in-flight task keeps the bitmap alive and the GC frees it afterwards.
        for (i in detBmp.indices) {
            detBmp[i] = null
            detW[i] = 0; detH[i] = 0
        }
        sharedDetArgb = IntArray(0)
        sharedDetXMap = IntArray(0)
        sharedDetW = 0; sharedDetH = 0; sharedDetFrame = -1L
    }

    companion object {
        private const val TAG = "UtdVideoFx"

        /** Master switch for the GL grade fast path (debug channel key `glGrade`).
         *  A kit shipped to many apps needs a way to put a device back on the path that
         *  has always worked without waiting for a release — the same reason
         *  [CpuEffects.TETRA_LUT] and [CpuEffects.ROW_BAND] are runtime flags.
         *
         *  DEFAULT ON — but only after a device earned it. It was defaulted on once
         *  before on nothing but a clean compile, and the first real device to run it
         *  (HONOR BRP-NX1, 2026-09-11) showed a black, flickering preview while the
         *  shaders compiled, the FBO came up and no GL error was raised. Compiling is
         *  not working, and nothing in CI can tell the two apart because CI has no GPU.
         *  The cause was a missing sync point, not a bad shader (see the glFinish in
         *  GlGrade.render), and the path has since been measured correct on that same
         *  device: a full preset went from 590 ms a frame to ~21 ms. If a device ever
         *  regresses, this flag is the way back to the CPU path without a release. */
        @Volatile var GL_GRADE = true

        /**
         * Master switch for drawing the makeup on the GPU ([GlMakeup], debug key
         * `glMakeup`).
         *
         * DEFAULT OFF until a device says otherwise — the same rule [GL_GRADE] earned the
         * hard way, and for the same reason: shaders that compile and link tell you
         * nothing about what appears on a face, and CI has no GPU to ask. It goes on when
         * a real camera pointed at a real person shows the GPU path matching the CPU one.
         */
        @Volatile var GL_MAKEUP = true

        /**
         * Hold each graded frame back by a few frames so its makeup is drawn from landmarks
         * on BOTH sides of it (see [updateDelayMode]), instead of extrapolated past the last
         * detection. Engages only when the face mesh runs on a worker too slow to wait for
         * ([FaceLandmarks.JOIN_MAX_WORKER_MS]); a fast mesh keeps the frame-exact join and no
         * delay. Cost: [MAX_DELAY_FRAMES] frames of video latency at most (~100-150 ms), and
         * video that trails the audio by the same amount. False restores extrapolation.
         */
        @Volatile var DELAYED_SYNC = true
        private const val MAX_DELAY_FRAMES = 4
        // The line is left once the worker is this fraction of the join threshold.
        private const val DELAY_EXIT_FRAC = 0.65f

        /** Build the face detector's input on the GPU on the GL path ([GlDetectInput]),
         *  instead of reading the whole frame back as I420. Self-verifying: the first
         *  frames compare it with the I420 route and switch it off for the session on a
         *  mismatch. False restores the readback route exactly. */
        @Volatile var GPU_DETECT_INPUT = true
        /** Mean |luma| difference (0..1) on the verification grid below which the GPU and
         *  I420 detector inputs count as the same picture. Bilinear vs nearest sampling and
         *  the two YUV->RGB transfers stay well under it; a wrong orientation or a wrong
         *  transform lands far above it. */
        private const val GPU_DETECT_MATCH = 0.06f

        /** Frames without a snapshot before tracking is reported LOST. At 30 fps this is
         *  half a second — long enough to ride out a blink or a fast turn, short enough
         *  that a user who points the camera away sees the truth before they give up on
         *  the slider. */
        private const val TRACKING_LOST_FRAMES = 15
        private const val FACE_SLOT = 0
        private const val SEG_SLOT = 1
        private const val POSE_SLOT = 2 // (WS3.2)

        // Frame-budget degradation tunables (3.1). ~22ms target at 30fps leaves
        // headroom for encode + the capture lock; recover well under it (dead-band
        // 16..22 avoids flapping). Defaults are reasoned — tune on device. MIRROR iOS.
        // (H.b) These are the 30fps RATIO ANCHORS now: the live thresholds are
        // dynFrameMs·(BUDGET_MS/FRAME_MS) etc., scaled by the measured capture cadence.
        private const val BUDGET_MS = 22.0
        /**
         * Frames must sit under this to ease a level back off.
         *
         * Was 16.0 against a 22.0 budget — a 6 ms band a device has to land INSIDE to
         * ever recover. Measured on an HONOR BRP-NX1 after the GPU work: frames run
         * 20-26 ms, so they cross the raise threshold on a spike and then never once
         * touch the recover threshold. The ladder climbed to level 4 and stayed, which
         * caps smoothing at a single 8-tap ring — the owner read that, correctly, as
         * the picture turning blocky when he leaned toward the camera.
         *
         * A ladder that can rise but not fall is not adaptive, it is a one-way latch.
         * 20.0 keeps a real dead band (20..22) against flapping, and the 30-frame
         * sustained requirement below is the other half of that guard.
         */
        private const val RECOVER_MS = 20.0
        private const val MAX_LEVEL = 4
        // (2026-07-05 device-lag fix) Was 1: a single GC hiccup or camera-start spike
        // escalated the ladder instantly, and with a 30-frame recovery it latched high —
        // stripping shimmer/smoothing and throttling detection on devices that could
        // sustain the full pipeline. Require a genuine streak before degrading.
        /** Frames to ignore before measuring: shader compiles and JIT warm-up. */
        private const val SETTLE_SKIP_FRAMES = 30
        /** Frames averaged to choose the session's level (~2s at 30fps). */
        private const val SETTLE_FRAMES = 45
        /** How far over budget counts as a collapse rather than a spike. */
        private const val COLLAPSE_FACTOR = 2.0
        /** Consecutive collapsed frames before the latched level is raised. */
        private const val COLLAPSE_FRAMES = 60
        // Recovery is deliberately slower and stricter than the raise: ten seconds
        // at 30fps, all of them under 60% of budget, buys exactly one step down.
        private const val RECOVER_FACTOR = 0.6
        private const val RECOVER_FRAMES = 300

        private const val RAISE_OVER_FRAMES = 3   // consecutive over-budget frames to raise
        private const val LOWER_UNDER_FRAMES = 30 // ~1s under RECOVER before easing one level

        // (#61) After the first full-stack-trace render error, log a summary only every
        // Nth failing frame (~every 10s at 30fps).
        private const val RENDER_ERROR_LOG_EVERY = 300L

        // Phase 5.1 perf histogram: 1ms bins over [0,64)ms + a final overflow bin (>=64ms).
        // FRAME_MS is the 30fps deadline (a frame slower than this dropped); BUDGET_MS (22)
        // is the degrade trigger. MIRROR iOS LutVideoProcessor + parity_perf_stats.dart.
        const val PERF_BIN_MS = 1.0

        /// 1 ms bins from 0 to 254 ms, plus a final overflow bin.
        ///
        /// WAS 65 — which put every frame at or above 64 ms into the overflow bin. On a
        /// device whose mean frame time is 110 ms that is MOST frames, so p50, p95 and
        /// p99 all resolved to the same bin and reported an identical 64.5 ms. The
        /// instrument was blind to exactly the range the struggling devices live in, and
        /// it reported that blindness as a number rather than as a gap. A customer team
        /// flagged the identical percentiles twice before it was believed.
        ///
        /// 255 longs is 2 KB. There was never a reason to be this stingy.
        const val PERF_BINS = 255
        const val FRAME_MS = 1000.0 / 30.0

        // (H.b) fps-relative budget tunables: capture-interval EMA alpha + per-delta clamp
        // (a stall/gap must not fling the EMA) and the dynFrameMs clamp (60fps..20fps —
        // the ladder never assumes faster than 16.6ms or slower than 50ms). MIRROR iOS.
        private const val CAPTURE_EMA_ALPHA = 0.1
        private const val CAPTURE_DELTA_MIN_MS = 10.0
        private const val CAPTURE_DELTA_MAX_MS = 100.0
        private const val DYN_FRAME_MIN_MS = 16.6
        private const val DYN_FRAME_MAX_MS = 50.0

        // (H.c) per-stage EMA indices + alpha (perfSnapshot "stageMs"). MIRROR iOS
        // (whose stage set is the CoreImage twin: detectFill/graphBuild/render/overlay/encode).
        private const val STAGE_EMA_ALPHA = 0.1
        // (Latency probe) pipeline report cadence: every 90 frames ≈ 3s at 30fps.
        private const val LATENCY_LOG_EVERY = 90L
        /** Face detection cadence when the in-frame (sync) mesh is the engine. */
        /**
         * Detect-cadence switchboard (runtime-settable from `setDebugFlags`).
         * A face does not change 30 times a second; on a device where the inference
         * is the bottleneck, halving the cadence halves its cost outright. Left as
         * private constants there was no way to try that in the field — only a
         * rebuild (field request 2026-09-22).
         */
        @Volatile var FACE_SYNC_STRIDE_ON = true
        @Volatile var FACE_SYNC_STRIDE = 2L

        private const val STAGE_DECODE = 0
        private const val STAGE_DETECT_FILL = 1
        private const val STAGE_GRADE = 2
        private const val STAGE_OVERLAY = 3
        private const val STAGE_BLUR = 4
        private const val STAGE_POST = 5
        private const val STAGE_ENCODE = 6
        private const val STAGE_COUNT = 7

        /** Histogram bin index for a frame time (ms); the last bin is the
         *  `>= (PERF_BINS-1)*PERF_BIN_MS` overflow. PURE — mirrored on iOS + Dart parity. */
        fun perfBinIndex(ms: Double): Int {
            if (ms <= 0.0) return 0
            val i = (ms / PERF_BIN_MS).toInt()
            return if (i >= PERF_BINS) PERF_BINS - 1 else i
        }

        /** Percentile (q in 0..1) in ms from a 1ms histogram: the midpoint of the bin that
         *  holds the `ceil(q*total)`-th sample (1-indexed). Saturates at the overflow-bin
         *  midpoint; 0 for an empty histogram. PURE — mirrored on iOS + Dart parity. */
        fun perfPercentileMs(bins: LongArray, q: Double): Double {
            var total = 0L
            for (b in bins) total += b
            if (total == 0L) return 0.0
            val rank = Math.ceil(q * total).toLong().coerceAtLeast(1L)
            var cum = 0L
            for (i in bins.indices) {
                cum += bins[i]
                if (cum >= rank) return (i + 0.5) * PERF_BIN_MS
            }
            return (PERF_BINS - 0.5) * PERF_BIN_MS
        }

        // Device tiers (3.3): 0 Budget, 1 Low, 2 Mid, 3 Flagship. Pure mappings so the
        // ladder + boundaries are offline-testable (parity harness) and identical in
        // meaning to iOS. Tune thresholds on device. MIRROR iOS LutVideoProcessor.
        /** Classify an Android device from cores / total RAM (MB) / 64-bit ABI. */
        fun tierFor(cores: Int, ramMb: Long, is64: Boolean): Int {
            if (!is64) return 0 // 32-bit: MediaPipe shaky + slow -> budget
            return when {
                ramMb < 3000L || cores <= 4 -> 1 // Low
                ramMb < 6000L || cores <= 6 -> 2 // Mid
                else -> 3                         // Flagship
            }
        }

        /** Degrade-level floor per tier (Flagship/Mid = 0 => no forced degradation). */
        fun floorForTier(tier: Int): Int = when (tier) {
            0 -> 2 // Budget
            1 -> 1 // Low
            else -> 0 // Mid / Flagship
        }

        /** Detection-stride floor per tier (Flagship/Mid = 1 => every frame, as before). */
        fun strideForTier(tier: Int): Int = when (tier) {
            0 -> 3 // Budget
            1 -> 2 // Low
            else -> 1 // Mid / Flagship
        }

        /** Dynamic detection stride for an effective degrade level (1/1/2/3/3). */
        fun strideForLevel(level: Int): Int = when {
            level >= 3 -> 3
            level == 2 -> 2
            else -> 1
        }
    }
}
