package com.incodes.tingle_live_filter.filter

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Handler
import android.os.Looper
import com.cloudwebrtc.webrtc.FlutterWebRTCPlugin
import com.cloudwebrtc.webrtc.video.LocalVideoTrack
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.MethodChannel.MethodCallHandler
import io.flutter.plugin.common.MethodChannel.Result
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Native entry point for the video-effects pipeline (Android, GPU path).
 *
 * Looks up the flutter_webrtc [LocalVideoTrack] by id (the id the media engine's
 * TrackProcessor.init hands us) via [FlutterWebRTCPlugin.sharedSingleton] and
 * registers an [EffectsVideoProcessor] that color-grades / smooths each frame on
 * the GPU. Because flutter_webrtc runs the processor at the shared VideoSource,
 * the effect shows in BOTH the local preview and the encoded/published stream.
 *
 * Channel contract (see VideoEffectsPlatform on the Dart side):
 *  - isSupported -> Bool
 *  - attach {trackId, state} -> {supported, sessionId}
 *  - detach {sessionId}
 *  - setEffects {sessionId, state}
 *  - getPerfStats {sessionId, reset} -> perf-telemetry map (5.1), or null
 *  - renderTestFrame {sessionId, rgba, width, height} -> {rgba, width, height} (4.2), or null
 *
 * state keys: enabled, smoothing, whitening, skinAmount, filterAsset (LUT key),
 * skinSkinAsset, skinBgAsset.
 */
class UtdVideoEffectsPlugin(
    /** Returns the flutter_webrtc plugin of THIS engine (null if it is not registered yet).
     *  Resolved on every lookup, so plugin registration order does not matter (D6). */
    private val webrtcLookup: () -> FlutterWebRTCPlugin? = { null },
) : FlutterPlugin, MethodCallHandler {
    private lateinit var channel: MethodChannel
    private lateinit var context: Context
    private lateinit var flutterAssets: FlutterPlugin.FlutterAssets

    // Native→Dart status push (3.1): the frame-budget degrade level. The sink is
    // touched only on the main thread (set in onListen, invoked via mainHandler).
    private var statusChannel: EventChannel? = null
    private var statusSink: EventChannel.EventSink? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    // (§13/§60) Single-threaded worker: LUT/skin PNG decode + 64³ cube builds and
    // the 4.2 test-frame grade run here instead of on the platform (UI) thread.
    // Single-threaded so LUT/skin state application stays ordered (last submit
    // wins); the finished cubes publish via CpuEffects' @Volatile swaps, so the
    // method-channel result may legitimately return before a cube lands.
    private val bgExecutor: ExecutorService = Executors.newSingleThreadExecutor { r ->
        Thread(r, "UtdVideoFxWorker")
    }

    private val sessions = HashMap<Int, Session>()
    private var nextSessionId = 1

    /** The flutter_webrtc plugin instance of THIS engine, captured at attach
     *  time. `FlutterWebRTCPlugin.sharedSingleton` is a static that the LAST
     *  attached engine overwrites — the app's background-service engine
     *  (room notification) steals it right at room entry, so going through the
     *  singleton resolved the camera against an engine whose localTracks map is
     *  empty (the `registered keys=<empty>` failure). [webrtcLookup] (the engine's
     *  own plugin registry) is tried first; this cached instance and the static
     *  singleton are fallbacks. */
    private var webrtcSameEngine: FlutterWebRTCPlugin? = null

    private class Session(val trackId: String, val processor: EffectsVideoProcessor)

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        context = binding.applicationContext
        flutterAssets = binding.flutterAssets
        channel = MethodChannel(binding.binaryMessenger, CHANNEL)
        channel.setMethodCallHandler(this)
        statusChannel = EventChannel(binding.binaryMessenger, STATUS_CHANNEL).apply {
            setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) { statusSink = events }
                override fun onCancel(arguments: Any?) { statusSink = null }
            })
        }
        webrtcSameEngine = webrtcLookup() ?: FlutterWebRTCPlugin.sharedSingleton
    }

    override fun onMethodCall(call: MethodCall, result: Result) {
        when (call.method) {
            "isSupported" -> result.success(true)

            "attach" -> {
                val trackId = call.argument<String>("trackId")
                @Suppress("UNCHECKED_CAST")
                val state = call.argument<Map<String, Any?>>("state") ?: emptyMap()
                if (trackId.isNullOrEmpty()) {
                    android.util.Log.w(TAG, "attach: empty trackId → passthrough")
                    result.success(mapOf("supported" to false)); return
                }
                // (§58) Hot restart re-runs the isolate WITHOUT detaching plugins, so the
                // restarted Dart side has lost its sessionIds and can never detach the old
                // sessions. Sweep any session whose track no longer resolves: disable +
                // dispose (closes the MediaPipe handles); removeProcessor is unreachable
                // once the track itself is gone. A stale track that still resolves here is
                // left alone and gets swept on a later attach once flutter_webrtc drops it.
                val staleIt = sessions.entries.iterator()
                while (staleIt.hasNext()) {
                    val (staleId, stale) = staleIt.next()
                    if (localVideoTrack(stale.trackId) != null) continue
                    staleIt.remove()
                    stale.processor.enabled = false
                    stale.processor.onBudgetChange = null
                    stale.processor.onTrackingChange = null
                    stale.processor.dispose()
                    android.util.Log.i(TAG, "attach: swept stale sessionId=$staleId (track '${stale.trackId}' gone)")
                }
                val track = localVideoTrack(trackId)
                if (track == null) {
                    android.util.Log.w(
                        TAG,
                        "attach: getLocalTrack('$trackId') = null → passthrough. " +
                            "The track the media engine handed us is not in flutter_webrtc's localTracks " +
                            "(sharedSingleton=${FlutterWebRTCPlugin.sharedSingleton != null}). " +
                            "registered keys=${registeredTrackKeys()}",
                    )
                    result.success(mapOf("supported" to false)); return
                }
                val processor = EffectsVideoProcessor(context)
                applyState(processor, state)
                val id = nextSessionId++
                // (§59) Push budget-degrade changes to Dart (capture thread → main thread).
                // Wired BEFORE addProcessor: RAISE_OVER_FRAMES = 1 and the first (JIT-cold)
                // frames are the slowest, so wiring after would let updateDegrade latch
                // lastEmittedLevel with a null callback — Dart would then permanently miss
                // the level-1 transition on a device that never changes level again.
                processor.onBudgetChange = { exceeded, level ->
                    mainHandler.post {
                        statusSink?.success(mapOf("sessionId" to id, "exceeded" to exceeded, "level" to level))
                    }
                }
                // Face-tracking health on the same channel. Every face effect hangs off one
                // snapshot gate; when it closes the whole beauty section does nothing while
                // its sliders keep moving. Pushed, not polled, so the sheet can say so.
                processor.onTrackingChange = { tracking, ageMs ->
                    mainHandler.post {
                        statusSink?.success(
                            mapOf("sessionId" to id, "tracking" to tracking, "landmarkAgeMs" to ageMs)
                        )
                    }
                }
                track.addProcessor(processor)
                sessions[id] = Session(trackId, processor)
                android.util.Log.i(
                    TAG,
                    "attach: OK trackId='$trackId' sessionId=$id enabled=${processor.enabled} " +
                        "lut=${processor.lutAssetKey ?: "none"}",
                )
                result.success(mapOf("supported" to true, "sessionId" to id, "tier" to processor.deviceTier))
            }

            "detach" -> {
                val id = call.argument<Int>("sessionId")
                val session = if (id != null) sessions.remove(id) else null
                if (session != null) {
                    // (§58) Disable first — if the track no longer resolves (the media engine often
                    // stops it before we detach), removeProcessor is unreachable and this
                    // keeps the still-attached processor a passthrough post-dispose.
                    session.processor.enabled = false
                    session.processor.onBudgetChange = null
                    session.processor.onTrackingChange = null
                    localVideoTrack(session.trackId)?.removeProcessor(session.processor)
                    session.processor.dispose()
                }
                result.success(null)
            }

            "setEffects" -> {
                val id = call.argument<Int>("sessionId")
                @Suppress("UNCHECKED_CAST")
                val state = call.argument<Map<String, Any?>>("state") ?: emptyMap()
                val session = if (id != null) sessions[id] else null
                if (session != null) {
                    applyState(session.processor, state)
                    android.util.Log.i(
                        TAG,
                        "setEffects: sessionId=$id enabled=${session.processor.enabled} " +
                            "smoothing=${session.processor.smoothing} whitening=${session.processor.whitening} " +
                            "lut=${session.processor.lutAssetKey ?: "none"}",
                    )
                } else {
                    android.util.Log.w(TAG, "setEffects: NO session for id=$id → effect change dropped")
                }
                result.success(null)
            }

            "getPerfStats" -> {
                // Phase 5.1: pull native frame-budget telemetry to gate the 5.2 decision.
                val id = call.argument<Int>("sessionId")
                val reset = call.argument<Boolean>("reset") ?: false
                val session = if (id != null) sessions[id] else null
                result.success(session?.processor?.perfSnapshot(reset))
            }

            "setDebugFlags" -> {
                // (WS5) Diagnostics-screen switchboard for the runtime-settable tracking/
                // pipeline toggles. Only keys present in [flags] are touched; a preferGpu
                // flip also schedules a landmarker rebuild so the delegate change lands.
                val id = call.argument<Int>("sessionId")
                val flags = call.argument<Map<String, Any?>>("flags") ?: emptyMap()
                val session = if (id != null) sessions[id] else null
                (flags["preferGpu"] as? Boolean)?.let {
                    if (it != FaceLandmarks.PREFER_GPU) {
                        FaceLandmarks.PREFER_GPU = it
                        session?.processor?.face?.requestRebuild()
                    }
                }
                (flags["debugLatency"] as? Boolean)?.let {
                    FaceLandmarks.DEBUG_LATENCY = it
                    // Armed-marker: proves in logcat that the probe build is
                    // installed AND the flag reached native (its absence after
                    // app start ⇒ stale APK or the Dart call was dropped).
                    android.util.Log.i("UtdVideoFx", "latency probe ${if (it) "ARMED" else "off"}")
                }
                // A.1/A.2/A.3 (makeup rework): sync-tracking switchboard. syncFace is an
                // int (0=auto, 1=force sync, 2=force async); the mode converges on the
                // next detect via maybeRebuild (no explicit rebuild call needed).
                (flags["syncFace"] as? Number)?.let { FaceLandmarks.SYNC_MODE = it.toInt().coerceIn(0, 2) }
                // Detect cadence: run the landmarker every Nth frame instead of every
                // frame. `faceStride` 1 = every frame (off); ≥2 = stride, still spent
                // in full while the head is moving (motionHot). The integrator needs
                // this lever without a kit rebuild — on a device where the inference is
                // the bottleneck it is the cheapest halving available.
                (flags["faceStride"] as? Number)?.let {
                    val n = it.toLong().coerceIn(1L, 8L)
                    EffectsVideoProcessor.FACE_SYNC_STRIDE = n
                    EffectsVideoProcessor.FACE_SYNC_STRIDE_ON = n > 1L
                }
                (flags["oneEuroNorm"] as? Boolean)?.let { FaceLandmarks.ONE_EURO_NORM = it }
                (flags["maskEma"] as? Boolean)?.let { FaceEffects.MASK_EMA = it }
                // B.3: debug-grid shape check; loads mesh_data.bin + debug_grid.png
                // on first flip-on (keys stashed by the last setEffects push).
                (flags["makeupDebugGrid"] as? Boolean)?.let {
                    FaceEffects.MAKEUP_DEBUG_GRID = it
                    if (it) session?.processor?.let { p -> ensureMakeupMesh(p) }
                }
                // D: mesh-makeup master kill-switch (R2). Textures for the active
                // features load on the next setEffects push after flip-on.
                (flags["meshMakeup"] as? Boolean)?.let { FaceEffects.MESH_MAKEUP = it }
                (flags["debugPose"] as? Boolean)?.let { FaceLandmarks.DEBUG_POSE = it }
                (flags["autoSignLock"] as? Boolean)?.let { FaceLandmarks.AUTO_SIGN_LOCK = it }
                (flags["geoRoll"] as? Boolean)?.let { FaceLandmarks.GEO_ROLL = it }
                (flags["coastGlide"] as? Boolean)?.let { FaceLandmarks.COAST_GLIDE = it }
                (flags["sizeScaledCutoff"] as? Boolean)?.let { FaceLandmarks.SIZE_SCALED_CUTOFF = it }
                (flags["segRotate"] as? Boolean)?.let { SelfieSegmenter.SEG_ROTATE = it }
                (flags["maskEmaSeg"] as? Boolean)?.let { SelfieSegmenter.MASK_EMA_SEG = it }
                // Live head-accessory scale (2026-07-05): dial the head-width fudge on
                // device from the diagnostics screen instead of rebuild-per-guess.
                // (A Dart bool maps to java.lang.Boolean, which is NOT a Number — no
                // guard needed, unlike iOS's CFBoolean.) Clamp to sanity.
                (flags["headWidthK"] as? Number)?.let {
                    FaceEffects.HEAD_W_K = it.toFloat().coerceIn(0.5f, 3f)
                }
                // Tetrahedral LUT sampling (Android CPU path only; iOS CIColorCube
                // is fixed trilinear — flipping this is a measured parity trade).
                (flags["tetraLut"] as? Boolean)?.let { CpuEffects.TETRA_LUT = it }
                (flags["rowBand"] as? Boolean)?.let { CpuEffects.ROW_BAND = it }
                // GL colour-grade fast path (Android only). Off puts every frame back on
                // the CPU path, which is the behaviour that shipped before 0.15.
                (flags["glGrade"] as? Boolean)?.let { EffectsVideoProcessor.GL_GRADE = it }
                (flags["glMakeup"] as? Boolean)?.let { EffectsVideoProcessor.GL_MAKEUP = it }
                // bilateralSmooth is an iOS-only operator flag; ignored on Android.
                result.success(null)
            }

            "getDebugInfo" -> {
                // (WS5) Face-tracking diagnostics readout (delegate, latency, pose signs).
                val id = call.argument<Int>("sessionId")
                val session = if (id != null) sessions[id] else null
                result.success(session?.processor?.face?.debugInfo())
            }

            "getSegMask" -> {
                // (WS5) Latest segmentation masks for the visualizer: soft person mask
                // (EMA'd 0..255) + raw category mask, with dims + detection rotation.
                val id = call.argument<Int>("sessionId")
                val session = if (id != null) sessions[id] else null
                val snap = session?.processor?.seg?.snapshot()
                if (snap == null) {
                    result.success(null)
                } else {
                    result.success(
                        mapOf(
                            "person" to (if (snap.person.isNotEmpty()) snap.person else snap.mask),
                            "mask" to snap.mask,
                            "width" to snap.width,
                            "height" to snap.height,
                            "rotation" to snap.rotationDegrees,
                        ),
                    )
                }
            }

            "getPoseLandmarks" -> {
                // (WS3.2) Latest predicted body pose for the Dart-side skeleton overlay,
                // or null when pose tracking is off / no body detected. Pull-based (the
                // consumer polls at its own cadence); xy/vis go over the channel as
                // double[] (StandardMessageCodec has no float[]).
                val id = call.argument<Int>("sessionId")
                val session = if (id != null) sessions[id] else null
                // System.nanoTime is the same monotonic base as the WebRTC frame
                // timestamps the detector was stamped with; a base mismatch degrades
                // gracefully (predicted() clamps dt / falls back to one interval).
                val snap = session?.processor?.pose?.predicted(System.nanoTime() / 1_000_000L)
                if (snap == null) {
                    result.success(null)
                } else {
                    val xy = DoubleArray(snap.xy.size)
                    for (i in snap.xy.indices) xy[i] = snap.xy[i].toDouble()
                    val vis = DoubleArray(snap.vis.size)
                    for (i in snap.vis.indices) vis[i] = snap.vis[i].toDouble()
                    result.success(
                        mapOf(
                            "xy" to xy,
                            "vis" to vis,
                            "count" to snap.count,
                            "tsMs" to snap.detectTsMs,
                            "confidence" to snap.confidence.toDouble(),
                            // (Review fix) rotation the detection ran with, so overlay
                            // consumers can inverse-map if landmarks arrive in upright space.
                            "rotation" to snap.rotationDegrees,
                        ),
                    )
                }
            }

            "renderTestFrame" -> {
                // 4.2: run an RGBA8888 test frame through the real color grade for CPU-vs-GPU
                // pixel-parity measurement. {rgba, width, height} -> {rgba, width, height} or null.
                // (4.2 face path) optional `faceLandmarks` (Float64List, normalized x,y
                // interleaved, 2·478) → the processor draws the real mesh makeup with a
                // synthetic frame-exact snapshot between grade and post.
                val id = call.argument<Int>("sessionId")
                val rgba = call.argument<ByteArray>("rgba")
                val w = call.argument<Int>("width") ?: 0
                val h = call.argument<Int>("height") ?: 0
                val lm = call.argument<DoubleArray>("faceLandmarks")
                val faceXy: FloatArray? =
                    if (lm != null && lm.size >= 2 * 478) FloatArray(lm.size) { i -> lm[i].toFloat() }
                    else null
                val session = if (id != null) sessions[id] else null
                if (session == null || rgba == null || w <= 0 || h <= 0 || rgba.size < w * h * 4) {
                    result.success(null)
                } else {
                    // (§60) The full grade over a parity frame (bilateral low-pass, bloom,
                    // vignette + two w*h conversion loops) is 50-200 ms — run it on the
                    // worker and post the result back instead of stalling the platform
                    // thread (ANR risk when the Dart harness sweeps combinations).
                    bgExecutor.execute {
                        val n = w * h
                        val argb = IntArray(n)
                        var p = 0
                        for (i in 0 until n) {
                            val r = rgba[p].toInt() and 0xFF
                            val g = rgba[p + 1].toInt() and 0xFF
                            val b = rgba[p + 2].toInt() and 0xFF
                            argb[i] = (r shl 16) or (g shl 8) or b
                            p += 4
                        }
                        val graded = session.processor.renderTestFrame(argb, w, h, faceXy)
                        if (graded.isEmpty()) {
                            // (WS2.5) Guard tripped: the session is still enabled. Null tells Dart
                            // the harness refused rather than returning bogus pixels.
                            mainHandler.post { result.success(null) }
                        } else {
                            val out = ByteArray(n * 4)
                            var q = 0
                            for (i in 0 until n) {
                                val c = graded[i]
                                out[q] = ((c ushr 16) and 0xFF).toByte()
                                out[q + 1] = ((c ushr 8) and 0xFF).toByte()
                                out[q + 2] = (c and 0xFF).toByte()
                                out[q + 3] = 0xFF.toByte()
                                q += 4
                            }
                            mainHandler.post { result.success(mapOf("rgba" to out, "width" to w, "height" to h)) }
                        }
                    }
                }
            }

            else -> result.notImplemented()
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        for ((_, session) in sessions) {
            // (§58) Disable FIRST: if the track no longer resolves, removeProcessor is
            // unreachable and the processor stays attached — enabled=false makes its
            // onFrame a passthrough instead of grading with disposed resources.
            session.processor.enabled = false
            session.processor.onBudgetChange = null
            session.processor.onTrackingChange = null
            localVideoTrack(session.trackId)?.removeProcessor(session.processor)
            session.processor.dispose()
        }
        sessions.clear()
        bgExecutor.shutdown()
        channel.setMethodCallHandler(null)
        statusChannel?.setStreamHandler(null)
        statusChannel = null
        statusSink = null
    }

    private fun localVideoTrack(trackId: String): LocalVideoTrack? {
        // Same-engine instance first; static singleton as fallback (and adopt
        // whichever one actually resolves the track).
        val candidates = listOfNotNull(
            webrtcLookup(),
            webrtcSameEngine,
            FlutterWebRTCPlugin.sharedSingleton,
        ).distinct()
        for (plugin in candidates) {
            val track = plugin.getLocalTrack(trackId) as? LocalVideoTrack
            if (track != null) {
                webrtcSameEngine = plugin
                return track
            }
        }
        return null
    }

    /** Debug aid for attach misses: reflectively lists the ids flutter_webrtc
     *  actually has in MethodCallHandlerImpl.localTracks, so a key mismatch is
     *  visible in one logcat line instead of being a black box. */
    private fun registeredTrackKeys(): String = try {
        val plugin = webrtcLookup() ?: webrtcSameEngine ?: FlutterWebRTCPlugin.sharedSingleton ?: return "<no flutter_webrtc>"
        val handlerField = FlutterWebRTCPlugin::class.java.getDeclaredField("methodCallHandler")
        handlerField.isAccessible = true
        val handler = handlerField.get(plugin) ?: return "<no handler>"
        val tracksField = handler.javaClass.getDeclaredField("localTracks")
        tracksField.isAccessible = true
        val map = tracksField.get(handler) as? Map<*, *> ?: return "<not a map>"
        map.entries.joinToString { "${it.key}:${it.value?.javaClass?.simpleName}" }
            .ifEmpty { "<empty>" }
    } catch (e: Throwable) {
        "<reflection failed: ${e.javaClass.simpleName}>"
    }

    /** Pushes Dart [EffectsState] into the native processor, loading assets on change. */
    private fun applyState(p: EffectsVideoProcessor, state: Map<String, Any?>) {
        // Warm-up is raised before any effect is switched on and lowered only after the new state is in (end).
        val warmup = state["warmup"] as? Boolean ?: false
        if (warmup) p.warmupOnly = true
        p.enabled = state["enabled"] as? Boolean ?: false
        p.smoothing = toFloat(state["smoothing"])
        p.whitening = toFloat(state["whitening"])
        p.skinAmount = toFloat(state["skinAmount"])
        p.skinToneShift = toFloat(state["skinToneShift"]) // 3.3 signed -1..1
        p.filterIntensity = toFloatOr(state["filterIntensity"], 1f)
        // Color-post tail (the "TikTok look"): soft glow, film grain, vignette.
        p.glow = toFloat(state["glow"])
        p.grain = toFloat(state["grain"])
        p.vignette = toFloat(state["vignette"])
        // Skin retouch: frequency-separation texture detail + signed clarity.
        p.textureDetail = toFloatOr(state["textureDetail"], 0.5f)
        p.clarity = toFloat(state["clarity"])

        // (§13) The asset-key compare/assign stays here (the channel is platform-thread
        // serial, so the dedupe never races), but the PNG decode + 262k-entry cube
        // builds go to the worker: a one-tap preset can swap all three assets in one
        // call — tens of ms of UI-thread stall on mid/budget devices otherwise. ALL
        // cube mutations (including the null clears) route through the single-threaded
        // executor so a clear can't be overtaken by a still-decoding earlier set.
        val filterAsset = state["filterAsset"] as? String
        if (filterAsset != p.lutAssetKey) {
            p.lutAssetKey = filterAsset
            bgExecutor.execute {
                p.setLutBitmap(if (filterAsset != null) loadBitmap(filterAsset) else null)
            }
        }

        val skinAsset = state["skinSkinAsset"] as? String
        val bgAsset = state["skinBgAsset"] as? String
        if (skinAsset != p.skinAssetKey) {
            p.skinAssetKey = skinAsset
            bgExecutor.execute {
                if (skinAsset != null && bgAsset != null) {
                    p.setSkinBitmaps(loadBitmap(skinAsset), loadBitmap(bgAsset))
                } else {
                    p.setSkinBitmaps(null, null)
                }
            }
        }

        // --- Face effects (MediaPipe FaceLandmarker) -------------------------
        val fx = p.faceEffects
        fx.eyeColor = parseColorOrNull(state["eyeColor"])
        fx.eyeColorOpacity = toFloat(state["eyeColorOpacity"])
        fx.lipstick = parseColorOrNull(state["lipstick"])
        fx.lipstickOpacity = toFloat(state["lipstickOpacity"])
        fx.lipFinish = state["lipFinish"] as? String ?: "satin"
        fx.lipStyle = state["lipStyle"] as? String ?: "full"
        fx.eyeshadow = parseColorOrNull(state["eyeshadow"])
        fx.eyeshadowOpacity = toFloat(state["eyeshadowOpacity"])
        fx.eyeshadowColor2 = parseColorOrNull(state["eyeshadowColor2"])
        fx.eyeshadowShimmer = toFloat(state["eyeshadowShimmer"])
        fx.blush = parseColorOrNull(state["blush"])
        fx.blushOpacity = toFloat(state["blushOpacity"])
        fx.brows = parseColorOrNull(state["brows"])
        fx.browOpacity = toFloatOr(state["browOpacity"], 0.6f)
        fx.eyeliner = parseColorOrNull(state["eyeliner"])
        fx.eyelinerOpacity = toFloatOr(state["eyelinerOpacity"], 0.7f)
        fx.eyelinerStyle = state["eyelinerStyle"] as? String ?: "classic"
        fx.contour = toFloat(state["contour"])
        fx.highlight = toFloat(state["highlight"])
        fx.teethWhitening = toFloat(state["teethWhitening"])
        fx.eyeBrightening = toFloat(state["eyeBrightening"])
        fx.underEyeBrightening = toFloat(state["underEyeBrightening"])

        // --- Reshape (landmark-driven liquify warp) --------------------------

        fx.glasses = state["glasses"] as? Boolean ?: false
        fx.crown = state["crown"] as? Boolean ?: false
        fx.catEars = state["catEars"] as? Boolean ?: false
        fx.sunglasses = state["sunglasses"] as? Boolean ?: false
        fx.flowerCrown = state["flowerCrown"] as? Boolean ?: false
        fx.partyHat = state["partyHat"] as? Boolean ?: false
        fx.bunnyEars = state["bunnyEars"] as? Boolean ?: false
        fx.mustache = state["mustache"] as? Boolean ?: false
        fx.halo = state["halo"] as? Boolean ?: false
        // Lazy-load accessory bitmaps the first time each toggle turns on.
        if (fx.glasses && fx.glassesBmp == null) {
            (state["glassesAsset"] as? String)?.let { fx.glassesBmp = loadBitmap(it) }
        }
        if (fx.crown && fx.crownBmp == null) {
            (state["crownAsset"] as? String)?.let { fx.crownBmp = loadBitmap(it) }
        }
        if (fx.catEars && fx.catEarsBmp == null) {
            (state["catEarsAsset"] as? String)?.let { fx.catEarsBmp = loadBitmap(it) }
        }
        if (fx.sunglasses && fx.sunglassesBmp == null) {
            (state["sunglassesAsset"] as? String)?.let { fx.sunglassesBmp = loadBitmap(it) }
        }
        if (fx.sunglasses && fx.sunglassesModel == null) {
            (state["sunglassesModelAsset"] as? String)?.let { fx.sunglassesModel = loadObjModel(it, ObjModel.Orientation.Z_UP_NEG_Y_FRONT) }
        }
        if (fx.crown && fx.crownModel == null) {
            (state["crownModelAsset"] as? String)?.let { fx.crownModel = loadObjModel(it, ObjModel.Orientation.Z_UP_NEG_Y_FRONT) }
        }
        if (fx.flowerCrown && fx.flowerCrownBmp == null) {
            (state["flowerCrownAsset"] as? String)?.let { fx.flowerCrownBmp = loadBitmap(it) }
        }
        if (fx.partyHat && fx.partyHatModel == null) {
            (state["partyHatModelAsset"] as? String)?.let { fx.partyHatModel = loadObjModel(it, ObjModel.Orientation.Y_UP_Z_FRONT) }
        }
        if (fx.partyHat && fx.partyHatBmp == null) {
            (state["partyHatAsset"] as? String)?.let { fx.partyHatBmp = loadBitmap(it) }
        }
        if (fx.bunnyEars && fx.bunnyEarsBmp == null) {
            (state["bunnyEarsAsset"] as? String)?.let { fx.bunnyEarsBmp = loadBitmap(it) }
        }
        if (fx.mustache && fx.mustacheBmp == null) {
            (state["mustacheAsset"] as? String)?.let { fx.mustacheBmp = loadBitmap(it) }
        }
        if (fx.halo && fx.haloBmp == null) {
            (state["haloAsset"] as? String)?.let { fx.haloBmp = loadBitmap(it) }
        }

        // --- B.2/D makeup mesh (canonical-UV renderer assets; lazy) ----------
        // Stash the keys every push (they're constant); load mesh + the active
        // features' textures only when a mesh-makeup consumer is on.
        p.makeupMeshAssetKey = state["makeupMeshAsset"] as? String
        p.makeupDebugGridAssetKey = state["makeupDebugGridAsset"] as? String
        val wantMeshLips = FaceEffects.MESH_MAKEUP && state["lipstick"] != null
        val wantMeshShadow = FaceEffects.MESH_MAKEUP && state["eyeshadow"] != null
        val wantMeshBlush = FaceEffects.MESH_MAKEUP && state["blush"] != null
        val wantMeshBrows = FaceEffects.MESH_MAKEUP && state["brows"] != null
        val wantMeshSculpt = FaceEffects.MESH_MAKEUP &&
            (toFloat(state["contour"]) > 0f || toFloat(state["highlight"]) > 0f)
        if (FaceEffects.MAKEUP_DEBUG_GRID || wantMeshLips || wantMeshShadow ||
            wantMeshBlush || wantMeshBrows || wantMeshSculpt
        ) {
            ensureMakeupMesh(p)
        }
        if (wantMeshSculpt) {
            if (toFloat(state["contour"]) > 0f && fx.contourTex == null) {
                (state["contourTexAsset"] as? String)?.let { k ->
                    loadBitmap(k)?.let { fx.contourTex = MakeupTexture.fromBitmap(it) }
                }
            }
            if (toFloat(state["highlight"]) > 0f && fx.highlightTex == null) {
                (state["highlightTexAsset"] as? String)?.let { k ->
                    loadBitmap(k)?.let { fx.highlightTex = MakeupTexture.fromBitmap(it) }
                }
            }
        }
        if (wantMeshShadow && fx.eyeshadowTex == null) {
            (state["eyeshadowTexAsset"] as? String)?.let { k ->
                loadBitmap(k)?.let { fx.eyeshadowTex = MakeupTexture.fromBitmap(it) }
            }
        }
        if (wantMeshBlush && fx.blushTex == null) {
            (state["blushTexAsset"] as? String)?.let { k ->
                loadBitmap(k)?.let { fx.blushTex = MakeupTexture.fromBitmap(it) }
            }
        }
        if (wantMeshBrows && fx.browTex == null) {
            (state["browTexAsset"] as? String)?.let { k ->
                loadBitmap(k)?.let { fx.browTex = MakeupTexture.fromBitmap(it) }
            }
        }
        if (wantMeshLips) {
            // D.1: the active lipStyle's density texture (others stay unloaded).
            when (state["lipStyle"] as? String ?: "full") {
                "ombre" -> if (fx.lipTexOmbre == null) {
                    (state["lipTexOmbreAsset"] as? String)?.let { k ->
                        loadBitmap(k)?.let { fx.lipTexOmbre = MakeupTexture.fromBitmap(it) }
                    }
                }
                "blurred" -> if (fx.lipTexBlurred == null) {
                    (state["lipTexBlurredAsset"] as? String)?.let { k ->
                        loadBitmap(k)?.let { fx.lipTexBlurred = MakeupTexture.fromBitmap(it) }
                    }
                }
                else -> if (fx.lipTexFull == null) {
                    (state["lipTexFullAsset"] as? String)?.let { k ->
                        loadBitmap(k)?.let { fx.lipTexFull = MakeupTexture.fromBitmap(it) }
                    }
                }
            }
        }

        // --- Background blur (MediaPipe selfie segmentation) -----------------
        p.bgBlur.amount = toFloat(state["backgroundBlur"])
        // (F.5) No-person policy: anything but "sharp" fails CLOSED (blurAll).
        p.bgBlur.noPersonBlurAll = (state["noPersonPolicy"] as? String ?: "blurAll") != "sharp"
        // (F.6) Background dim rides the same composite (works blur-less too).
        p.bgBlur.dim = toFloat(state["backgroundDim"])
        // (F.7) Virtual background image: decode ONCE per path change on the worker
        // (EXIF-upright), publish @Volatile. Decode failure logs and clears → the
        // composite behaves as if no image were set (blur/sharp per policy).
        val bgImgPath = state["backgroundImagePath"] as? String
        if (bgImgPath != p.bgImagePath) {
            p.bgImagePath = bgImgPath
            bgExecutor.execute {
                val img = decodeBgImage(bgImgPath)
                p.bgBlur.bgImage = img
                // (Review fix) A failed decode must not latch the dedupe key:
                // re-applying the SAME path (file finished downloading, perms
                // granted) has to retry instead of being silently skipped.
                if (img == null && bgImgPath != null && p.bgImagePath == bgImgPath) {
                    p.bgImagePath = null
                }
            }
        }
        // 3.2 face-skin region gate (default off): selects the multiclass seg model below.
        val segSkin = state["segmentationSkin"] as? Boolean ?: false
        p.segSkin = segSkin

        // --- Body pose tracking (WS3.2, optional, default off) ----------------
        p.poseTracking = state["poseTracking"] as? Boolean ?: false

        // --- MediaPipe model asset paths (providers init lazily on first use) -
        (state["faceLandmarkerAsset"] as? String)?.let {
            p.face.modelAssetPath = assetFilePath(it)
        }
        // The same two graphs, extracted from that bundle, for [TfliteFaceMesh].
        (state["faceDetectorTfliteAsset"] as? String)?.let {
            p.face.tfliteDetectorAssetPath = assetFilePath(it)
        }
        (state["faceMeshTfliteAsset"] as? String)?.let {
            p.face.tfliteLandmarkAssetPath = assetFilePath(it)
        }
        (state["poseLandmarkerAsset"] as? String)?.let {
            p.pose.modelAssetPath = assetFilePath(it)
        }
        // Use the multiclass model when the face-skin gate is on (it also serves bg-blur via the
        // != 0 person test); else the small binary model. NOTE: the segmenter caches its model on
        // first use, so toggling segmentationSkin mid-session needs an effect restart to swap.
        // The polarity flag rides with the chosen model — the binary model's raw category mask
        // is inverted (0 = person) and SelfieSegmenter normalizes it at extraction — and is set
        // ATOMICALLY with the path (one setModel call) so a detect racing this update can never
        // pair one call's path with another's polarity.
        val multiKey = if (segSkin) state["segmenterMulticlassAsset"] as? String else null
        (multiKey ?: state["segmenterAsset"] as? String)?.let {
            p.seg.setModel(assetFilePath(it), multiKey != null)
        }
        if (!warmup) p.warmupOnly = false
    }

    /** B.2: one-shot lazy load of the canonical makeup mesh + debug-grid texture
     *  (accessory pattern: platform thread decodes, @Volatile publish, draw pass
     *  picks them up next frame). Parse failures fail closed with a log — the
     *  legacy procedural renderer keeps running. */
    private fun ensureMakeupMesh(p: EffectsVideoProcessor) {
        val fx = p.faceEffects
        if (fx.makeupMesh == null) {
            p.makeupMeshAssetKey?.let { key ->
                try {
                    val path = flutterAssets.getAssetFilePathByName(key)
                    val bytes = context.assets.open(path).use { it.readBytes() }
                    fx.makeupMesh = MakeupMesh.parse(bytes)
                    if (fx.makeupMesh == null) {
                        android.util.Log.e(TAG, "MakeupMesh: structural parse failure for '$key' — mesh makeup disabled")
                    }
                } catch (e: Exception) {
                    android.util.Log.e(TAG, "MakeupMesh: failed to read '$key'", e)
                }
            }
        }
        if (fx.makeupDebugTex == null && FaceEffects.MAKEUP_DEBUG_GRID) {
            p.makeupDebugGridAssetKey?.let { key ->
                loadBitmap(key)?.let { fx.makeupDebugTex = MakeupTexture.fromBitmap(it) }
            }
        }
    }

    /** (F.7) Decodes a background image file into a [BackgroundBlur.BgImage]
     *  (EXIF-uprighted so the photo is upright in VIEW space), or null on any
     *  failure — one log line, then the composite behaves as if no image.
     *
     *  Bounded (review fix): a raw camera-roll photo is 12-48MP — decoding it
     *  full-size, then EXIF-rotating (second full copy), then getPixels (third)
     *  ran up to ~580MB of concurrent allocations and OOM'd silently into the
     *  catch. Two-pass decode subsamples toward ≤[BG_IMAGE_MAX_EDGE]px on the
     *  long side (the composite samples it bilinearly at ≤frame size, so extra
     *  resolution is pure waste), intermediates are recycled, and alpha is
     *  flattened over an opaque BLACK matte so transparent PNGs render the
     *  same on both platforms (MIRROR iOS). */
    private fun decodeBgImage(path: String?): BackgroundBlur.BgImage? {
        if (path == null) return null
        return try {
            // Pass 1: bounds only → inSampleSize toward the max edge.
            val bounds = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
            android.graphics.BitmapFactory.decodeFile(path, bounds)
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
                android.util.Log.e(TAG, "backgroundImage: decode failed for '$path' — no image")
                return null
            }
            var sample = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= BG_IMAGE_MAX_EDGE) {
                sample *= 2
            }
            val opts = android.graphics.BitmapFactory.Options().apply { inSampleSize = sample }
            var bmp = android.graphics.BitmapFactory.decodeFile(path, opts) ?: run {
                android.util.Log.e(TAG, "backgroundImage: decode failed for '$path' — no image")
                return null
            }
            // decodeFile ignores EXIF orientation — bake it, or sideways photos.
            val deg = try {
                when (android.media.ExifInterface(path).getAttributeInt(
                        android.media.ExifInterface.TAG_ORIENTATION,
                        android.media.ExifInterface.ORIENTATION_NORMAL,
                    )) {
                    android.media.ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                    android.media.ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                    android.media.ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                    else -> 0f
                }
            } catch (_: Throwable) { 0f }
            if (deg != 0f) {
                val mtx = android.graphics.Matrix().apply { postRotate(deg) }
                val rot = android.graphics.Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, mtx, true)
                if (rot !== bmp) bmp.recycle()
                bmp = rot
            }
            val px = IntArray(bmp.width * bmp.height)
            bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
            val w = bmp.width; val h = bmp.height
            bmp.recycle()
            // Flatten alpha over black (consistent transparent-PNG policy, both
            // platforms): the composite ignores the alpha byte, so whatever RGB
            // the encoder stored under transparent pixels would leak through.
            for (i in px.indices) {
                val a = px[i] ushr 24
                if (a < 255) {
                    val r = ((px[i] ushr 16) and 0xFF) * a / 255
                    val g = ((px[i] ushr 8) and 0xFF) * a / 255
                    val b = (px[i] and 0xFF) * a / 255
                    px[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
            BackgroundBlur.BgImage(px, w, h)
        } catch (e: Throwable) {
            android.util.Log.e(TAG, "backgroundImage: decode failed for '$path' — no image", e)
            null
        }
    }

    /** Parses a `#RRGGBB` / `#AARRGGBB` hex string to an ARGB int, or null. */
    private fun parseColorOrNull(v: Any?): Int? {
        val s = v as? String ?: return null
        return try {
            android.graphics.Color.parseColor(if (s.startsWith("#")) s else "#$s")
        } catch (e: Exception) {
            null
        }
    }

    /** Resolves a Flutter asset key to its in-APK assets path (for MediaPipe's
     *  `BaseOptions.setModelAssetPath`), or null if it can't be resolved. */
    private fun assetFilePath(assetKey: String): String? = try {
        flutterAssets.getAssetFilePathByName(assetKey)
    } catch (e: Exception) {
        android.util.Log.e(TAG, "assetFilePath: failed to resolve '$assetKey'", e)
        null
    }

    private fun toFloat(v: Any?): Float = when (v) {
        is Double -> v.toFloat()
        is Int -> v.toFloat()
        is Float -> v
        else -> 0f
    }

    /** Like [toFloat] but falls back to [fallback] when the key is absent/non-numeric. */
    private fun toFloatOr(v: Any?, fallback: Float): Float = when (v) {
        is Double -> v.toFloat()
        is Int -> v.toFloat()
        is Float -> v
        else -> fallback
    }

    /** Decodes a Flutter asset key (e.g. "packages/…/assets/luts/fresh.png") to a Bitmap. */
    private fun loadBitmap(assetKey: String): Bitmap? {
        return try {
            val path = flutterAssets.getAssetFilePathByName(assetKey)
            context.assets.open(path).use { BitmapFactory.decodeStream(it) }
        } catch (e: Exception) {
            android.util.Log.e(TAG, "loadBitmap: failed to load asset '$assetKey' → LUT/skin will be null", e)
            null
        }
    }

    /** Parses a Flutter asset key (a .obj or .glb) into an [ObjModel], or null. */
    private fun loadObjModel(assetKey: String, glbOrientation: ObjModel.Orientation): ObjModel? {
        return try {
            val path = flutterAssets.getAssetFilePathByName(assetKey)
            context.assets.open(path).use {
                val bytes = it.readBytes()
                if (assetKey.endsWith(".glb", ignoreCase = true)) {
                    ObjModel.parseGlb(bytes, glbOrientation)
                } else {
                    ObjModel.parse(bytes)
                }
            }
        } catch (e: Exception) {
            android.util.Log.e(TAG, "loadObjModel: failed to load asset '$assetKey' → sprite fallback", e)
            null
        }
    }

    companion object {
        private const val CHANNEL = "tingle_filter_engine/control"
        private const val STATUS_CHANNEL = "tingle_filter_engine/status"
        private const val TAG = "UtdVideoFx"
        // (F.7 review fix) Background-image decode bound: subsample toward this
        // long edge — the composite samples at ≤frame size, so a 48MP camera
        // photo decoded full-size was 3× ~200MB of concurrent waste. MIRROR iOS.
        private const val BG_IMAGE_MAX_EDGE = 1920
    }
}
