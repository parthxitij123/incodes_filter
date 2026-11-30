package com.incodes.tingle_live_filter

import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.os.Looper
import android.util.Log
import com.cloudwebrtc.webrtc.FlutterWebRTCPlugin
import com.cloudwebrtc.webrtc.video.LocalVideoTrack
import im.zego.zego_express_engine.ZGFlutterPublishChannel
import im.zego.zego_express_engine.ZGFlutterVideoFrameFormat
import im.zego.zego_express_engine.ZGFlutterVideoFrameParam
import im.zego.zego_express_engine.ZegoCustomVideoCaptureManager
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import org.webrtc.VideoFrame
import org.webrtc.VideoSink
import org.webrtc.VideoTrack
import org.webrtc.YuvHelper
import java.nio.ByteBuffer

/**
 * Forwards the camera frames of a flutter_webrtc local track to an RTC SDK that captures the camera itself
 * (ZEGO / Agora). The common filter (utd_video_effects_kit) edits the SAME track in place, so a sink that runs
 * AFTER the effects processor receives already-filtered frames.
 *
 * Processors on [LocalVideoTrack] run in insertion order, so [ensureLast] re-adds the sink after every
 * (re)attach of the effects processor.
 *
 * - zego : frames go straight to ZEGO custom video capture (native, no Dart involved).
 * - agora: the Agora Flutter engine has no native entry point, so frames are streamed to Dart
 *          (event channel [FRAMES_CHANNEL_NAME]) which calls `MediaEngine.pushVideoFrame`. To keep this cheap the
 *          frame is downscaled / rate limited and frames are DROPPED while the previous one is still in flight
 *          (never queued). "In flight" ends when Dart acknowledges the push ("frameConsumed"), so the event channel
 *          can never accumulate stale ~800KB frames behind a slow Dart isolate.
 */
class FilterFrameBridge(
    messenger: BinaryMessenger,
    /** Returns the flutter_webrtc plugin of THIS engine (null if it is not registered yet). Resolved on every lookup (D6). */
    private val webrtcLookup: () -> FlutterWebRTCPlugin? = { null },
) : MethodChannel.MethodCallHandler, EventChannel.StreamHandler {
    private val channel = MethodChannel(messenger, CHANNEL_NAME)
    private val framesChannel = EventChannel(messenger, FRAMES_CHANNEL_NAME)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val sendThread = HandlerThread("FilterFrameBridgeSend").apply { start() }
    private val sendHandler = Handler(sendThread.looper)

    /**
     * flutter_webrtc plugin of THIS engine (the last one that resolved a track). The static `sharedSingleton` is
     * overwritten by the last attached engine (e.g. the background-service engine), so looking the track up through
     * it alone can miss the camera track. [webrtcLookup] (the engine's own plugin registry) is tried first.
     */
    private var webrtcSameEngine: FlutterWebRTCPlugin? = webrtcLookup() ?: FlutterWebRTCPlugin.sharedSingleton

    private var track: LocalVideoTrack? = null
    private var sink: FrameSink? = null

    /**
     * libwebrtc drops camera frames BEFORE any processor runs while a track has no consumer, so a track that is not
     * rendered / published (our ZEGO / Agora camera) would deliver nothing. This sink only marks the track as "wanted"
     * (it discards the frame), so the processors (effects + forwarding sink) keep receiving frames at no render cost.
     */
    private var keepAliveSink: VideoSink? = null

    /** Camera muted by the app: frames are not forwarded (the SDK then publishes no video). */
    @Volatile
    private var paused = false

    @Volatile
    private var eventSink: EventChannel.EventSink? = null

    companion object {
        const val CHANNEL_NAME = "filter_frame_bridge"
        const val FRAMES_CHANNEL_NAME = "filter_frame_bridge/frames"
        private const val TAG = "FilterFrameBridge"
        private const val IN_FLIGHT_TIMEOUT_MS = 500L
    }

    init {
        channel.setMethodCallHandler(this)
        framesChannel.setStreamHandler(this)
    }

    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
        eventSink = events
    }

    override fun onCancel(arguments: Any?) {
        eventSink = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "start" -> {
                val trackId = call.argument<String>("trackId")
                val target = call.argument<String>("target")
                if (trackId.isNullOrEmpty() || target.isNullOrEmpty()) {
                    result.error("INVALID_ARGUMENTS", "trackId and target are required", null)
                    return
                }
                result.success(start(trackId, target, call.argument<Int>("maxWidth") ?: 960, call.argument<Int>("maxFps") ?: 30))
            }
            "ensureLast" -> result.success(ensureLast())
            "frameConsumed" -> {
                (sink as? AgoraSink)?.onConsumed()
                result.success(true)
            }
            "setPaused" -> {
                paused = call.argument<Boolean>("paused") ?: false
                result.success(true)
            }
            "stop" -> {
                stop()
                result.success(true)
            }
            else -> result.notImplemented()
        }
    }

    private fun start(trackId: String, target: String, maxWidth: Int, maxFps: Int): Boolean {
        stop()
        paused = false

        val localTrack = findLocalTrack(trackId)
        if (localTrack == null) {
            Log.w(TAG, "start: local track not found => $trackId")
            return false
        }

        val frameSink: FrameSink = when (target) {
            "zego" -> ZegoSink()
            "agora" -> AgoraSink(maxWidth, maxFps)
            else -> {
                Log.w(TAG, "start: unsupported target => $target")
                return false
            }
        }

        (localTrack.track as? VideoTrack)?.let {
            val keepAlive = VideoSink { }
            it.addSink(keepAlive)
            keepAliveSink = keepAlive
        }

        track = localTrack
        sink = frameSink
        localTrack.addProcessor(frameSink)
        Log.i(TAG, "start: OK => trackId=$trackId target=$target")
        return true
    }

    private fun findLocalTrack(trackId: String): LocalVideoTrack? {
        for (plugin in listOfNotNull(webrtcLookup(), webrtcSameEngine, FlutterWebRTCPlugin.sharedSingleton).distinct()) {
            val found = plugin.getLocalTrack(trackId) as? LocalVideoTrack
            if (found != null) {
                webrtcSameEngine = plugin
                return found
            }
        }
        return null
    }

    /** Move the sink behind every other processor (the effects processor is added when it attaches). */
    private fun ensureLast(): Boolean {
        val localTrack = track ?: return false
        val frameSink = sink ?: return false
        localTrack.removeProcessor(frameSink)
        localTrack.addProcessor(frameSink)
        return true
    }

    private fun stop() {
        val localTrack = track
        val frameSink = sink
        if (localTrack != null && frameSink != null) localTrack.removeProcessor(frameSink)
        keepAliveSink?.let { (localTrack?.track as? VideoTrack)?.removeSink(it) }
        keepAliveSink = null
        track = null
        sink = null
    }

    /** Engine detached: remove the sink from the track, unregister the channels and end the send thread. */
    fun dispose() {
        stop()
        eventSink = null
        channel.setMethodCallHandler(null)
        framesChannel.setStreamHandler(null)
        sendThread.quitSafely()
    }

    private abstract class FrameSink : LocalVideoTrack.ExternalVideoFrameProcessing

    /**
     * Pushes frames to ZEGO custom video capture (raw I420). The frame itself is returned untouched.
     *
     * The ZEGO call is made on a dedicated worker thread, NOT on libwebrtc's camera thread: ZEGO touches EGL state
     * on the calling thread, which invalidated the camera thread's EGLContext (`SurfaceTexture.updateTexImage`
     * crash). A frame arriving while the previous one is still being sent is dropped (never queued).
     */
    private inner class ZegoSink : FrameSink() {
        private var buffer: ByteBuffer? = null
        private val param = ZGFlutterVideoFrameParam().apply { format = ZGFlutterVideoFrameFormat.I420 }

        private var sentCount = 0
        private var droppedCount = 0
        private var lastLogMs = 0L

        @Volatile
        private var inFlight = false

        override fun onFrame(frame: VideoFrame): VideoFrame {
            if (paused) return frame
            if (inFlight) {
                droppedCount++
                return frame
            }
            try {
                val i420 = frame.buffer.toI420() ?: return frame
                try {
                    val width = i420.width
                    val height = i420.height
                    val total = i420Size(width, height)

                    var dst = buffer
                    if (dst == null || dst.capacity() < total) {
                        dst = ByteBuffer.allocateDirect(total) // reused for every frame (no per-frame allocation)
                        buffer = dst
                    }
                    dst.clear()

                    // ZEGO does not render frames that carry a rotation, so the frame is rotated upright here
                    // (libyuv) and always sent with rotation 0.
                    val rotation = frame.rotation
                    val outWidth: Int
                    val outHeight: Int
                    if (rotation == 0) {
                        YuvHelper.I420Copy(i420.dataY, i420.strideY, i420.dataU, i420.strideU, i420.dataV, i420.strideV, dst, width, height)
                        outWidth = width
                        outHeight = height
                    } else {
                        YuvHelper.I420Rotate(i420.dataY, i420.strideY, i420.dataU, i420.strideU, i420.dataV, i420.strideV, dst, width, height, rotation)
                        val swap = rotation == 90 || rotation == 270
                        outWidth = if (swap) height else width
                        outHeight = if (swap) width else height
                    }

                    val chromaWidth = (outWidth + 1) / 2
                    param.width = outWidth
                    param.height = outHeight
                    param.rotation = 0
                    param.strides[0] = outWidth
                    param.strides[1] = chromaWidth
                    param.strides[2] = chromaWidth
                    param.strides[3] = 0

                    dst.position(0)
                    dst.limit(total)

                    inFlight = true // buffer / param are not touched again until the worker is done
                    val data = dst
                    val timestamp = System.currentTimeMillis()
                    if (timestamp - lastLogMs >= 5000) {
                        Log.i(TAG, "ZegoSink: sent=$sentCount dropped=$droppedCount in=${width}x$height rotation=$rotation out=${outWidth}x$outHeight")
                        lastLogMs = timestamp
                    }
                    sendHandler.post {
                        try {
                            ZegoCustomVideoCaptureManager.getInstance().sendRawData(data, total, param, timestamp, ZGFlutterPublishChannel.MAIN)
                            sentCount++
                        } catch (e: Throwable) {
                            Log.w(TAG, "ZegoSink.send error => $e")
                        } finally {
                            inFlight = false
                        }
                    }
                } finally {
                    i420.release()
                }
            } catch (e: Throwable) {
                inFlight = false
                Log.w(TAG, "ZegoSink.onFrame error => $e")
            }
            return frame
        }
    }

    /** Streams downscaled, rate limited I420 frames to Dart (Agora `pushVideoFrame`). */
    private inner class AgoraSink(private val maxWidth: Int, maxFps: Int) : FrameSink() {
        // Camera frames arrive with a few ms of jitter. A strict `elapsed >= 1000/fps` test against a 30fps camera
        // rejects every second frame (33ms < 33.3ms) and publishes ~15fps; 15% slack removes that aliasing.
        private val minIntervalMs = (1000L / maxFps.coerceAtLeast(1)) * 85 / 100
        private var lastSentMs = 0L
        private var bytes: ByteArray? = null
        private var directBuffer: ByteBuffer? = null

        /** True from the moment a frame is copied until Dart's channel has consumed it. Frames arriving meanwhile are dropped. */
        @Volatile
        private var inFlight = false

        @Volatile
        private var inFlightSinceMs = 0L

        private var lastArrivalMs = 0L
        private var lastBufferKind = ""
        private var statArrived = 0
        private var statPushed = 0
        private var statSinceMs = 0L

        override fun onFrame(frame: VideoFrame): VideoFrame {
            val events = eventSink ?: return frame
            if (paused) return frame
            val now = System.currentTimeMillis()

            // Freeze diagnostics: a long gap between frames reaching this sink (after the effects processor) means the
            // capture / effects thread stalled; a buffer-kind change marks the effects pipeline switching path.
            val kind = frame.buffer.javaClass.simpleName
            if (lastArrivalMs != 0L && now - lastArrivalMs > 120) Log.w(TAG, "AgoraSink: frame gap ${now - lastArrivalMs}ms (buffer=$kind)")
            if (kind != lastBufferKind) Log.i(TAG, "AgoraSink: buffer kind $lastBufferKind -> $kind")
            lastArrivalMs = now
            lastBufferKind = kind

            // Throughput summary (frames arriving after the effects processor vs frames actually pushed to Agora).
            statArrived++
            if (statSinceMs == 0L) statSinceMs = now
            if (now - statSinceMs >= 5000) {
                val seconds = (now - statSinceMs) / 1000f
                Log.i(TAG, "AgoraSink: arrived=%.1ffps pushed=%.1ffps (buffer=%s)".format(statArrived / seconds, statPushed / seconds, kind))
                statArrived = 0
                statPushed = 0
                statSinceMs = now
            }

            // An ack lost to a Dart-side error must not wedge the bridge: a push that is overdue counts as finished.
            if (inFlight && now - inFlightSinceMs > IN_FLIGHT_TIMEOUT_MS) inFlight = false
            if (inFlight || now - lastSentMs < minIntervalMs) return frame

            try {
                val source = frame.buffer
                val width = source.width
                val height = source.height
                val needScale = width > maxWidth
                val targetWidth = if (needScale) maxWidth and 1.inv() else width
                val targetHeight = if (needScale) ((height.toLong() * targetWidth / width).toInt()) and 1.inv() else height

                val sized: VideoFrame.Buffer = if (needScale) {
                    source.cropAndScale(0, 0, width, height, targetWidth, targetHeight)
                } else {
                    source.retain()
                    source
                }
                try {
                    val i420 = sized.toI420()
                    if (i420 != null) {
                        try {
                            publish(events, i420, i420.width, i420.height, frame.rotation, now)
                        } finally {
                            i420.release()
                        }
                    }
                } finally {
                    sized.release()
                }
            } catch (e: Throwable) {
                Log.w(TAG, "AgoraSink.onFrame error => $e")
                inFlight = false
            }
            return frame
        }

        private fun publish(events: EventChannel.EventSink, i420: VideoFrame.I420Buffer, width: Int, height: Int, rotation: Int, now: Long) {
            val total = i420Size(width, height)

            // YuvHelper (libyuv) needs a DIRECT buffer: a heap ByteBuffer.wrap(array) silently writes nothing (all-zero
            // I420 renders green). Convert / rotate upright into the direct buffer, then copy to the array sent to Dart.
            var direct = directBuffer
            if (direct == null || direct.capacity() < total) {
                direct = ByteBuffer.allocateDirect(total)
                directBuffer = direct
            }
            direct.clear()

            val outWidth: Int
            val outHeight: Int
            if (rotation == 0) {
                YuvHelper.I420Copy(i420.dataY, i420.strideY, i420.dataU, i420.strideU, i420.dataV, i420.strideV, direct, width, height)
                outWidth = width
                outHeight = height
            } else {
                YuvHelper.I420Rotate(i420.dataY, i420.strideY, i420.dataU, i420.strideU, i420.dataV, i420.strideV, direct, width, height, rotation)
                val swap = rotation == 90 || rotation == 270
                outWidth = if (swap) height else width
                outHeight = if (swap) width else height
            }

            var out = bytes
            if (out == null || out.size != total) {
                out = ByteArray(total)
                bytes = out
            }
            direct.position(0)
            direct.get(out, 0, total)

            inFlight = true
            statPushed++
            inFlightSinceMs = now
            lastSentMs = now
            // 32-bit, monotonic timestamp (Agora's frame timestamp is an int; epoch millis overflow it)
            val timestamp = SystemClock.elapsedRealtime().toInt()
            val payload = hashMapOf<String, Any>("data" to out, "width" to outWidth, "height" to outHeight, "rotation" to 0, "timestamp" to timestamp)
            mainHandler.post {
                try {
                    events.success(payload)
                } catch (e: Throwable) {
                    Log.w(TAG, "AgoraSink.success error => $e")
                    inFlight = false // the frame never reached Dart, so no ack will follow
                }
            }
        }

        /** Dart finished (or dropped) the pushed frame: the next camera frame may be sent. */
        fun onConsumed() {
            inFlight = false
        }
    }
}

private fun i420Size(width: Int, height: Int): Int = width * height + 2 * ((width + 1) / 2) * ((height + 1) / 2)
