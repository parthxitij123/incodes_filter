import Flutter
import UIKit
import WebRTC
import flutter_webrtc
import QuartzCore
import CoreVideo
import CoreMedia
import zego_express_engine

/// iOS counterpart of Android's `FilterFrameBridge.kt` — forwards the frames of a flutter_webrtc camera track to
/// Agora (which captures its own camera natively and therefore can't use the in-place filter directly).
///
/// The common filter (`LutVideoProcessor`, registered through `UtdVideoEffectsPlugin`) edits the SAME track in place.
/// flutter_webrtc runs a track's processors in insertion order, so a sink added AFTER the effects processor receives
/// already-filtered frames; `ensureLast` re-adds the sink after every effects (re)attach.
///
/// agora: the Agora Flutter engine has no native entry point, so upright I420 frames are streamed to Dart over the
/// event channel `filter_frame_bridge/frames`, which calls `MediaEngine.pushVideoFrame`. To keep that cheap, frames
/// are rate limited and DROPPED while the previous one is still in flight (never queued); "in flight" ends when Dart
/// acknowledges the push (`frameConsumed`).
///
/// Channel contract is identical to Android (see lib/live/filter/live_filter_camera_bridge.dart):
///   start {trackId, target, maxWidth, maxFps} -> Bool     ("agora" streams to Dart, "zego" pushes native CVPixelBuffers)
///   ensureLast / frameConsumed / setPaused {paused} / stop
public final class FilterFrameBridge: NSObject, FlutterPlugin, FlutterStreamHandler {
  private static let channelName = "filter_frame_bridge"
  private static let framesChannelName = "filter_frame_bridge/frames"

  private let lock = NSLock()
  private var eventSink: FlutterEventSink?
  private var track: LocalVideoTrack?
  private var sink: ExternalVideoProcessingDelegate?
  private var paused = false

  public static func register(with registrar: FlutterPluginRegistrar) {
    let instance = FilterFrameBridge()
    let channel = FlutterMethodChannel(name: channelName, binaryMessenger: registrar.messenger())
    registrar.addMethodCallDelegate(instance, channel: channel)
    let frames = FlutterEventChannel(name: framesChannelName, binaryMessenger: registrar.messenger())
    frames.setStreamHandler(instance)
  }

  // MARK: FlutterStreamHandler

  public func onListen(withArguments arguments: Any?, eventSink events: @escaping FlutterEventSink) -> FlutterError? {
    lock.lock(); eventSink = events; lock.unlock()
    return nil
  }

  public func onCancel(withArguments arguments: Any?) -> FlutterError? {
    lock.lock(); eventSink = nil; lock.unlock()
    return nil
  }

  fileprivate func isPaused() -> Bool {
    lock.lock(); defer { lock.unlock() }
    return paused
  }

  fileprivate func currentEventSink() -> FlutterEventSink? {
    lock.lock(); defer { lock.unlock() }
    return paused ? nil : eventSink
  }

  // MARK: FlutterPlugin

  public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    let args = call.arguments as? [String: Any]
    switch call.method {
    case "start":
      guard let trackId = args?["trackId"] as? String, !trackId.isEmpty,
            let target = args?["target"] as? String, !target.isEmpty else {
        result(FlutterError(code: "INVALID_ARGUMENTS", message: "trackId and target are required", details: nil))
        return
      }
      result(start(trackId: trackId, target: target,
                   maxWidth: args?["maxWidth"] as? Int ?? 960, maxFps: args?["maxFps"] as? Int ?? 30))
    case "ensureLast":
      result(ensureLast())
    case "frameConsumed":
      (sink as? AgoraSink)?.onConsumed()
      result(true)
    case "setPaused":
      lock.lock(); paused = args?["paused"] as? Bool ?? false; lock.unlock()
      result(true)
    case "stop":
      stop()
      result(true)
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  private func start(trackId: String, target: String, maxWidth: Int, maxFps: Int) -> Bool {
    stop()
    lock.lock(); paused = false; lock.unlock()
    guard let local = FlutterWebRTCPlugin.sharedSingleton()?.localTracks?[trackId] as? LocalVideoTrack else {
      return false
    }
    let s: ExternalVideoProcessingDelegate
    switch target {
    case "agora": s = AgoraSink(bridge: self, maxWidth: maxWidth, maxFps: maxFps)
    case "zego": s = ZegoSink(bridge: self)
    default: return false
    }
    track = local
    sink = s
    local.addProcessing(s)
    return true
  }

  /// Move the sink behind every other processor (the effects processor is added when it attaches).
  private func ensureLast() -> Bool {
    guard let local = track, let s = sink else { return false }
    local.removeProcessing(s)
    local.addProcessing(s)
    return true
  }

  private func stop() {
    if let local = track, let s = sink { local.removeProcessing(s) }
    track = nil
    sink = nil
  }

  // MARK: sink

  /// Streams rate-limited, upright I420 frames to Dart (Agora `pushVideoFrame`). The frame itself is returned untouched.
  private final class AgoraSink: NSObject, ExternalVideoProcessingDelegate {
    private weak var bridge: FilterFrameBridge?
    // Camera frames arrive with jitter; a strict 1000/fps test against a 30 fps camera rejects every 2nd frame.
    // 15 % slack removes that aliasing (same as Android).
    private let minIntervalMs: Double
    private let maxWidth: Int
    private var lastSentMs: Double = 0
    private var bytes = [UInt8]()
    private let stateLock = NSLock()
    private var inFlight = false
    private var inFlightSinceMs: Double = 0

    init(bridge: FilterFrameBridge, maxWidth: Int, maxFps: Int) {
      self.bridge = bridge
      self.maxWidth = maxWidth
      self.minIntervalMs = (1000.0 / Double(max(maxFps, 1))) * 0.85
    }

    func onConsumed() {
      stateLock.lock(); inFlight = false; stateLock.unlock()
    }

    func onFrame(_ frame: RTCVideoFrame) -> RTCVideoFrame {
      guard let events = bridge?.currentEventSink() else { return frame }
      let now = CACurrentMediaTime() * 1000
      stateLock.lock()
      // An ack lost to a Dart-side error must not wedge the bridge: an overdue push counts as finished.
      if inFlight && now - inFlightSinceMs > 500 { inFlight = false }
      let skip = inFlight || now - lastSentMs < minIntervalMs
      stateLock.unlock()
      if skip { return frame }

      let i420 = frame.buffer.toI420()
      let w = Int(i420.width), h = Int(i420.height)
      if w < 2 || h < 2 { return frame }

      let rotation = frame.rotation
      let swap = rotation == ._90 || rotation == ._270
      let outW = swap ? h : w, outH = swap ? w : h
      let chromaW = (outW + 1) / 2, chromaH = (outH + 1) / 2
      let total = outW * outH + 2 * chromaW * chromaH
      if bytes.count != total { bytes = [UInt8](repeating: 0, count: total) }

      bytes.withUnsafeMutableBufferPointer { buf in
        let base = buf.baseAddress!
        RTCYUVHelper.i420Rotate(i420.dataY, srcStrideY: i420.strideY,
                                srcU: i420.dataU, srcStrideU: i420.strideU,
                                srcV: i420.dataV, srcStrideV: i420.strideV,
                                dstY: base, dstStrideY: Int32(outW),
                                dstU: base + outW * outH, dstStrideU: Int32(chromaW),
                                dstV: base + outW * outH + chromaW * chromaH, dstStrideV: Int32(chromaW),
                                width: Int32(w), height: Int32(h), mode: rotation)
      }

      stateLock.lock(); inFlight = true; inFlightSinceMs = now; lastSentMs = now; stateLock.unlock()
      // 32-bit monotonic timestamp (Agora's frame timestamp is an int).
      let ts = Int(Int32(truncatingIfNeeded: Int(now)))
      let payload: [String: Any] = ["data": FlutterStandardTypedData(bytes: Data(bytes)),
                                    "width": outW, "height": outH, "rotation": 0, "timestamp": ts]
      DispatchQueue.main.async { [weak self] in
        events(payload)
        _ = self // keep ack bookkeeping alive until delivered
      }
      return frame
    }
  }

  /// Pushes upright NV12 CVPixelBuffers to ZEGO custom video capture (native, no Dart involved). The frame itself is
  /// returned untouched. Mirrors Android's ZegoSink: the frame is rotated upright (ZEGO ignores frame rotation),
  /// sent with rotation 0, and a frame arriving while the previous one is still being sent is DROPPED (never queued).
  /// The ZEGO call runs on a dedicated serial queue, not on WebRTC's capture thread.
  private final class ZegoSink: NSObject, ExternalVideoProcessingDelegate {
    private weak var bridge: FilterFrameBridge?
    private let queue = DispatchQueue(label: "FilterFrameBridgeZegoSend", qos: .userInteractive)
    private let stateLock = NSLock()
    private var inFlight = false
    private var rotated = [UInt8]()
    private var pool: CVPixelBufferPool?
    private var poolW = 0, poolH = 0

    init(bridge: FilterFrameBridge) { self.bridge = bridge }

    private func makeBuffer(width: Int, height: Int) -> CVPixelBuffer? {
      if pool == nil || poolW != width || poolH != height {
        let attrs: [CFString: Any] = [
          kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
          kCVPixelBufferWidthKey: width, kCVPixelBufferHeightKey: height,
          kCVPixelBufferIOSurfacePropertiesKey: [String: Any](),
        ]
        var p: CVPixelBufferPool?
        CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attrs as CFDictionary, &p)
        pool = p; poolW = width; poolH = height
      }
      guard let pool = pool else { return nil }
      var pb: CVPixelBuffer?
      CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb)
      return pb
    }

    func onFrame(_ frame: RTCVideoFrame) -> RTCVideoFrame {
      if bridge?.isPaused() ?? true { return frame }
      stateLock.lock()
      if inFlight { stateLock.unlock(); return frame }
      stateLock.unlock()

      let i420 = frame.buffer.toI420()
      let w = Int(i420.width), h = Int(i420.height)
      if w < 2 || h < 2 { return frame }

      let rotation = frame.rotation
      let swap = rotation == ._90 || rotation == ._270
      let outW = swap ? h : w, outH = swap ? w : h
      let chromaW = (outW + 1) / 2, chromaH = (outH + 1) / 2
      let total = outW * outH + 2 * chromaW * chromaH
      if rotated.count != total { rotated = [UInt8](repeating: 0, count: total) }

      guard let pixelBuffer = makeBuffer(width: outW, height: outH) else { return frame }

      var ok = false
      CVPixelBufferLockBaseAddress(pixelBuffer, [])
      rotated.withUnsafeMutableBufferPointer { buf in
        let base = buf.baseAddress!
        let dstU = base + outW * outH, dstV = base + outW * outH + chromaW * chromaH
        RTCYUVHelper.i420Rotate(i420.dataY, srcStrideY: i420.strideY,
                                srcU: i420.dataU, srcStrideU: i420.strideU,
                                srcV: i420.dataV, srcStrideV: i420.strideV,
                                dstY: base, dstStrideY: Int32(outW),
                                dstU: dstU, dstStrideU: Int32(chromaW),
                                dstV: dstV, dstStrideV: Int32(chromaW),
                                width: Int32(w), height: Int32(h), mode: rotation)
        if let y = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0),
           let uv = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 1) {
          ok = RTCYUVHelper.i420(toNV12: base, srcStrideY: Int32(outW),
                                 srcU: dstU, srcStrideU: Int32(chromaW),
                                 srcV: dstV, srcStrideV: Int32(chromaW),
                                 dstY: y.assumingMemoryBound(to: UInt8.self),
                                 dstStrideY: Int32(CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)),
                                 dstUV: uv.assumingMemoryBound(to: UInt8.self),
                                 dstStrideUV: Int32(CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 1)),
                                 width: Int32(outW), height: Int32(outH)) == 0
        }
      }
      CVPixelBufferUnlockBaseAddress(pixelBuffer, [])
      if !ok { return frame }

      stateLock.lock(); inFlight = true; stateLock.unlock()
      let ts = CMTime(value: Int64(CACurrentMediaTime() * 1000), timescale: 1000)
      queue.async { [weak self] in
        ZegoCustomVideoCaptureManager.sharedInstance().send(pixelBuffer, timestamp: ts, channel: .main)
        self?.stateLock.lock(); self?.inFlight = false; self?.stateLock.unlock()
      }
      return frame
    }
  }
}
