import 'package:flutter/services.dart';
import 'package:flutter_webrtc/flutter_webrtc.dart';

import 'license/watermark_orientation.dart';
import 'live_filter_logger.dart';
import 'live_filter_service.dart';

/// Camera + frame bridge for RTC providers that capture the camera in their own native engine (ZEGO / Agora).
///
/// The camera is captured by flutter_webrtc instead, so the filter engine can edit the
/// track in place; a native sink ([FilterFrameBridge.kt]) then forwards the already-filtered frames to the
/// provider's custom video source.
class LiveFilterCameraBridge {
  LiveFilterCameraBridge._();
  /// The single bridge instance.
  static final LiveFilterCameraBridge instance = LiveFilterCameraBridge._();

  static const MethodChannel _channel = MethodChannel("filter_frame_bridge");
  static const EventChannel _framesChannel = EventChannel("filter_frame_bridge/frames");

  MediaStream? _stream;
  /// The camera track the bridge opened (null when stopped).
  MediaStreamTrack? track;

  /// Whether the open camera is the front one.
  bool isFrontCamera = true;

  /// Whether the camera is open.
  bool get isActive => track != null;

  /// Downscaled I420 frames (Agora only): `{data: Uint8List, width, height, rotation, timestamp}`.
  Stream<dynamic> get frames => _framesChannel.receiveBroadcastStream();

  /// Open the camera, attach the common filter to it and start forwarding its frames to [target] ("zego" or "agora").
  Future<bool> start({required String target, int maxWidth = 960, int maxFps = 30}) async {
    try {
      if (isActive) await stop();

      // Agora only ever receives frames downscaled to [maxWidth], so capturing (and CPU filtering) at 720p would just
      // be thrown away: capture at the delivery size instead (~44% fewer pixels per filtered frame, same output).
      final captureWidth = target == "agora" ? maxWidth : 1280;
      final captureHeight = (captureWidth * 9 / 16).round();

      final stream = await navigator.mediaDevices.getUserMedia({
        "audio": false,
        "video": {
          "facingMode": "user",
          "width": {"ideal": captureWidth},
          "height": {"ideal": captureHeight},
          "frameRate": {"ideal": 30},
        },
      });

      final videoTrack = stream.getVideoTracks().firstOrNull;
      if (videoTrack == null) {
        await stream.dispose();
        LiveFilterLogger.log("🔴 LIVE FILTER BRIDGE => No video track");
        return false;
      }

      _stream = stream;
      track = videoTrack;
      isFrontCamera = true;

      // The effects processor must attach BEFORE the forwarding sink is added (the sink has to see filtered frames).
      await LiveFilterService.instance.onSyncTrack();

      final started = await _channel.invokeMethod<bool>("start", {"trackId": videoTrack.id, "target": target, "maxWidth": maxWidth, "maxFps": maxFps}) ?? false;
      if (!started) {
        await stop();
        return false;
      }

      LiveFilterLogger.log("🟡 LIVE FILTER BRIDGE => Start Success => target => $target => trackId => ${videoTrack.id}");
      return true;
    } catch (e) {
      LiveFilterLogger.log("🔴 LIVE FILTER BRIDGE => Start Error => $e");
      await stop();
      return false;
    }
  }

  /// Keep the forwarding sink behind the effects processor (call after every effects (re)attach).
  Future<void> ensureSinkLast() async {
    if (!isActive) return;
    try {
      await _channel.invokeMethod("ensureLast");
    } catch (e) {
      LiveFilterLogger.log("🔴 LIVE FILTER BRIDGE => EnsureSinkLast Error => $e");
    }
  }

  /// Agora only: tell native the last pushed frame is done so it may send the next (newest) camera frame.
  /// Native sends one frame at a time, so a slow Dart isolate can never build a queue of stale frames.
  void onFrameConsumed() {
    if (!isActive) return;
    _channel.invokeMethod("frameConsumed").catchError((Object _) {});
  }

  /// Mute / unmute the forwarded video (camera off) without closing the camera.
  Future<void> setPaused(bool paused) async {
    if (!isActive) return;
    try {
      await _channel.invokeMethod("setPaused", {"paused": paused});
    } catch (e) {
      LiveFilterLogger.log("🔴 LIVE FILTER BRIDGE => SetPaused Error => $e");
    }
  }

  /// Switch between front and back camera. The track stays the same, so the filter stays attached.
  Future<void> switchCamera() async {
    final current = track;
    if (current == null) return;
    try {
      await Helper.switchCamera(current);
      isFrontCamera = !isFrontCamera;
      await setWatermarkMirrored(isFrontCamera);
    } catch (e) {
      LiveFilterLogger.log("🔴 LIVE FILTER BRIDGE => Switch Camera Error => $e");
    }
  }

  /// Close the camera, remove the native sink and detach the filter.
  Future<void> stop() async {
    final stream = _stream;
    final current = track;
    _stream = null;
    track = null;

    try {
      await _channel.invokeMethod("stop");
    } catch (e) {
      LiveFilterLogger.log("🔴 LIVE FILTER BRIDGE => Stop Error => $e");
    }

    try {
      await LiveFilterService.instance.onDetach();
      await current?.stop();
      await stream?.dispose();
    } catch (e) {
      LiveFilterLogger.log("🔴 LIVE FILTER BRIDGE => Release Error => $e");
    }
  }
}
