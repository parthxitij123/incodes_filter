// Agora + tingle_live_filter: reference code (copy into your app).
//
// Agora normally captures the camera inside its own engine, where the filter cannot
// reach it. So the camera is opened by LiveFilterCameraBridge (flutter_webrtc), the
// filter edits it in place, and the filtered frames (downscaled I420) are streamed to
// Dart, which pushes them to Agora as an external video source.
//
// The bridge sends ONE frame at a time and waits for onFrameConsumed(), so a slow
// Dart isolate drops frames instead of queueing stale ones.
//
// Placeholders: <YOUR_APP_ID>, <YOUR_TOKEN>, channel name.

import 'dart:async';
import 'dart:typed_data';

import 'package:agora_rtc_engine/agora_rtc_engine.dart';
import 'package:flutter/widgets.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';

class AgoraFilterIntegration {
  static const String appId = '<YOUR_APP_ID>';
  static const String token = '<YOUR_TOKEN>';

  final LiveFilterService _filter = LiveFilterService.instance;
  final LiveFilterCameraBridge _bridge = LiveFilterCameraBridge.instance;

  RtcEngine? engine;
  bool isFilterBridge = false;
  StreamSubscription<dynamic>? _frames;
  bool _isPushing = false;

  /// Host goes live with a filtered camera.
  Future<void> startLive({required String channel, required int uid}) async {
    final engine = createAgoraRtcEngine();
    await engine.initialize(const RtcEngineContext(appId: appId, channelProfile: ChannelProfileType.channelProfileLiveBroadcasting));
    await engine.enableVideo();
    this.engine = engine;

    // 1. External video source BEFORE joining.
    await engine.getMediaEngine().setExternalVideoSource(enabled: true, useTexture: false, sourceType: ExternalVideoSourceType.videoFrame);

    // 2. Open the camera through the bridge; it attaches the filter and streams frames to Dart.
    _filter.setProvider(LiveFilterProvider.agora);
    isFilterBridge = await _bridge.start(target: 'agora', maxWidth: 960, maxFps: 30);
    if (isFilterBridge) {
      _frames = _bridge.frames.listen(_onFrame);
    } else {
      await engine.getMediaEngine().setExternalVideoSource(enabled: false, useTexture: false); // Agora camera, no filter
    }

    // 3. Publish the custom track (or the normal camera if the bridge did not start).
    await engine.joinChannel(
      token: token,
      channelId: channel,
      uid: uid,
      options: ChannelMediaOptions(
        clientRoleType: ClientRoleType.clientRoleBroadcaster,
        publishCameraTrack: !isFilterBridge,
        publishCustomVideoTrack: isFilterBridge,
        publishMicrophoneTrack: true,
      ),
    );
    await engine.startPreview(sourceType: isFilterBridge ? VideoSourceType.videoSourceCustom : VideoSourceType.videoSourceCameraPrimary);
  }

  /// Push one filtered frame. Always call onFrameConsumed(), even when the frame is dropped.
  Future<void> _onFrame(dynamic event) async {
    final engine = this.engine;
    if (_isPushing || engine == null || event is! Map) {
      if (event is Map) _bridge.onFrameConsumed();
      return;
    }
    _isPushing = true;
    try {
      await engine.getMediaEngine().pushVideoFrame(
        frame: ExternalVideoFrame(
          type: VideoBufferType.videoBufferRawData,
          format: VideoPixelFormat.videoPixelI420,
          buffer: event['data'] as Uint8List,
          stride: event['width'] as int,
          height: event['height'] as int,
          rotation: event['rotation'] as int,
          timestamp: event['timestamp'] as int,
        ),
      );
    } finally {
      _isPushing = false;
      _bridge.onFrameConsumed();
    }
  }

  /// Local preview of the custom (filtered) source.
  Widget localPreview() {
    final engine = this.engine;
    if (engine == null) return const SizedBox.shrink();
    return AgoraVideoView(
      controller: VideoViewController(
        rtcEngine: engine,
        canvas: VideoCanvas(uid: 0, sourceType: isFilterBridge ? VideoSourceType.videoSourceCustom : VideoSourceType.videoSourceCameraPrimary),
      ),
    );
  }

  Future<void> switchCamera() async {
    if (isFilterBridge) {
      await _bridge.switchCamera();
    } else {
      await engine?.switchCamera();
    }
  }

  /// Camera off / on without closing the camera.
  Future<void> setCameraEnabled(bool enabled) async {
    if (isFilterBridge) {
      await engine?.updateChannelMediaOptions(ChannelMediaOptions(publishCustomVideoTrack: enabled));
      await _bridge.setPaused(!enabled);
    } else {
      await engine?.updateChannelMediaOptions(ChannelMediaOptions(publishCameraTrack: enabled));
    }
  }

  /// Host ends the live.
  Future<void> endLive() async {
    await _frames?.cancel();
    _frames = null;

    final wasBridge = isFilterBridge;
    isFilterBridge = false;
    await _bridge.stop();
    await _filter.onDispose();

    final engine = this.engine;
    this.engine = null;
    if (engine == null) return;
    if (wasBridge) await engine.getMediaEngine().setExternalVideoSource(enabled: false, useTexture: false);
    await engine.leaveChannel();
    await engine.release();
  }
}
