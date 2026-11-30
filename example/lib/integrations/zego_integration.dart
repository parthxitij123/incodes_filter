// ZEGO + tingle_live_filter: reference code (copy into your app).
//
// ZEGO normally captures the camera inside its own engine, where the filter cannot
// reach it. So the camera is opened by LiveFilterCameraBridge (flutter_webrtc), the
// filter edits it in place, and a native sink feeds the filtered frames to ZEGO
// custom video capture. No frames pass through Dart.
//
// Placeholders: <YOUR_APP_ID>, <YOUR_APP_SIGN>, room / user / stream ids.

import 'dart:io' show Platform;

import 'package:flutter/widgets.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';
import 'package:zego_express_engine/zego_express_engine.dart';

class ZegoFilterIntegration {
  static const int appId = 0; // <YOUR_APP_ID>
  static const String appSign = '<YOUR_APP_SIGN>';

  final LiveFilterService _filter = LiveFilterService.instance;
  final LiveFilterCameraBridge _bridge = LiveFilterCameraBridge.instance;

  bool isFilterBridge = false;
  int? _previewViewId;

  ZegoExpressEngine get _zego => ZegoExpressEngine.instance;

  /// Host goes live with a filtered camera.
  Future<void> startLive({required String roomId, required String userId, required String streamId}) async {
    await ZegoExpressEngine.createEngineWithProfile(ZegoEngineProfile(appId, ZegoScenario.Broadcast, appSign: appSign));

    // 1. Custom capture BEFORE preview / publish. iOS takes CVPixelBuffers, Android raw I420.
    await _zego.enableCustomVideoCapture(
      true,
      config: ZegoCustomVideoCaptureConfig(Platform.isIOS ? ZegoVideoBufferType.CVPixelBuffer : ZegoVideoBufferType.RawData),
    );

    // 2. Open the camera through the bridge; it attaches the filter and the ZEGO sink.
    _filter.setProvider(LiveFilterProvider.zego);
    isFilterBridge = await _bridge.start(target: 'zego');
    if (!isFilterBridge) {
      await _zego.enableCustomVideoCapture(false); // fall back to ZEGO's own camera (no filter)
    }

    // 3. With custom capture, ZEGO does not mirror by itself: mirror the host preview for the front camera.
    await _zego.setVideoMirrorMode(_bridge.isFrontCamera ? ZegoVideoMirrorMode.OnlyPreviewMirror : ZegoVideoMirrorMode.NoMirror);

    await _zego.loginRoom(roomId, ZegoUser(userId, userId));
    await _zego.startPublishingStream(streamId);
  }

  /// Local preview (shows the filtered custom-capture frames).
  Future<Widget?> localPreview() {
    return ZegoExpressEngine.instance.createCanvasView((viewId) async {
      _previewViewId = viewId;
      await _zego.startPreview(canvas: ZegoCanvas.view(viewId));
    });
  }

  Future<void> switchCamera() async {
    if (!isFilterBridge) return _zego.useFrontCamera(false);
    await _bridge.switchCamera(); // same track, so the filter stays attached
    await _zego.setVideoMirrorMode(_bridge.isFrontCamera ? ZegoVideoMirrorMode.OnlyPreviewMirror : ZegoVideoMirrorMode.NoMirror);
  }

  /// Camera off / on without closing the camera.
  Future<void> setCameraEnabled(bool enabled) async {
    await _zego.mutePublishStreamVideo(!enabled);
    if (isFilterBridge) await _bridge.setPaused(!enabled);
  }

  /// Host ends the live.
  Future<void> endLive() async {
    await _zego.stopPublishingStream();
    await _zego.stopPreview();
    await _zego.logoutRoom();
    if (_previewViewId != null) await ZegoExpressEngine.instance.destroyCanvasView(_previewViewId!);

    await _bridge.stop();
    await _filter.onDispose();
    if (isFilterBridge) await _zego.enableCustomVideoCapture(false);
    isFilterBridge = false;

    await ZegoExpressEngine.destroyEngine();
  }
}
