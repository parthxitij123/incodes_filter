import 'dart:typed_data';

import 'package:flutter/services.dart';

/// Thin method-channel wrapper over the native effects pipeline.
///
/// Every call is defensive: on web, on a device without the native plugin
/// registered, or on any native error, the methods degrade to "unsupported /
/// no-op" so the caller falls back to a passthrough rather than breaking the
/// camera stream.
class VideoEffectsPlatform {
  static const MethodChannel _channel =
      MethodChannel('tingle_filter_engine/control');

  /// Native→Dart status push (frame-budget degrade level). Broadcast so multiple
  /// sessions share one stream; each event carries its `sessionId` for filtering.
  static const EventChannel _statusChannel =
      EventChannel('tingle_filter_engine/status');

  /// The ONE shared status stream for the whole app. Flutter's [EventChannel]
  /// supports a single active Dart-side listen per channel name: a second
  /// `receiveBroadcastStream()` would replace the binary-messenger handler, and
  /// cancelling the FIRST subscription would then null the handler + send
  /// `cancel` to native, silencing everyone. Processor instances routinely
  /// overlap during a camera restart (fresh instance per capture), so they all
  /// listen here and filter by `sessionId` instead of re-listening per instance.
  static final Stream<Map<String, dynamic>> _statusEvents = _statusChannel
      .receiveBroadcastStream()
      .map((e) => (e as Map).map((k, v) => MapEntry(k.toString(), v)))
      .handleError((Object _) {});

  /// Stream of native status events (`{sessionId, exceeded, level}`). Defensive:
  /// on platforms without the plugin this stays silent rather than throwing.
  Stream<Map<String, dynamic>> statusEvents() => _statusEvents;

  /// Whether the native side can actually process pixels on this device.
  /// false on web, when the plugin isn't registered, or while the native GPU
  /// pipeline is still a scaffold (Milestone 0/1).
  Future<bool> isSupported() async {
    try {
      return (await _channel.invokeMethod<bool>('isSupported')) ?? false;
    } on MissingPluginException {
      return false;
    } catch (_) {
      return false;
    }
  }

  /// Hands the source camera track to native, which attaches a WebRTC video
  /// processor / RTCVideoFrame interceptor and runs the GPU chain. Returns the
  /// native session id + the device performance tier (0 Budget .. 3 Flagship, 3.3),
  /// or null if native declined (→ passthrough).
  ///
  /// NOTE: returning the *processed* track back to Dart as a `MediaStreamTrack`
  /// is the Milestone-0 spike (see PLAN.md §3.3). Until then native returns
  /// `supported:false` and this yields null.
  Future<({int sessionId, int tier})?> attach({
    required String trackId,
    required Map<String, dynamic> state,
  }) async {
    try {
      final res = await _channel.invokeMapMethod<String, dynamic>(
        'attach',
        {'trackId': trackId, 'state': state},
      );
      if (res == null || res['supported'] != true) return null;
      final sessionId = (res['sessionId'] as num?)?.toInt();
      if (sessionId == null) return null;
      // tier absent (older native) → 3 (Flagship = no restriction).
      final tier = (res['tier'] as num?)?.toInt() ?? 3;
      return (sessionId: sessionId, tier: tier);
    } catch (_) {
      return null;
    }
  }

  /// Tears down a native session (follows the native init/teardown discipline —
  /// skipping it leaks GPU/native memory).
  Future<void> detach({required int sessionId}) async {
    try {
      await _channel.invokeMethod('detach', {'sessionId': sessionId});
    } catch (_) {}
  }

  /// Pushes new effect parameters to a live native session (cheap; avoids
  /// re-attaching the track for an intensity change).
  Future<void> setEffects({
    required int sessionId,
    required Map<String, dynamic> state,
  }) async {
    try {
      await _channel
          .invokeMethod('setEffects', {'sessionId': sessionId, 'state': state});
    } catch (_) {}
  }

  /// Pulls native frame-budget telemetry (Phase 5.1) for the session. Pass
  /// [reset] to clear the counters after snapshotting (measure a fresh window).
  /// Returns null on web / unsupported / native error.
  Future<Map<String, dynamic>?> getPerfStats({
    required int sessionId,
    bool reset = false,
  }) async {
    try {
      return await _channel.invokeMapMethod<String, dynamic>(
        'getPerfStats',
        {'sessionId': sessionId, 'reset': reset},
      );
    } catch (_) {
      return null;
    }
  }

  /// (WS5) Sets runtime debug/validation flags on the native pipeline (diagnostics
  /// screen). Only the keys present in [flags] are touched. Known bool keys: preferGpu,
  /// debugLatency, debugPose, autoSignLock, geoRoll, coastGlide, sizeScaledCutoff,
  /// segRotate, maskEmaSeg, bilateralSmooth (iOS), bilateralClarity (iOS),
  /// resampleColorDiag (iOS). Numeric keys: headWidthK (double).
  Future<void> setDebugFlags({
    required int sessionId,
    required Map<String, Object> flags,
  }) async {
    try {
      await _channel.invokeMethod(
        'setDebugFlags',
        {'sessionId': sessionId, 'flags': flags},
      );
    } catch (_) {}
  }

  /// (WS5) Pulls the native face-tracking diagnostics readout (delegate, latency,
  /// pose + geometric proxies + locked signs, iOS centre-pixel colour sample).
  Future<Map<Object?, Object?>?> getDebugInfo({required int sessionId}) async {
    try {
      return await _channel.invokeMethod<Map<Object?, Object?>>(
        'getDebugInfo',
        {'sessionId': sessionId},
      );
    } catch (_) {
      return null;
    }
  }

  /// (WS5) Pulls the latest segmentation mask(s) for the diagnostics visualizer:
  /// `{person: bytes, width, height, rotation}` (+ `mask` categories on Android).
  Future<Map<Object?, Object?>?> getSegMask({required int sessionId}) async {
    try {
      return await _channel.invokeMethod<Map<Object?, Object?>>(
        'getSegMask',
        {'sessionId': sessionId},
      );
    } catch (_) {
      return null;
    }
  }

  /// (WS3.2) Pulls the latest predicted body-pose sample (33 landmarks) from the
  /// native PoseLandmarker. Null when pose tracking is off, no body is detected,
  /// or on web / unsupported / native error.
  Future<Map<Object?, Object?>?> getPoseLandmarks({required int sessionId}) async {
    try {
      return await _channel.invokeMethod<Map<Object?, Object?>>(
        'getPoseLandmarks',
        {'sessionId': sessionId},
      );
    } catch (_) {
      return null;
    }
  }

  /// Runs an RGBA8888 frame through the native color grade for CPU-vs-GPU pixel-parity
  /// testing (Phase 4.2). Returns the graded RGBA8888 + dimensions, or null on
  /// web / unsupported / native error / bad input.
  ///
  /// (4.2 face path) [faceLandmarks] — optional normalized x,y interleaved landmarks
  /// (length `2*478`): native builds a synthetic frame-exact snapshot and draws the
  /// real mesh makeup between grade and post. Crosses the channel as a Float64List.
  Future<({Uint8List rgba, int width, int height})?> renderTestFrame({
    required int sessionId,
    required Uint8List rgba,
    required int width,
    required int height,
    List<double>? faceLandmarks,
  }) async {
    // (Review fix) Enforce the 2*478 contract HERE, where the caller's stack is
    // still attached — both natives silently DROP the face pass on a wrong
    // length, which reads as "the harness face path doesn't work" instead of a
    // caller bug.
    if (faceLandmarks != null && faceLandmarks.length != 2 * 478) {
      throw ArgumentError.value(
        faceLandmarks.length,
        'faceLandmarks',
        'must be 2*478 normalized x,y values (${2 * 478}), got',
      );
    }
    try {
      final res = await _channel.invokeMapMethod<String, dynamic>(
        'renderTestFrame',
        {
          'sessionId': sessionId,
          'rgba': rgba,
          'width': width,
          'height': height,
          if (faceLandmarks != null)
            'faceLandmarks': Float64List.fromList(faceLandmarks),
        },
      );
      final out = res?['rgba'];
      if (out is! Uint8List) return null;
      return (
        rgba: out,
        width: (res!['width'] as num?)?.toInt() ?? width,
        height: (res['height'] as num?)?.toInt() ?? height,
      );
    } catch (_) {
      return null;
    }
  }
}
