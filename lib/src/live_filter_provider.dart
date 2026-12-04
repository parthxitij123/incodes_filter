import 'dart:io' show Platform;

import 'package:flutter_webrtc/flutter_webrtc.dart' show MediaStreamTrack;

import 'live_filter_camera_bridge.dart';

/// The RTC SDK that publishes the host camera.
///
/// Tell the package which one is active with `LiveFilterService.instance.setProvider(...)`.
enum LiveFilterProvider {
  /// Agora: the camera is captured by [LiveFilterCameraBridge] and the filtered frames
  /// are streamed to Dart ([LiveFilterCameraBridge.frames]); the app pushes them to Agora
  /// with `pushVideoFrame` (external video source).
  agora,

  /// ZEGO: the camera is captured by [LiveFilterCameraBridge] and a native sink feeds
  /// the filtered frames to ZEGO custom video capture.
  zego,

  /// LiveKit: LiveKit publishes a flutter_webrtc camera track itself; the app passes it
  /// through the `trackGetter` of `setProvider`.
  liveKit,
}

/// Returns the camera track that is currently published (null if none yet).
typedef LiveFilterTrackGetter = MediaStreamTrack? Function();

/// Per-provider bridge for `LiveFilterService`.
///
/// The filter engine edits frames in place on a flutter_webrtc camera track, so a
/// provider can use the filter only if it publishes such a track. An adapter just
/// reports whether it can do that and which track it publishes; all filter logic
/// stays in `LiveFilterService`.
abstract class LiveFilterAdapter {
  /// Base constructor for subclasses.
  const LiveFilterAdapter();

  /// The provider this adapter serves.
  LiveFilterProvider get provider;

  /// Display name for logs, e.g. `LiveKit`.
  String get name;

  /// Whether this provider can publish filtered frames on the current platform.
  bool get isSupported;

  /// Why [isSupported] is false (empty when supported).
  String get unsupportedReason => "";

  /// The camera track that is actually published to the remote viewers (null if none yet).
  MediaStreamTrack? get publishedTrack;

  /// Whether [track] comes from the front camera (a track that does not say counts as front, the start camera).
  bool isFrontCamera(MediaStreamTrack track) {
    try {
      return track.getSettings()['facingMode'] != 'environment';
    } catch (_) {
      return true;
    }
  }

  /// Called after the effects processor (re)attached to [publishedTrack].
  Future<void> onProcessorAttached() async {}

  /// Builds the adapter for [provider]. [trackGetter] is required for
  /// [LiveFilterProvider.liveKit] (without it no track is ever attached).
  factory LiveFilterAdapter.forProvider(LiveFilterProvider provider, {LiveFilterTrackGetter? trackGetter}) {
    switch (provider) {
      case LiveFilterProvider.agora:
        return const _BridgeFilterAdapter(LiveFilterProvider.agora, "Agora");
      case LiveFilterProvider.zego:
        return const _BridgeFilterAdapter(LiveFilterProvider.zego, "ZEGO");
      case LiveFilterProvider.liveKit:
        return _LiveKitFilterAdapter(trackGetter);
    }
  }
}

/// LiveKit publishes a flutter_webrtc camera track (`LocalVideoTrack`) directly,
/// so the filter edits exactly what is encoded and sent to the room.
class _LiveKitFilterAdapter extends LiveFilterAdapter {
  const _LiveKitFilterAdapter(this._trackGetter);

  final LiveFilterTrackGetter? _trackGetter;

  @override
  LiveFilterProvider get provider => LiveFilterProvider.liveKit;

  @override
  String get name => "LiveKit";

  @override
  bool get isSupported => true;

  @override
  MediaStreamTrack? get publishedTrack => _trackGetter?.call();
}

/// Agora and ZEGO capture the camera inside their own native engine. The filter works on a
/// flutter_webrtc camera track, so the host camera is captured by [LiveFilterCameraBridge]
/// instead, and its already-filtered frames are forwarded to the provider's custom / external
/// video source (native side: FilterFrameBridge.kt on Android, FilterFrameBridge.swift on iOS).
class _BridgeFilterAdapter extends LiveFilterAdapter {
  const _BridgeFilterAdapter(this.provider, this.name);

  @override
  final LiveFilterProvider provider;

  @override
  final String name;

  @override
  bool get isSupported => Platform.isAndroid || Platform.isIOS;

  @override
  String get unsupportedReason => "$name frame bridge is only implemented for Android and iOS.";

  @override
  MediaStreamTrack? get publishedTrack => LiveFilterCameraBridge.instance.track;

  // The bridge switches the camera on the same track, so the track settings keep the camera it was opened with.
  @override
  bool isFrontCamera(MediaStreamTrack track) => LiveFilterCameraBridge.instance.isFrontCamera;

  @override
  Future<void> onProcessorAttached() => LiveFilterCameraBridge.instance.ensureSinkLast();
}
