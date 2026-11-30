// LiveKit + tingle_live_filter: reference code (copy into your app).
//
// LiveKit publishes a flutter_webrtc camera track itself, so the filter edits that
// exact track in place: the published stream is already filtered and viewers need
// nothing special. Your app only tells the service which track is published.
//
// Placeholders: <YOUR_LIVEKIT_URL>, <YOUR_TOKEN>.

import 'package:flutter/widgets.dart';
import 'package:livekit_client/livekit_client.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';

class LiveKitFilterIntegration {
  static const String url = '<YOUR_LIVEKIT_URL>';
  static const String token = '<YOUR_TOKEN>';

  final LiveFilterService _filter = LiveFilterService.instance;

  Room? room;
  LocalVideoTrack? cameraTrack;
  CameraPosition _position = CameraPosition.front;

  /// Host goes live with a filtered camera.
  Future<void> startLive() async {
    final room = Room();
    await room.connect(url, token);
    this.room = room;

    // 1. Point the service at the track LiveKit publishes. The getter is read on
    //    every sync, so it always returns the current track.
    _filter.setProvider(LiveFilterProvider.liveKit, trackGetter: () => cameraTrack?.mediaStreamTrack);

    // 2. Publish the camera, then attach the filter to it.
    final track = await LocalVideoTrack.createCameraTrack(const CameraCaptureOptions(cameraPosition: CameraPosition.front));
    await room.localParticipant?.publishVideoTrack(track);
    cameraTrack = track;
    await _filter.onSyncTrack();

    await room.localParticipant?.setMicrophoneEnabled(true);
  }

  /// Switching camera restarts the track (new MediaStreamTrack), so sync again.
  /// The selected effects are kept and re-applied to the new track.
  Future<void> switchCamera() async {
    final track = cameraTrack;
    if (track == null) return;
    _position = _position == CameraPosition.front ? CameraPosition.back : CameraPosition.front;
    await track.setCameraPosition(_position);
    await _filter.onSyncTrack();
  }

  /// Camera off / on. A muted track keeps the processor; nothing to do on the filter side.
  Future<void> setCameraEnabled(bool enabled) async {
    final track = cameraTrack;
    if (track == null) return;
    enabled ? await track.unmute() : await track.mute();
  }

  /// Apply any effect at any time, before or after the track exists.
  Future<void> applySomeEffects() async {
    await _filter.setFilter('fresh', intensity: 0.8);
    await _filter.update((s) => s.copyWith(smoothing: 0.6, backgroundBlur: 0.5));
  }

  /// Host ends the live.
  Future<void> endLive() async {
    await _filter.onDispose(); // releases the native session and resets the effects
    await cameraTrack?.stop();
    cameraTrack = null;
    await room?.disconnect();
    await room?.dispose();
    room = null;
  }

  /// Local preview of the (already filtered) camera.
  Widget localPreview() {
    final track = cameraTrack;
    if (track == null) return const SizedBox.shrink();
    return VideoTrackRenderer(track);
  }
}
