import 'dart:typed_data';

/// (WS3.2) One pulled body-pose sample from the native PoseLandmarker — 33
/// MediaPipe pose landmarks, already Kalman-gated, One-Euro-smoothed and
/// extrapolated to the pull time by the native provider.
///
/// Pull-based: call [VideoEffectsProcessor.poseLandmarks] at your own cadence
/// (the example app's skeleton overlay polls ~15 fps). Null when pose tracking
/// is off ([EffectsState.poseTracking]) or no body is currently detected.
class PoseFrame {
  /// Creates a pose frame.
  const PoseFrame({
    required this.xy,
    required this.vis,
    required this.count,
    required this.tsMs,
    required this.confidence,
    this.rotation = 0,
  });

  /// Normalized landmark coordinates, interleaved `x0,y0,x1,y1,…`
  /// (length `2 * count`), in the unrotated frame space.
  final Float32List xy;

  /// Per-landmark visibility score `0..1` (0 when the model omits it) — hide
  /// limbs below ~0.5 when drawing.
  final Float32List vis;

  /// Landmark count (33 for MediaPipe Pose; 11/12 = left/right shoulder).
  final int count;

  /// Detection timestamp (ms, native monotonic base) of the underlying sample.
  final int tsMs;

  /// Track confidence: 1 = fresh detection, `<1` = coasting after a brief loss.
  final double confidence;

  /// Rotation (degrees, 0/90/180/270) the detection ran with. MediaPipe normally
  /// projects landmarks back into the unrotated frame space, but this is exposed
  /// so an overlay can inverse-map if a device is observed returning upright-space
  /// landmarks (validate with the diagnostics skeleton).
  final int rotation;

  /// Parses the map produced by the native `getPoseLandmarks` channel method.
  static PoseFrame? fromMap(Map<Object?, Object?>? map) {
    if (map == null) return null;
    final xyRaw = map['xy'];
    final visRaw = map['vis'];
    if (xyRaw is! List && xyRaw is! Float64List) return null;
    final xyList = (xyRaw as dynamic).cast<num>() as List<num>;
    final visList = visRaw == null
        ? const <num>[]
        : ((visRaw as dynamic).cast<num>() as List<num>);
    final xy = Float32List(xyList.length);
    for (var i = 0; i < xyList.length; i++) {
      xy[i] = xyList[i].toDouble();
    }
    final vis = Float32List(visList.length);
    for (var i = 0; i < visList.length; i++) {
      vis[i] = visList[i].toDouble();
    }
    return PoseFrame(
      xy: xy,
      vis: vis,
      count: (map['count'] as num?)?.toInt() ?? xy.length ~/ 2,
      tsMs: (map['tsMs'] as num?)?.toInt() ?? 0,
      confidence: (map['confidence'] as num?)?.toDouble() ?? 1.0,
      rotation: (map['rotation'] as num?)?.toInt() ?? 0,
    );
  }
}
