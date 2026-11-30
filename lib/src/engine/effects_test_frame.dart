import 'package:flutter/foundation.dart';

/// Result of [VideoEffectsProcessor.renderTestFrame] (Phase 4.2): an RGBA8888 image
/// (row-major, 4 bytes/pixel, no padding) produced by running a known input frame through
/// the native COLOR grade with the session's current effect settings.
///
/// This is the on-device integration harness the offline parity tests structurally can't be:
/// it runs the REAL native operators (Android pure-CPU `CpuEffects`, iOS CoreImage), so a
/// CPU-vs-GPU pixel divergence (smoothing/clarity/bloom operator mismatch, the 4.1 whitening
/// transfer, LUT×filterIntensity) shows up as a real pixel delta. Drive it from a device test:
/// feed the SAME synthetic image to a session on each platform, then [FrameDiff.compare] the
/// two results. Covers smoothing → clarity → dual-LUT skin → skin-shift → LUT×filterIntensity →
/// whitening → bloom → vignette; excludes grain (RNG) and the face-overlay/warp/bg-blur stages.
@immutable
class EffectsTestFrame {
  /// Creates a test frame result.
  const EffectsTestFrame({
    required this.rgba,
    required this.width,
    required this.height,
  });

  /// Graded pixels, RGBA8888 row-major (`width*height*4` bytes), alpha opaque.
  final Uint8List rgba;
  /// Frame width in pixels.
  final int width;
  /// Frame height in pixels.
  final int height;
}

/// A per-channel difference summary between two RGBA8888 buffers (Phase 4.2). Pure Dart, so
/// the comparison itself is unit-testable offline; only producing the two [EffectsTestFrame]s
/// needs a device.
@immutable
class FrameDiff {
  /// Creates a frame comparison result.
  const FrameDiff({
    required this.maxDelta,
    required this.meanDelta,
    required this.pixels,
    required this.diffPixels,
    required this.threshold,
    this.sizeMismatch = false,
  });

  /// Largest absolute per-channel delta found (0..255).
  final int maxDelta;

  /// Mean absolute per-channel delta over the RGB channels (0..255).
  final double meanDelta;

  /// Total pixels compared.
  final int pixels;

  /// Pixels where any RGB channel differed by more than [threshold].
  final int diffPixels;

  /// The per-channel delta above which a pixel was counted as different.
  final int threshold;

  /// True when the two buffers had different lengths (or were empty), so ZERO
  /// pixels were actually compared. The deltas are then pinned to the 255
  /// sentinel (and [diffFraction] to 1.0) so a `maxDelta <= tol` parity
  /// assertion can never green-light a comparison that didn't happen.
  final bool sizeMismatch;

  /// Fraction of pixels that differed by more than [threshold] (`0.0..1.0`).
  /// Pinned to `1.0` on [sizeMismatch].
  double get diffFraction =>
      sizeMismatch ? 1.0 : (pixels > 0 ? diffPixels / pixels : 0.0);

  /// Compares two RGBA8888 buffers on their RGB channels (alpha ignored). A pixel counts as
  /// "different" when any of R/G/B differs by more than [threshold] (default 2, to absorb
  /// benign rounding). Returns a 255-sentinel diff ([sizeMismatch] true) when sizes
  /// mismatch or are empty — never a passable all-zero one.
  static FrameDiff compare(Uint8List a, Uint8List b, {int threshold = 2}) {
    final n = a.length <= b.length ? a.length : b.length;
    final pixels = n ~/ 4;
    if (pixels == 0 || a.length != b.length) {
      return FrameDiff(
        maxDelta: 255,
        meanDelta: 255,
        pixels: 0,
        diffPixels: 0,
        threshold: threshold,
        sizeMismatch: true,
      );
    }
    var maxDelta = 0;
    var sum = 0; // sum of abs channel deltas over RGB
    var diffPixels = 0;
    for (var p = 0; p < pixels; p++) {
      final i = p * 4;
      final dr = (a[i] - b[i]).abs();
      final dg = (a[i + 1] - b[i + 1]).abs();
      final db = (a[i + 2] - b[i + 2]).abs();
      sum += dr + dg + db;
      final m = dr > dg ? (dr > db ? dr : db) : (dg > db ? dg : db);
      if (m > maxDelta) maxDelta = m;
      if (m > threshold) diffPixels++;
    }
    return FrameDiff(
      maxDelta: maxDelta,
      meanDelta: sum / (pixels * 3),
      pixels: pixels,
      diffPixels: diffPixels,
      threshold: threshold,
    );
  }

  @override
  String toString() => 'FrameDiff(maxDelta: $maxDelta, '
      'meanDelta: ${meanDelta.toStringAsFixed(2)}, '
      'diff: $diffPixels/$pixels (${(diffFraction * 100).toStringAsFixed(2)}% '
      '> $threshold)${sizeMismatch ? ', SIZE MISMATCH' : ''})';
}
