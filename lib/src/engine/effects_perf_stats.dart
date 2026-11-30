import 'package:flutter/foundation.dart';

/// An immutable snapshot of the native frame-budget telemetry (Phase 5.1).
///
/// The native pipeline (Android pure-CPU `EffectsVideoProcessor`, iOS CoreImage
/// `LutVideoProcessor`) times every processed frame on the capture thread and
/// accumulates a 1 ms histogram plus a handful of counters. Pull a snapshot with
/// [VideoEffectsProcessor.perfStats] to gate the **Phase 5.2** decision (revive a
/// GPU/SIMD grade path vs keep the pure-CPU Android path) on real device numbers
/// instead of a guess.
///
/// How to read it:
///  - [overBudgetRate] — fraction of frames slower than [budgetMs] (the degrade
///    trigger, ~22 ms). A persistently high rate on a mid/low [tier] device is the
///    "routinely over budget" signal the plan gates 5.2 on.
///  - [overFrameRate] / [p95Ms] / [maxMs] — frames slower than [frameMs]
///    (the 30 fps deadline, ~33.3 ms) actually drop; p95/max show the tail.
///  - [levelFrames] — frames spent at each *effective* degrade level `0..4`
///    (`0` = full quality). Time at level ≥ 1 = visible quality shedding.
///  - [raiseEvents] / [lowerEvents] — how often the adaptive ladder moved.
///
/// On Android these are CPU-grade times; on iOS they are the GPU (CoreImage)
/// baseline the Android CPU path should be compared against on the same device class.
@immutable
class EffectsPerfStats {
  /// Creates a stats snapshot (normally built by [EffectsPerfStats.fromMap]).
  const EffectsPerfStats({
    required this.frames,
    required this.overBudget,
    required this.overFrame,
    required this.raiseEvents,
    required this.lowerEvents,
    required this.levelFrames,
    required this.meanMs,
    required this.maxMs,
    required this.windowMaxMs,
    required this.p50Ms,
    required this.p95Ms,
    required this.p99Ms,
    required this.binMs,
    required this.bins,
    required this.tier,
    required this.budgetMs,
    required this.frameMs,
    this.renderMeanMs = 0.0,
    this.renderP95Ms = 0.0,
    this.syncMeanMs = 0.0,
    this.textureFrames = 0,
    this.textureImplFrames = 0,
    this.oesFrames = 0,
    this.gpuEligibleFrames = 0,
    this.readbackMeanMs = 0.0,
    this.overflowFrames = 0,
    this.stageMs = const <String, double>{},
  });

  /// Total frames timed since the last reset.
  final int frames;

  /// Frames slower than [budgetMs] (the adaptive-degrade trigger).
  final int overBudget;

  /// Frames slower than [frameMs] (the 30 fps deadline — these actually dropped).
  final int overFrame;

  /// Times the degrade level was raised (the trigger fired).
  final int raiseEvents;

  /// Times the degrade level eased back down (recovered).
  final int lowerEvents;

  /// Frames spent at each *effective* degrade level, index `0..4`
  /// (`0` = full quality, `4` = max shedding).
  final List<int> levelFrames;

  /// Mean frame time (ms).
  final double meanMs;

  /// Worst single frame time (ms) **since the session started**, tracked exactly.
  ///
  /// Only cleared when the snapshot is taken with `reset: true`, which is NOT the
  /// default — so with the default polling this value is fixed by the session's
  /// cold start (first frame: camera open, GL context, model load) and then never
  /// moves. Reading it window after window and seeing the same number does not
  /// mean the stall recurs; it means nothing cleared it. For a per-window figure
  /// use [windowMaxMs], which clears on every read.
  final double maxMs;

  /// Worst single frame time (ms) **since the previous snapshot** — a true
  /// per-window maximum, cleared on every read regardless of `reset`.
  final double windowMaxMs;

  /// Median frame time (ms), from the histogram.
  final double p50Ms;

  /// 95th-percentile frame time (ms), from the histogram.
  final double p95Ms;

  /// 99th-percentile frame time (ms), from the histogram.
  final double p99Ms;

  /// Histogram bin width (ms) — `1.0` (one bin per millisecond).
  final double binMs;

  /// Raw frame-time histogram: `bins[i]` = frames in `[i*binMs, (i+1)*binMs)`,
  /// the last bin being the `>= (length-1)*binMs` overflow. Lets a debug overlay
  /// recompute any quantile / draw a chart.
  final List<int> bins;

  /// Static device performance tier (3.3): `0` Budget .. `3` Flagship.
  final int tier;

  /// The degrade-trigger threshold (ms) the native side used. Since the (H.b)
  /// fps-relative budgets this is DYNAMIC — `frameMs * (22 / 33.3)`, scaled by the
  /// measured capture cadence (~22 at 30 fps).
  final double budgetMs;

  /// The frame deadline (ms) the native side used. Since the (H.b) fps-relative
  /// budgets this is the measured capture interval EMA clamped to 16.6..50 ms
  /// (~33.3 at 30 fps).
  final double frameMs;

  /// (H.a) Mean SHEDDABLE render time (ms) — the composed wall time minus in-frame
  /// sync landmark inference. The decontaminated §9 5.2 go/no-go signal. `0.0` on
  /// older natives that don't emit the split.
  final double renderMeanMs;

  /// (H.a) 95th-percentile sheddable render time (ms). `0.0` on older natives.
  final double renderP95Ms;

  /// (H.a) Mean in-frame sync landmark-inference time (ms; 0 when async mode is
  /// active). `0.0` on older natives.
  final double syncMeanMs;

  /// (5.2) Frames whose camera buffer arrived as a GPU texture rather than pixels.
  ///
  /// This is the gate on moving the colour grade to the GPU. The grade is ~90% of the
  /// frame cost, and most of that is not arithmetic — it is `toI420()`, a GPU→CPU
  /// readback of a frame the GPU already holds. A GL grade removes the readback, the
  /// YUV decode and the re-encode together, but only for frames that arrive as
  /// textures. `0` here means the port cannot help this pipeline at all.
  final int textureFrames;

  /// (5.2) Of those, frames that also carry the GL handler and YUV converter — i.e.
  /// frames a graded texture can be handed back in place of. Below [textureFrames]
  /// means the frame is a texture but not one this pipeline can round-trip.
  final int textureImplFrames;

  /// (5.2) Of those, frames on an OES external texture (the normal camera path).
  final int oesFrames;

  /// (5.2) Texture frames whose work is COLOUR ONLY — what a GL grade covers today.
  ///
  /// ⚠️ This is NOT "the GPU path is available". Availability is [textureImplFrames];
  /// this counter says how many frames happened to need nothing but the colour chain.
  /// The moment a face-drawn effect switches on — makeup, teeth, eyes, accessories,
  /// reshape, background blur — the frame needs the CPU overlay pass and stops counting
  /// here, even though the texture is still perfectly available.
  ///
  /// So this counter going flat mid-session means the user turned a face effect ON, not
  /// that anything degraded or broke. A customer team read a flat line as the GPU path
  /// becoming unavailable, which is a fair reading of the name and the reason this
  /// warning exists.
  final int gpuEligibleFrames;

  /// Frames that landed in the histogram's final (overflow) bin.
  ///
  /// Read this BEFORE any percentile. When it is a large share of [frames], every
  /// percentile at or above that share is pinned to the top bin and means nothing —
  /// which is how p50, p95 and p99 once all reported an identical 64.5 ms on a device
  /// whose mean frame time was 110 ms. The histogram now reaches 254 ms, but a slow
  /// enough device can still saturate it, and a measurement that can lie silently is
  /// worse than one that cannot measure at all.
  final int overflowFrames;

  /// Share of frames beyond the histogram's range (`0.0..1.0`). Percentiles above
  /// `1 - overflowRate` are meaningless.
  double get overflowRate => frames > 0 ? overflowFrames / frames : 0.0;

  /// (5.2) Mean `toI420()` wall time (ms): what skipping the readback would save on
  /// an average frame. Read it against [meanMs] — that ratio is the size of the prize.
  final double readbackMeanMs;

  /// (H.c) Per-stage EMA timings (ms), e.g. Android `decode/detectFill/grade/overlay/
  /// blur/post/encode`, iOS `detectFill/graphBuild/render/overlay/encode` (CoreImage is
  /// lazy — `render` carries the GPU wait). Empty on older natives.
  final Map<String, double> stageMs;

  /// (5.2) Fraction of the average frame spent in the GPU→CPU readback alone.
  double get readbackShare => meanMs > 0 ? readbackMeanMs / meanMs : 0.0;

  /// Fraction of frames slower than [budgetMs] (`0.0..1.0`). The primary 5.2 signal.
  double get overBudgetRate => frames > 0 ? overBudget / frames : 0.0;

  /// Fraction of frames slower than [frameMs] — i.e. frames that actually dropped.
  double get overFrameRate => frames > 0 ? overFrame / frames : 0.0;

  /// Builds a snapshot from the native channel map; returns null for a null/empty map
  /// (unsupported platform or no active session).
  static EffectsPerfStats? fromMap(Map<String, dynamic>? m) {
    if (m == null || m.isEmpty) return null;
    double d(Object? v) => (v as num?)?.toDouble() ?? 0.0;
    int i(Object? v) => (v as num?)?.toInt() ?? 0;
    List<int> il(Object? v) =>
        (v as List?)?.map((e) => (e as num).toInt()).toList(growable: false) ??
        const <int>[];
    return EffectsPerfStats(
      frames: i(m['frames']),
      overBudget: i(m['overBudget']),
      overFrame: i(m['overFrame']),
      raiseEvents: i(m['raiseEvents']),
      lowerEvents: i(m['lowerEvents']),
      levelFrames: il(m['levelFrames']),
      meanMs: d(m['meanMs']),
      maxMs: d(m['maxMs']),
      windowMaxMs: d(m['windowMaxMs']),
      p50Ms: d(m['p50Ms']),
      p95Ms: d(m['p95Ms']),
      p99Ms: d(m['p99Ms']),
      binMs: m['binMs'] == null ? 1.0 : d(m['binMs']),
      bins: il(m['bins']),
      tier: m['tier'] == null ? 3 : i(m['tier']),
      budgetMs: m['budgetMs'] == null ? 22.0 : d(m['budgetMs']),
      frameMs: m['frameMs'] == null ? 1000.0 / 30.0 : d(m['frameMs']),
      // (H.a/H.c) nullable-safe: an older native simply doesn't emit these keys.
      renderMeanMs: d(m['renderMeanMs']),
      renderP95Ms: d(m['renderP95Ms']),
      syncMeanMs: d(m['syncMeanMs']),
      textureFrames: i(m['textureFrames'] ?? 0),
      textureImplFrames: i(m['textureImplFrames'] ?? 0),
      oesFrames: i(m['oesFrames'] ?? 0),
      gpuEligibleFrames: i(m['gpuEligibleFrames'] ?? 0),
      readbackMeanMs: d(m['readbackMeanMs']),
      overflowFrames: i(m['overflowFrames'] ?? 0),
      stageMs: (m['stageMs'] as Map?)
              ?.map((k, v) => MapEntry(k.toString(), (v as num?)?.toDouble() ?? 0.0)) ??
          const <String, double>{},
    );
  }

  @override
  String toString() => 'EffectsPerfStats(frames: $frames, tier: $tier, '
      'overBudget: ${(overBudgetRate * 100).toStringAsFixed(1)}% '
      '(>${budgetMs.toStringAsFixed(0)}ms), '
      'overFrame: ${(overFrameRate * 100).toStringAsFixed(1)}% '
      '(>${frameMs.toStringAsFixed(0)}ms), '
      'mean: ${meanMs.toStringAsFixed(1)}ms, p50: ${p50Ms.toStringAsFixed(1)}ms, '
      'p95: ${p95Ms.toStringAsFixed(1)}ms, p99: ${p99Ms.toStringAsFixed(1)}ms, '
      'max: ${maxMs.toStringAsFixed(1)}ms (session), '
      'windowMax: ${windowMaxMs.toStringAsFixed(1)}ms, raises: $raiseEvents, '
      'levelFrames: $levelFrames, '
      'renderMean: ${renderMeanMs.toStringAsFixed(1)}ms, '
      'renderP95: ${renderP95Ms.toStringAsFixed(1)}ms, '
      'syncMean: ${syncMeanMs.toStringAsFixed(2)}ms, '
      'texture: $textureFrames/$frames (impl $textureImplFrames, oes $oesFrames, '
      'gpuEligible $gpuEligibleFrames), '
      'readbackMean: ${readbackMeanMs.toStringAsFixed(1)}ms '
      '(${(readbackShare * 100).toStringAsFixed(0)}% of the frame), '
      'stageMs: ${stageMs.map((k, v) => MapEntry(k, v.toStringAsFixed(1)))})';
}
