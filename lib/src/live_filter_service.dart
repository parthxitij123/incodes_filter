import 'dart:async';

import 'package:flutter/foundation.dart' show ValueNotifier, kDebugMode, kReleaseMode;

import 'package:flutter_webrtc/flutter_webrtc.dart' show MediaStreamTrack;

import 'engine/filter_engine.dart';
import 'license/watermark_orientation.dart';
import 'live_filter_logger.dart';
import 'live_filter_provider.dart';

/// Provider-independent live filter service.
///
/// The package edits frames IN PLACE on the flutter_webrtc camera track, before the
/// encoder, so whatever the provider publishes is already filtered (remote viewers
/// receive the filtered stream, no local filtering on their side is needed).
/// The app selects its RTC provider with [setProvider]; the provider only hands over
/// its published track through a [LiveFilterAdapter].
///
/// - Attach / release run on a serial queue (no interleaving on rapid switching or dispose).
/// - Filter changes are coalesced: only the latest selection is applied, so slider drags
///   or fast taps can never build a backlog.
/// - Any failure leaves the stream untouched (passthrough).
class LiveFilterService {
  LiveFilterService._();

  /// The single service instance.
  static final LiveFilterService instance = LiveFilterService._();

  LiveFilterAdapter _adapter = LiveFilterAdapter.forProvider(LiveFilterProvider.liveKit);

  static const double _prewarmIntensity = 0.02;
  static const int _prewarmFrames = 20;
  static const Duration _prewarmDelay = Duration(seconds: 2); // let the publish / first frames settle first
  static const int _prewarmMaxMs = 12000; // face model + makeup shaders alone took ~6s on a Pixel 3

  VideoEffectsProcessor? _processor;
  MediaStreamTrack? _track;
  Future<void> _queue = Future.value();
  Future<void>? _applyFuture;
  int _generation = 0;

  /// Complete effect configuration (filter, skin, retouch, makeup, accessories). Survives camera restarts.
  EffectsState config = const EffectsState();

  /// Preset highlighted in the filter sheet (UI selection only; the effects themselves live in [config]).
  String? selectedPresetKey;

  /// The selected LUT filter key (null = no filter).
  String? get filterKey => config.filterKey;

  /// Strength of the selected LUT filter (0..1).
  double get filterIntensity => config.filterIntensity;

  /// The adapter of the active provider (see [setProvider]).
  LiveFilterAdapter get adapter => _adapter;

  /// The active RTC provider (default: [LiveFilterProvider.liveKit]).
  LiveFilterProvider get provider => _adapter.provider;

  /// Select the RTC SDK that publishes the host camera. Call it before the live starts
  /// (before [onSyncTrack] or `LiveFilterCameraBridge.start`), and again if the app
  /// switches SDK at runtime.
  ///
  /// [trackGetter] is required for [LiveFilterProvider.liveKit]: it returns the camera
  /// track LiveKit currently publishes, e.g.
  /// `() => LiveKitServices.instance.localVideoTrack?.mediaStreamTrack`.
  /// Agora and ZEGO ignore it (their track comes from `LiveFilterCameraBridge`).
  void setProvider(LiveFilterProvider provider, {LiveFilterTrackGetter? trackGetter}) {
    assert(provider != LiveFilterProvider.liveKit || trackGetter != null, "LiveFilterProvider.liveKit needs a trackGetter");
    _adapter = LiveFilterAdapter.forProvider(provider, trackGetter: trackGetter);
  }

  /// Whether the active RTC provider can publish filtered frames.
  bool get isAvailable => adapter.isSupported;

  /// True once the native pipeline is running on the published track.
  bool get isReady => readyListenable.value;

  /// Changes to `true` when the pipeline becomes ready and back to `false` when it is released.
  /// Use it to rebuild a UI that shows a "starting" hint (the filter sheet does).
  final ValueNotifier<bool> readyListenable = ValueNotifier<bool>(false);

  /// The processor attached to the published track, or null when nothing is attached.
  ///
  /// Read-only use: `perfStats()`, `faceTracked`, `degradeLevel`, `deviceTier`, `poseLandmarks()`.
  /// Change effects through [update] / [setFilter] / [applyPreset] instead, so the
  /// configuration survives camera restarts.
  VideoEffectsProcessor? get processor => _processor;

  Future<void> _enqueue(Future<void> Function() task, String name) {
    final next = _queue.then((_) => task()).catchError((Object e, StackTrace st) {
      LiveFilterLogger.log("🔴 LIVE FILTER => $name Error => $e");
    });
    _queue = next;
    return next;
  }

  /// Attach to the track the active provider currently publishes. Call after the host
  /// publishes / re-publishes the camera (start, camera restart, co-host join).
  Future<void> onSyncTrack() {
    final track = adapter.publishedTrack;
    if (track == null) return onDetach();
    return _onAttach(track);
  }

  Future<void> _onAttach(MediaStreamTrack track) {
    final gen = _generation;
    return _enqueue(() async {
      if (gen != _generation) return; // disposed while waiting
      final isFront = track.id == _switchedTrackId ? _switchedToFront : adapter.isFrontCamera(track);
      await setWatermarkMirrored(isFront); // before the first frames of a new track
      if (_processor != null && _track?.id == track.id) return; // same track, already attached

      await _release();

      final processor = VideoEffectsProcessor.create();
      try {
        await processor.init(VideoProcessorOptions(track: track));
      } catch (e) {
        processor.dispose();
        rethrow;
      }
      if (gen != _generation) {
        await processor.destroy();
        processor.dispose();
        return;
      }
      _processor = processor;
      readyListenable.value = processor.isSupported;
      _track = track;
      _startPerfLog(processor);

      // Face tracking mode: auto (0). The frame-exact TFLite mesh runs in-frame (landmarks come from the frame being
      // drawn, so no lag) and the engine latches itself to the async path if it measures over budget. The MediaPipe
      // landmarker used by that async path is now built off the camera thread, so a mode flip can no longer freeze the
      // stream (the old reason this was forced to async: a ~7.5s rebuild on the camera thread on a Pixel 3).
      try {
        await processor.setDebugTunables({"syncFace": 0.0});
        if (kDebugMode) await processor.setDebugFlags({"debugLatency": true}); // tracking-latency log lines (debug builds only)
      } catch (e) {
        LiveFilterLogger.log("🔴 LIVE FILTER => Tracking mode Error => $e");
      }

      await _push(processor);
      await adapter.onProcessorAttached();
      LiveFilterLogger.log("🟡 LIVE FILTER => Attach Success => ${adapter.name} => supported => ${processor.isSupported}");

      _schedulePrewarm(processor, gen);
    }, "Attach");
  }

  String? _switchedTrackId;
  bool _switchedToFront = true;

  /// Call after switching the camera on the SAME track yourself (`Helper.switchCamera`), with the value it returns.
  /// Not needed when the switch creates a new track (then call [onSyncTrack]) or goes through
  /// `LiveFilterCameraBridge.switchCamera`. Only the watermark's orientation depends on it.
  Future<void> setFrontCamera(bool isFront) {
    _switchedTrackId = adapter.publishedTrack?.id;
    _switchedToFront = isFront;
    return setWatermarkMirrored(isFront);
  }

  VideoEffectsProcessor? _prewarmed;

  /// Load the face model / makeup shaders ahead of the first face effect. The cost is a multi-second stall of the
  /// camera thread, so it must never happen while the host interacts with the filter sheet (that froze / shrank the
  /// preview). It runs once per attach, shortly after the stream is up, while the host is not yet using the sheet.
  void _schedulePrewarm(VideoEffectsProcessor processor, int gen) {
    if (identical(_prewarmed, processor)) return;
    _prewarmed = processor;
    unawaited(
      Future<void>.delayed(_prewarmDelay, () async {
        if (gen != _generation || !identical(_processor, processor)) return; // track changed / live ended
        await _prewarm(processor, gen); // not queued: filter changes made meanwhile must not wait for it
      }),
    );
  }

  /// Kept for callers that want to make sure the pipeline is warm; a no-op when it already was (or is) scheduled.
  void prewarm() {
    final processor = _processor;
    if (processor != null) _schedulePrewarm(processor, _generation);
  }

  /// The package builds its pipeline lazily on the first filtered frame (LUT decode + cube build, pixel buffers,
  /// JIT, passthrough -> CPU path switch), all while the camera thread is busy with that frame. Doing it here, right
  /// after the camera starts and before the host picks a filter, moves that cost off the first user-visible apply.
  /// A 2% LUT runs for a few real frames (capped by time), then the real configuration is restored. It is a warm-up
  /// state ([EffectsState.warmup]): those frames are computed but the untouched camera frame is what goes out.
  Future<void> _prewarm(VideoEffectsProcessor processor, int gen) async {
    if (!processor.isSupported || hasEffects || VideoEffectsFilters.all.isEmpty) return;
    final watch = Stopwatch()..start();
    try {
      await processor.perfStats(reset: true);
      await processor.apply(
        EffectsState(
          enabled: true,
          warmup: true,
          filterKey: VideoEffectsFilters.all.first.key,
          filterIntensity: _prewarmIntensity,
          smoothing: _prewarmIntensity, // loads the face-landmark model (GPU delegate)
          lipstick: "#CC2244", // compiles the makeup shaders
          lipstickOpacity: _prewarmIntensity,
        ),
      );

      EffectsPerfStats? stats;
      while (watch.elapsedMilliseconds < _prewarmMaxMs && gen == _generation && identical(_processor, processor)) {
        await Future<void>.delayed(const Duration(milliseconds: 150));
        stats = await processor.perfStats();
        if ((stats?.frames ?? 0) >= _prewarmFrames) break;
      }
      LiveFilterLogger.log(
        "🟡 LIVE FILTER => Prewarm ${watch.elapsedMilliseconds}ms => frames => ${stats?.frames} mean => ${stats?.meanMs.toStringAsFixed(1)}ms p95 => ${stats?.p95Ms.toStringAsFixed(1)}ms max => ${stats?.maxMs.toStringAsFixed(1)}ms",
      );
    } catch (e) {
      LiveFilterLogger.log("🔴 LIVE FILTER => Prewarm Error => $e");
    } finally {
      // Restore whatever the host selected meanwhile (or "no filter"); identical states are not re-sent.
      unawaited(
        _enqueue(() async {
          if (gen == _generation && identical(_processor, processor)) await _push(processor);
        }, "PrewarmEnd"),
      );
    }
  }

  /// Change any part of the configuration, e.g. `update((s) => s.copyWith(smoothing: 0.5))`.
  /// Rapid calls are coalesced so only the latest configuration is pushed to native.
  Future<void> update(EffectsState Function(EffectsState current) change) {
    config = change(config);
    return _applyFuture ??= _enqueue(() async {
      _applyFuture = null; // later calls schedule a fresh push of the latest configuration
      final processor = _processor;
      if (processor != null) {
        final watch = Stopwatch()..start();
        await _push(processor);
        LiveFilterLogger.log("🟡 LIVE FILTER => Apply took ${watch.elapsedMilliseconds}ms => filter => ${config.filterKey}");
      }
    }, "Update");
  }

  /// Select a filter (null = original camera output) and/or its intensity.
  Future<void> setFilter(String? key, {double? intensity}) =>
      update((s) => s.copyWith(filterKey: key, filterIntensity: intensity ?? s.filterIntensity));

  /// Change only the strength of the selected LUT filter (`0..1`).
  Future<void> setIntensity(double value) => update((s) => s.copyWith(filterIntensity: value));

  /// Apply a one-tap full look from [VideoEffectsPresets.all] (null clears every
  /// preset-owned field). Accessories and background effects are kept.
  /// Also sets [selectedPresetKey].
  Future<void> applyPreset(FilterPreset? preset) {
    selectedPresetKey = preset?.key;
    return update((s) => VideoEffectsPresets.applyTo(s, preset));
  }

  /// Apply a coordinated makeup look from [VideoEffectsMakeup.looks] (null clears all makeup).
  Future<void> applyMakeupLook(MakeupLook? look) => update((s) => VideoEffectsMakeup.applyLook(s, look));

  /// Remove every effect and return to the original camera output.
  Future<void> reset() {
    selectedPresetKey = null;
    return update((_) => const EffectsState());
  }

  /// True when any effect is active (otherwise the native pipeline is bypassed).
  bool get hasEffects => config.copyWith(enabled: false) != const EffectsState();

  Future<void> _push(VideoEffectsProcessor processor) => processor.apply(config.copyWith(enabled: hasEffects));

  Timer? _perfTimer;

  /// Debug only: per-window frame-time telemetry so stutter can be read from the log.
  void _startPerfLog(VideoEffectsProcessor processor) {
    _perfTimer?.cancel();
    if (kReleaseMode) return;
    _perfTimer = Timer.periodic(const Duration(seconds: 3), (_) async {
      if (!identical(_processor, processor)) return;
      try {
        final s = await processor.perfStats(reset: true);
        if (s == null) return;
        LiveFilterLogger.log(
          "🟡 LIVE PERF => frames ${s.frames} (~${(s.frames / 3).toStringAsFixed(1)}fps) mean ${s.meanMs.toStringAsFixed(1)} p95 ${s.p95Ms.toStringAsFixed(1)} winMax ${s.windowMaxMs.toStringAsFixed(1)} over33 ${s.overFrame} level ${s.levelFrames} tier ${s.tier} stage ${s.stageMs.map((k, v) => MapEntry(k, v.toStringAsFixed(1)))}",
        );
      } catch (_) {}
    });
  }

  Future<void> _release() async {
    _perfTimer?.cancel();
    final processor = _processor;
    _processor = null;
    readyListenable.value = false;
    _track = null;
    if (processor == null) return;
    try {
      await processor.destroy();
    } catch (e) {
      LiveFilterLogger.log("🔴 LIVE FILTER => Release Error => $e");
    }
    processor.dispose();
  }

  /// The published track is going away (stopped / screen share / co-host leave).
  /// The selected filter is kept and re-applied on the next [onSyncTrack].
  Future<void> onDetach() => _enqueue(_release, "Detach");

  /// Live ended: release native sessions and reset to "no filter" for the next live.
  Future<void> onDispose() {
    _generation++;
    config = const EffectsState();
    selectedPresetKey = null;
    return _enqueue(_release, "Dispose");
  }
}
