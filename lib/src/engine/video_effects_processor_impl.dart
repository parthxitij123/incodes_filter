import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_webrtc/flutter_webrtc.dart' as rtc;

import 'effects_perf_stats.dart';
import 'effects_state.dart';
import 'effects_test_frame.dart';
import 'pose_frame.dart';
import 'live_filter_assets.dart';
import 'video_effects_filters.dart';
import 'video_effects_platform.dart';
import 'video_effects_presets.dart';
import 'video_effects_processor.dart';

/// Default [VideoEffectsProcessor] implementation.
///
/// Lifecycle is driven by the media engine's `LocalTrack.setProcessor` / `restartTrack` /
/// `stopProcessor` (see utd_media_client `local.dart`):
/// `init` → (camera switch) `restart` → `destroy`. Because the media engine *destroys*
/// the processor on every `restartTrack`, callers should build a FRESH instance
/// per capture (the kit holds a `buildVideoProcessor` factory, not a singleton).
class VideoEffectsProcessorImpl extends VideoEffectsProcessor {
  /// Creates a processor. Prefer [VideoEffectsProcessor.create].
  VideoEffectsProcessorImpl({
    EffectsState initial = const EffectsState(),
    bool entitled = true,
  })  : _entitled = entitled, // ignore: prefer_initializing_formals
        _state = ValueNotifier<EffectsState>(initial);

  final VideoEffectsPlatform _platform = VideoEffectsPlatform();
  final ValueNotifier<EffectsState> _state;

  // Trusted (server-resolved) entitlement for THIS platform. When false the
  // processor is a forced passthrough: no native session is attached and no
  // effect is ever pushed to native, regardless of how the setters are called.
  final bool _entitled;

  int? _sessionId;
  bool _supported = false;
  // Set once in dispose(): guards the async init() tail from writing disposed
  // ValueNotifiers (a teardown can race an in-flight attach) and makes dispose idempotent.
  bool _disposed = false;
  // Bumped by every destroy(). init() snapshots it at entry and aborts after
  // each await if it moved: destroy() nulls _sessionId — exactly the attach
  // loop's continue condition — so without this a destroy() landing mid-loop
  // would be undone by a late retry re-attaching an orphaned session.
  int _teardownGen = 0;
  rtc.MediaStreamTrack? _processedTrack;

  // Native-reported frame-budget status (3.1). Updated from the status EventChannel,
  // filtered to this session's id.
  final ValueNotifier<bool> _budgetExceeded = ValueNotifier<bool>(false);
  final ValueNotifier<int> _degradeLevel = ValueNotifier<int>(0);

  /// Whether the pipeline is currently getting a face to draw on.
  ///
  /// EVERY face effect — smoothing, teeth whitening, eye brightening, makeup, reshape —
  /// is behind one gate: a face snapshot must exist for this frame. When that gate
  /// closes the entire beauty section silently does nothing while its sliders keep
  /// moving, which was reported twice as "the effects are half working" and read both
  /// times by the user as their own mistake.
  ///
  /// Starts `true` so a sheet opened before the first frame does not flash a warning.
  final ValueNotifier<bool> _faceTracked = ValueNotifier<bool>(true);

  /// Age in ms of the snapshot at the last draw; `-1` when nothing was drawn.
  ///
  /// Separates "no face at all" from "a face, but from a second ago" — two failures that
  /// look identical on screen and are fixed in completely different places.
  final ValueNotifier<int> _landmarkAgeMs = ValueNotifier<int>(-1);
  // Static device tier reported by native at attach (3.3); 3 = Flagship (no restriction)
  // until proven otherwise / on unsupported platforms.
  final ValueNotifier<int> _deviceTier = ValueNotifier<int>(3);
  StreamSubscription<Map<String, dynamic>>? _statusSub;

  @override
  String get name => 'utd-video-effects';

  @override
  ValueListenable<EffectsState> get state => _state;

  @override
  bool get isSupported => _supported;

  @override
  bool get entitled => _entitled;

  @override
  ValueListenable<bool> get budgetExceeded => _budgetExceeded;

  @override
  ValueListenable<int> get degradeLevel => _degradeLevel;

  @override
  ValueListenable<int> get deviceTier => _deviceTier;

  @override
  ValueListenable<bool> get faceTracked => _faceTracked;

  @override
  ValueListenable<int> get landmarkAgeMs => _landmarkAgeMs;

  @override
  rtc.MediaStreamTrack? get processedTrack => _processedTrack;

  @override
  Future<EffectsPerfStats?> perfStats({bool reset = false}) async {
    final id = _sessionId;
    if (!_supported || id == null) return null;
    return EffectsPerfStats.fromMap(
      await _platform.getPerfStats(sessionId: id, reset: reset),
    );
  }

  @override
  Future<EffectsTestFrame?> renderTestFrame(
    Uint8List rgba, {
    required int width,
    required int height,
    List<double>? faceLandmarks,
  }) async {
    final id = _sessionId;
    if (!_supported || id == null) return null;
    final r = await _platform.renderTestFrame(
      sessionId: id,
      rgba: rgba,
      width: width,
      height: height,
      faceLandmarks: faceLandmarks,
    );
    if (r == null) return null;
    return EffectsTestFrame(rgba: r.rgba, width: r.width, height: r.height);
  }

  @override
  Future<void> init(VideoProcessorOptions options) async {
    // IN-PLACE model (see NATIVE.md): we never produce a separate processed
    // track. Native registers an ExternalVideoFrameProcessing on the SAME
    // underlying flutter_webrtc track (found by id) and edits frames at the
    // shared VideoSource, so both the local preview and the encoder see the
    // effect. [processedTrack] therefore stays null by design — the media engine keeps
    // the original LocalVideoTrack published.
    //
    // the media engine re-runs init() on the SAME processor instance after a
    // restartTrack (camera flip / reconnect) with the NEW track id, so this
    // re-attaches to the new track automatically; destroy() detaches the old.
    //
    // A teardown (dispose()/destroy()) can land during ANY await below — the
    // attach retry loop alone is a ~1.5 s window. Snapshot the generation and
    // re-check after every await so a torn-down init never subscribes, writes
    // disposed notifiers, or stores an orphaned native session.
    final gen = _teardownGen;
    bool tornDown() => _disposed || _teardownGen != gen;
    _supported = !kIsWeb && await _platform.isSupported();
    if (tornDown()) return;
    if (!_supported) {
      // Web / unsupported → safe passthrough (original frames flow untouched).
      debugPrint(
          '[UtdVideoFx] init: isSupported=false (web or MissingPluginException) '
          '→ passthrough, native effects NOT running');
      _processedTrack = null;
      return;
    }
    if (!_entitled) {
      // Not activated/paid for this platform → forced passthrough. Deliberately do
      // NOT attach a native session, so zero pixel work runs (stronger than only
      // gating the setters). The trusted claim comes from the signed token (see
      // VideoEffectsProcessor.create). Re-creating with entitled:true re-enables.
      debugPrint('[UtdVideoFx] init: entitled=false → passthrough, native effects NOT running');
      _processedTrack = null;
      return;
    }
    // Subscribe once to native budget-status pushes; filter to the active session
    // (the broadcast stream is shared, and the sessionId changes on camera flip).
    _statusSub ??= _platform.statusEvents().listen((m) {
      if (_disposed) return; // notifiers below are disposed with us
      if ((m['sessionId'] as num?)?.toInt() != _sessionId) return;
      // Two kinds of push share this channel; each message carries only its own keys.
      final tracking = m['tracking'] as bool?;
      if (tracking != null) {
        _faceTracked.value = tracking;
        _landmarkAgeMs.value = (m['landmarkAgeMs'] as num?)?.toInt() ?? -1;
        return;
      }
      _degradeLevel.value = (m['level'] as num?)?.toInt() ?? 0;
      _budgetExceeded.value = (m['exceeded'] as bool?) ?? (_degradeLevel.value > 0);
    });
    // A stale session can survive when the media engine re-inits this instance against a
    // new track without having called destroy() (this instance is reused across
    // captures) — detach it first or the attach loop below would be skipped.
    final stale = _sessionId;
    if (stale != null) {
      _sessionId = null;
      await _platform.detach(sessionId: stale);
      if (tornDown()) return;
    }
    // flutter_webrtc registers the native LocalTrack during getUserMedia, but
    // the media engine calls processor.init in the same microtask burst — retry briefly
    // so a registration race doesn't silently leave the session in passthrough.
    final trackId = options.track.id ?? '';
    for (var attempt = 0; attempt < 5 && _sessionId == null; attempt++) {
      if (attempt > 0) {
        await Future<void>.delayed(const Duration(milliseconds: 300));
        if (tornDown()) return;
      }
      final attachState = _state.value;
      final res = await _platform.attach(
        trackId: trackId,
        state: _nativeState(attachState),
      );
      if (tornDown()) {
        // Attach won the race against teardown: release the session immediately
        // instead of storing it — nobody is left to detach it, and the native
        // pipeline would keep MediaPipe models/buffers alive for the track's life.
        if (res != null) await _platform.detach(sessionId: res.sessionId);
        return;
      }
      if (res != null) {
        _sessionId = res.sessionId;
        _deviceTier.value = res.tier; // static device tier (3.3)
        // attach carried [attachState]; a setter that ran during the await had
        // no session to push to, so deliver the newer state now (52).
        _pushedState = attachState;
        if (_state.value != attachState) _pumpPush();
      }
    }
    debugPrint(
        '[UtdVideoFx] init: trackId=${options.track.id} supported=$_supported '
        'sessionId=$_sessionId  (null sessionId ⇒ native attach failed ⇒ passthrough)');
    _processedTrack = null; // intentional — in-place editing, not a new track
  }

  @override
  Future<void> restart(VideoProcessorOptions options) async {
    await destroy();
    await init(options);
  }

  @override
  Future<void> destroy() async {
    _teardownGen++; // abort any in-flight init() (it re-checks after each await)
    final id = _sessionId;
    if (id != null) {
      _sessionId = null;
      await _platform.detach(sessionId: id);
    }
    _pushedState = null; // next session starts from the attach-time state (52)
    // Session gone → no degradation to report (the subscription is kept for
    // re-init). the media engine calls destroy() asynchronously from stopProcessor, so
    // it can land AFTER the host already dispose()d us — never write disposed
    // notifiers (debug assert; silent state corruption in release).
    if (!_disposed) {
      _degradeLevel.value = 0;
      _faceTracked.value = true;
      _landmarkAgeMs.value = -1;
      _budgetExceeded.value = false;
    }
    _processedTrack = null;
  }

  // ---------------------------------------------------------------------------
  // Effect controls — update local state + push to the native session (if any).
  // ---------------------------------------------------------------------------

  /// The map [_nativeState] sends to native. Tests use it to check that every
  /// asset key it contains is a bundled file.
  @visibleForTesting
  Map<String, dynamic> nativeStateForTesting(EffectsState s) => _nativeState(s);

  /// State sent to native, with the active filter + skin-tone bundled LUT asset
  /// paths, the accessory PNG paths, and the MediaPipe model asset keys resolved
  /// from the catalogs so the native pipeline can load them.
  Map<String, dynamic> _nativeState(EffectsState s) {
    final tone = VideoEffectsSkinTones.byKey(s.skinColor);
    return {
      ...s.toMap(),
      'filterAsset': VideoEffectsFilters.assetFor(s.filterKey),
      'skinSkinAsset': tone?.skinAsset,
      'skinBgAsset': tone?.bgAsset,
      'skinAmount': tone != null ? s.skinColorIntensity.clamp(0.0, 1.0) : 0.0,
      // Accessory PNG paths (constant catalog paths; native lazy-loads the
      // bitmap the first time the matching toggle turns on).
      'glassesAsset': VideoEffectsAccessories.assetFor('glasses'),
      'crownAsset': VideoEffectsAccessories.assetFor('crown'),
      'catEarsAsset': VideoEffectsAccessories.assetFor('catEars'),
      'sunglassesAsset': VideoEffectsAccessories.assetFor('sunglasses'),
      // 3D model drawn on the GPU path instead of the sprite (native falls back to the
      // sprite if it cannot load or draw it).
      'sunglassesModelAsset': '$kFilterAssetRoot/models3d/sunglasses.glb',
      'crownModelAsset': '$kFilterAssetRoot/models3d/crown.glb',
      'partyHatModelAsset': '$kFilterAssetRoot/models3d/party_hat.glb',
      'flowerCrownAsset': VideoEffectsAccessories.assetFor('flowerCrown'),
      'partyHatAsset': VideoEffectsAccessories.assetFor('partyHat'),
      'bunnyEarsAsset': VideoEffectsAccessories.assetFor('bunnyEars'),
      'mustacheAsset': VideoEffectsAccessories.assetFor('mustache'),
      'haloAsset': VideoEffectsAccessories.assetFor('halo'),
      // MediaPipe model asset keys (native loads lazily, only when a
      // landmark/segmentation effect is active).
      'faceLandmarkerAsset': _faceLandmarkerAsset,
      'faceDetectorTfliteAsset': _faceDetectorTfliteAsset,
      'faceMeshTfliteAsset': _faceMeshTfliteAsset,
      'poseLandmarkerAsset': _poseLandmarkerAsset,
      'segmenterAsset': _segmenterAsset,
      // Multiclass selfie model (3.2): native swaps the segmenter to this when
      // segmentationSkin is on (face-skin region refinement); else uses the small binary.
      'segmenterMulticlassAsset': _segmenterMulticlassAsset,
      // B.2/D canonical-UV mesh-makeup assets (native lazy-loads mesh + the
      // active features' textures; debug grid only for the diagnostics mode).
      'makeupMeshAsset': _makeupMeshAsset,
      'makeupDebugGridAsset': _makeupDebugGridAsset,
      'lipTexFullAsset': '$_makeupDir/lip_full.png',
      'lipTexOmbreAsset': '$_makeupDir/lip_ombre.png',
      'lipTexBlurredAsset': '$_makeupDir/lip_blurred.png',
      'eyeshadowTexAsset': '$_makeupDir/eyeshadow_zones.png',
      'blushTexAsset': '$_makeupDir/blush.png',
      'browTexAsset': '$_makeupDir/brow.png',
      'contourTexAsset': '$_makeupDir/contour.png',
      'highlightTexAsset': '$_makeupDir/highlight.png',
    };
  }

  static const String _makeupDir = '$kFilterAssetRoot/makeup';

  /// B.2 canonical MediaPipe face-mesh data (UV table + aperture-free triangle
  /// list + per-feature subsets; 'UMK1' binary emitted by tool/makeupgen.py).
  static const String _makeupMeshAsset =
      '$kFilterAssetRoot/makeup/mesh_data.bin';

  /// B.3 canonical-UV debug checker texture (on-device mesh shape validation).
  static const String _makeupDebugGridAsset =
      '$kFilterAssetRoot/makeup/debug_grid.png';

  /// Bundled MediaPipe FaceLandmarker task model (eye color / makeup / accessories).
  static const String _faceLandmarkerAsset =
      '$kFilterAssetRoot/models/face_landmarker.task';

  /// The same two graphs `face_landmarker.task` bundles, extracted so they can be
  /// run on the bare TFLite interpreter instead of through the MediaPipe Tasks graph
  /// — which measured 47-72 ms on an Adreno 710 against Google's own 3.6 + 11.4 ms
  /// benchmark of these exact files.
  static const String _faceDetectorTfliteAsset =
      '$kFilterAssetRoot/models/face_detector.tflite';
  static const String _faceMeshTfliteAsset =
      '$kFilterAssetRoot/models/face_landmarks_detector.tflite';

  /// (WS3.2) Bundled MediaPipe PoseLandmarker lite model (~5.8 MB; body-pose
  /// tracking). Native loads it only when poseTracking is on.
  static const String _poseLandmarkerAsset =
      '$kFilterAssetRoot/models/pose_landmarker_lite.task';

  /// Bundled MediaPipe selfie-segmentation model (background blur).
  static const String _segmenterAsset =
      '$kFilterAssetRoot/models/selfie_segmenter.tflite';

  /// Bundled MediaPipe selfie **multiclass** model (3.2 face-skin region). ~16 MB; native
  /// loads it only when segmentationSkin is on.
  static const String _segmenterMulticlassAsset =
      '$kFilterAssetRoot/models/selfie_multiclass.tflite';

  Future<void> _apply(EffectsState next) async {
    if (_disposed) return; // teardown raced a setter — notifiers are gone (51)
    // Always reflect the requested state so UI bound to [state] stays in sync.
    _state.value = next;
    // Forced passthrough when not entitled: never push effects to native (and there
    // is no session anyway, since init() skipped attach). Belt-and-suspenders.
    if (!_entitled) return;
    if (_sessionId == null) return;
    await _pushState();
  }

  // --- (52) Coalesced native pushes -----------------------------------------
  // Slider drags call the setters at pointer-move rate (~60-120 Hz) and every
  // push is a full ~80-key state encode, so: at most ONE setEffects in flight,
  // bursts inside [_kPushThrottle] merge into a single trailing-edge send of
  // the LATEST state, and a state identical to what native already has is
  // never sent at all (EffectsState has full value equality).

  static const Duration _kPushThrottle = Duration(milliseconds: 70);
  Timer? _pushTimer;
  bool _pushing = false;
  // Monotonic: a wall-clock (DateTime) source stalls every push for the skew
  // duration if the system clock steps backwards mid-session.
  final Stopwatch _pushClock = Stopwatch()..start();
  int? _lastPushMs;
  EffectsState? _pushedState; // last state actually delivered to native
  Completer<void>? _pendingPush; // completes when the coalesced send lands

  /// Completes once the caller's state (or a newer one) has reached native, so
  /// awaited setter chains keep their "state is live when the await returns"
  /// semantics (the diagnostics renderTestFrame flows depend on that).
  Future<void> _pushState() {
    final pending = _pendingPush ??= Completer<void>();
    _pumpPush();
    return pending.future;
  }

  void _pumpPush() {
    if (_pushing || _pushTimer != null) return; // the trailing edge delivers
    final since = _lastPushMs == null
        ? _kPushThrottle
        : Duration(milliseconds: _pushClock.elapsedMilliseconds - _lastPushMs!);
    if (since < _kPushThrottle) {
      _pushTimer = Timer(_kPushThrottle - since, () {
        _pushTimer = null;
        if (!_disposed) _pumpPush();
      });
      return;
    }
    final id = _sessionId;
    final next = _state.value;
    final pending = _pendingPush;
    _pendingPush = null;
    if (id == null || next == _pushedState) {
      pending?.complete(); // no-op send suppressed (or session already gone)
      return;
    }
    _pushing = true;
    _lastPushMs = _pushClock.elapsedMilliseconds;
    _pushedState = next;
    _platform
        .setEffects(sessionId: id, state: _nativeState(next))
        .whenComplete(() {
      _pushing = false;
      pending?.complete();
      if (_disposed) {
        _pendingPush?.complete(); // never leave an awaited setter hanging
        _pendingPush = null;
        return;
      }
      if (_pendingPush != null) _pumpPush(); // state moved mid-flight
    });
  }

  @override
  Future<void> apply(EffectsState next) => _apply(next);

  @override
  Future<void> setEnabled(bool enabled) =>
      _apply(_state.value.copyWith(enabled: enabled));

  @override
  Future<void> setSmoothing(double amount) =>
      _apply(_state.value.copyWith(smoothing: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setWhitening(double amount) =>
      _apply(_state.value.copyWith(whitening: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setFilter(String? lutAssetKey, {double intensity = 1.0}) {
    // A typo'd key would silently apply NO grade while state.filterKey still
    // reports it (assetFor resolves unknown keys to null on the native side).
    if (lutAssetKey != null &&
        VideoEffectsFilters.assetFor(lutAssetKey) == null) {
      debugPrint('[UtdVideoFx] setFilter: unknown filter key "$lutAssetKey" — '
          'no bundled LUT, the grade will be a no-op (see VideoEffectsFilters.all)');
    }
    return _apply(_state.value.copyWith(
      filterKey: lutAssetKey,
      filterIntensity: intensity.clamp(0.0, 1.0),
    ));
  }

  @override
  Future<void> applyPreset(FilterPreset? preset) {
    // One atomic copyWith → one native push, so the look lands as a unit (no
    // slider-by-slider flicker). A preset is a FULL look (owner decision
    // 2026-08-08): color tail + skin + retouch + reshape + makeup + lenses.
    // null resets every preset-owned field (accessories/background are the
    // only families a preset never touches).
    return _apply(VideoEffectsPresets.applyTo(_state.value, preset));
  }

  @override
  Future<void> setBackgroundBlur(double amount,
          {NoPersonPolicy? noPersonPolicy}) =>
      _apply(_state.value.copyWith(
        backgroundBlur: amount.clamp(0.0, 1.0),
        // null = leave the current policy unchanged (non-breaking call sites).
        noPersonPolicy: noPersonPolicy,
      ));

  @override
  Future<void> setBackgroundDim(double amount) =>
      _apply(_state.value.copyWith(backgroundDim: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setBackgroundImage(String? path) =>
      _apply(_state.value.copyWith(backgroundImagePath: path));

  @override
  Future<void> setGlow(double amount) =>
      _apply(_state.value.copyWith(glow: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setGrain(double amount) =>
      _apply(_state.value.copyWith(grain: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setVignette(double amount) =>
      _apply(_state.value.copyWith(vignette: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setTextureDetail(double amount) =>
      _apply(_state.value.copyWith(textureDetail: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setClarity(double amount) =>
      _apply(_state.value.copyWith(clarity: amount.clamp(-1.0, 1.0)));

  @override
  Future<void> setTeethWhitening(double amount) =>
      _apply(_state.value.copyWith(teethWhitening: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setEyeBrightening(double amount) =>
      _apply(_state.value.copyWith(eyeBrightening: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setUnderEyeBrightening(double amount) =>
      _apply(_state.value.copyWith(underEyeBrightening: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setSkinColor(String? presetKey) =>
      _apply(_state.value.copyWith(skinColor: presetKey));

  @override
  Future<void> setSkinToneShift(double amount) =>
      _apply(_state.value.copyWith(skinToneShift: amount.clamp(-1.0, 1.0)));

  @override
  Future<void> setSegmentationSkin(bool enabled) =>
      _apply(_state.value.copyWith(segmentationSkin: enabled));

  @override
  Future<void> setPoseTracking(bool enabled) =>
      _apply(_state.value.copyWith(poseTracking: enabled));

  @override
  Future<PoseFrame?> poseLandmarks() async {
    final id = _sessionId;
    if (id == null || !_state.value.poseTracking) return null;
    return PoseFrame.fromMap(await _platform.getPoseLandmarks(sessionId: id));
  }

  // --- (WS5) Diagnostics API --------------------------------------------------

  @override
  Future<void> setDebugFlags(Map<String, bool> flags) async {
    final id = _sessionId;
    if (id == null) return;
    await _platform.setDebugFlags(sessionId: id, flags: flags);
  }

  @override
  Future<void> setDebugTunables(Map<String, double> tunables) async {
    final id = _sessionId;
    if (id == null) return;
    // Same native switchboard as the bool flags — the platforms key on value type.
    await _platform.setDebugFlags(sessionId: id, flags: tunables);
  }

  @override
  Future<Map<Object?, Object?>?> debugInfo() async {
    final id = _sessionId;
    if (id == null) return null;
    return _platform.getDebugInfo(sessionId: id);
  }

  @override
  Future<Map<Object?, Object?>?> debugSegMask() async {
    final id = _sessionId;
    if (id == null) return null;
    return _platform.getSegMask(sessionId: id);
  }

  // --- Face effects (a null color clears the effect) -------------------------

  @override
  Future<void> setEyeColor(String? hex, {double opacity = 0.5}) =>
      _apply(_state.value
          .copyWith(eyeColor: hex, eyeColorOpacity: opacity.clamp(0.0, 1.0)));

  @override
  Future<void> setLipstick(String? hex,
          {double opacity = 0.6, String finish = 'satin', String style = 'full'}) =>
      _apply(_state.value.copyWith(
        lipstick: hex,
        lipstickOpacity: opacity.clamp(0.0, 1.0),
        lipFinish: finish,
        lipStyle: style,
      ));

  @override
  Future<void> setEyeshadow(String? hex,
          {double opacity = 0.45, String? color2, double shimmer = 0}) =>
      _apply(_state.value.copyWith(
        eyeshadow: hex,
        eyeshadowOpacity: opacity.clamp(0.0, 1.0),
        eyeshadowColor2: color2,
        eyeshadowShimmer: shimmer.clamp(0.0, 1.0),
      ));

  @override
  Future<void> setBlush(String? hex, {double opacity = 0.4}) => _apply(
      _state.value.copyWith(blush: hex, blushOpacity: opacity.clamp(0.0, 1.0)));

  @override
  Future<void> setBrows(String? hex, {double opacity = 0.6}) => _apply(
      _state.value.copyWith(brows: hex, browOpacity: opacity.clamp(0.0, 1.0)));

  @override
  Future<void> setEyeliner(String? hex,
          {double opacity = 0.7, String style = 'classic'}) =>
      _apply(_state.value.copyWith(
        eyeliner: hex,
        eyelinerOpacity: opacity.clamp(0.0, 1.0),
        eyelinerStyle: style,
      ));

  @override
  Future<void> setContour(double amount) =>
      _apply(_state.value.copyWith(contour: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setHighlight(double amount) =>
      _apply(_state.value.copyWith(highlight: amount.clamp(0.0, 1.0)));

  @override
  Future<void> setMakeupLook(MakeupLook? look) {
    // A look must fully define the face: every makeup field the engine renders
    // is set-or-cleared here, so a prior custom two-tone/shimmer/liner/ombre
    // can never leak into an authored look (and null clears ALL of it).
    return _apply(VideoEffectsMakeup.applyLook(_state.value, look));
  }

  @override
  Future<void> setGlasses(bool enabled) =>
      _apply(_state.value.copyWith(glasses: enabled));

  @override
  Future<void> setCrown(bool enabled) =>
      _apply(_state.value.copyWith(crown: enabled));

  @override
  Future<void> setCatEars(bool enabled) =>
      _apply(_state.value.copyWith(catEars: enabled));

  @override
  Future<void> setSunglasses(bool enabled) =>
      _apply(_state.value.copyWith(sunglasses: enabled));

  @override
  Future<void> setFlowerCrown(bool enabled) =>
      _apply(_state.value.copyWith(flowerCrown: enabled));

  @override
  Future<void> setPartyHat(bool enabled) =>
      _apply(_state.value.copyWith(partyHat: enabled));

  @override
  Future<void> setBunnyEars(bool enabled) =>
      _apply(_state.value.copyWith(bunnyEars: enabled));

  @override
  Future<void> setMustache(bool enabled) =>
      _apply(_state.value.copyWith(mustache: enabled));

  @override
  Future<void> setHalo(bool enabled) =>
      _apply(_state.value.copyWith(halo: enabled));

  @override
  void dispose() {
    // Native session (if any) is detached by the media engine's destroy() when the track
    // stops; here we only release the Dart-side listenables + status subscription.
    if (_disposed) return; // idempotent: guard double-dispose
    _disposed = true;
    _pushTimer?.cancel();
    _pushTimer = null;
    _pendingPush?.complete(); // never leave an awaited setter hanging (52)
    _pendingPush = null;
    _statusSub?.cancel();
    _statusSub = null;
    _budgetExceeded.dispose();
    _degradeLevel.dispose();
    _deviceTier.dispose();
    _state.dispose();
  }
}
