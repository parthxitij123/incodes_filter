import 'package:flutter/foundation.dart';
import 'package:flutter_webrtc/flutter_webrtc.dart' show MediaStreamTrack;

import 'effects_perf_stats.dart';
import 'effects_state.dart';
import 'effects_test_frame.dart';
import 'pose_frame.dart';
import 'video_effects_filters.dart';
import 'video_effects_presets.dart';
import 'video_effects_processor_impl.dart';

/// Input of [VideoEffectsProcessor.init]: the flutter_webrtc camera track the effects are
/// applied to (in place, before the encoder).
class VideoProcessorOptions {
  /// Creates options for [track].
  VideoProcessorOptions({required this.track});

  /// The flutter_webrtc camera track to filter.
  final MediaStreamTrack track;
}

/// A video processor that applies GPU beauty/filter effects
/// natively and exposes the result via [processedTrack].
///
/// Lifecycle: `init` -> (`restart`) -> `destroy`. There is intentionally NO
/// `process(VideoFrame)` method: all pixel work happens on the native side;
/// this Dart object is a lifecycle + effect-control wrapper.
///
/// While native pixel processing is unavailable ([isSupported] == false — web
/// or unsupported devices) the processor is a **safe passthrough**:
/// [processedTrack] stays null and the media engine keeps the original camera track, so
/// video always publishes.
abstract class VideoEffectsProcessor {
  /// Generative constructor so concrete subclasses can `super()`.
  VideoEffectsProcessor();

  /// Implementation name, for logs.
  String get name;

  /// Attach to [VideoProcessorOptions.track] (in place; no new track is produced).
  Future<void> init(VideoProcessorOptions options);

  /// Re-attach after the camera track changed (camera flip / restart).
  Future<void> restart(VideoProcessorOptions options);

  /// Detach from the track and release the native session.
  Future<void> destroy();

  /// Always null: effects are applied in place on the original track.
  MediaStreamTrack? get processedTrack;

  /// Builds the default native-backed implementation.
  ///
  /// [entitled] gates whether effects actually run. It must come from the trusted,
  /// server-signed entitlement claim the engine stamps into the media engine token
  /// metadata (`videoEffects`), surfaced by the SDK — NOT a value the host app
  /// invents. When `false`, the processor is a forced **passthrough**: every effect
  /// setter still updates [state] (so the UI stays in sync) but NO native work runs
  /// and [processedTrack] stays null, exactly like an unsupported device. Defaults
  /// to `true` for backward-compatibility with hosts that don't wire entitlement yet.
  factory VideoEffectsProcessor.create({
    EffectsState initial = const EffectsState(),
    bool entitled = true,
  }) =>
      VideoEffectsProcessorImpl(initial: initial, entitled: entitled);

  /// Live, read-only snapshot of current effect settings (bind UI to this).
  ValueListenable<EffectsState> get state;

  /// Whether this device/platform can actually process pixels. false ⇒
  /// [processedTrack] is a passthrough.
  bool get isSupported;

  /// Whether the customer is entitled (activated + paid) to run effects on THIS
  /// platform. Resolved server-side from the signed token claim (see [create]).
  /// When `false`, effects are forced to passthrough regardless of [isSupported];
  /// bind UI to this to show an "Activate to unlock" state.
  bool get entitled;

  /// True while the native pipeline is shedding work to hold the frame budget
  /// (degrade level > 0). Bind UI to this to surface a "performance mode" hint or
  /// to lower capture resolution. Emits only when the level changes. Stays `false`
  /// on unsupported platforms.
  ValueListenable<bool> get budgetExceeded;

  /// Current adaptive frame-budget degrade level: `0` (full quality) .. `4` (max
  /// shedding: shimmer → bloom/grain → bilateral smoothing → warp). `0` on
  /// unsupported platforms.
  ValueListenable<int> get degradeLevel;

  /// Whether the pipeline is currently getting a face to draw on.
  ///
  /// EVERY face effect — smoothing, teeth whitening, eye brightening, makeup, reshape —
  /// sits behind ONE gate: a face snapshot must exist for this frame. When that gate
  /// closes, the entire beauty section silently does nothing while its sliders keep
  /// moving. That was reported twice as "the effects are half working", and both times
  /// the user read it as their own mistake.
  ///
  /// Debounced natively (half a second without a snapshot before it reports `false`), so
  /// a blink or a fast turn does not strobe the UI. Starts `true`, so a sheet opened
  /// before the first frame arrives does not flash a warning at nobody.
  ///
  /// A slider that moves and changes nothing is a broken promise. Use this to say so.
  ///
  /// Defaults to a constant `true` so existing implementers keep compiling.
  ValueListenable<bool> get faceTracked => _kAlwaysTracked;

  /// Age in ms of the face snapshot at the last draw; `-1` when nothing was drawn.
  ///
  /// Separates two failures that look identical on screen and are fixed in completely
  /// different places: no face at all (`-1` — detection is not landing) versus a face
  /// from a second ago (a large age — detection lands but far too late, so effects are
  /// painted where the face used to be).
  ///
  /// Defaults to a constant `-1` so existing implementers keep compiling.
  ValueListenable<int> get landmarkAgeMs => _kUnknownAge;

  /// Static device performance tier classified natively at attach (3.3):
  /// `0` Budget, `1` Low, `2` Mid, `3` Flagship. Weak tiers raise a floor on the
  /// degrade ladder + detection cadence so the pipeline stays real-time. Bind UI to
  /// this to pick a default capture resolution / effect set. `3` on unsupported
  /// platforms or before the first successful attach.
  ValueListenable<int> get deviceTier;

  /// Pull a snapshot of native frame-budget telemetry (Phase 5.1): the real
  /// over-budget rate + frame-time distribution measured on this device. Use it to
  /// gate the Phase 5.2 architecture decision (revive a GPU/SIMD grade path vs keep
  /// the pure-CPU Android path) on data instead of assumption. Pass [reset] to clear
  /// the counters after reading so the next call measures a fresh window (e.g. enable
  /// a heavy effect set, reset, run ~30 s, then read). Returns null on web /
  /// unsupported platforms or when no native session is attached.
  Future<EffectsPerfStats?> perfStats({bool reset = false});

  /// Run [rgba] (RGBA8888, row-major, `width*height*4` bytes) through the native COLOR
  /// grade with the CURRENT effect settings and return the processed RGBA8888 (Phase 4.2).
  /// This is the on-device CPU-vs-GPU pixel-parity harness: feed the SAME synthetic image to
  /// a session on each platform and [FrameDiff.compare] the two [EffectsTestFrame] results.
  /// Covers smoothing/clarity/skin/LUT×filterIntensity/whitening/bloom/vignette; excludes
  /// grain (RNG) and the face-overlay/warp/bg-blur stages. Returns null on web / unsupported
  /// platforms or when no native session is attached.
  ///
  /// Call this with effects DISABLED ([setEnabled]`(false)`) — effect *settings* are still
  /// honored, but the live pipelines share state with the test render (Android: the grade
  /// scratch buffers; iOS: the CIFilter instances), so a concurrent camera frame and a test
  /// render would race. BOTH platforms now ENFORCE this: the call returns null while the
  /// session is enabled. With effects off, live frames pass through and the harness is safe.
  ///
  /// (4.2 face path) [faceLandmarks] — optional normalized x,y interleaved landmarks
  /// (length `2*478`, MediaPipe FaceLandmarker order): native builds a synthetic
  /// frame-exact snapshot (confidence 1, no pose) and runs the REAL mesh-makeup draw
  /// between grade and post, so the harness can exercise the makeup path too. Omit it
  /// for the color-only render (byte-identical to before — the FrameDiff contract).
  Future<EffectsTestFrame?> renderTestFrame(
    Uint8List rgba, {
    required int width,
    required int height,
    List<double>? faceLandmarks,
  });

  /// Bulk-apply a complete [EffectsState] in ONE native push — e.g. a saved
  /// look restored with [EffectsState.fromMap], or A/B switching between
  /// authored states. Equivalent to calling every setter, without the
  /// per-setter channel traffic. Ranges are clamped at serialization exactly
  /// like the setter paths ([EffectsState.toMap]).
  Future<void> apply(EffectsState next);

  /// Master on/off switch.
  Future<void> setEnabled(bool enabled);

  /// Skin-smoothing strength, `0.0..1.0`.
  Future<void> setSmoothing(double amount);

  /// Whitening / brightness strength, `0.0..1.0`.
  Future<void> setWhitening(double amount);

  /// Apply a LUT color filter by [lutAssetKey] (null clears it), with [intensity]
  /// `0.0..1.0`.
  Future<void> setFilter(String? lutAssetKey, {double intensity = 1.0});

  /// (WS4.3) Apply a one-tap [FilterPreset] — atomically sets the LUT (+intensity),
  /// skin smoothing/textureDetail, clarity, glow, grain, vignette and whitening the
  /// look was authored with, in ONE native push. Pass null to reset exactly those
  /// fields back to defaults (makeup/accessories/reshape are never touched).
  Future<void> applyPreset(FilterPreset? preset);

  /// Background-blur strength, `0.0..1.0` (`0` = off).
  ///
  /// (F.5) [noPersonPolicy] controls what happens when the person mask is
  /// empty or unavailable (user out of frame / segmenter warming up / seg init
  /// failed): [NoPersonPolicy.blurAll] (the state default — privacy fails
  /// CLOSED, the whole frame blurs) or [NoPersonPolicy.sharp] (legacy: blur is
  /// skipped). Pass null (the default) to leave the current policy unchanged.
  Future<void> setBackgroundBlur(double amount,
      {NoPersonPolicy? noPersonPolicy});

  /// (F.6) Background dim/desaturate strength, `0.0..1.0` (`0` = off):
  /// `bg' = lerp(bg, luma(bg), 0.5·amount) · (1 − 0.6·amount)` on the
  /// segmentation-composited background — portrait-relight-lite. Works with or
  /// without blur / a background image (it applies on top of both); strictly
  /// cheaper than blur.
  Future<void> setBackgroundDim(double amount);

  /// (F.7) Set a virtual background image by absolute file [path] (null
  /// clears it). The image is decoded once, cover-fit (center-cropped) to the
  /// frame and placed upright in view space; it replaces the blurred
  /// background sample in the composite (blur amount then only matters when no
  /// image is set; [setBackgroundDim] composes on top). On decode failure
  /// native logs once and behaves as if no image were set.
  Future<void> setBackgroundImage(String? path);

  /// Soft glow / bloom (Orton) strength, `0.0..1.0` (`0` = off). The single
  /// highest-impact "TikTok beauty filter" color post effect.
  Future<void> setGlow(double amount);

  /// Film-grain amount, `0.0..1.0` (`0` = off). Animated per frame.
  Future<void> setGrain(double amount);

  /// Vignette strength, `0.0..1.0` (`0` = off).
  Future<void> setVignette(double amount);

  /// Pore/texture retained by frequency-separation smoothing, `0.0..1.0`
  /// (`0` = plastic, `1` = full texture). Only affects skin when [setSmoothing] > 0.
  Future<void> setTextureDetail(double amount);

  /// Local-contrast clarity, **signed** `-1.0..1.0`. Positive = punchy/pop,
  /// negative = soft dreamy skin. `0` = off.
  Future<void> setClarity(double amount);

  /// Teeth-whitening strength, `0.0..1.0` (`0` = off).
  Future<void> setTeethWhitening(double amount);

  /// Eye-white (sclera) brightening, `0.0..1.0` (`0` = off).
  Future<void> setEyeBrightening(double amount);

  /// Under-eye (tear-trough) brightening, `0.0..1.0` (`0` = off).
  Future<void> setUnderEyeBrightening(double amount);

  /// Apply a skin-tone preset by key (null clears it). See [VideoEffectsSkinTones].
  Future<void> setSkinColor(String? presetKey);

  /// Skin-tone shift, **signed** `-1.0..1.0`: warms (+) or cools (−) the skin via a
  /// hue rotation gated by the adaptive skin mask (3.3). `0` = off.
  Future<void> setSkinToneShift(double amount);

  /// Use multiclass segmentation to refine the skin region (3.2): the real face-skin mask
  /// (floored by the face box) constrains skin effects to actual skin. Loads a larger/slower
  /// model; needs on-device dark-tone IoU validation before use. Default off.
  Future<void> setSegmentationSkin(bool enabled);

  /// (WS3.2) Enable body-pose tracking (MediaPipe PoseLandmarker, 33 landmarks).
  /// Default off. Purely a tracking capability: nothing is drawn natively — poll
  /// [poseLandmarks] to consume the pose (e.g. a Dart-side skeleton overlay).
  /// Costs one extra CPU detector per detection cycle while on.
  Future<void> setPoseTracking(bool enabled);

  /// (WS3.2) The latest predicted body pose, or null when [setPoseTracking] is off,
  /// no body is detected, or the platform is unsupported. Pull-based — poll at your
  /// own cadence (~15 fps is plenty for an overlay).
  Future<PoseFrame?> poseLandmarks();

  // ---------------------------------------------------------------------------
  // (WS5) Diagnostics API — powers the example app's device-validation screen.
  // Not intended for production UI; defaults are safe without ever calling these.
  // ---------------------------------------------------------------------------

  /// (WS5) Set runtime debug/validation flags on the native pipeline. Only keys
  /// present in [flags] are touched. Known keys: `preferGpu`, `debugLatency`,
  /// `debugPose`, `autoSignLock`, `geoRoll`, `coastGlide`, `sizeScaledCutoff`,
  /// `oneEuroNorm` (A.2 MediaPipe-normalized One-Euro in sync mode), `maskEma`
  /// (A.3 makeup mask-stability EMA; auto-disabled while sync tracking is active),
  /// `makeupDebugGrid` (B.3 canonical-UV debug checker warped by the live mesh —
  /// the on-device makeup shape validation), `segRotate`, `maskEmaSeg`,
  /// `bilateralSmooth` (iOS), `bilateralClarity` (iOS), `resampleColorDiag`
  /// (iOS). Numeric knobs go through [setDebugTunables].
  Future<void> setDebugFlags(Map<String, bool> flags);

  /// (WS5) Set runtime NUMERIC tuning knobs on the native pipeline (diagnostics
  /// screen). Only keys present in [tunables] are touched. Known keys:
  /// `headWidthK` (live scale for all head-spanning accessories; default 1.22,
  /// clamped to 0.5–3.0 natively); `syncFace` (A.1 frame-exact tracking policy:
  /// 0 = auto by device tier + budget guard, 1 = force sync, 2 = force async —
  /// read back via `debugInfo`'s `syncActive`/`syncInferMs`/`syncFellBack`/
  /// `landmarkAgeMs`). Non-abstract with a no-op default so existing
  /// [VideoEffectsProcessor] implementers keep compiling (additive API).
  Future<void> setDebugTunables(Map<String, double> tunables) async {}

  /// (WS5) Native face-tracking diagnostics readout: delegate, detection latency,
  /// pose angles + geometric proxies + auto-locked signs, iOS centre-pixel colour
  /// sample. Null when no session is attached.
  Future<Map<Object?, Object?>?> debugInfo();

  /// (WS5) Latest segmentation mask for the diagnostics visualizer:
  /// `{person: bytes, width, height, rotation}`. Null when no session / no mask.
  Future<Map<Object?, Object?>?> debugSegMask();

  // ---------------------------------------------------------------------------
  // Face effects (MediaPipe FaceLandmarker). A null color clears the effect.
  // ---------------------------------------------------------------------------

  /// Recolor the iris with [hex] (e.g. `"#3366CC"`, null clears it), at
  /// [opacity] `0.0..1.0`.
  Future<void> setEyeColor(String? hex, {double opacity = 0.5});

  /// Apply lipstick in [hex] (null clears it) at [opacity] `0.0..1.0`.
  /// [finish] is `matte` or `satin` (specular sheen on the lips).
  /// [style] is `full`, `ombre` (deeper at the edges), or `blurred` (soft stain).
  Future<void> setLipstick(String? hex,
      {double opacity = 0.6, String finish = 'satin', String style = 'full'});

  /// Apply eyeshadow in [hex] (null clears it) at [opacity] `0.0..1.0`. Pass
  /// [color2] for a two-tone gradient (darker lash-line stop) and [shimmer]
  /// `0.0..1.0` for sparkle.
  Future<void> setEyeshadow(String? hex,
      {double opacity = 0.45, String? color2, double shimmer = 0});

  /// Apply blush in [hex] (null clears it) at [opacity] `0.0..1.0`.
  Future<void> setBlush(String? hex, {double opacity = 0.4});

  /// Fill/darken the brows in [hex] (null clears it) at [opacity] `0.0..1.0`.
  Future<void> setBrows(String? hex, {double opacity = 0.6});

  /// Apply eyeliner in [hex] (null clears it) at [opacity] `0.0..1.0`. [style]
  /// is `classic` (upper lash-line stroke) or `wing` (adds an outer flick).
  Future<void> setEyeliner(String? hex,
      {double opacity = 0.7, String style = 'classic'});

  /// Contour (cool-gray cheek/nose burn) strength, `0.0..1.0` (`0` = off).
  Future<void> setContour(double amount);

  /// Highlight (warm-white dodge on the high points) strength, `0.0..1.0`
  /// (`0` = off).
  Future<void> setHighlight(double amount);

  /// Lip-plump strength, `0.0..1.0` (`0` = off).

  /// Chin-shorten strength, `0.0..1.0` (`0` = off).

  /// Apply a coordinated [MakeupLook] in one call. Every makeup field the
  /// engine renders is set-or-cleared from the look (lipstick + finish/style,
  /// eyeshadow + color2/shimmer, blush, eye color, brows, eyeliner + style,
  /// contour, highlight), so nothing from a previous custom mix leaks into an
  /// authored look. Pass null to clear all makeup regions at once.
  /// See `VideoEffectsMakeup.looks`.
  Future<void> setMakeupLook(MakeupLook? look);

  /// Toggle the glasses accessory overlay.
  Future<void> setGlasses(bool enabled);

  /// Toggle the crown accessory overlay.
  Future<void> setCrown(bool enabled);

  /// Toggle the cat-ears accessory overlay.
  Future<void> setCatEars(bool enabled);

  /// Toggle the sunglasses accessory overlay.
  Future<void> setSunglasses(bool enabled);

  /// Toggle the flower-crown accessory overlay.
  Future<void> setFlowerCrown(bool enabled);

  /// Toggle the party-hat accessory overlay.
  Future<void> setPartyHat(bool enabled);

  /// Toggle the bunny-ears accessory overlay.
  Future<void> setBunnyEars(bool enabled);

  /// Toggle the mustache accessory overlay.
  Future<void> setMustache(bool enabled);

  /// Toggle the halo accessory overlay.
  Future<void> setHalo(bool enabled);

  /// Final teardown: releases the effect-state listenable. Call when the live
  /// session ends. This is distinct from the media engine's per-capture [destroy] (which
  /// only detaches the native session and is reused across camera restarts).
  void dispose();
}

/// Default for [VideoEffectsProcessor.faceTracked] on implementers that don't report it.
final ValueNotifier<bool> _kAlwaysTracked = ValueNotifier<bool>(true);

/// Default for [VideoEffectsProcessor.landmarkAgeMs] on implementers that don't report it.
final ValueNotifier<int> _kUnknownAge = ValueNotifier<int>(-1);
