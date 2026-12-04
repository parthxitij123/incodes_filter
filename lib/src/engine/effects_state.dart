import 'package:flutter/foundation.dart';

/// Sentinel so [EffectsState.copyWith] can distinguish "leave a nullable field
/// unchanged" from "set it to null" (clear the effect). Shared by every nullable
/// field ([filterKey], [skinColor], and the makeup/eye color hex strings).
const Object _unset = Object();

/// (F.5) What background blur does when the segmentation mask is empty or
/// unavailable (user leaned out of frame, segmenter still warming up, or its
/// init failed on this device).
///
/// [blurAll] (the default) fails **closed**: with blur enabled and no person
/// mask, the WHOLE frame is blurred — the privacy feature never silently shows
/// a sharp background. [sharp] restores the legacy behavior (blur is skipped,
/// the frame stays sharp).
enum NoPersonPolicy {
  /// No person ⇒ skip the blur (frame stays sharp). Legacy behavior.
  sharp,

  /// No person ⇒ treat the whole frame as background and blur all of it.
  blurAll,
}

/// Immutable snapshot of the active video-effect settings.
///
/// Mirrors the per-effect toggles in a native beauty-effects SDK, reduced to the feature
/// set this package builds in-house:
///   * **Color/beauty** (no landmarks): LUT color filter, skin smoothing,
///     whitening, skin-tone, background blur.
///   * **Face effects** (MediaPipe FaceLandmarker): eye-color recolor, makeup
///     (lipstick / eyeshadow / blush), and PNG accessories (glasses / crown /
///     cat-ears).
///
/// All intensities/opacities are normalized to `0.0..1.0`. A nullable color hex
/// string being non-null is what *enables* the corresponding makeup/eye effect
/// (same convention as [filterKey]); the matching `*Opacity` is just its
/// strength. Accessories are plain on/off bools.
@immutable
class EffectsState {
  /// Master switch. When false the native pipeline is a 1:1 copy (visually
  /// identical to no processor).
  final bool enabled;

  /// Skin-smoothing strength (frequency-separation / bilateral). `0` = off.
  final double smoothing;

  /// Whitening / brightness lift folded into the smoothing composite. `0` = off.
  final double whitening;

  /// Key of the active LUT (HALD CLUT) color filter, or null for none.
  final String? filterKey;

  /// Blend amount for [filterKey] (`0` = neutral, `1` = full grade).
  final double filterIntensity;

  /// Background-blur strength (MediaPipe selfie segmentation + blur). `0` = off.
  final double backgroundBlur;

  /// (F.5) Policy when the person mask is empty/unavailable while blur is on.
  /// Defaults to [NoPersonPolicy.blurAll] (privacy fails closed).
  final NoPersonPolicy noPersonPolicy;

  /// (F.6) Background dim/desaturate strength (`0` = off): the background is
  /// desaturated toward its luma and darkened (portrait-relight-lite), riding
  /// the same segmentation composite as blur. Works with or without
  /// [backgroundBlur]/[backgroundImagePath]; applies on top of both.
  final double backgroundDim;

  /// (F.7) Absolute file path of a virtual background image, or null for none.
  /// Replaces the blurred background sample in the composite (cover-fit,
  /// upright in view space). On decode failure native behaves as if no image.
  final String? backgroundImagePath;

  // ---- Color post-processing (the "TikTok look" tail, applied after the LUT) -

  /// Soft glow / bloom (Orton effect) strength: bright areas are blurred and
  /// screen-blended back, giving the dreamy "beauty-filter" diffusion. `0` = off.
  final double glow;

  /// Film-grain amount overlaid after grading (animated per frame so it shimmers
  /// like real grain rather than fixed sensor dust). `0` = off.
  final double grain;

  /// Vignette strength — gently darkens the frame corners to pull focus to the
  /// face, the near-universal finish under cinematic/aesthetic looks. `0` = off.
  final double vignette;

  /// Warm-up run: the native pipeline processes the frames but hands the ORIGINAL camera frame on, so nothing of it
  /// (and no watermark) is ever seen. Used by the pre-warm after the camera starts.
  final bool warmup;

  // ---- Skin retouch (frequency-separation smoothing + selective brightening) -

  /// How much pore/skin texture the frequency-separation smoothing re-adds
  /// (`0` = fully smooth/plastic, `1` = keep all texture). Only matters when
  /// [smoothing] > 0. Default `0.5`.
  final double textureDetail;

  /// Local-contrast (clarity/structure), **signed** `-1.0..1.0`. Positive makes
  /// eyes/lips/texture pop; negative gives the soft, dreamy "clean girl" skin.
  /// `0` = off.
  final double clarity;

  /// Teeth-whitening strength `0.0..1.0` (desaturates yellow + brightens the
  /// inner-mouth region). `0` = off.
  final double teethWhitening;

  /// Eye-white (sclera) brightening `0.0..1.0` (brightens + de-reddens the eye
  /// whites). `0` = off.
  final double eyeBrightening;

  /// Under-eye brightening `0.0..1.0` (lifts the tear-trough shadow). `0` = off.
  final double underEyeBrightening;

  /// Key of the active skin-tone preset (dual-LUT skin grade), or null for none.
  /// See `VideoEffectsSkinTones`.
  final String? skinColor;

  /// Strength of the [skinColor] preset `0.0..1.0` (how much of the graded skin is mixed in). Default `1.0`.
  final double skinColorIntensity;

  /// Skin-tone shift (3.3), signed `-1.0..1.0`: warms (+) or cools (−) the skin via
  /// a hue rotation gated by the adaptive YCbCr skin mask. `0` = off.
  final double skinToneShift;

  /// Use MediaPipe multiclass segmentation to refine the skin region (3.2): the real
  /// face-skin mask (floored by the landmark/face box so a weak mask never gates a darker
  /// face off) constrains where skin effects apply. **Default false** — needs on-device
  /// dark-tone IoU validation before enabling, and loads a larger/slower model. `false` = off.
  final bool segmentationSkin;

  /// (WS3.2) Body-pose tracking (MediaPipe PoseLandmarker, 33 landmarks). **Default
  /// false** — an optional capability with no built-in pixel effect yet; consumers
  /// poll `VideoEffectsProcessor.poseLandmarks()` (e.g. the example app's debug
  /// skeleton overlay). Costs one extra CPU detector per detection cycle when on.
  final bool poseTracking;

  // ---- Face effects (MediaPipe FaceLandmarker). A non-null color enables. ----

  /// Iris recolor hex (e.g. `#3366CC`), or null for off.
  final String? eyeColor;

  /// Iris recolor strength, `0.0..1.0`.
  final double eyeColorOpacity;

  /// Lipstick hex, or null for off.
  final String? lipstick;

  /// Lipstick strength, `0.0..1.0`.
  final double lipstickOpacity;

  /// Lipstick finish: `matte` or `satin`. Controls the specular highlight the
  /// native pass adds — `matte` flattens it. Defaults to `satin` (natural).
  /// (A former `gloss` finish was removed; any stored `gloss` is read as `satin`.)
  final String lipFinish;

  /// Lipstick style: `full` (uniform), `ombre` (deeper at the outer edge), or
  /// `blurred` (soft diffuse "just-bitten" stain). Defaults to `full`.
  final String lipStyle;

  /// Eyeshadow hex, or null for off.
  final String? eyeshadow;

  /// Eyeshadow strength, `0.0..1.0`.
  final double eyeshadowOpacity;

  /// Optional second eyeshadow hex for a two-tone gradient (the darker
  /// lash-line / outer stop; [eyeshadow] is the lighter crease stop). Null = a
  /// single flat tone.
  final String? eyeshadowColor2;

  /// Eyeshadow shimmer/sparkle amount, `0.0..1.0`. `0` = matte.
  final double eyeshadowShimmer;

  /// Blush hex, or null for off.
  final String? blush;

  /// Blush strength, `0.0..1.0`.
  final double blushOpacity;

  /// Brow fill/darken hex, or null for off. Darkens the existing brow hairs
  /// (Multiply, hair-gated) for fuller, more defined brows.
  final String? brows;

  /// Brow fill strength, `0.0..1.0`.
  final double browOpacity;

  /// Eyeliner hex (upper lash-line stroke), or null for off.
  final String? eyeliner;

  /// Eyeliner strength, `0.0..1.0`.
  final double eyelinerOpacity;

  /// Eyeliner style: `classic` (lash-line stroke) or `wing` (adds an outer
  /// flick at the temple corner). Defaults to `classic`.
  final String eyelinerStyle;

  // ---- Sculpt (dodge/burn contour + highlight). Scalar intensities. ----

  /// Contour strength `0.0..1.0` — a soft, cool-gray burn under the cheekbones
  /// and along the nose sides ("snatched" sculpt). `0` = off.
  final double contour;

  /// Highlight strength `0.0..1.0` — a soft, warm-white dodge on the high points
  /// (nose bridge, cheekbone tops, cupid's bow, chin, brow bone). `0` = off.
  final double highlight;

  // ---- Reshape (landmark-driven liquify warp). Scalar intensities. ----

  /// Eye-enlarge strength `0.0..1.0` (radial magnify centered on each iris).
  /// `0` = off.

  /// Face-slim strength `0.0..1.0` (horizontal compress toward the face centre,
  /// strongest at the jaw). `0` = off.

  /// Nose-narrow strength `0.0..1.0` (horizontal compress toward the nose centre
  /// line). `0` = off.

  /// Lip-plump strength `0.0..1.0` (radial magnify centered on the mouth).
  /// `0` = off.

  /// Chin-shorten strength `0.0..1.0` (vertical compress lifting the chin toward
  /// the mouth). `0` = off.

  // ---- Accessories (landmark-positioned PNG overlays). On/off. ----

  /// Glasses overlay on/off.
  final bool glasses;

  /// Crown overlay on/off.
  final bool crown;

  /// Cat-ears overlay on/off.
  final bool catEars;

  /// Sunglasses overlay on/off.
  final bool sunglasses;

  /// Flower-crown overlay on/off.
  final bool flowerCrown;

  /// Party-hat overlay on/off.
  final bool partyHat;

  /// Bunny-ears overlay on/off.
  final bool bunnyEars;

  /// Mustache overlay on/off.
  final bool mustache;

  /// Halo overlay on/off.
  final bool halo;

  /// Creates a state. Every effect defaults to off.
  const EffectsState({
    this.enabled = false,
    this.smoothing = 0,
    this.whitening = 0,
    this.filterKey,
    this.filterIntensity = 1.0,
    this.backgroundBlur = 0,
    this.noPersonPolicy = NoPersonPolicy.blurAll,
    this.backgroundDim = 0,
    this.backgroundImagePath,
    this.glow = 0,
    this.grain = 0,
    this.vignette = 0,
    this.warmup = false,
    this.textureDetail = 0.5,
    this.clarity = 0,
    this.teethWhitening = 0,
    this.eyeBrightening = 0,
    this.underEyeBrightening = 0,
    this.skinColor,
    this.skinColorIntensity = 1,
    this.skinToneShift = 0,
    this.segmentationSkin = false,
    this.poseTracking = false,
    this.eyeColor,
    this.eyeColorOpacity = 0.5,
    this.lipstick,
    this.lipstickOpacity = 0.6,
    this.lipFinish = 'satin',
    this.lipStyle = 'full',
    this.eyeshadow,
    this.eyeshadowOpacity = 0.45,
    this.eyeshadowColor2,
    this.eyeshadowShimmer = 0,
    this.blush,
    this.blushOpacity = 0.4,
    this.brows,
    this.browOpacity = 0.6,
    this.eyeliner,
    this.eyelinerOpacity = 0.7,
    this.eyelinerStyle = 'classic',
    this.contour = 0,
    this.highlight = 0,
    this.glasses = false,
    this.crown = false,
    this.catEars = false,
    this.sunglasses = false,
    this.flowerCrown = false,
    this.partyHat = false,
    this.bunnyEars = false,
    this.mustache = false,
    this.halo = false,
  });

  /// Returns a copy with the given fields changed. Pass `null` to a nullable field (e.g. `filterKey: null`) to clear it.
  EffectsState copyWith({
    bool? enabled,
    double? smoothing,
    double? whitening,
    Object? filterKey = _unset,
    double? filterIntensity,
    double? backgroundBlur,
    NoPersonPolicy? noPersonPolicy,
    double? backgroundDim,
    Object? backgroundImagePath = _unset,
    double? glow,
    double? grain,
    double? vignette,
    bool? warmup,
    double? textureDetail,
    double? clarity,
    double? teethWhitening,
    double? eyeBrightening,
    double? underEyeBrightening,
    Object? skinColor = _unset,
    double? skinColorIntensity,
    double? skinToneShift,
    bool? segmentationSkin,
    bool? poseTracking,
    Object? eyeColor = _unset,
    double? eyeColorOpacity,
    Object? lipstick = _unset,
    double? lipstickOpacity,
    String? lipFinish,
    String? lipStyle,
    Object? eyeshadow = _unset,
    double? eyeshadowOpacity,
    Object? eyeshadowColor2 = _unset,
    double? eyeshadowShimmer,
    Object? blush = _unset,
    double? blushOpacity,
    Object? brows = _unset,
    double? browOpacity,
    Object? eyeliner = _unset,
    double? eyelinerOpacity,
    String? eyelinerStyle,
    double? contour,
    double? highlight,
    bool? glasses,
    bool? crown,
    bool? catEars,
    bool? sunglasses,
    bool? flowerCrown,
    bool? partyHat,
    bool? bunnyEars,
    bool? mustache,
    bool? halo,
  }) {
    return EffectsState(
      enabled: enabled ?? this.enabled,
      smoothing: smoothing ?? this.smoothing,
      whitening: whitening ?? this.whitening,
      filterKey:
          identical(filterKey, _unset) ? this.filterKey : filterKey as String?,
      filterIntensity: filterIntensity ?? this.filterIntensity,
      backgroundBlur: backgroundBlur ?? this.backgroundBlur,
      noPersonPolicy: noPersonPolicy ?? this.noPersonPolicy,
      backgroundDim: backgroundDim ?? this.backgroundDim,
      backgroundImagePath: identical(backgroundImagePath, _unset)
          ? this.backgroundImagePath
          : backgroundImagePath as String?,
      glow: glow ?? this.glow,
      grain: grain ?? this.grain,
      vignette: vignette ?? this.vignette,
      warmup: warmup ?? this.warmup,
      textureDetail: textureDetail ?? this.textureDetail,
      clarity: clarity ?? this.clarity,
      teethWhitening: teethWhitening ?? this.teethWhitening,
      eyeBrightening: eyeBrightening ?? this.eyeBrightening,
      underEyeBrightening: underEyeBrightening ?? this.underEyeBrightening,
      skinColor:
          identical(skinColor, _unset) ? this.skinColor : skinColor as String?,
      skinColorIntensity: skinColorIntensity ?? this.skinColorIntensity,
      skinToneShift: skinToneShift ?? this.skinToneShift,
      segmentationSkin: segmentationSkin ?? this.segmentationSkin,
      poseTracking: poseTracking ?? this.poseTracking,
      eyeColor:
          identical(eyeColor, _unset) ? this.eyeColor : eyeColor as String?,
      eyeColorOpacity: eyeColorOpacity ?? this.eyeColorOpacity,
      lipstick:
          identical(lipstick, _unset) ? this.lipstick : lipstick as String?,
      lipstickOpacity: lipstickOpacity ?? this.lipstickOpacity,
      lipFinish: lipFinish ?? this.lipFinish,
      lipStyle: lipStyle ?? this.lipStyle,
      eyeshadow:
          identical(eyeshadow, _unset) ? this.eyeshadow : eyeshadow as String?,
      eyeshadowOpacity: eyeshadowOpacity ?? this.eyeshadowOpacity,
      eyeshadowColor2: identical(eyeshadowColor2, _unset)
          ? this.eyeshadowColor2
          : eyeshadowColor2 as String?,
      eyeshadowShimmer: eyeshadowShimmer ?? this.eyeshadowShimmer,
      blush: identical(blush, _unset) ? this.blush : blush as String?,
      blushOpacity: blushOpacity ?? this.blushOpacity,
      brows: identical(brows, _unset) ? this.brows : brows as String?,
      browOpacity: browOpacity ?? this.browOpacity,
      eyeliner:
          identical(eyeliner, _unset) ? this.eyeliner : eyeliner as String?,
      eyelinerOpacity: eyelinerOpacity ?? this.eyelinerOpacity,
      eyelinerStyle: eyelinerStyle ?? this.eyelinerStyle,
      contour: contour ?? this.contour,
      highlight: highlight ?? this.highlight,
      glasses: glasses ?? this.glasses,
      crown: crown ?? this.crown,
      catEars: catEars ?? this.catEars,
      sunglasses: sunglasses ?? this.sunglasses,
      flowerCrown: flowerCrown ?? this.flowerCrown,
      partyHat: partyHat ?? this.partyHat,
      bunnyEars: bunnyEars ?? this.bunnyEars,
      mustache: mustache ?? this.mustache,
      halo: halo ?? this.halo,
    );
  }

  // The ONE authoritative range clamp. The processor setters clamp their inputs
  // too, but `create(initial:)` / `apply(fromMap(...))` serialize a caller-built
  // state directly — clamping here guarantees native never receives an
  // out-of-range value regardless of entry path (Android's applyState doesn't
  // clamp, so a >1 blend factor would overshoot before final channel clamping).
  static double _c01(double v) => v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
  static double _c11(double v) => v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v);

  /// Serialized form sent to the native pipeline over the method channel.
  /// Numeric fields are clamped to their documented ranges (`0.0..1.0`, signed
  /// fields `-1.0..1.0`) so out-of-range values can never reach native.
  Map<String, dynamic> toMap() => {
        'enabled': enabled,
        'warmup': warmup,
        'smoothing': _c01(smoothing),
        'whitening': _c01(whitening),
        'filterKey': filterKey,
        'filterIntensity': _c01(filterIntensity),
        'backgroundBlur': _c01(backgroundBlur),
        'noPersonPolicy': noPersonPolicy.name,
        'backgroundDim': _c01(backgroundDim),
        'backgroundImagePath': backgroundImagePath,
        'glow': _c01(glow),
        'grain': _c01(grain),
        'vignette': _c01(vignette),
        'textureDetail': _c01(textureDetail),
        'clarity': _c11(clarity),
        'teethWhitening': _c01(teethWhitening),
        'eyeBrightening': _c01(eyeBrightening),
        'underEyeBrightening': _c01(underEyeBrightening),
        'skinColor': skinColor,
        'skinColorIntensity': _c01(skinColorIntensity),
        'skinToneShift': _c11(skinToneShift),
        'segmentationSkin': segmentationSkin,
        'poseTracking': poseTracking,
        'eyeColor': eyeColor,
        'eyeColorOpacity': _c01(eyeColorOpacity),
        'lipstick': lipstick,
        'lipstickOpacity': _c01(lipstickOpacity),
        'lipFinish': lipFinish,
        'lipStyle': lipStyle,
        'eyeshadow': eyeshadow,
        'eyeshadowOpacity': _c01(eyeshadowOpacity),
        'eyeshadowColor2': eyeshadowColor2,
        'eyeshadowShimmer': _c01(eyeshadowShimmer),
        'blush': blush,
        'blushOpacity': _c01(blushOpacity),
        'brows': brows,
        'browOpacity': _c01(browOpacity),
        'eyeliner': eyeliner,
        'eyelinerOpacity': _c01(eyelinerOpacity),
        'eyelinerStyle': eyelinerStyle,
        'contour': _c01(contour),
        'highlight': _c01(highlight),
        // SIGNED (-1..1). Each of these three reads naturally in both directions —
        // eyes larger or smaller, face slimmer or fuller, nose narrower or wider —
        // and a user who wants the opposite of the default had no control at all
        // while they were 0..1. Zero is "leave it alone"; the sign picks the way.
        'glasses': glasses,
        'crown': crown,
        'catEars': catEars,
        'sunglasses': sunglasses,
        'flowerCrown': flowerCrown,
        'partyHat': partyHat,
        'bunnyEars': bunnyEars,
        'mustache': mustache,
        'halo': halo,
      };

  /// Inverse of [toMap]: rebuilds a state from a serialized map (persisted
  /// looks / look sharing / `VideoEffectsProcessor.apply`). Missing keys fall
  /// back to the constructor defaults, so maps persisted by OLDER package
  /// versions keep loading as fields are added. Round-trips key-for-key:
  /// `EffectsState.fromMap(s.toMap()) == s` for any in-range state.
  factory EffectsState.fromMap(Map<String, dynamic> map) {
    double d(String key, double fallback) =>
        (map[key] as num?)?.toDouble() ?? fallback;
    bool b(String key, {bool fallback = false}) =>
        (map[key] as bool?) ?? fallback;
    String? hex(String key) => map[key] as String?;
    String s(String key, String fallback) =>
        (map[key] as String?) ?? fallback;
    return EffectsState(
      enabled: b('enabled'),
      warmup: b('warmup'),
      smoothing: d('smoothing', 0),
      whitening: d('whitening', 0),
      filterKey: hex('filterKey'),
      filterIntensity: d('filterIntensity', 1.0),
      backgroundBlur: d('backgroundBlur', 0),
      // (F.5) Serialized by name; unknown/missing values keep the fail-closed default.
      noPersonPolicy: map['noPersonPolicy'] == NoPersonPolicy.sharp.name
          ? NoPersonPolicy.sharp
          : NoPersonPolicy.blurAll,
      backgroundDim: d('backgroundDim', 0),
      backgroundImagePath: hex('backgroundImagePath'),
      glow: d('glow', 0),
      grain: d('grain', 0),
      vignette: d('vignette', 0),
      textureDetail: d('textureDetail', 0.5),
      clarity: d('clarity', 0),
      teethWhitening: d('teethWhitening', 0),
      eyeBrightening: d('eyeBrightening', 0),
      underEyeBrightening: d('underEyeBrightening', 0),
      skinColor: hex('skinColor'),
      skinColorIntensity: d('skinColorIntensity', 1),
      skinToneShift: d('skinToneShift', 0),
      segmentationSkin: b('segmentationSkin'),
      poseTracking: b('poseTracking'),
      eyeColor: hex('eyeColor'),
      eyeColorOpacity: d('eyeColorOpacity', 0.5),
      lipstick: hex('lipstick'),
      lipstickOpacity: d('lipstickOpacity', 0.6),
      lipFinish: s('lipFinish', 'satin') == 'matte' ? 'matte' : 'satin', // `gloss` was removed → satin
      lipStyle: s('lipStyle', 'full'),
      eyeshadow: hex('eyeshadow'),
      eyeshadowOpacity: d('eyeshadowOpacity', 0.45),
      eyeshadowColor2: hex('eyeshadowColor2'),
      eyeshadowShimmer: d('eyeshadowShimmer', 0),
      blush: hex('blush'),
      blushOpacity: d('blushOpacity', 0.4),
      brows: hex('brows'),
      browOpacity: d('browOpacity', 0.6),
      eyeliner: hex('eyeliner'),
      eyelinerOpacity: d('eyelinerOpacity', 0.7),
      eyelinerStyle: s('eyelinerStyle', 'classic'),
      contour: d('contour', 0),
      highlight: d('highlight', 0),
      glasses: b('glasses'),
      crown: b('crown'),
      catEars: b('catEars'),
      sunglasses: b('sunglasses'),
      flowerCrown: b('flowerCrown'),
      partyHat: b('partyHat'),
      bunnyEars: b('bunnyEars'),
      mustache: b('mustache'),
      halo: b('halo'),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is EffectsState &&
          runtimeType == other.runtimeType &&
          enabled == other.enabled &&
          smoothing == other.smoothing &&
          whitening == other.whitening &&
          filterKey == other.filterKey &&
          filterIntensity == other.filterIntensity &&
          backgroundBlur == other.backgroundBlur &&
          noPersonPolicy == other.noPersonPolicy &&
          backgroundDim == other.backgroundDim &&
          backgroundImagePath == other.backgroundImagePath &&
          glow == other.glow &&
          grain == other.grain &&
          vignette == other.vignette &&
          warmup == other.warmup &&
          textureDetail == other.textureDetail &&
          clarity == other.clarity &&
          teethWhitening == other.teethWhitening &&
          eyeBrightening == other.eyeBrightening &&
          underEyeBrightening == other.underEyeBrightening &&
          skinColor == other.skinColor &&
          skinColorIntensity == other.skinColorIntensity &&
          skinToneShift == other.skinToneShift &&
          segmentationSkin == other.segmentationSkin &&
          poseTracking == other.poseTracking &&
          eyeColor == other.eyeColor &&
          eyeColorOpacity == other.eyeColorOpacity &&
          lipstick == other.lipstick &&
          lipstickOpacity == other.lipstickOpacity &&
          lipFinish == other.lipFinish &&
          lipStyle == other.lipStyle &&
          eyeshadow == other.eyeshadow &&
          eyeshadowOpacity == other.eyeshadowOpacity &&
          eyeshadowColor2 == other.eyeshadowColor2 &&
          eyeshadowShimmer == other.eyeshadowShimmer &&
          blush == other.blush &&
          blushOpacity == other.blushOpacity &&
          brows == other.brows &&
          browOpacity == other.browOpacity &&
          eyeliner == other.eyeliner &&
          eyelinerOpacity == other.eyelinerOpacity &&
          eyelinerStyle == other.eyelinerStyle &&
          contour == other.contour &&
          highlight == other.highlight &&
          glasses == other.glasses &&
          crown == other.crown &&
          catEars == other.catEars &&
          sunglasses == other.sunglasses &&
          flowerCrown == other.flowerCrown &&
          partyHat == other.partyHat &&
          bunnyEars == other.bunnyEars &&
          mustache == other.mustache &&
          halo == other.halo;

  @override
  int get hashCode => Object.hashAll([
        enabled,
        warmup,
        smoothing,
        whitening,
        filterKey,
        filterIntensity,
        backgroundBlur,
        noPersonPolicy,
        backgroundDim,
        backgroundImagePath,
        glow,
        grain,
        vignette,
        textureDetail,
        clarity,
        teethWhitening,
        eyeBrightening,
        underEyeBrightening,
        skinColor,
        skinColorIntensity,
        skinToneShift,
        segmentationSkin,
        poseTracking,
        eyeColor,
        eyeColorOpacity,
        lipstick,
        lipstickOpacity,
        lipFinish,
        lipStyle,
        eyeshadow,
        eyeshadowOpacity,
        eyeshadowColor2,
        eyeshadowShimmer,
        blush,
        blushOpacity,
        brows,
        browOpacity,
        eyeliner,
        eyelinerOpacity,
        eyelinerStyle,
        contour,
        highlight,
        glasses,
        crown,
        catEars,
        sunglasses,
        flowerCrown,
        partyHat,
        bunnyEars,
        mustache,
        halo,
      ]);

  @override
  String toString() => 'EffectsState(enabled: $enabled, smoothing: $smoothing, '
      'whitening: $whitening, filterKey: $filterKey, '
      'filterIntensity: $filterIntensity, backgroundBlur: $backgroundBlur, '
      'noPersonPolicy: ${noPersonPolicy.name}, backgroundDim: $backgroundDim, '
      'backgroundImagePath: $backgroundImagePath, '
      'glow: $glow, grain: $grain, vignette: $vignette, '
      'textureDetail: $textureDetail, clarity: $clarity, '
      'teethWhitening: $teethWhitening, eyeBrightening: $eyeBrightening, '
      'underEyeBrightening: $underEyeBrightening, '
      'skinColor: $skinColor, skinColorIntensity: $skinColorIntensity, skinToneShift: $skinToneShift, '
      'segmentationSkin: $segmentationSkin, poseTracking: $poseTracking, '
      'eyeColor: $eyeColor '
      '(${eyeColorOpacity.toStringAsFixed(2)}), '
      'lipstick: $lipstick (${lipstickOpacity.toStringAsFixed(2)}, $lipFinish, $lipStyle), '
      'eyeshadow: $eyeshadow (${eyeshadowOpacity.toStringAsFixed(2)}), '
      'eyeshadowColor2: $eyeshadowColor2, eyeshadowShimmer: $eyeshadowShimmer, '
      'blush: $blush (${blushOpacity.toStringAsFixed(2)}), '
      'brows: $brows (${browOpacity.toStringAsFixed(2)}), '
      'eyeliner: $eyeliner (${eyelinerOpacity.toStringAsFixed(2)}, $eyelinerStyle), '
      'contour: $contour, highlight: $highlight, '
      'glasses: $glasses, crown: $crown, catEars: $catEars, '
      'sunglasses: $sunglasses, flowerCrown: $flowerCrown, '
      'partyHat: $partyHat, bunnyEars: $bunnyEars, '
      'mustache: $mustache, halo: $halo)';
}
