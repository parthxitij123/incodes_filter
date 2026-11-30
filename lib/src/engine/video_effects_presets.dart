/// One-tap FULL beauty looks — the live-platform "named filter" experience
/// (Mico/BIGO-style): each preset composes the ENTIRE pipeline — face reshape
/// (eye enlarge / face slim / nose / lips / chin), skin retouch (smoothing,
/// texture, whitening, teeth, eyes, under-eye), full makeup (lipstick /
/// eyeshadow / blush / eyeliner / brows / contour / highlight / eye color
/// "lenses") and the color tail (LUT + glow + grain + vignette) — applied
/// atomically by [VideoEffectsProcessor.applyPreset] in a single native push.
///
/// No native code is involved: presets only compose parameters the pipeline
/// already honors, so a preset always looks exactly like setting its sliders
/// by hand — and every field remains individually adjustable AFTER applying
/// (the Mico model: looks first, customization on top).
///
/// Design rules for the catalog (owner decision 2026-08-08):
///  - Smoothing is the FOUNDATION: every look ships meaningful smoothing.
///  - Every look must differ in FELT effect (reshape/makeup mix), not just
///    color grade — color-only variants are what made the old catalog feel
///    like one filter repeated twelve times.
///  - Values are tuned for live-stream cameras (visible but not grotesque);
///    the sheet's single "strength" control scales the whole look.
library;

import 'effects_state.dart';
import 'live_filter_assets.dart';

/// A one-tap full look: color grade + skin + retouch + makeup, applied as one change. See [VideoEffectsPresets.all].
class FilterPreset {
  /// Creates a preset. Fields left out stay off.
  const FilterPreset(
    this.key,
    this.label, {
    // ---- Color tail ----
    this.lutKey,
    this.intensity = 1.0,
    this.clarity = 0.0,
    this.glow = 0.0,
    this.grain = 0.0,
    this.vignette = 0.0,
    // ---- Skin (the foundation) ----
    this.smoothing = 0.0,
    this.textureDetail = 0.5,
    this.whitening = 0.0,
    // ---- Retouch ----
    this.teethWhitening = 0.0,
    this.eyeBrightening = 0.0,
    this.underEyeBrightening = 0.0,
    // ---- Reshape (landmark liquify) ----
    // ---- Makeup + iris "lenses" ----
    this.eyeColor,
    this.eyeColorOpacity = 0.5,
    this.lipstick,
    this.lipstickOpacity = 0.6,
    this.lipFinish = 'satin',
    this.eyeshadow,
    this.eyeshadowOpacity = 0.45,
    this.blush,
    this.blushOpacity = 0.4,
    this.eyeliner,
    this.eyelinerOpacity = 0.7,
    this.eyelinerStyle = 'classic',
    this.brows,
    this.browOpacity = 0.6,
    this.contour = 0.0,
    this.highlight = 0.0,
    this.audience = PresetAudience.women,
  });

  /// Stable identifier (also names the preview asset `preset_<key>.jpg`).
  final String key;

  /// Display label for pickers.
  final String label;

  // ---- Color tail ----
  /// LUT filter key, or null for no color grade.
  final String? lutKey;
  /// LUT strength `0..1`.
  final double intensity;
  /// Local contrast `-1..1` (see [EffectsState.clarity]).
  final double clarity;
  /// Glow `0..1`.
  final double glow;
  /// Film grain `0..1`.
  final double grain;
  /// Vignette `0..1`.
  final double vignette;

  // ---- Skin ----
  /// Skin smoothing `0..1`.
  final double smoothing;
  /// Skin texture kept `0..1`.
  final double textureDetail;
  /// Whitening `0..1`.
  final double whitening;

  // ---- Retouch ----
  /// Teeth whitening `0..1`.
  final double teethWhitening;
  /// Sclera (eye-white) lift.
  ///
  /// Every preset was cut ~40% on 2026-09-11: the owner reported eye whites reading
  /// unnaturally bright across the set. The native ceiling (`SCLERA_LIFT`) was not the
  /// problem — the presets were simply dialling too much of it, and a lifted sclera is
  /// one of the first things that makes a face read as filtered rather than retouched.
  final double eyeBrightening;
  /// Under-eye brightening `0..1`.
  final double underEyeBrightening;

  // ---- Reshape ----

  // ---- Makeup + lenses ----
  /// Iris recolor hex, or null for none.
  final String? eyeColor;
  /// Iris recolor strength `0..1`.
  final double eyeColorOpacity;
  /// Lipstick hex, or null for none.
  final String? lipstick;
  /// Lipstick strength `0..1`.
  final double lipstickOpacity;
  /// Lip finish (see [EffectsState.lipFinish]).
  final String lipFinish;
  /// Eyeshadow hex, or null for none.
  final String? eyeshadow;
  /// Eyeshadow strength `0..1`.
  final double eyeshadowOpacity;
  /// Blush hex, or null for none.
  final String? blush;
  /// Blush strength `0..1`.
  final double blushOpacity;
  /// Eyeliner hex, or null for none.
  final String? eyeliner;
  /// Eyeliner strength `0..1`.
  final double eyelinerOpacity;
  /// Eyeliner style (see [EffectsState.eyelinerStyle]).
  final String eyelinerStyle;
  /// Brow tint hex, or null for none.
  final String? brows;
  /// Brow tint strength `0..1`.
  final double browOpacity;
  /// Contour `0..1`.
  final double contour;
  /// Highlight `0..1`.
  final double highlight;

  /// Who the look is authored for. Carried in the LABEL, not the artwork: the
  /// catalog ships one portrait per look and a men's look is told apart by its
  /// name and by what it does (no lipstick, no shadow, no lenses), which is the
  /// part a user actually chooses on.
  final PresetAudience audience;

  /// Bundled preview thumbnail (portrait rendered through the preset stack).
  String get previewAsset => VideoEffectsPresets.previewAsset(key);
}

/// Who a look is authored for. `unisex` keeps the existing portrait.
enum PresetAudience {
  /// Authored for women.
  women,

  /// Authored for men.
  men,

  /// For everyone.
  unisex,
}

/// Curated FULL-look catalog. Ordering = display order (broad-appeal first,
/// characterful later). Keys are stable API; labels are display-only.
///
/// Every look: smoothing is on (the foundation), and at least TWO non-color
/// families (reshape / retouch / makeup) are active so looks differ in shape
/// and feature treatment, never just tint.
class VideoEffectsPresets {
  /// All bundled presets, in display order.
  static const List<FilterPreset> all = [
    // 1 — الطبيعي المحسّن: the "me but better" default. Skin + subtle reshape
    // + teeth/eye retouch. No visible makeup, no strong grade.
    FilterPreset('fresh', 'Fresh (men)',
        audience: PresetAudience.men,
        smoothing: 0.82,
        clarity: 0.12,
        textureDetail: 0.55,
        whitening: 0.15,
        teethWhitening: 0.35,
        eyeBrightening: 0.15,
        underEyeBrightening: 0.35,
        // A whisper of blush. "Fresh" is the me-but-better look, and with reshape
        // gone from the kit it needs a second non-colour family to be a LOOK rather
        // than a grade — this is the least makeup that still reads as one.
        blush: '#EFA391',
        blushOpacity: 0.18,
        lutKey: 'clean_girl',
        intensity: 0.5,
        glow: 0.15),

    // 2 — ملاك: soft dreamy skin, bigger eyes, hazel lenses, bright whites.
    FilterPreset('angel', 'Angel',
        smoothing: 0.90,
        textureDetail: 0.35,
        whitening: 0.30,
        teethWhitening: 0.30,
        eyeBrightening: 0.24,
        underEyeBrightening: 0.45,
        eyeColor: '#8E6B3F', // hazel lenses
        eyeColorOpacity: 0.45,
        blush: '#F2A488',
        blushOpacity: 0.30,
        highlight: 0.25,
        lutKey: 'clean_girl',
        intensity: 0.6,
        glow: 0.35),

    // 3 — قمر: the glam live-host look — full makeup, wing liner, contour.
    FilterPreset('glam_night', 'Glam Night',
        smoothing: 0.86,
        clarity: 0.12,
        textureDetail: 0.40,
        whitening: 0.20,
        teethWhitening: 0.45,
        eyeBrightening: 0.20,
        lipstick: '#B11226',
        lipstickOpacity: 0.70,
        lipFinish: 'satin',
        eyeshadow: '#8A5A2B',
        eyeshadowOpacity: 0.50,
        eyeliner: '#1A1A1A',
        eyelinerOpacity: 0.75,
        eyelinerStyle: 'wing',
        blush: '#E08A9A',
        blushOpacity: 0.35,
        contour: 0.35,
        highlight: 0.30,
        lutKey: 'paris',
        intensity: 0.55,
        glow: 0.20,
        vignette: 0.20),

    // 4 — عيون خضرا: the lens look — emerald eyes carried by clean skin and
    // a cool grade; liner frames the lenses.
    FilterPreset('emerald', 'Emerald',
        smoothing: 0.84,
        clarity: 0.12,
        textureDetail: 0.45,
        whitening: 0.15,
        eyeBrightening: 0.26,
        eyeColor: '#2E7D5B', // emerald lenses
        eyeColorOpacity: 0.60,
        eyeliner: '#2B2B2B',
        eyelinerOpacity: 0.55,
        lutKey: 'cold_brew',
        intensity: 0.45,
        glow: 0.15),

    // 5 — سوفت روز: romantic soft look — rose makeup family, plumper lips.
    FilterPreset('soft_rose', 'Soft Rose',
        smoothing: 0.86,
        clarity: 0.12,
        textureDetail: 0.40,
        whitening: 0.20,
        underEyeBrightening: 0.30,
        lipstick: '#C85A6B',
        lipstickOpacity: 0.55,
        eyeshadow: '#B76E79',
        eyeshadowOpacity: 0.45,
        blush: '#E08A9A',
        blushOpacity: 0.40,
        lutKey: 'peach_soda',
        intensity: 0.55,
        glow: 0.25),

    // 6 — سمر سطع: warm sunkissed — amber lenses, coral lips, golden grade.
    FilterPreset('sunkissed', 'Sunkissed',
        smoothing: 0.84,
        clarity: 0.12,
        textureDetail: 0.50,
        teethWhitening: 0.40,
        eyeBrightening: 0.18,
        eyeColor: '#B5772E', // amber lenses
        eyeColorOpacity: 0.45,
        lipstick: '#F0654E',
        lipstickOpacity: 0.55,
        lipFinish: 'satin',
        eyeshadow: '#9C5A3C',
        eyeshadowOpacity: 0.45,
        blush: '#F08A6E',
        blushOpacity: 0.40,
        highlight: 0.30,
        lutKey: 'golden_hour',
        intensity: 0.60,
        glow: 0.30),

    // 7 — حاد وواثق: the sculpted look — strong slim/contour, berry lips,
    // smoky eyes. Reads instantly different from every soft look above.
    FilterPreset('sculpted', 'Sculpted',
        smoothing: 0.82,
        clarity: 0.12,
        textureDetail: 0.55,
        teethWhitening: 0.35,
        lipstick: '#7D2240',
        lipstickOpacity: 0.70,
        lipFinish: 'matte',
        eyeshadow: '#4A4458',
        eyeshadowOpacity: 0.55,
        eyeliner: '#141414',
        eyelinerOpacity: 0.70,
        contour: 0.45,
        highlight: 0.20,
        lutKey: 'matte_fade',
        intensity: 0.50,
        vignette: 0.25),

    // 8 — بيبي فيس: maximum soft — heavy smoothing, big eyes, short chin,
    // soft satin pink; the classic "cute" live filter.
    FilterPreset('baby_face', 'Baby Face',
        smoothing: 0.94,
        clarity: 0.12,
        textureDetail: 0.25,
        whitening: 0.30,
        underEyeBrightening: 0.40,
        lipstick: '#E07A9A',
        lipstickOpacity: 0.45,
        lipFinish: 'satin',
        blush: '#F2A488',
        blushOpacity: 0.45,
        lutKey: 'peach_soda',
        intensity: 0.50,
        glow: 0.30),

    // 9 — سهرة سينمائية: evening drama — sapphire lenses, wing liner, cinema
    // grade. The most stylized look kept from the color era, now with a face.
    FilterPreset('cinema_night', 'Cinema Night',
        smoothing: 0.84,
        clarity: 0.12,
        textureDetail: 0.45,
        eyeBrightening: 0.20,
        eyeColor: '#2A5CA6', // sapphire lenses
        eyeColorOpacity: 0.55,
        lipstick: '#9B1B30',
        lipstickOpacity: 0.65,
        eyeliner: '#101018',
        eyelinerOpacity: 0.75,
        eyelinerStyle: 'wing',
        contour: 0.25,
        lutKey: 'cinema',
        intensity: 0.55,
        grain: 0.10,
        vignette: 0.30),

    // 10 — صافي: retouch-only for men / natural hosts — skin, teeth, eyes,
    // zero makeup, zero visible grade. The "I'm not wearing a filter" filter.
    FilterPreset('clear', 'Clear (men)',
        audience: PresetAudience.men,
        smoothing: 0.80,
        clarity: 0.12,
        textureDetail: 0.60,
        teethWhitening: 0.40,
        eyeBrightening: 0.18,
        underEyeBrightening: 0.35,),

    // ---- Men's looks -------------------------------------------------------
    // No lipstick, no eyeshadow, no blush, no lenses. What is left is skin,
    // retouch and grade — which is the whole ask: a man wants to look like
    // himself on a good day, not like he is wearing something.
    //
    // 'clear' and 'fresh' above are the other two; they were authored this way
    // before the split and are tagged rather than duplicated.

    // 11 — رجالي: حادّ. Definition first — clarity high, smoothing still at the
    // shared floor so the skin is clean without going soft.
    FilterPreset('men_sharp', 'Sharp (men)',
        audience: PresetAudience.men,
        smoothing: 0.80,
        clarity: 0.28,
        textureDetail: 0.70,
        teethWhitening: 0.45,
        eyeBrightening: 0.20,
        underEyeBrightening: 0.40,
        contour: 0.20,
        lutKey: 'crisp_clean',
        intensity: 0.45),

    // 12 — رجالي: سينما. The warm, slightly graded broadcast look — for a host
    // on camera rather than a selfie.
    FilterPreset('men_cinema', 'Cinema (men)',
        audience: PresetAudience.men,
        smoothing: 0.86,
        clarity: 0.18,
        textureDetail: 0.55,
        teethWhitening: 0.40,
        eyeBrightening: 0.18,
        underEyeBrightening: 0.45,
        contour: 0.25,
        lutKey: 'cinema',
        intensity: 0.50,
        vignette: 0.20),
  ];

  /// Lookup by key, or null.
  static FilterPreset? byKey(String? key) {
    if (key == null) return null;
    for (final p in all) {
      if (p.key == key) return p;
    }
    return null;
  }

  /// Full asset key of the bundled preview thumbnail for the preset [key]
  /// (same as [FilterPreset.previewAsset]). Use it with `Image.asset(...)`.
  static String previewAsset(String key) => '$kFilterAssetRoot/previews/preset_$key.jpg';

  /// Returns [current] with the full look of [preset] applied, or with every
  /// preset-owned field cleared when [preset] is null.
  ///
  /// A preset is a FULL look (owner decision 2026-08-08): color tail + skin +
  /// retouch + makeup + lenses. Accessories and background are the only families
  /// a preset never touches. Used by [VideoEffectsProcessor.applyPreset] and
  /// `LiveFilterService.applyPreset`, so both give the same result.
  static EffectsState applyTo(EffectsState current, FilterPreset? preset) {
    if (preset == null) {
      return current.copyWith(
        filterKey: null,
        filterIntensity: 1.0,
        smoothing: 0.0,
        textureDetail: 0.5,
        clarity: 0.0,
        glow: 0.0,
        grain: 0.0,
        vignette: 0.0,
        whitening: 0.0,
        teethWhitening: 0.0,
        eyeBrightening: 0.0,
        underEyeBrightening: 0.0,
        eyeColor: null,
        lipstick: null,
        eyeshadow: null,
        blush: null,
        eyeliner: null,
        brows: null,
        contour: 0.0,
        highlight: 0.0,
      );
    }
    return current.copyWith(
      filterKey: preset.lutKey,
      filterIntensity: preset.intensity.clamp(0.0, 1.0),
      smoothing: preset.smoothing.clamp(0.0, 1.0),
      textureDetail: preset.textureDetail.clamp(0.0, 1.0),
      clarity: preset.clarity.clamp(-1.0, 1.0),
      glow: preset.glow.clamp(0.0, 1.0),
      grain: preset.grain.clamp(0.0, 1.0),
      vignette: preset.vignette.clamp(0.0, 1.0),
      whitening: preset.whitening.clamp(0.0, 1.0),
      teethWhitening: preset.teethWhitening.clamp(0.0, 1.0),
      eyeBrightening: preset.eyeBrightening.clamp(0.0, 1.0),
      underEyeBrightening: preset.underEyeBrightening.clamp(0.0, 1.0),
      eyeColor: preset.eyeColor,
      eyeColorOpacity: preset.eyeColorOpacity.clamp(0.0, 1.0),
      lipstick: preset.lipstick,
      lipstickOpacity: preset.lipstickOpacity.clamp(0.0, 1.0),
      lipFinish: preset.lipFinish,
      eyeshadow: preset.eyeshadow,
      eyeshadowOpacity: preset.eyeshadowOpacity.clamp(0.0, 1.0),
      blush: preset.blush,
      blushOpacity: preset.blushOpacity.clamp(0.0, 1.0),
      eyeliner: preset.eyeliner,
      eyelinerOpacity: preset.eyelinerOpacity.clamp(0.0, 1.0),
      eyelinerStyle: preset.eyelinerStyle,
      brows: preset.brows,
      browOpacity: preset.browOpacity.clamp(0.0, 1.0),
      contour: preset.contour.clamp(0.0, 1.0),
      highlight: preset.highlight.clamp(0.0, 1.0),
    );
  }
}
