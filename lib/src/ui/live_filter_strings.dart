/// Every text the filter bottom sheet shows.
///
/// The defaults are English. Pass your own (for example from your
/// localization system) when you open the sheet:
///
/// ```dart
/// LiveFilterStrings(presets: 'Presets'.tr, reset: 'Reset'.tr)
/// ```
///
/// Names that come from the package catalog (filter, preset, look and skin
/// tone names) are not part of this class; they stay in English.
class LiveFilterStrings {
  /// Creates the strings; every field has an English default.
  const LiveFilterStrings({
    this.presets = 'Presets',
    this.filters = 'Filters',
    this.retouch = 'Retouch',
    this.skinTone = 'Skin tone',
    this.makeup = 'Makeup',
    this.accessories = 'Accessories',
    this.effects = 'Effects',
    this.reset = 'Reset',
    this.starting = 'Filter is starting, please wait...',
    this.none = 'None',
    this.smoothing = 'Smoothing',
    this.whitening = 'Whitening',
    this.clarity = 'Clarity',
    this.teethWhitening = 'Teeth whitening',
    this.eyeBrightening = 'Eye brightening',
    this.underEye = 'Under-eye',
    this.contour = 'Contour',
    this.highlight = 'Highlight',
    this.toneShift = 'Tone shift',
    this.intensity = 'Intensity',
    this.looks = 'Looks',
    this.lipstick = 'Lipstick',
    this.eyeshadow = 'Eyeshadow',
    this.blush = 'Blush',
    this.eyeColor = 'Eye color',
    this.backgroundBlur = 'Background blur',
    this.glow = 'Glow',
    this.filmGrain = 'Film grain',
    this.vignette = 'Vignette',
    this.needFace = 'Keep your face visible to the camera for this effect.',
  });

  // ---- Tab titles
  /// Tab: ready-made looks that combine several effects.
  final String presets;

  /// Tab: LUT colour filters.
  final String filters;

  /// Tab: skin retouch / beauty sliders.
  final String retouch;

  /// Tab: skin tone.
  final String skinTone;

  /// Tab: makeup.
  final String makeup;

  /// Tab: 3D accessories (hidden unless `showAccessories` is true).
  final String accessories;

  /// Tab: background blur, glow, grain and vignette.
  final String effects;

  // ---- Header and hints
  /// Reset button.
  final String reset;

  /// Hint shown while the filter engine is still starting.
  final String starting;

  /// "No filter / no preset / no look" item.
  final String none;

  // ---- Retouch tab
  /// Skin smoothing slider.
  final String smoothing;

  /// Skin whitening slider.
  final String whitening;

  /// Clarity slider.
  final String clarity;

  /// Teeth whitening slider.
  final String teethWhitening;

  /// Eye brightening slider.
  final String eyeBrightening;

  /// Under-eye brightening slider.
  final String underEye;

  /// Face contour slider.
  final String contour;

  /// Face highlight slider.
  final String highlight;

  // ---- Skin tone tab
  /// Label of the tone-shift mode.
  final String toneShift;

  /// Suffix for a skin-tone intensity slider, e.g. "Warm Intensity".
  final String intensity;

  // ---- Makeup tab
  /// Makeup looks section title.
  final String looks;

  /// Lipstick section title.
  final String lipstick;

  /// Eyeshadow section title.
  final String eyeshadow;

  /// Blush section title.
  final String blush;

  /// Eye colour section title.
  final String eyeColor;

  // ---- Effects tab
  /// Background blur slider.
  final String backgroundBlur;

  /// Glow slider.
  final String glow;

  /// Film grain slider.
  final String filmGrain;

  /// Vignette slider.
  final String vignette;

  // ---- Hints
  /// Hint under effects that need a visible face (makeup, accessories).
  final String needFace;
}
