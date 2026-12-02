import 'package:flutter/foundation.dart';

import '../engine/filter_engine.dart';
import '../live_filter_service.dart';
import 'live_filter_model.dart';

const String _base = 'live_filter';

/// State and actions of the filter bottom sheet.
///
/// Every change is pushed to [LiveFilterService] (the single source of truth for
/// the live configuration). The sheet rebuilds only what changed: each part of
/// the UI listens to its own id through [listenable] (for example [skinId]), so
/// dragging a slider does not rebuild the whole sheet.
class LiveFilterSheetController extends ChangeNotifier {
  /// Creates the controller. [service] is for tests; the app uses the shared one.
  LiveFilterSheetController({LiveFilterService? service}) : _service = service ?? LiveFilterService.instance;

  final LiveFilterService _service;

  final Map<String, _IdNotifier> _notifiers = {};
  bool _disposed = false;

  /// A [Listenable] that fires when the part of the UI with this [id] must rebuild.
  Listenable listenable(String id) => _notifiers.putIfAbsent(id, _IdNotifier.new);

  void _notifyIds(Iterable<String> ids) {
    if (_disposed) return;
    for (final id in ids.toSet()) {
      _notifiers[id]?.fire();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    for (final n in _notifiers.values) {
      n.dispose();
    }
    _notifiers.clear();
    super.dispose();
  }

  /// Catalog filters shown in the Filters tab.
  List<LiveFilterModel> filters = LiveFilterModel.all;

  /// False while the native pipeline is still starting. Live value: listen to [readyListenable] to rebuild.
  bool get isReady => _service.isReady;

  /// Fires when the pipeline becomes ready (or is released).
  Listenable get readyListenable => _service.readyListenable;

  /// Live configuration (single source of truth lives in the common service).
  EffectsState get config => _service.config;

  /// Id of the filter intensity slider.
  static const String filterIntensityId = _base;

  /// Id of the Retouch / Skin tone tabs.
  static const String skinId = "${_base}_skin";

  /// Id of the Makeup tab.
  static const String makeupId = "${_base}_makeup";

  /// Id of the Accessories tab.
  static const String accessoryId = "${_base}_accessory";

  /// Id of the Effects tab.
  static const String effectsId = "${_base}_effects";

  /// Id of one filter tile.
  static String itemId(String? key) => "${_base}_${key ?? "none"}";

  /// Push a configuration change to the common service and rebuild only the given ids.
  void onChange(EffectsState Function(EffectsState current) change, List<String> ids) {
    _service.update(change);
    _notifyIds(ids);
  }

  // ---------------------------------------------------------------- FILTERS

  /// Selects a LUT filter (the same one again is ignored).
  void onSelectFilter(LiveFilterModel filter) {
    final previousKey = config.filterKey;
    if (filter.key == previousKey) return;

    onChange((s) => s.copyWith(filterKey: filter.key), [itemId(previousKey), itemId(filter.key), filterIntensityId]);
  }

  /// Strength of the selected LUT filter.
  void onChangeIntensity(double value) => onChange((s) => s.copyWith(filterIntensity: value), [filterIntensityId]);

  // ----------------------------------------------------------------- PRESETS

  /// Kept in the common service (not here) so the highlighted preset survives closing / reopening the sheet.
  String? get selectedPresetKey => _service.selectedPresetKey;
  set selectedPresetKey(String? value) => _service.selectedPresetKey = value;

  /// A preset is a complete look; it replaces the preset-owned fields in one push
  /// (accessories and background are never touched), exactly like the package's own `applyPreset`.
  void onSelectPreset(FilterPreset? preset) {
    final previousKey = selectedPresetKey;
    selectedPresetKey = preset?.key;

    onChange((s) {
      if (preset == null) {
        return s.copyWith(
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
      return s.copyWith(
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
    }, [presetId(previousKey), presetId(selectedPresetKey), filterIntensityId, skinId, makeupId, effectsId, ..._allFilterItemIds()]);
  }

  /// Id of one preset tile.
  static String presetId(String? key) => "${_base}_preset_${key ?? "none"}";

  /// A preset can change the selected LUT, so refresh every filter tile.
  List<String> _allFilterItemIds() => [itemId(null), for (final f in filters) itemId(f.key)];

  // ----------------------------------------------------------------- EFFECTS

  /// Background blur amount.
  void onChangeBackgroundBlur(double value) => onChange((s) => s.copyWith(backgroundBlur: value), [effectsId]);
  /// Glow amount.
  void onChangeGlow(double value) => onChange((s) => s.copyWith(glow: value), [effectsId]);
  /// Film grain amount.
  void onChangeGrain(double value) => onChange((s) => s.copyWith(grain: value), [effectsId]);
  /// Vignette amount.
  void onChangeVignette(double value) => onChange((s) => s.copyWith(vignette: value), [effectsId]);

  // ---------------------------------------------------------- SKIN & RETOUCH

  /// Smoothing drives pore texture too (same pairing the package's own UI uses).
  void onChangeSmoothing(double value) => onChange((s) => s.copyWith(smoothing: value, textureDetail: 1.0 - value), [skinId]);

  /// Whitening amount.
  void onChangeWhitening(double value) => onChange((s) => s.copyWith(whitening: value), [skinId]);
  /// Clarity (-1..1).
  void onChangeClarity(double value) => onChange((s) => s.copyWith(clarity: value), [skinId]);
  /// Warm/cool skin tone shift.
  void onChangeSkinToneShift(double value) => onChange((s) => s.copyWith(skinToneShift: value), [skinId]);

  /// Slider value remembered per skin-tone type, so every tone (Warm, Cool, Pink ...) keeps its OWN intensity
  /// instead of all of them sharing one value.
  final Map<String, double> _toneIntensities = {};

  /// Choosing a tone preset (or None) clears the warm/cool shift: the two are mutually exclusive in the UI.
  /// The tone comes back with the intensity it was last set to (full strength the first time).
  void onSelectSkinTone(String? key) {
    final restored = key == null ? 1.0 : (_toneIntensities[key] ?? 1.0);
    onChange((s) => s.copyWith(skinColor: key, skinToneShift: 0, skinColorIntensity: restored), [skinId]);
  }

  /// Switching to warm/cool shift clears the tone preset.
  void onSelectToneShiftMode() => onChange((s) => s.copyWith(skinColor: null, skinColorIntensity: 1), [skinId]);

  /// Clears the warm/cool tone shift.
  void onClearToneShift() => onChange((s) => s.copyWith(skinToneShift: 0), [skinId]);
  /// Intensity of the selected skin tone (remembered per tone).
  void onChangeSkinToneIntensity(double value) {
    final key = config.skinColor;
    if (key != null) _toneIntensities[key] = value; // remember it for THIS tone only
    onChange((s) => s.copyWith(skinColorIntensity: value), [skinId]);
  }
  /// Teeth whitening amount.
  void onChangeTeethWhitening(double value) => onChange((s) => s.copyWith(teethWhitening: value), [skinId]);
  /// Eye brightening amount.
  void onChangeEyeBrightening(double value) => onChange((s) => s.copyWith(eyeBrightening: value), [skinId]);
  /// Under-eye brightening amount.
  void onChangeUnderEye(double value) => onChange((s) => s.copyWith(underEyeBrightening: value), [skinId]);
  /// Face contour amount.
  void onChangeContour(double value) => onChange((s) => s.copyWith(contour: value), [skinId, makeupId]);
  /// Face highlight amount.
  void onChangeHighlight(double value) => onChange((s) => s.copyWith(highlight: value), [skinId, makeupId]);

  // ------------------------------------------------------------------ MAKEUP

  /// Lipstick shade (null clears it).
  void onSelectLipstick(MakeupShade? shade) => onChange((s) => s.copyWith(lipstick: shade?.hex, lipstickOpacity: shade?.opacity ?? s.lipstickOpacity), [makeupId]);

  /// Lip finish (e.g. satin, matte, gloss).
  void onSelectLipFinish(String finish) => onChange((s) => s.copyWith(lipFinish: finish), [makeupId]);

  /// Eyeshadow shade (null clears it).
  void onSelectEyeshadow(MakeupShade? shade) => onChange((s) => s.copyWith(eyeshadow: shade?.hex, eyeshadowOpacity: shade?.opacity ?? s.eyeshadowOpacity), [makeupId]);

  /// Blush shade (null clears it).
  void onSelectBlush(MakeupShade? shade) => onChange((s) => s.copyWith(blush: shade?.hex, blushOpacity: shade?.opacity ?? s.blushOpacity), [makeupId]);

  /// Eye color shade (null clears it).
  void onSelectEyeColor(MakeupShade? shade) => onChange((s) => s.copyWith(eyeColor: shade?.hex, eyeColorOpacity: shade?.opacity ?? s.eyeColorOpacity), [makeupId]);

  /// A look fully defines the makeup (set-or-clear every field), so nothing from a previous mix leaks in.
  void onSelectLook(MakeupLook? look) {
    onChange((s) {
      if (look == null) {
        return s.copyWith(
          lipstick: null,
          lipFinish: 'satin',
          lipStyle: 'full',
          eyeshadow: null,
          eyeshadowColor2: null,
          eyeshadowShimmer: 0.0,
          blush: null,
          eyeColor: null,
          brows: null,
          eyeliner: null,
          eyelinerStyle: 'classic',
          contour: 0.0,
          highlight: 0.0,
        );
      }
      return s.copyWith(
        lipstick: look.lipstick,
        lipstickOpacity: look.lipstickOpacity,
        lipFinish: look.lipFinish,
        lipStyle: look.lipStyle,
        eyeshadow: look.eyeshadow,
        eyeshadowOpacity: look.eyeshadowOpacity,
        eyeshadowColor2: look.eyeshadowColor2,
        eyeshadowShimmer: look.eyeshadowShimmer,
        blush: look.blush,
        blushOpacity: look.blushOpacity,
        eyeColor: look.eyeColor,
        eyeColorOpacity: look.eyeColorOpacity,
        brows: look.brows,
        browOpacity: look.browOpacity,
        eyeliner: look.eyeliner,
        eyelinerOpacity: look.eyelinerOpacity,
        eyelinerStyle: look.eyelinerStyle,
        contour: look.contour,
        highlight: look.highlight,
      );
    }, [makeupId, skinId]);
  }

  /// Key of the look whose every field matches the current makeup (null if the user mixed custom shades).
  String? get activeLookKey {
    final s = config;
    for (final look in VideoEffectsMakeup.looks) {
      if (s.lipstick == look.lipstick &&
          s.lipFinish == look.lipFinish &&
          s.eyeshadow == look.eyeshadow &&
          s.blush == look.blush &&
          s.eyeColor == look.eyeColor &&
          s.brows == look.brows &&
          s.eyeliner == look.eyeliner) {
        return look.key;
      }
    }
    return null;
  }

  // ------------------------------------------------------------- ACCESSORIES

  /// Whether the accessory with this [key] is on.
  bool isAccessoryOn(String key) {
    final s = config;
    switch (key) {
      case 'glasses':
        return s.glasses;
      case 'crown':
        return s.crown;
      case 'catEars':
        return s.catEars;
      case 'sunglasses':
        return s.sunglasses;
      case 'flowerCrown':
        return s.flowerCrown;
      case 'partyHat':
        return s.partyHat;
      case 'bunnyEars':
        return s.bunnyEars;
      case 'mustache':
        return s.mustache;
      case 'halo':
        return s.halo;
    }
    return false;
  }

  /// Turns the accessory with this [key] on or off.
  void onToggleAccessory(String key) {
    final on = !isAccessoryOn(key);
    onChange((s) {
      switch (key) {
        case 'glasses':
          return s.copyWith(glasses: on);
        case 'crown':
          return s.copyWith(crown: on);
        case 'catEars':
          return s.copyWith(catEars: on);
        case 'sunglasses':
          return s.copyWith(sunglasses: on);
        case 'flowerCrown':
          return s.copyWith(flowerCrown: on);
        case 'partyHat':
          return s.copyWith(partyHat: on);
        case 'bunnyEars':
          return s.copyWith(bunnyEars: on);
        case 'mustache':
          return s.copyWith(mustache: on);
        case 'halo':
          return s.copyWith(halo: on);
      }
      return s;
    }, [accessoryId]);
  }

  // ------------------------------------------------------------------- RESET

  /// Remove every effect and return to the original camera output.
  void onReset() {
    final previousPresetKey = selectedPresetKey;
    selectedPresetKey = null;
    resetVersion++;
    _toneIntensities.clear();
    _service.reset();

    // Every list listens to its own id (a plain update() would not reach them), so refresh them all:
    // presets, filters, skin/tone, makeup, accessories and effects all fall back to "None".
    _notifyIds([filterIntensityId, skinId, makeupId, accessoryId, effectsId, presetId(previousPresetKey), presetId(null), ..._allFilterItemIds()]);
  }

  /// Bumped on every reset so tabs that keep local selection state (e.g. tone shift mode) can clear it.
  int resetVersion = 0;
}

class _IdNotifier extends ChangeNotifier {
  void fire() => notifyListeners();
}
