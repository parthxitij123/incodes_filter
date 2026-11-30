import 'effects_state.dart';
import 'live_filter_assets.dart';

/// A bundled LUT color filter.
///
/// Each filter is a 512×512 square LUT PNG (the same format a third-party
/// beauty-effects ColorfulStyle / FaceWhitening resource ships in) consumed by the native LUT
/// pass. [asset] is a Flutter asset key resolvable with `rootBundle` /
/// `AssetImage` from any package in the app.
class VideoEffectFilter {
  /// Stable key passed to [VideoEffectsProcessor.setFilter]. e.g. `fresh`.
  final String key;

  /// Human-readable label for pickers. e.g. `Fresh`.
  final String label;

  /// Packaged asset path of the 512×512 LUT PNG.
  final String asset;

  /// Creates a filter entry.
  const VideoEffectFilter(this.key, this.label, this.asset);
}

/// Catalog of the LUT color filters bundled with this package (sourced from a
/// third-party beauty-effects ColorfulStyle + FaceWhitening resource set, which are plain square LUTs).
///
/// Only LUT-based effects live here — they run in the DIY native pipeline with
/// no third-party engine. The other bundled resources (makeup `.lua`, 3D pendants,
/// `.model` AI files, skin-color/rosy/clarity) are engine-proprietary and are
/// NOT part of this catalog; see README "Using the third-party asset set".
class VideoEffectsFilters {
  VideoEffectsFilters._();

  static const String _dir = '$kFilterAssetRoot/luts';

  /// All bundled LUT filters, in display order.
  static const List<VideoEffectFilter> all = [
    VideoEffectFilter('fresh', 'Fresh', '$_dir/fresh.png'),
    VideoEffectFilter('night', 'Night', '$_dir/night.png'),
    VideoEffectFilter('autumn', 'Autumn', '$_dir/autumn.png'),
    VideoEffectFilter('brighten', 'Brighten', '$_dir/brighten.png'),
    VideoEffectFilter('sunset', 'Sunset', '$_dir/sunset.png'),
    VideoEffectFilter('cool', 'Cool', '$_dir/cool.png'),
    VideoEffectFilter('sweet', 'Sweet', '$_dir/sweet.png'),
    VideoEffectFilter('cozily', 'Cozily', '$_dir/cozily.png'),
    VideoEffectFilter('creamy', 'Creamy', '$_dir/creamy.png'),
    VideoEffectFilter('film_like', 'Film', '$_dir/film_like.png'),
    // Global-style LUTs lifted from the third-party beauty resources (each a single
    // `type:"style"` LUT PNG — no face mask / engine needed).
    VideoEffectFilter('whitening', 'Whitening', '$_dir/whitening.png'),
    VideoEffectFilter('rosy', 'Rosy', '$_dir/rosy.png'),
    VideoEffectFilter('clarity', 'Clarity', '$_dir/clarity.png'),
    // Owner-supplied pack (2026-06-10), converted from .cube to square LUT PNG.
    VideoEffectFilter('vivid_skin', 'Vivid Skin', '$_dir/vivid_skin.png'),
    VideoEffectFilter('romance', 'Romance', '$_dir/romance.png'),
    VideoEffectFilter('peachy', 'Peachy', '$_dir/peachy.png'),
    VideoEffectFilter('ocean_blue', 'Ocean Blue', '$_dir/ocean_blue.png'),
    VideoEffectFilter('cinema', 'Cinema', '$_dir/cinema.png'),
    VideoEffectFilter('classic_film', 'Classic Film', '$_dir/classic_film.png'),
    VideoEffectFilter('summer', 'Summer', '$_dir/summer.png'),
    VideoEffectFilter('tokyo', 'Tokyo', '$_dir/tokyo.png'),
    VideoEffectFilter('portra', 'Portra', '$_dir/portra.png'),
    VideoEffectFilter('infrared', 'Infrared', '$_dir/infrared.png'),
    VideoEffectFilter('crimson', 'Crimson', '$_dir/crimson.png'),
    VideoEffectFilter('spring', 'Spring', '$_dir/spring.png'),
    VideoEffectFilter('hollywood', 'Hollywood', '$_dir/hollywood.png'),
    VideoEffectFilter('madmax', 'Mad Max', '$_dir/madmax.png'),
    // TikTok-style base grades (2026-06): warm low-contrast "clean girl glow",
    // cool faded "aesthetic", and the muted-brown "latte" trend. Best paired with
    // the glow/grain/vignette color-post tail + a partial filterIntensity.
    VideoEffectFilter('clean_girl', 'Clean Girl', '$_dir/clean_girl.png'),
    VideoEffectFilter('cool_aesthetic', 'Cool Aesthetic', '$_dir/cool_aesthetic.png'),
    VideoEffectFilter('latte', 'Latte', '$_dir/latte.png'),
    // Color-science looks generated in-house (2026-06) as clean 64-level square
    // LUTs — see tool/ pipeline. Previews rendered from the bundled portrait.
    VideoEffectFilter('teal_orange', 'Teal & Orange', '$_dir/teal_orange.png'),
    VideoEffectFilter('golden_hour', 'Golden Hour', '$_dir/golden_hour.png'),
    VideoEffectFilter('sunset_glow', 'Sunset Glow', '$_dir/sunset_glow.png'),
    VideoEffectFilter('vibrant_pop', 'Vibrant Pop', '$_dir/vibrant_pop.png'),
    VideoEffectFilter('crisp_clean', 'Crisp Clean', '$_dir/crisp_clean.png'),
    VideoEffectFilter('vintage_warm', 'Vintage Warm', '$_dir/vintage_warm.png'),
    VideoEffectFilter('faded_film', 'Faded Film', '$_dir/faded_film.png'),
    VideoEffectFilter('matte_fade', 'Matte Fade', '$_dir/matte_fade.png'),
    VideoEffectFilter('moody_blue', 'Moody Blue', '$_dir/moody_blue.png'),
    VideoEffectFilter('cold_winter', 'Cold Winter', '$_dir/cold_winter.png'),
    VideoEffectFilter('dreamy_pink', 'Dreamy Pink', '$_dir/dreamy_pink.png'),
    VideoEffectFilter('emerald', 'Emerald', '$_dir/emerald.png'),
    VideoEffectFilter('cyberpunk', 'Cyberpunk', '$_dir/cyberpunk.png'),
    VideoEffectFilter('sepia', 'Sepia', '$_dir/sepia.png'),
    VideoEffectFilter('noir_bw', 'Noir B&W', '$_dir/noir_bw.png'),
    VideoEffectFilter('silver_bw', 'Silver B&W', '$_dir/silver_bw.png'),
    // In-house color-science pack (2026-07, tool/lutgen.py): trend looks that
    // back the one-tap presets (VideoEffectsPresets) but work standalone too.
    // All skin-protected except the stylized B&W/VHS looks.
    VideoEffectFilter('cold_brew', 'Cold Brew', '$_dir/cold_brew.png'),
    VideoEffectFilter('paris', 'Paris', '$_dir/paris.png'),
    VideoEffectFilter('ibiza_pop', 'Ibiza Pop', '$_dir/ibiza_pop.png'),
    VideoEffectFilter('y2k_chrome', 'Y2K Chrome', '$_dir/y2k_chrome.png'),
    VideoEffectFilter('vhs_warm', 'VHS Warm', '$_dir/vhs_warm.png'),
    VideoEffectFilter('noir_soft', 'Noir Soft', '$_dir/noir_soft.png'),
    VideoEffectFilter('noir_high', 'Noir High', '$_dir/noir_high.png'),
    VideoEffectFilter('peach_soda', 'Peach Soda', '$_dir/peach_soda.png'),
    VideoEffectFilter('malibu', 'Malibu', '$_dir/malibu.png'),
    VideoEffectFilter('espresso', 'Espresso', '$_dir/espresso.png'),
    VideoEffectFilter('icy_blue', 'Icy Blue', '$_dir/icy_blue.png'),
    VideoEffectFilter('rosewood', 'Rosewood', '$_dir/rosewood.png'),
  ];

  /// The asset path for a filter [key], or null for an unknown / cleared key.
  static String? assetFor(String? key) {
    if (key == null) return null;
    for (final f in all) {
      if (f.key == key) return f.asset;
    }
    return null;
  }

  /// Preview thumbnail (a portrait with the filter applied) for pickers.
  /// Generated offline into `assets/previews/<key>.jpg`. Pass null for the
  /// unfiltered "none" preview.
  static String previewFor(String? key) =>
      '$kFilterAssetRoot/previews/${key ?? 'none'}.jpg';

  /// Preview thumbnail for a skin-tone preset (same portrait, skin LUT grade).
  static String skinPreviewFor(String? key) =>
      '$kFilterAssetRoot/previews/${key == null ? 'none' : 'skin_$key'}.jpg';
}

/// A skin-tone preset (dual-LUT grade: a skin LUT applied over skin regions, a
/// background LUT elsewhere; from a third-party beauty-effects SkinColorResources set). Both LUTs are
/// 512² square LUTs.
class VideoEffectSkinTone {
  /// Stable key, e.g. `nuanbai`.
  final String key; // 'nuanbai'
  /// Display label, e.g. `Warm`.
  final String label; // 'Warm'
  /// Asset key of the LUT applied to skin regions.
  final String skinAsset; // filter_skin.png
  /// Asset key of the LUT applied to the background.
  final String bgAsset; // filter_bg.png
  /// Creates a skin-tone entry.
  const VideoEffectSkinTone(this.key, this.label, this.skinAsset, this.bgAsset);
}

/// Catalog of bundled skin-tone presets (`assets/skin/<key>/`).
class VideoEffectsSkinTones {
  VideoEffectsSkinTones._();

  static const String _dir = '$kFilterAssetRoot/skin';

  /// All bundled skin-tone presets, in display order.
  static const List<VideoEffectSkinTone> all = [
    VideoEffectSkinTone('nuanbai', 'Warm', '$_dir/nuanbai/filter_skin.png',
        '$_dir/nuanbai/filter_bg.png'),
    VideoEffectSkinTone('lengbai', 'Cool', '$_dir/lengbai/filter_skin.png',
        '$_dir/lengbai/filter_bg.png'),
    VideoEffectSkinTone('fenbai', 'Pink', '$_dir/fenbai/filter_skin.png',
        '$_dir/fenbai/filter_bg.png'),
    VideoEffectSkinTone('xiaomai', 'Wheat', '$_dir/xiaomai/filter_skin.png',
        '$_dir/xiaomai/filter_bg.png'),
    VideoEffectSkinTone('meihei', 'Tan', '$_dir/meihei/filter_skin.png',
        '$_dir/meihei/filter_bg.png'),
  ];

  /// The skin tone for [key], or null for an unknown / cleared key.
  static VideoEffectSkinTone? byKey(String? key) {
    if (key == null) return null;
    for (final t in all) {
      if (t.key == key) return t;
    }
    return null;
  }
}

/// A landmark-positioned PNG accessory overlay (glasses / crown / cat-ears),
/// drawn by the native FaceLandmarker pass. [asset] is a Flutter asset key.
class VideoEffectAccessory {
  /// Stable key matching the [EffectsState] toggle, e.g. `glasses`.
  final String key;

  /// Human-readable label for pickers. e.g. `Glasses`.
  final String label;

  /// Packaged PNG asset path (transparent background, faces the camera).
  final String asset;

  /// Creates an accessory entry.
  const VideoEffectAccessory(this.key, this.label, this.asset);
}

/// Catalog of the bundled PNG accessories (`assets/accessories/<key>.png`).
///
/// The shipped art are realistic 3D renders with transparent backgrounds. Each
/// is drawn by the native [FaceLandmarker] pass, scaled/rotated from the temple
/// + nose/forehead landmarks (see `drawAccessory` in the native FaceEffects).
class VideoEffectsAccessories {
  VideoEffectsAccessories._();

  static const String _dir =
      '$kFilterAssetRoot/accessories';

  /// All bundled accessories, in display order.
  static const List<VideoEffectAccessory> all = [
    VideoEffectAccessory('glasses', 'Glasses', '$_dir/glasses.png'),
    VideoEffectAccessory('crown', 'Crown', '$_dir/crown.png'),
    VideoEffectAccessory('catEars', 'Cat Ears', '$_dir/cat_ears.png'),
    VideoEffectAccessory('sunglasses', 'Sunglasses', '$_dir/sunglasses.png'),
    VideoEffectAccessory('flowerCrown', 'Flower Crown', '$_dir/flower_crown.png'),
    VideoEffectAccessory('partyHat', 'Party Hat', '$_dir/party_hat.png'),
    VideoEffectAccessory('bunnyEars', 'Bunny Ears', '$_dir/bunny_ears.png'),
    VideoEffectAccessory('mustache', 'Mustache', '$_dir/mustache.png'),
    VideoEffectAccessory('halo', 'Halo', '$_dir/halo.png'),
  ];

  /// The PNG asset path for an accessory [key], or null for an unknown key.
  static String? assetFor(String? key) {
    if (key == null) return null;
    for (final a in all) {
      if (a.key == key) return a.asset;
    }
    return null;
  }

  /// Whether the accessory [key] is switched on in [s] (false for an unknown key).
  static bool isEnabled(EffectsState s, String key) => switch (key) {
        'glasses' => s.glasses,
        'crown' => s.crown,
        'catEars' => s.catEars,
        'sunglasses' => s.sunglasses,
        'flowerCrown' => s.flowerCrown,
        'partyHat' => s.partyHat,
        'bunnyEars' => s.bunnyEars,
        'mustache' => s.mustache,
        'halo' => s.halo,
        _ => false,
      };

  /// Returns [s] with the accessory [key] switched [on] (unchanged for an unknown key).
  static EffectsState setEnabled(EffectsState s, String key, bool on) => switch (key) {
        'glasses' => s.copyWith(glasses: on),
        'crown' => s.copyWith(crown: on),
        'catEars' => s.copyWith(catEars: on),
        'sunglasses' => s.copyWith(sunglasses: on),
        'flowerCrown' => s.copyWith(flowerCrown: on),
        'partyHat' => s.copyWith(partyHat: on),
        'bunnyEars' => s.copyWith(bunnyEars: on),
        'mustache' => s.copyWith(mustache: on),
        'halo' => s.copyWith(halo: on),
        _ => s,
      };
}

/// A curated makeup shade — a hex color plus a recommended opacity for one
/// region (lipstick / eyeshadow / blush / eye color). Feed [hex] + [opacity]
/// straight into the matching `VideoEffectsProcessor` setter.
class MakeupShade {
  /// Stable key, e.g. `classic_red`.
  final String key;

  /// Human-readable label, e.g. `Classic Red`.
  final String label;

  /// `#RRGGBB` color.
  final String hex;

  /// Recommended strength `0.0..1.0` for this shade.
  final double opacity;

  /// Creates a makeup shade.
  const MakeupShade(this.key, this.label, this.hex, this.opacity);
}

/// A full makeup look bundling coordinated shades across regions. Apply it in
/// one call with `VideoEffectsProcessor.setMakeupLook`.
class MakeupLook {
  /// Stable key, e.g. `soft_glam`.
  final String key;
  /// Display label.
  final String label;
  /// Lipstick hex, or null for none.
  final String? lipstick;
  /// Lipstick strength `0..1`.
  final double lipstickOpacity;

  /// `matte` or `satin`.
  final String lipFinish;

  /// `full`, `ombre`, or `blurred`.
  final String lipStyle;
  /// Eyeshadow hex, or null for none.
  final String? eyeshadow;
  /// Eyeshadow strength `0..1`.
  final double eyeshadowOpacity;

  /// Optional second eyeshadow hex (darker lash-line/outer gradient stop).
  final String? eyeshadowColor2;
  /// Eyeshadow shimmer `0..1`.
  final double eyeshadowShimmer;
  /// Blush hex, or null for none.
  final String? blush;
  /// Blush strength `0..1`.
  final double blushOpacity;
  /// Iris recolor hex, or null for none.
  final String? eyeColor;
  /// Iris recolor strength `0..1`.
  final double eyeColorOpacity;
  /// Brow tint hex, or null for none.
  final String? brows;
  /// Brow tint strength `0..1`.
  final double browOpacity;
  /// Eyeliner hex, or null for none.
  final String? eyeliner;
  /// Eyeliner strength `0..1`.
  final double eyelinerOpacity;

  /// `classic` or `wing`.
  final String eyelinerStyle;

  /// Contour (cheek/nose burn) strength; `0` = off.
  final double contour;

  /// Highlight (high-point dodge) strength; `0` = off.
  final double highlight;

  /// Creates a makeup look. Unset regions stay off.
  const MakeupLook(
    this.key,
    this.label, {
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
    this.eyeColor,
    this.eyeColorOpacity = 0.5,
    this.brows,
    this.browOpacity = 0.6,
    this.eyeliner,
    this.eyelinerOpacity = 0.7,
    this.eyelinerStyle = 'classic',
    this.contour = 0,
    this.highlight = 0,
  });

  /// Preview thumbnail (AI-rendered face wearing the look) for pickers:
  /// `assets/previews/makeup/<key>.jpg`.
  String get preview =>
      '$kFilterAssetRoot/previews/makeup/$key.jpg';
}

/// Curated, realistic makeup shades + full looks. Pure data — the live effect is
/// still the native landmark blend; these just supply flattering, coordinated
/// values instead of raw hex.
class VideoEffectsMakeup {
  VideoEffectsMakeup._();

  /// Curated lipstick shades.
  static const List<MakeupShade> lipstick = [
    MakeupShade('classic_red', 'Classic Red', '#B11226', 0.7),
    MakeupShade('ruby', 'Ruby', '#9B1B30', 0.7),
    MakeupShade('brick', 'Brick', '#A0432E', 0.65),
    MakeupShade('coral', 'Coral', '#F0654E', 0.6),
    MakeupShade('rose', 'Rose', '#C85A6B', 0.6),
    MakeupShade('pink', 'Pink', '#E07A9A', 0.55),
    MakeupShade('mauve', 'Mauve', '#A6647A', 0.6),
    MakeupShade('berry', 'Berry', '#7D2240', 0.7),
    MakeupShade('plum', 'Plum', '#6E2A4E', 0.7),
    MakeupShade('nude', 'Nude', '#C68A77', 0.5),
  ];

  /// Curated eyeshadow shades.
  static const List<MakeupShade> eyeshadow = [
    MakeupShade('taupe', 'Taupe', '#8C7B6B', 0.45),
    MakeupShade('bronze', 'Bronze', '#8A5A2B', 0.5),
    MakeupShade('copper', 'Copper', '#9C5A3C', 0.5),
    MakeupShade('rose_gold', 'Rose Gold', '#B76E79', 0.45),
    MakeupShade('peach', 'Peach', '#D9A38A', 0.4),
    MakeupShade('gold', 'Gold', '#B8860B', 0.45),
    MakeupShade('olive', 'Olive', '#6B6B3A', 0.45),
    MakeupShade('smoky', 'Smoky', '#4A4458', 0.55),
    MakeupShade('plum', 'Plum', '#5C3A5A', 0.5),
    MakeupShade('navy', 'Navy', '#2E3A5C', 0.5),
  ];

  /// Curated blush shades.
  static const List<MakeupShade> blush = [
    MakeupShade('peach', 'Peach', '#F2A488', 0.4),
    MakeupShade('rose', 'Rose', '#E08A9A', 0.4),
    MakeupShade('coral', 'Coral', '#F08A6E', 0.4),
    MakeupShade('nude', 'Nude', '#D6967E', 0.35),
    MakeupShade('berry', 'Berry', '#C25A77', 0.45),
  ];

  /// Curated eye (iris) colors.
  static const List<MakeupShade> eyeColor = [
    MakeupShade('hazel', 'Hazel', '#8E6B3F', 0.5),
    MakeupShade('emerald', 'Emerald', '#2E7D5B', 0.55),
    MakeupShade('sapphire', 'Sapphire', '#2A5CA6', 0.55),
    MakeupShade('amber', 'Amber', '#B5772E', 0.5),
    MakeupShade('violet', 'Violet', '#7A5AA6', 0.55),
    MakeupShade('gray', 'Gray', '#8A8F96', 0.5),
  ];

  /// Coordinated full looks (lip + eyeshadow + blush [+ eye color]).
  static const List<MakeupLook> looks = [
    MakeupLook('natural', 'Natural',
        lipstick: '#C68A77',
        lipstickOpacity: 0.45,
        lipFinish: 'satin',
        eyeshadow: '#8C7B6B',
        eyeshadowOpacity: 0.4,
        blush: '#F2A488',
        blushOpacity: 0.35),
    MakeupLook('glam', 'Glam',
        lipstick: '#B11226',
        lipstickOpacity: 0.75,
        lipFinish: 'satin',
        eyeshadow: '#8A5A2B',
        eyeshadowOpacity: 0.55,
        blush: '#E08A9A',
        blushOpacity: 0.4),
    MakeupLook('soft_rose', 'Soft Rose',
        lipstick: '#C85A6B',
        lipstickOpacity: 0.55,
        lipFinish: 'satin',
        eyeshadow: '#B76E79',
        eyeshadowOpacity: 0.45,
        blush: '#E08A9A',
        blushOpacity: 0.4),
    MakeupLook('bold_berry', 'Bold Berry',
        lipstick: '#7D2240',
        lipstickOpacity: 0.75,
        lipFinish: 'matte',
        eyeshadow: '#5C3A5A',
        eyeshadowOpacity: 0.5,
        blush: '#C25A77',
        blushOpacity: 0.4),
    MakeupLook('sunkissed', 'Sunkissed',
        lipstick: '#F0654E',
        lipstickOpacity: 0.6,
        lipFinish: 'satin',
        eyeshadow: '#9C5A3C',
        eyeshadowOpacity: 0.5,
        blush: '#F08A6E',
        blushOpacity: 0.4,
        eyeColor: '#B5772E',
        eyeColorOpacity: 0.45),
    MakeupLook('smoky_night', 'Smoky Night',
        lipstick: '#9B1B30',
        lipstickOpacity: 0.7,
        lipFinish: 'satin',
        eyeshadow: '#4A4458',
        eyeshadowOpacity: 0.6,
        blush: '#D6967E',
        blushOpacity: 0.35),
  ];

  /// The look for [key], or null for an unknown / cleared key.
  static MakeupLook? lookByKey(String? key) {
    if (key == null) return null;
    for (final l in looks) {
      if (l.key == key) return l;
    }
    return null;
  }

  /// Returns [current] with the makeup of [look] applied. A look fully defines
  /// the makeup: every makeup field is set or cleared, so a previous custom mix
  /// (two-tone shadow, shimmer, liner, ombre lips) never leaks into it. A null
  /// [look] clears all makeup. Used by `VideoEffectsProcessor.setMakeupLook` and
  /// `LiveFilterService.applyMakeupLook`, so both give the same result.
  static EffectsState applyLook(EffectsState current, MakeupLook? look) {
    if (look == null) {
      return current.copyWith(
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
    return current.copyWith(
      lipstick: look.lipstick,
      lipstickOpacity: look.lipstickOpacity.clamp(0.0, 1.0),
      lipFinish: look.lipFinish,
      lipStyle: look.lipStyle,
      eyeshadow: look.eyeshadow,
      eyeshadowOpacity: look.eyeshadowOpacity.clamp(0.0, 1.0),
      eyeshadowColor2: look.eyeshadowColor2,
      eyeshadowShimmer: look.eyeshadowShimmer.clamp(0.0, 1.0),
      blush: look.blush,
      blushOpacity: look.blushOpacity.clamp(0.0, 1.0),
      eyeColor: look.eyeColor,
      eyeColorOpacity: look.eyeColorOpacity.clamp(0.0, 1.0),
      brows: look.brows,
      browOpacity: look.browOpacity.clamp(0.0, 1.0),
      eyeliner: look.eyeliner,
      eyelinerOpacity: look.eyelinerOpacity.clamp(0.0, 1.0),
      eyelinerStyle: look.eyelinerStyle,
      contour: look.contour.clamp(0.0, 1.0),
      highlight: look.highlight.clamp(0.0, 1.0),
    );
  }
}
