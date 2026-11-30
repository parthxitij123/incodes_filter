/// Root of the filter assets bundled with this package, as a full Flutter asset key.
///
/// Package assets are bundled under `packages/<package>/`, so this key works with
/// `rootBundle`, `Image.asset(...)` and the native lookups
/// (`FlutterAssets.getAssetFilePathByName` on Android, `lookupKey(forAsset:)` on iOS)
/// without passing a `package:` argument.
const String kFilterAssetRoot = 'packages/tingle_live_filter/assets/filter_engine';

/// Full asset keys for the files bundled in this package's `assets/filter_engine/`.
///
/// Use these to show the bundled preview thumbnails in your own UI:
/// ```dart
/// Image.asset(LiveFilterAssets.path('previews/skin_toneshift.jpg'));
/// Image.asset(VideoEffectsPresets.previewAsset('fresh'));
/// ```
class LiveFilterAssets {
  LiveFilterAssets._();

  /// Same as [kFilterAssetRoot].
  static const String root = kFilterAssetRoot;

  /// Full asset key for [relativePath] inside `assets/filter_engine/`,
  /// e.g. `path('previews/none.jpg')`.
  static String path(String relativePath) {
    final clean = relativePath.startsWith('/') ? relativePath.substring(1) : relativePath;
    return '$kFilterAssetRoot/$clean';
  }
}
