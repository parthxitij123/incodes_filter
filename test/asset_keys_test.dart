import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:tingle_live_filter/src/engine/video_effects_processor_impl.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';

/// Every asset key the package builds (catalogs, previews, and the keys sent to
/// native) must be a real file in this package's `assets/filter_engine/`, and
/// every folder holding files must be listed in pubspec.yaml.
void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const prefix = 'packages/tingle_live_filter/';

  /// `packages/tingle_live_filter/assets/...` → `assets/...` (relative to the package root).
  String fileFor(String key) {
    expect(key, startsWith(prefix), reason: 'not a package key: $key');
    return key.substring(prefix.length);
  }

  final keys = <String>{
    for (final f in VideoEffectsFilters.all) ...[f.asset, VideoEffectsFilters.previewFor(f.key)],
    VideoEffectsFilters.previewFor(null),
    for (final t in VideoEffectsSkinTones.all) ...[t.skinAsset, t.bgAsset, VideoEffectsFilters.skinPreviewFor(t.key)],
    for (final a in VideoEffectsAccessories.all) a.asset,
    for (final p in VideoEffectsPresets.all) ...[p.previewAsset, VideoEffectsPresets.previewAsset(p.key)],
    for (final l in VideoEffectsMakeup.looks) l.preview,
    LiveFilterAssets.path('previews/skin_toneshift.jpg'), // used by the filter sheet
    for (final n in ['lipstick', 'eyeshadow', 'blush', 'eye_color']) LiveFilterAssets.path('icons/ic_makeup_$n.png'), // filter sheet makeup icons
  };

  // Keys the processor sends to native (models, 3D models, makeup textures, ...).
  final processor = VideoEffectsProcessorImpl();
  final nativeState = processor.nativeStateForTesting(const EffectsState());
  for (final entry in nativeState.entries) {
    if (entry.key.endsWith('Asset') && entry.value is String) keys.add(entry.value as String);
  }

  test('asset root constant matches the package name', () {
    expect(kFilterAssetRoot, '${prefix}assets/filter_engine');
    expect(LiveFilterAssets.path('/luts/fresh.png'), '$kFilterAssetRoot/luts/fresh.png');
  });

  test('native state carries the model keys', () {
    for (final name in ['faceLandmarkerAsset', 'segmenterAsset', 'makeupMeshAsset', 'crownModelAsset']) {
      expect(nativeState[name], isA<String>(), reason: name);
    }
  });

  test('every asset key is a bundled file (${keys.length} keys)', () {
    final missing = keys.where((k) => !File(fileFor(k)).existsSync()).toList()..sort();
    expect(missing, isEmpty, reason: 'missing files:\n${missing.join('\n')}');
  });

  test('every asset folder is listed in pubspec.yaml', () {
    final pubspec = File('pubspec.yaml').readAsStringSync();
    final folders = keys.map((k) => fileFor(k)).map((f) => '${File(f).parent.path.replaceAll('\\', '/')}/').toSet();
    final unlisted = folders.where((d) => !pubspec.contains('    - $d\n') && !pubspec.contains('    - $d\r\n')).toList()..sort();
    expect(unlisted, isEmpty, reason: 'not in pubspec assets:\n${unlisted.join('\n')}');
  });
}
