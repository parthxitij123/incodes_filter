import 'package:flutter_test/flutter_test.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  final service = LiveFilterService.instance;
  late LiveFilterSheetController c;

  setUp(() async {
    await service.reset();
    c = LiveFilterSheetController();
  });
  tearDown(() => c.dispose());


  test('config changes reach the service', () {
    c.onChangeSmoothing(0.6);
    expect(service.config.smoothing, 0.6);
    expect(service.config.textureDetail, closeTo(0.4, 1e-9)); // smoothing drives texture too
    c.onChangeBackgroundBlur(0.3);
    c.onChangeContour(0.5);
    expect(c.config.backgroundBlur, 0.3);
    expect(c.config.contour, 0.5);
  });

  test('selecting a filter notifies only the old tile, the new tile and the intensity', () {
    final fired = <String>[];
    final first = LiveFilterModel.all.first;
    for (final id in [LiveFilterSheetController.itemId(null), LiveFilterSheetController.itemId(first.key), LiveFilterSheetController.skinId, LiveFilterSheetController.filterIntensityId]) {
      c.listenable(id).addListener(() => fired.add(id));
    }
    c.onSelectFilter(first);
    expect(c.config.filterKey, first.key);
    expect(fired.toSet(), {LiveFilterSheetController.itemId(null), LiveFilterSheetController.itemId(first.key), LiveFilterSheetController.filterIntensityId});
    fired.clear();
    c.onSelectFilter(first); // same filter again: nothing happens
    expect(fired, isEmpty);
  });

  test('a slider change does not notify other tabs', () {
    var skin = 0, effects = 0;
    c.listenable(LiveFilterSheetController.skinId).addListener(() => skin++);
    c.listenable(LiveFilterSheetController.effectsId).addListener(() => effects++);
    c.onChangeGlow(0.5);
    expect(effects, 1);
    expect(skin, 0);
  });

  test('skin tone intensity is remembered per tone', () {
    final tones = VideoEffectsSkinTones.all;
    final a = tones[0].key, b = tones[1].key;
    c.onSelectSkinTone(a);
    c.onChangeSkinToneIntensity(0.3);
    c.onSelectSkinTone(b);
    expect(c.config.skinColorIntensity, 1.0); // first time: full strength
    c.onSelectSkinTone(a);
    expect(c.config.skinColorIntensity, 0.3);
    c.onSelectToneShiftMode();
    expect(c.config.skinColor, isNull);
    c.onSelectSkinTone(null);
    expect(c.config.skinToneShift, 0);
  });

  test('presets replace the look and remember the selected key in the service', () {
    final preset = VideoEffectsPresets.all.first;
    c.onSelectPreset(preset);
    expect(c.selectedPresetKey, preset.key);
    expect(service.selectedPresetKey, preset.key);
    expect(c.config.filterKey, preset.lutKey);
    c.onSelectPreset(null);
    expect(service.selectedPresetKey, isNull);
    expect(c.config.filterKey, isNull);
    expect(c.config.smoothing, 0.0);
  });

  test('makeup looks: activeLookKey follows, custom shades clear it', () {
    final look = VideoEffectsMakeup.looks.first;
    c.onSelectLook(look);
    expect(c.activeLookKey, look.key);
    c.onSelectLook(null);
    expect(c.activeLookKey, isNull);
    expect(c.config.lipstick, isNull);
  });

  test('accessories toggle on and off', () {
    expect(c.isAccessoryOn('crown'), isFalse);
    c.onToggleAccessory('crown');
    expect(c.isAccessoryOn('crown'), isTrue);
    c.onToggleAccessory('crown');
    expect(c.isAccessoryOn('crown'), isFalse);
    expect(c.isAccessoryOn('unknown'), isFalse);
  });

  test('reset clears everything and bumps resetVersion', () {
    c.onSelectFilter(LiveFilterModel.all.first);
    c.onChangeWhitening(0.7);
    c.onToggleAccessory('halo');
    c.onSelectPreset(VideoEffectsPresets.all.first);
    final v = c.resetVersion;
    var accessory = 0;
    c.listenable(LiveFilterSheetController.accessoryId).addListener(() => accessory++);
    c.onReset();
    expect(c.config, const EffectsState());
    expect(c.selectedPresetKey, isNull);
    expect(c.resetVersion, v + 1);
    expect(accessory, 1);
  });

  test('notifying after dispose does nothing (a late update must not throw)', () {
    final late = LiveFilterSheetController();
    late.dispose();
    expect(() => late.onChangeGlow(0.2), returnsNormally);
  });

}
