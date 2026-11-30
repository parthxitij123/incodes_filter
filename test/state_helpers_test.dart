import 'package:flutter_test/flutter_test.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';

void main() {
  group('VideoEffectsPresets.applyTo', () {
    final preset = VideoEffectsPresets.all.first;

    test('applies the look and keeps accessories / background', () {
      const start = EffectsState(crown: true, backgroundBlur: 0.4);
      final s = VideoEffectsPresets.applyTo(start, preset);
      expect(s.filterKey, preset.lutKey);
      expect(s.smoothing, preset.smoothing.clamp(0.0, 1.0));
      expect(s.lipstick, preset.lipstick);
      expect(s.crown, isTrue);
      expect(s.backgroundBlur, 0.4);
    });

    test('null clears the preset-owned fields', () {
      final applied = VideoEffectsPresets.applyTo(const EffectsState(halo: true), preset);
      final cleared = VideoEffectsPresets.applyTo(applied, null);
      expect(cleared.filterKey, isNull);
      expect(cleared.smoothing, 0.0);
      expect(cleared.lipstick, isNull);
      expect(cleared.halo, isTrue);
    });
  });

  group('VideoEffectsMakeup.applyLook', () {
    final look = VideoEffectsMakeup.looks.first;

    test('sets every makeup field from the look', () {
      final s = VideoEffectsMakeup.applyLook(const EffectsState(eyeshadowColor2: '#000000'), look);
      expect(s.lipstick, look.lipstick);
      expect(s.eyeshadow, look.eyeshadow);
      expect(s.eyeshadowColor2, look.eyeshadowColor2);
      expect(s.blush, look.blush);
    });

    test('null clears all makeup but not the filter', () {
      final s = VideoEffectsMakeup.applyLook(
        VideoEffectsMakeup.applyLook(const EffectsState(filterKey: 'fresh'), look),
        null,
      );
      expect(s.lipstick, isNull);
      expect(s.eyeshadow, isNull);
      expect(s.blush, isNull);
      expect(s.filterKey, 'fresh');
    });
  });

  test('VideoEffectsAccessories.setEnabled / isEnabled cover every accessory', () {
    for (final a in VideoEffectsAccessories.all) {
      final on = VideoEffectsAccessories.setEnabled(const EffectsState(), a.key, true);
      expect(VideoEffectsAccessories.isEnabled(on, a.key), isTrue, reason: a.key);
      final off = VideoEffectsAccessories.setEnabled(on, a.key, false);
      expect(VideoEffectsAccessories.isEnabled(off, a.key), isFalse, reason: a.key);
    }
    expect(VideoEffectsAccessories.isEnabled(const EffectsState(), 'unknown'), isFalse);
  });
}
