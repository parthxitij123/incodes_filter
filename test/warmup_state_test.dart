import 'package:flutter_test/flutter_test.dart';
import 'package:incodes_filter/incodes_filter.dart';

void main() {
  test('warm-up is off by default and reaches native only when asked', () {
    expect(const EffectsState().toMap()['warmup'], false);

    const warm = EffectsState(enabled: true, warmup: true);
    expect(warm.toMap()['warmup'], true);
    expect(EffectsState.fromMap(warm.toMap()), warm);
    expect(warm, isNot(const EffectsState(enabled: true)));
  });
}
