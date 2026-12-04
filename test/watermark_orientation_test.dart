import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:incodes_filter/src/license/watermark_orientation.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel('incodes_filter/license');
  final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  test('sends the camera orientation to native', () async {
    final calls = <MethodCall>[];
    messenger.setMockMethodCallHandler(channel, (call) async {
      calls.add(call);
      return null;
    });

    await setWatermarkMirrored(true);
    await setWatermarkMirrored(false);

    expect(calls.map((c) => c.method), ['setWatermarkMirrored', 'setWatermarkMirrored']);
    expect(calls.map((c) => c.arguments), [true, false]);
  });

  test('never throws without a native side', () async {
    await expectLater(setWatermarkMirrored(true), completes);
  });
}
