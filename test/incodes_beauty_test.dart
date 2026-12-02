import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:incodes_filter/incodes_filter.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const channel = MethodChannel('incodes_filter/license');
  final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  test('without a native side nothing is licensed (missing)', () async {
    expect(await IncodesBeauty.init(licenseKey: 'incodesbeauty.a.b'), LicenseStatus.missing);
    expect(IncodesBeauty.isLicenseValid, isFalse);
  });

  test('init passes the license text to native and returns its verdict', () async {
    Object? received;
    messenger.setMockMethodCallHandler(channel, (call) async {
      received = call.arguments;
      return {'status': 'valid', 'valid': true};
    });
    expect(await IncodesBeauty.init(licenseKey: 'incodesbeauty.a.b'), LicenseStatus.valid);
    expect(received, 'incodesbeauty.a.b');
    expect(IncodesBeauty.isLicenseValid, isTrue);
    expect(IncodesBeauty.status, LicenseStatus.valid);
  });

  test('every native status maps to the enum', () async {
    for (final s in LicenseStatus.values) {
      messenger.setMockMethodCallHandler(channel, (call) async => {'status': s.name, 'valid': s == LicenseStatus.valid});
      expect(await IncodesBeauty.init(licenseKey: 'x'), s);
    }
  });

  test('an unknown status or a native error fails closed', () async {
    messenger.setMockMethodCallHandler(channel, (call) async => {'status': 'weird'});
    expect(await IncodesBeauty.init(licenseKey: 'x'), LicenseStatus.invalid);
    messenger.setMockMethodCallHandler(channel, (call) async => throw PlatformException(code: 'boom'));
    expect(await IncodesBeauty.init(licenseKey: 'x'), LicenseStatus.missing);
    expect(IncodesBeauty.isLicenseValid, isFalse);
  });

  test('a null license is sent as null so native can try the asset', () async {
    Object? received = 'unset';
    messenger.setMockMethodCallHandler(channel, (call) async {
      received = call.arguments;
      return {'status': 'missing', 'valid': false};
    });
    await IncodesBeauty.init();
    expect(received, isNull);
  });

  test('refreshStatus asks native for the current status', () async {
    String? method;
    messenger.setMockMethodCallHandler(channel, (call) async {
      method = call.method;
      return {'status': 'expired', 'valid': false};
    });
    expect(await IncodesBeauty.refreshStatus(), LicenseStatus.expired);
    expect(method, 'status');
  });
}
