import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';

import '../tool/license_signer.dart';

void main() {
  final keys = generateLicenseKeyPair();
  final otherKeys = generateLicenseKeyPair();

  String sign({String appId = 'com.client.app', DateTime? expiry}) =>
      signLicense(privateKeyBase64: keys.privateKeyBase64, payload: buildLicensePayload(appId: appId, expiry: expiry));

  test('public key is a 65-byte uncompressed point, private key is 32 bytes', () {
    expect(base64.decode(keys.publicKeyBase64).length, 65);
    expect(base64.decode(keys.publicKeyBase64).first, 0x04);
    expect(base64.decode(keys.privateKeyBase64).length, 32);
  });

  test('a signed license has the incodesbeauty prefix, 3 parts, and verifies with the matching public key', () {
    final license = sign();
    expect(license.startsWith('incodesbeauty.'), isTrue);
    expect(license.split('.').length, 3);
    expect(checkLicense(publicKeyBase64: keys.publicKeyBase64, license: license), isNull);
    final payload = readLicensePayload(license);
    expect(payload['issuer'], 'incodesbeauty');
    expect(payload['appId'], 'com.client.app');
    expect(payload.containsKey('expiry'), isFalse);
  });

  test('expiry is written when given', () {
    final license = sign(expiry: DateTime.utc(2030, 1, 2));
    expect(readLicensePayload(license)['expiry'], '2030-01-02');
  });

  test('expiresAt is written as exact epoch seconds and still verifies', () {
    final at = DateTime.utc(2030, 1, 2, 3, 4, 5);
    final license = signLicense(privateKeyBase64: keys.privateKeyBase64, payload: buildLicensePayload(appId: 'com.client.app', expiresAt: at));
    expect(readLicensePayload(license)['expiresAt'], at.millisecondsSinceEpoch ~/ 1000);
    expect(readLicensePayload(license).containsKey('expiry'), isFalse);
    expect(checkLicense(publicKeyBase64: keys.publicKeyBase64, license: license), isNull);
  });

  test('a different public key rejects the license', () {
    expect(checkLicense(publicKeyBase64: otherKeys.publicKeyBase64, license: sign()), isNotNull);
  });

  test('changing the payload (another appId) breaks the signature', () {
    final parts = sign().split('.');
    final forged = jsonEncode({...jsonDecode(utf8.decode(base64Url.decode(base64Url.normalize(parts[1])))) as Map, 'appId': 'com.evil.app'});
    final forgedLicense = '${parts[0]}.${base64Url.encode(utf8.encode(forged)).replaceAll('=', '')}.${parts[2]}';
    expect(checkLicense(publicKeyBase64: keys.publicKeyBase64, license: forgedLicense), isNotNull);
  });

  test('garbage and wrong prefix are rejected, not thrown', () {
    for (final bad in ['', 'abc', 'a.b.c', 'incodesbeauty.x.y', 'other.${sign().split('.')[1]}.${sign().split('.')[2]}']) {
      expect(checkLicense(publicKeyBase64: keys.publicKeyBase64, license: bad), isNotNull, reason: bad);
    }
  });

  test('empty appId is refused when building a payload', () {
    expect(() => buildLicensePayload(appId: '  '), throwsArgumentError);
  });

  test('DER signature round trip, including values with the high bit set and short values', () {
    for (final (r, s) in [
      (BigInt.one, BigInt.two),
      (BigInt.parse('ff' * 32, radix: 16), BigInt.parse('80${'00' * 31}', radix: 16)),
      (BigInt.parse('7f${'ab' * 31}', radix: 16), BigInt.parse('01${'cd' * 30}', radix: 16)),
    ]) {
      final der = encodeDerSignature(r, s);
      expect(der.first, 0x30);
      final (r2, s2) = decodeDerSignature(Uint8List.fromList(der));
      expect(r2, r);
      expect(s2, s);
    }
  });

  test('many signatures all verify (DER length edge cases)', () {
    for (var i = 0; i < 40; i++) {
      expect(checkLicense(publicKeyBase64: keys.publicKeyBase64, license: sign(appId: 'com.client.app$i')), isNull);
    }
  });
}
