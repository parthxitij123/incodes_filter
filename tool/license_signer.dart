// Offline license signing for incodes_filter (developer machine only, never shipped to apps).
//
// License format (one line of text):
//
//     incodesbeauty.<base64url(payload JSON)>.<base64url(signature)>
//
// payload JSON : {"issuer":"incodesbeauty","appId":"com.client.app","issuedAt":"2026-12-02","expiry":"2027-12-02"}
//                `expiry` is optional (no expiry = valid forever). `appId` is the Android package name /
//                iOS bundle id the license is bound to.
// signature    : ECDSA P-256 over SHA-256 of the exact payload bytes, ASN.1 DER encoded (r, s).
//                Java `SHA256withECDSA` and iOS `ecdsaSignatureMessageX962SHA256` both read this format.
// public key   : raw uncompressed point (65 bytes: 0x04 | X | Y), base64. This is what Kotlin / Swift embed.
//
// The private key (`d`, 32 bytes, base64) lives only on the machine that signs licenses.
import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:pointycastle/export.dart';

const String kLicenseIssuer = 'incodesbeauty';

final ECDomainParameters _curve = ECDomainParameters('prime256v1');

class LicenseKeyPair {
  LicenseKeyPair(this.privateKeyBase64, this.publicKeyBase64);

  /// Secret. Base64 of the 32-byte private scalar `d`. Never commit it, never ship it.
  final String privateKeyBase64;

  /// Base64 of the 65-byte uncompressed public point. Safe to embed in the native code.
  final String publicKeyBase64;
}

SecureRandom _secureRandom() {
  final random = Random.secure();
  final seed = Uint8List.fromList(List<int>.generate(32, (_) => random.nextInt(256)));
  return FortunaRandom()..seed(KeyParameter(seed));
}

/// Generates a new ECDSA P-256 key pair.
LicenseKeyPair generateLicenseKeyPair() {
  final generator = ECKeyGenerator()..init(ParametersWithRandom(ECKeyGeneratorParameters(_curve), _secureRandom()));
  final pair = generator.generateKeyPair();
  final priv = pair.privateKey;
  final pub = pair.publicKey;
  return LicenseKeyPair(
    base64.encode(_bigIntToBytes(priv.d!, 32)),
    base64.encode(pub.Q!.getEncoded(false)),
  );
}

/// Builds the payload JSON (fixed key order, so the bytes that get signed are the bytes that get shipped).
///
/// [expiresAt] is an exact expiry (stored as epoch seconds, UTC) for short licenses such as a 3 minute test;
/// when [expiry] is also given, the earlier of the two applies.
String buildLicensePayload({required String appId, DateTime? expiry, DateTime? expiresAt, DateTime? issuedAt}) {
  if (appId.trim().isEmpty) throw ArgumentError('appId must not be empty');
  final map = <String, Object>{
    'issuer': kLicenseIssuer,
    'appId': appId.trim(),
    'issuedAt': _date(issuedAt ?? DateTime.now().toUtc()),
    if (expiry != null) 'expiry': _date(expiry),
    if (expiresAt != null) 'expiresAt': expiresAt.toUtc().millisecondsSinceEpoch ~/ 1000,
  };
  return jsonEncode(map);
}

/// Signs [payload] and returns the final license string.
String signLicense({required String privateKeyBase64, required String payload}) {
  final d = _bytesToBigInt(base64.decode(privateKeyBase64));
  final signer = ECDSASigner(SHA256Digest())
    ..init(true, ParametersWithRandom(PrivateKeyParameter<ECPrivateKey>(ECPrivateKey(d, _curve)), _secureRandom()));
  final sig = signer.generateSignature(Uint8List.fromList(utf8.encode(payload))) as ECSignature;
  final der = encodeDerSignature(sig.r, sig.s);
  return '$kLicenseIssuer.${_b64url(utf8.encode(payload))}.${_b64url(der)}';
}

/// Developer-side check (the app itself verifies natively, never in Dart). Returns null when the signature is
/// good, otherwise the reason. Used by the CLI and by the tests.
String? checkLicense({required String publicKeyBase64, required String license}) {
  final parts = license.trim().split('.');
  if (parts.length != 3 || parts[0] != kLicenseIssuer) return 'not an $kLicenseIssuer license';
  try {
    final payload = _b64urlDecode(parts[1]);
    final (r, s) = decodeDerSignature(_b64urlDecode(parts[2]));
    final q = _curve.curve.decodePoint(base64.decode(publicKeyBase64));
    final verifier = ECDSASigner(SHA256Digest())..init(false, PublicKeyParameter<ECPublicKey>(ECPublicKey(q, _curve)));
    return verifier.verifySignature(Uint8List.fromList(payload), ECSignature(r, s)) ? null : 'signature does not match';
  } catch (e) {
    return 'malformed license ($e)';
  }
}

/// The payload JSON of a license (no signature check).
Map<String, dynamic> readLicensePayload(String license) {
  final parts = license.trim().split('.');
  return jsonDecode(utf8.decode(_b64urlDecode(parts[1]))) as Map<String, dynamic>;
}

// ---------------------------------------------------------------- DER

/// SEQUENCE { INTEGER r, INTEGER s }.
Uint8List encodeDerSignature(BigInt r, BigInt s) {
  final rb = _derInteger(r);
  final sb = _derInteger(s);
  final body = <int>[0x02, rb.length, ...rb, 0x02, sb.length, ...sb];
  return Uint8List.fromList([0x30, ...(_derLength(body.length)), ...body]);
}

(BigInt, BigInt) decodeDerSignature(Uint8List der) {
  var i = 0;
  if (der[i++] != 0x30) throw const FormatException('no SEQUENCE');
  var len = der[i++];
  if (len & 0x80 != 0) {
    final n = len & 0x7f;
    len = 0;
    for (var k = 0; k < n; k++) {
      len = (len << 8) | der[i++];
    }
  }
  BigInt readInt() {
    if (der[i++] != 0x02) throw const FormatException('no INTEGER');
    final l = der[i++];
    final v = _bytesToBigInt(der.sublist(i, i + l));
    i += l;
    return v;
  }

  final r = readInt();
  final s = readInt();
  return (r, s);
}

List<int> _derLength(int n) => n < 0x80 ? [n] : [0x81, n];

List<int> _derInteger(BigInt v) {
  var bytes = _bigIntToBytes(v, 0);
  if (bytes.isEmpty) bytes = Uint8List.fromList([0]);
  return bytes[0] & 0x80 != 0 ? [0, ...bytes] : bytes;
}

// ---------------------------------------------------------------- helpers

String _date(DateTime d) => '${d.year.toString().padLeft(4, '0')}-${d.month.toString().padLeft(2, '0')}-${d.day.toString().padLeft(2, '0')}';

String _b64url(List<int> bytes) => base64Url.encode(bytes).replaceAll('=', '');

Uint8List _b64urlDecode(String s) => Uint8List.fromList(base64Url.decode(base64Url.normalize(s)));

BigInt _bytesToBigInt(List<int> bytes) {
  var result = BigInt.zero;
  for (final b in bytes) {
    result = (result << 8) | BigInt.from(b);
  }
  return result;
}

/// Big-endian bytes; with [length] > 0 left-padded to that length, otherwise minimal.
Uint8List _bigIntToBytes(BigInt v, int length) {
  var hex = v.toRadixString(16);
  if (hex.length.isOdd) hex = '0$hex';
  final bytes = <int>[for (var i = 0; i < hex.length; i += 2) int.parse(hex.substring(i, i + 2), radix: 16)];
  if (length > 0 && bytes.length < length) {
    return Uint8List.fromList([...List<int>.filled(length - bytes.length, 0), ...bytes]);
  }
  return Uint8List.fromList(bytes);
}
