// Command line tool for incodes_filter licenses. Run from the package root:
//
//   dart run tool/license_tool.dart keygen --out <folder>
//   dart run tool/license_tool.dart sign   --key <private key file> --app-id com.client.app [--expiry 2027-12-31] [--out license.lic]
//   dart run tool/license_tool.dart verify --public-key <base64> --license <string or file> [--app-id com.client.app]
//
// keygen: writes `incodes_license_private.key` into <folder> (keep it OUTSIDE every git repo, back it up, never
//         share it) and prints the public key, which must be pasted into LicenseVerifier.kt (Android) and
//         LicenseVerifier.swift (iOS). Do this once. Changing the key invalidates every license already issued.
// sign:   prints the license string (and writes it to --out when given). Give that string to the client app.
import 'dart:io';

import 'license_signer.dart';

void main(List<String> args) {
  if (args.isEmpty) return _usage();
  final command = args.first;
  final options = _parse(args.skip(1).toList());
  switch (command) {
    case 'keygen':
      _keygen(options);
    case 'sign':
      _sign(options);
    case 'verify':
      _verify(options);
    default:
      _usage();
  }
}

void _keygen(Map<String, String> o) {
  final folder = o['out'];
  if (folder == null) return _fail('keygen needs --out <folder> (outside any git repo)');
  final dir = Directory(folder)..createSync(recursive: true);
  final file = File('${dir.path}${Platform.pathSeparator}incodes_license_private.key');
  if (file.existsSync()) return _fail('${file.path} already exists. Refusing to overwrite a private key.');
  final pair = generateLicenseKeyPair();
  file.writeAsStringSync(pair.privateKeyBase64);
  stdout.writeln('Private key written to ${file.path}  (SECRET: keep it out of git, back it up)');
  stdout.writeln('');
  stdout.writeln('Public key (embed in the native code):');
  stdout.writeln(pair.publicKeyBase64);
}

void _sign(Map<String, String> o) {
  final keyFile = o['key'];
  final appId = o['app-id'];
  if (keyFile == null || appId == null) return _fail('sign needs --key <private key file> and --app-id <package name / bundle id>');
  DateTime? expiry;
  if (o['expiry'] != null) {
    expiry = DateTime.tryParse(o['expiry']!);
    if (expiry == null) return _fail('--expiry must look like 2027-12-31');
  }
  final payload = buildLicensePayload(appId: appId, expiry: expiry);
  final license = signLicense(privateKeyBase64: File(keyFile).readAsStringSync().trim(), payload: payload);
  if (o['out'] != null) File(o['out']!).writeAsStringSync(license);
  stdout.writeln(license);
}

void _verify(Map<String, String> o) {
  final pub = o['public-key'];
  var license = o['license'];
  if (pub == null || license == null) return _fail('verify needs --public-key <base64> and --license <string or file>');
  if (File(license).existsSync()) license = File(license).readAsStringSync();
  final problem = checkLicense(publicKeyBase64: pub, license: license);
  if (problem != null) return _fail('INVALID: $problem');
  final payload = readLicensePayload(license);
  final appId = o['app-id'];
  if (appId != null && payload['appId'] != appId) return _fail('MISMATCH: license is for ${payload['appId']}, not $appId');
  stdout.writeln('VALID: $payload');
}

Map<String, String> _parse(List<String> args) {
  final map = <String, String>{};
  for (var i = 0; i < args.length - 1; i++) {
    if (args[i].startsWith('--')) map[args[i].substring(2)] = args[++i];
  }
  return map;
}

void _usage() {
  stdout.writeln('Usage: dart run tool/license_tool.dart <keygen|sign|verify> [options]  (see the header of this file)');
}

void _fail(String message) {
  stderr.writeln(message);
  exitCode = 1;
}
