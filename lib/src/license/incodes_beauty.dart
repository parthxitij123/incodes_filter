import 'package:flutter/services.dart';

/// Result of the offline license check. The check itself runs in native code (Kotlin / Swift): this is only the
/// answer it sends back.
enum LicenseStatus {
  /// Authentic license for this app, not expired. No watermark.
  valid,

  /// Signature wrong, text malformed, or the check failed for any reason (fails closed).
  invalid,

  /// Authentic license, but for another app (package name / bundle id differs).
  mismatch,

  /// Authentic license for this app, past its expiry date.
  expired,

  /// No license was given (or [IncodesBeauty.init] was never called).
  missing;

  /// Anything but [valid] makes the filters draw the "INCODESBEAUTY" watermark on the video.
  bool get isValid => this == LicenseStatus.valid;
}

/// Offline license for the filter engine.
///
/// ```dart
/// final status = await IncodesBeauty.init(licenseKey: kIncodesLicense);
/// ```
///
/// Without a valid license for the running app the filters still work, but every processed frame carries an
/// "INCODESBEAUTY" watermark. Call [init] once at startup, before the live starts. The license is signed with a
/// private key we keep; the app only holds the license text, which is useless for any other app.
class IncodesBeauty {
  IncodesBeauty._();

  static const MethodChannel _channel = MethodChannel('incodes_filter/license');

  static LicenseStatus _status = LicenseStatus.missing;

  /// Last status reported by the native check ([init] / [refreshStatus]).
  static LicenseStatus get status => _status;

  /// True when the last check said [LicenseStatus.valid]. Only informational: the watermark decision is made natively
  /// on every frame, so changing this value (or hooking this class) cannot remove the watermark.
  static bool get isLicenseValid => _status.isValid;

  /// Hands the license to the native verifier and returns its verdict.
  ///
  /// [licenseKey] is the text from `tool/license_tool.dart sign`. When it is null or empty, the native side looks
  /// for the Flutter asset `assets/incodes_license.lic` (declare it under `flutter: assets:` in the app pubspec).
  static Future<LicenseStatus> init({String? licenseKey}) async {
    try {
      final reply = await _channel.invokeMethod<Map<Object?, Object?>>('setLicense', licenseKey);
      return _status = _parse(reply);
    } catch (_) {
      return _status = LicenseStatus.missing; // no native side (tests, web): nothing is licensed
    }
  }

  /// Asks the native side again, e.g. to notice that a license with an expiry date has run out.
  static Future<LicenseStatus> refreshStatus() async {
    try {
      final reply = await _channel.invokeMethod<Map<Object?, Object?>>('status');
      return _status = _parse(reply);
    } catch (_) {
      return _status = LicenseStatus.missing;
    }
  }

  static LicenseStatus _parse(Map<Object?, Object?>? reply) {
    final name = reply?['status'];
    for (final s in LicenseStatus.values) {
      if (s.name == name) return s;
    }
    return LicenseStatus.invalid;
  }
}
