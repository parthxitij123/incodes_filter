import Flutter
import Foundation
import Security

/// Result of a license check. The Dart layer only ever sees the raw value.
enum IncodesLicenseStatus: String {
  case valid, invalid, mismatch, expired, missing
}

/// Offline license verification. The decision is made here, in native code, never in Dart.
///
/// License text: `incodesbeauty.<base64url payload JSON>.<base64url DER ECDSA P-256 signature>`.
/// The payload carries `issuer` ("incodesbeauty"), `appId` (the bundle id this license is for) and an optional
/// `expiry` (yyyy-MM-dd, valid through the end of that day, UTC).
///
/// Fails closed: anything that is not a clearly valid license leaves `isValid` false, and the video processor
/// then draws the watermark. MIRROR of Android `LicenseVerifier.kt`.
final class IncodesLicenseVerifier {
  /// Raw uncompressed P-256 public key (0x04 | X | Y), base64. The private half is NOT in this repo.
  private static let publicKeyBase64 =
    "BLJTQw26QR+pk7fz6J4uVyrOoJyJf1FwwgLXgKCbsdKIfIcoVI9Q0xpFL9f3ceYqx+cfPXXOsdpWFtURU2qzgrc="
  private static let issuer = "incodesbeauty"

  private static let lock = NSLock()
  private static var status: IncodesLicenseStatus = .missing
  private static var expiry = Date.distantFuture

  /// Current status; a valid license that has since expired reports `.expired`.
  static var currentStatus: IncodesLicenseStatus {
    lock.lock()
    defer { lock.unlock() }
    if status == .valid && Date() >= expiry { return .expired }
    return status
  }

  /// True only while a valid license for THIS app is loaded and not expired.
  static var isValid: Bool { currentStatus == .valid }

  @discardableResult
  static func configure(license: String?, bundleId: String?) -> IncodesLicenseStatus {
    let result = verify(license: license, bundleId: bundleId, now: Date(), publicKey: publicKeyBase64)
    lock.lock()
    status = result.status
    expiry = result.expiry
    lock.unlock()
    return currentStatus
  }

  /// Pure check, no state.
  static func verify(license: String?, bundleId: String?, now: Date, publicKey: String)
    -> (status: IncodesLicenseStatus, expiry: Date) {
    let never = Date.distantFuture
    guard let text = license?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else {
      return (.missing, never)
    }
    let parts = text.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
    guard parts.count == 3, parts[0] == issuer,
          let payload = decodeBase64(parts[1]),
          let signature = decodeBase64(parts[2]),
          signatureMatches(payload: payload, signature: signature, publicKey: publicKey),
          let json = (try? JSONSerialization.jsonObject(with: payload)) as? [String: Any],
          json["issuer"] as? String == issuer
    else { return (.invalid, never) }

    // The payload is authentic from here on, so another app is a mismatch.
    guard let appId = json["appId"] as? String, !appId.isEmpty, appId == bundleId else { return (.mismatch, never) }

    var end = never
    if let rawExpiry = json["expiry"] {
      let formatter = DateFormatter()
      formatter.locale = Locale(identifier: "en_US_POSIX")
      formatter.timeZone = TimeZone(identifier: "UTC")
      formatter.dateFormat = "yyyy-MM-dd"
      formatter.isLenient = false
      guard let string = rawExpiry as? String, let day = formatter.date(from: string) else { return (.invalid, never) }
      end = day.addingTimeInterval(24 * 60 * 60)
    }
    // Optional exact expiry (epoch seconds, UTC). When both fields exist the earlier one wins.
    if let rawExact = json["expiresAt"] {
      guard let seconds = (rawExact as? NSNumber)?.doubleValue, seconds > 0 else { return (.invalid, never) }
      end = min(end, Date(timeIntervalSince1970: seconds))
    }
    return (now < end ? .valid : .expired, end)
  }

  private static func signatureMatches(payload: Data, signature: Data, publicKey: String) -> Bool {
    guard let point = Data(base64Encoded: publicKey), point.count == 65, point.first == 0x04 else { return false }
    let attributes: [String: Any] = [
      kSecAttrKeyType as String: kSecAttrKeyTypeECSECPrimeRandom,
      kSecAttrKeyClass as String: kSecAttrKeyClassPublic,
      kSecAttrKeySizeInBits as String: 256,
    ]
    guard let key = SecKeyCreateWithData(point as CFData, attributes as CFDictionary, nil) else { return false }
    return SecKeyVerifySignature(key, .ecdsaSignatureMessageX962SHA256, payload as CFData, signature as CFData, nil)
  }

  /// base64 / base64url, padded or not.
  private static func decodeBase64(_ text: String) -> Data? {
    var s = text.replacingOccurrences(of: "-", with: "+").replacingOccurrences(of: "_", with: "/")
    while s.count % 4 != 0 { s += "=" }
    return Data(base64Encoded: s)
  }
}

/// Channel `incodes_filter/license`. Dart is only a bridge: it hands the license text over and shows the result.
final class IncodesLicenseChannel {
  private static let assetName = "assets/incodes_license.lic"

  static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(name: "incodes_filter/license", binaryMessenger: registrar.messenger())
    let assetKey = registrar.lookupKey(forAsset: assetName)
    channel.setMethodCallHandler { call, result in
      switch call.method {
      case "setLicense":
        var license = call.arguments as? String
        if (license ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
          // The license may also ship as a Flutter asset.
          license = Bundle.main.path(forResource: assetKey, ofType: nil)
            .flatMap { try? String(contentsOfFile: $0, encoding: .utf8) }
        }
        IncodesLicenseVerifier.configure(license: license, bundleId: Bundle.main.bundleIdentifier)
        result(reply())
      case "status":
        result(reply())
      case "setWatermarkMirrored":
        // Orientation only: true while the front camera is open.
        IncodesWatermark.mirrored = call.arguments as? Bool ?? true
        result(nil)
      default:
        result(FlutterMethodNotImplemented)
      }
    }
  }

  private static func reply() -> [String: Any] {
    let status = IncodesLicenseVerifier.currentStatus
    return ["status": status.rawValue, "valid": status == .valid]
  }
}
