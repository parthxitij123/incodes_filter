/// Sample licenses to try the license check in this example app (signed with the real key, see `tool/license_tool.dart`).
/// Both have an expiry date on purpose: this file is in the repo, so a license in it must not stay useful.
/// When the valid one has expired, sign a new short-lived one:
/// `dart run tool/license_tool.dart sign --key <private key> --app-id com.incodes.tingle_live_filter_example --expiry <date>`
abstract class SampleLicenses {
  /// Bound to this example app (com.incodes.tingle_live_filter_example), valid through 2026-12-31: no watermark.
  static const valid =
      'incodesbeauty.eyJpc3N1ZXIiOiJpbmNvZGVzYmVhdXR5IiwiYXBwSWQiOiJjb20uaW5jb2Rlcy50aW5nbGVfbGl2ZV9maWx0ZXJfZXhhbXBsZSIsImlzc3VlZEF0IjoiMjAyNi0xMi0wMiIsImV4cGlyeSI6IjIwMjYtMTItMzEifQ.MEYCIQDHzmxjo2_6LldPwQaZZLkG2w-klWt9gDCZu2MAyz4c9AIhAIwBYD2tGpN4DtTuEDijZ4tJ6bsHVKRTx8m_2fg8Sb7h';

  /// Bound to com.other.app (and long expired): this app shows the watermark (mismatch).
  static const otherApp =
      'incodesbeauty.eyJpc3N1ZXIiOiJpbmNvZGVzYmVhdXR5IiwiYXBwSWQiOiJjb20ub3RoZXIuYXBwIiwiaXNzdWVkQXQiOiIyMDI2LTEyLTAyIiwiZXhwaXJ5IjoiMjAyMC0wMS0wMSJ9.MEUCIC7V2lEEdXnE8v_Q3owkCT63mEfvWIeOZg29vBFUCzcLAiEAuITp8YgYbXGdfLv-sk8aMFxt9BJh5qBsbp43-oMljkw';

  /// The valid license with the end of the signature changed: invalid.
  static final corrupted = '${valid.substring(0, valid.length - 4)}AAAA';
}
