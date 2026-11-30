import 'package:flutter/foundation.dart' show debugPrint, kDebugMode;

/// Receives every log line the package writes (attach, apply timing, perf, errors).
typedef LiveFilterLogCallback = void Function(String message);

/// Internal log sink. Set it with `TingleLiveFilter.setLogger(...)`.
///
/// With no logger set, lines go to [debugPrint] in debug builds and are dropped
/// in profile / release builds.
class LiveFilterLogger {
  LiveFilterLogger._();

  static LiveFilterLogCallback? _callback;

  /// Sets the log sink (null = default).
  static void setCallback(LiveFilterLogCallback? callback) => _callback = callback;

  /// Writes one log line.
  static void log(String message) {
    final callback = _callback;
    if (callback != null) {
      callback(message);
    } else if (kDebugMode) {
      debugPrint(message);
    }
  }
}
