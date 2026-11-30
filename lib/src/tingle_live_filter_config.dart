import 'live_filter_logger.dart';

/// Package-level configuration.
class TingleLiveFilter {
  TingleLiveFilter._();

  /// Send the package's log lines to your own logger, e.g.
  /// `TingleLiveFilter.setLogger(Utils.showLog)`. Pass null to go back to the
  /// default ([debugPrint] in debug builds, silent in release).
  static void setLogger(LiveFilterLogCallback? logger) => LiveFilterLogger.setCallback(logger);
}
