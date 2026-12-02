/// Real-time camera filter engine for live streaming with Agora, Zego and
/// LiveKit on Android and iOS.
///
/// Frames are edited in place on a flutter_webrtc camera track by the native
/// pipeline, so whatever the RTC SDK publishes is already filtered.
///
/// ```dart
/// TingleLiveFilter.setLogger(print);
/// LiveFilterService.instance.setProvider(LiveFilterProvider.zego);
/// await LiveFilterCameraBridge.instance.start(target: "zego");
/// await LiveFilterService.instance.setFilter('fresh', intensity: 0.8);
/// ```
library;

export 'src/engine/filter_engine.dart';
export 'src/live_filter_camera_bridge.dart';
export 'src/live_filter_logger.dart' show LiveFilterLogCallback;
export 'src/live_filter_provider.dart';
export 'src/live_filter_service.dart';
export 'src/tingle_live_filter_config.dart';
export 'src/ui/live_filter_strings.dart';
export 'src/ui/live_filter_theme.dart';
export 'src/ui/live_filter_model.dart';
export 'src/ui/live_filter_sheet_controller.dart';
export 'src/ui/live_filter_bottom_sheet.dart' show LiveFilterBottomSheet;
export 'src/license/incodes_beauty.dart';
