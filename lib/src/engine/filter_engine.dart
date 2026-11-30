/// Tingle live filter engine (vendored from the MIT-licensed `utd_video_effects_kit`,
/// see `LICENSE_utd_video_effects_kit_MIT.txt` in this package).
///
/// Frames are edited IN PLACE on a flutter_webrtc camera track by the native pipeline
/// (`android/.../tingle_live_filter/filter`, `ios/Classes`), so whatever is published is already filtered.
library;

export 'effects_perf_stats.dart';
export 'effects_state.dart';
export 'effects_test_frame.dart';
export 'live_filter_assets.dart';
export 'pose_frame.dart';
export 'video_effects_filters.dart';
export 'video_effects_presets.dart';
export 'video_effects_processor.dart';
