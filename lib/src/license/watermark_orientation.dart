import 'package:flutter/services.dart';

import '../live_filter_logger.dart';

const MethodChannel _channel = MethodChannel('incodes_filter/license');

/// Tells the native watermark which camera is open. Apps show the front camera mirrored (host preview and viewers),
/// so for it the text is written flipped into the frame and reads normally on screen. Never throws.
Future<void> setWatermarkMirrored(bool mirrored) async {
  try {
    await _channel.invokeMethod<void>('setWatermarkMirrored', mirrored);
  } catch (e) {
    LiveFilterLogger.log("🔴 LIVE FILTER => Watermark orientation Error => $e");
  }
}
