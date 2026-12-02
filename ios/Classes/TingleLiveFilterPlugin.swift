import Flutter
import UIKit

/// Single entry point of the package. Flutter registers it automatically (GeneratedPluginRegistrant),
/// so the app needs no code in AppDelegate.
///
/// D7: registers, on the same registrar,
///  - the effects plugin: `tingle_filter_engine/control`, `tingle_filter_engine/status`
///  - the frame bridge (ZEGO / Agora): `filter_frame_bridge`, `filter_frame_bridge/frames`
///
/// Unlike Android (D6), iOS flutter_webrtc 1.6.0 does not publish its plugin instance to the engine,
/// so both classes still reach it through `FlutterWebRTCPlugin.sharedSingleton()`, as tingle_main
/// does today. They only look it up when a track is attached, long after all plugins are registered,
/// so registration order does not matter here either.
public class TingleLiveFilterPlugin: NSObject, FlutterPlugin {
  public static func register(with registrar: FlutterPluginRegistrar) {
    UtdVideoEffectsPlugin.register(with: registrar)
    FilterFrameBridge.register(with: registrar)
    IncodesLicenseChannel.register(with: registrar)
  }
}
