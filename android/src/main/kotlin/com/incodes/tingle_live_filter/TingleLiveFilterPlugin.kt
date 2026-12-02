package com.incodes.tingle_live_filter

import com.cloudwebrtc.webrtc.FlutterWebRTCPlugin
import com.incodes.tingle_live_filter.filter.UtdVideoEffectsPlugin
import com.incodes.tingle_live_filter.license.LicenseChannel
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.embedding.engine.plugins.FlutterPlugin

/**
 * Single entry point of the package. Flutter registers it automatically (GeneratedPluginRegistrant),
 * so the app needs no code in MainActivity.
 *
 * Registers, on every engine it is attached to:
 *  - the effects plugin: `tingle_filter_engine/control`, `tingle_filter_engine/status`
 *  - the frame bridge (ZEGO / Agora): `filter_frame_bridge`, `filter_frame_bridge/frames`
 *  - the license check: `incodes_filter/license` (verification runs natively, see LicenseVerifier)
 *
 * D6: both look flutter_webrtc up in THIS engine's plugin registry each time they need a track,
 * instead of relying on `FlutterWebRTCPlugin.sharedSingleton` (which the last attached engine, e.g.
 * a background-service engine, overwrites). So registration order does not matter.
 */
class TingleLiveFilterPlugin : FlutterPlugin {
    private var effectsPlugin: UtdVideoEffectsPlugin? = null
    private var frameBridge: FilterFrameBridge? = null
    private var licenseChannel: LicenseChannel? = null

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        @Suppress("DEPRECATION") // the only way to reach this engine's plugin registry from a FlutterPlugin
        val engine: FlutterEngine = binding.flutterEngine
        val webrtcLookup: () -> FlutterWebRTCPlugin? = {
            engine.plugins.get(FlutterWebRTCPlugin::class.java) as? FlutterWebRTCPlugin
        }

        effectsPlugin = UtdVideoEffectsPlugin(webrtcLookup).also { it.onAttachedToEngine(binding) }
        frameBridge = FilterFrameBridge(binding.binaryMessenger, webrtcLookup)
        licenseChannel = LicenseChannel(binding.binaryMessenger, binding.applicationContext, binding.flutterAssets)
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        licenseChannel?.dispose()
        licenseChannel = null
        frameBridge?.dispose()
        frameBridge = null
        effectsPlugin?.onDetachedFromEngine(binding)
        effectsPlugin = null
    }
}
