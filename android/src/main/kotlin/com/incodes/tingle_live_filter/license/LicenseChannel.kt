package com.incodes.tingle_live_filter.license

import android.content.Context
import com.incodes.tingle_live_filter.filter.Watermark
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel

/**
 * Channel `incodes_filter/license`. Dart is only a bridge: it hands the license text over and shows the result,
 * the check itself ([LicenseVerifier]) runs here.
 *
 *  - `setLicense` (arg: license text, or null to look for the app asset `assets/incodes_license.lic`)
 *  - `status`
 *  - `setWatermarkMirrored` (arg: Boolean, true while the front camera is open): orientation only, returns null
 * `setLicense` and `status` return `{"status": "valid|invalid|mismatch|expired|missing", "valid": Boolean}`.
 */
class LicenseChannel(
    messenger: BinaryMessenger,
    private val context: Context,
    private val flutterAssets: FlutterPlugin.FlutterAssets,
) : MethodChannel.MethodCallHandler {
    private val channel = MethodChannel(messenger, CHANNEL).also { it.setMethodCallHandler(this) }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        try {
            when (call.method) {
                "setLicense" -> {
                    val given = call.arguments as? String
                    val license = if (given.isNullOrBlank()) readAssetLicense() else given
                    LicenseVerifier.configure(license, context.packageName)
                    result.success(reply())
                }
                "status" -> result.success(reply())
                "setWatermarkMirrored" -> {
                    Watermark.mirrored = call.arguments as? Boolean ?: true
                    result.success(null)
                }
                else -> result.notImplemented()
            }
        } catch (t: Throwable) {
            // Fail closed: whatever went wrong, the license is not valid.
            LicenseVerifier.configure(null, context.packageName)
            result.success(reply())
        }
    }

    private fun reply(): Map<String, Any> {
        val status = LicenseVerifier.currentStatus()
        return mapOf("status" to status.name.lowercase(), "valid" to LicenseVerifier.isValid())
    }

    /** The license may also ship as a Flutter asset: `assets/incodes_license.lic`. */
    private fun readAssetLicense(): String? = try {
        context.assets.open(flutterAssets.getAssetFilePathByName(ASSET_NAME)).bufferedReader().use { it.readText() }
    } catch (_: Throwable) {
        null
    }

    fun dispose() = channel.setMethodCallHandler(null)

    companion object {
        const val CHANNEL = "incodes_filter/license"
        const val ASSET_NAME = "assets/incodes_license.lic"
    }
}
