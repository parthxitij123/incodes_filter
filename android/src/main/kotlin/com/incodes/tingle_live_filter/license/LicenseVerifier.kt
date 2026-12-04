package com.incodes.tingle_live_filter.license

import org.json.JSONObject
import java.security.KeyFactory
import java.security.Signature
import java.security.spec.X509EncodedKeySpec
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

/** Result of a license check. The Dart layer only ever sees [name] (lower case). */
enum class LicenseStatus { VALID, INVALID, MISMATCH, EXPIRED, MISSING }

/**
 * Offline license verification. The decision is made here, in native code, never in Dart.
 *
 * License text: `incodesbeauty.<base64url payload JSON>.<base64url DER ECDSA P-256 signature>`.
 * The payload carries `issuer` ("incodesbeauty"), `appId` (the package name this license is for) and an
 * optional `expiry` (yyyy-MM-dd, valid through the end of that day, UTC).
 *
 * Fails closed: anything that is not a clearly valid license (missing, malformed, bad signature, other app,
 * expired, or any exception) leaves [isValid] false, and the frame processors then draw the watermark.
 *
 * Android only reads [isValid] on the frame path (one volatile read + a clock read).
 */
object LicenseVerifier {
    /** Raw uncompressed P-256 public key (0x04 | X | Y), base64. The private half is NOT in this repo. */
    private const val PUBLIC_KEY_B64 = "BLJTQw26QR+pk7fz6J4uVyrOoJyJf1FwwgLXgKCbsdKIfIcoVI9Q0xpFL9f3ceYqx+cfPXXOsdpWFtURU2qzgrc="

    private const val ISSUER = "incodesbeauty"
    private const val DAY_MS = 24L * 60 * 60 * 1000

    // ASN.1 header that turns a raw P-256 point into an X.509 SubjectPublicKeyInfo (what KeyFactory wants).
    private val SPKI_P256_PREFIX = intArrayOf(
        0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01,
        0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
    ).map { it.toByte() }.toByteArray()

    @Volatile private var status: LicenseStatus = LicenseStatus.MISSING
    @Volatile private var expiryMs: Long = Long.MAX_VALUE

    /** True only while a valid license for THIS app is loaded and not expired. */
    @JvmStatic
    fun isValid(): Boolean = status == LicenseStatus.VALID && System.currentTimeMillis() < expiryMs

    /** Current status; a valid license that has since expired reports [LicenseStatus.EXPIRED]. */
    @JvmStatic
    fun currentStatus(): LicenseStatus =
        if (status == LicenseStatus.VALID && System.currentTimeMillis() >= expiryMs) LicenseStatus.EXPIRED else status

    /** Verifies [license] for [packageName] and stores the result. Never throws. */
    @JvmStatic
    fun configure(license: String?, packageName: String): LicenseStatus {
        val result = try {
            verify(license, packageName, System.currentTimeMillis(), PUBLIC_KEY_B64)
        } catch (t: Throwable) {
            Result(LicenseStatus.INVALID, Long.MAX_VALUE)
        }
        expiryMs = result.expiryMs
        status = result.status
        return currentStatus()
    }

    internal class Result(val status: LicenseStatus, val expiryMs: Long)

    /** Pure check, no state: [publicKeyB64] and [nowMs] are parameters so it can be unit tested. */
    internal fun verify(license: String?, packageName: String, nowMs: Long, publicKeyB64: String): Result {
        val text = license?.trim()
        if (text.isNullOrEmpty()) return Result(LicenseStatus.MISSING, Long.MAX_VALUE)
        val parts = text.split('.')
        if (parts.size != 3 || parts[0] != ISSUER) return Result(LicenseStatus.INVALID, Long.MAX_VALUE)

        val payload = decodeBase64(parts[1])
        val signature = decodeBase64(parts[2])
        if (!signatureMatches(payload, signature, publicKeyB64)) return Result(LicenseStatus.INVALID, Long.MAX_VALUE)

        // From here on the payload is authentic (signed by the private key), so a wrong app is a MISMATCH.
        val json = JSONObject(String(payload, Charsets.UTF_8))
        if (json.optString("issuer") != ISSUER) return Result(LicenseStatus.INVALID, Long.MAX_VALUE)
        val appId = json.optString("appId")
        if (appId.isEmpty() || appId != packageName) return Result(LicenseStatus.MISMATCH, Long.MAX_VALUE)

        var expiry = Long.MAX_VALUE
        if (json.has("expiry")) {
            val format = SimpleDateFormat("yyyy-MM-dd", Locale.ROOT)
            format.timeZone = TimeZone.getTimeZone("UTC")
            format.isLenient = false
            val day = format.parse(json.getString("expiry")) ?: return Result(LicenseStatus.INVALID, Long.MAX_VALUE)
            expiry = day.time + DAY_MS
        }
        // Optional exact expiry (epoch seconds, UTC). When both fields exist the earlier one wins.
        if (json.has("expiresAt")) {
            val seconds = json.optLong("expiresAt", -1L)
            if (seconds <= 0L) return Result(LicenseStatus.INVALID, Long.MAX_VALUE)
            expiry = minOf(expiry, seconds * 1000L)
        }
        if (nowMs >= expiry) return Result(LicenseStatus.EXPIRED, expiry)
        return Result(LicenseStatus.VALID, expiry)
    }

    private fun signatureMatches(payload: ByteArray, signatureDer: ByteArray, publicKeyB64: String): Boolean {
        val point = decodeBase64(publicKeyB64)
        if (point.size != 65 || point[0] != 0x04.toByte()) return false
        val key = KeyFactory.getInstance("EC").generatePublic(X509EncodedKeySpec(SPKI_P256_PREFIX + point))
        val verifier = Signature.getInstance("SHA256withECDSA")
        verifier.initVerify(key)
        verifier.update(payload)
        return verifier.verify(signatureDer)
    }

    /** base64 / base64url, padded or not (java.util.Base64 needs API 26, this app supports 24). */
    internal fun decodeBase64(text: String): ByteArray {
        val out = java.io.ByteArrayOutputStream(text.length * 3 / 4)
        var buffer = 0
        var bits = 0
        for (ch in text) {
            val v = when (ch) {
                in 'A'..'Z' -> ch - 'A'
                in 'a'..'z' -> ch - 'a' + 26
                in '0'..'9' -> ch - '0' + 52
                '+', '-' -> 62
                '/', '_' -> 63
                '=' -> continue
                else -> throw IllegalArgumentException("bad base64 character")
            }
            buffer = (buffer shl 6) or v
            bits += 6
            if (bits >= 8) {
                bits -= 8
                out.write((buffer shr bits) and 0xFF)
            }
        }
        return out.toByteArray()
    }
}
