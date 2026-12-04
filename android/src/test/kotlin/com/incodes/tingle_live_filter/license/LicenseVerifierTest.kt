package com.incodes.tingle_live_filter.license

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

/**
 * Runs on the JVM (`gradlew :incodes_filter:testDebugUnitTest`). Uses a THROWAWAY key pair made only for these tests;
 * the production private key is not in the repo. Licenses were signed with `tool/license_tool.dart`.
 */
class LicenseVerifierTest {
    private val testPublicKey = "BBYOjd4IFcLjNMyFSOivG570B95w/RUmptylOQkB5y1ZQc2UjpkglvB3rfrtRM8qKPYrx5iQalROrLugtxHBVCQ="

    private val valid =
        "incodesbeauty.eyJpc3N1ZXIiOiJpbmNvZGVzYmVhdXR5IiwiYXBwSWQiOiJjb20udGVzdC5hcHAiLCJpc3N1ZWRBdCI6IjIwMjYtMTItMDIifQ." +
            "MEUCIHgNksHvimV00mRdQkEEiuxYwFYcd3xQAYWDsA0fc18vAiEAyFneBBsLPEtcszKj9AlqXqjNJLjXkYyia4jReIj2YRI"
    private val expired =
        "incodesbeauty.eyJpc3N1ZXIiOiJpbmNvZGVzYmVhdXR5IiwiYXBwSWQiOiJjb20udGVzdC5hcHAiLCJpc3N1ZWRBdCI6IjIwMjYtMTItMDIiLCJleHBpcnkiOiIyMDIwLTAxLTAxIn0." +
            "MEYCIQCrNKO_yk40nVkrJbE4LDJ7UWbIOam6U0XjScXQBppdfQIhAKFlksNHAJMmwpzCxhHUfmjLS0Y1G_IdCBP237yWnZyO"
    private val future =
        "incodesbeauty.eyJpc3N1ZXIiOiJpbmNvZGVzYmVhdXR5IiwiYXBwSWQiOiJjb20udGVzdC5hcHAiLCJpc3N1ZWRBdCI6IjIwMjYtMTItMDIiLCJleHBpcnkiOiIyMDk5LTEyLTMxIn0." +
            "MEQCICvfGcHLhVAT8efzPMACP4sJBXpYfjtBdd9MzUILY1E5AiB2e4YRjsvhgstrp2en9x10ZAXXD3l2oNY1Mdt4ssQQcw"
    private val otherApp =
        "incodesbeauty.eyJpc3N1ZXIiOiJpbmNvZGVzYmVhdXR5IiwiYXBwSWQiOiJjb20ub3RoZXIuYXBwIiwiaXNzdWVkQXQiOiIyMDI2LTEyLTAyIn0." +
            "MEYCIQCrMEHuNz7YyZXfHk3wQ5y5TwFI-2nEthxcPm90d-pvGwIhAIRChVogkTMK0Iar_vWEY7n1QYlWRjJc7CGq5w8kz_WM"

    // 2026-12-02 12:00 UTC
    private val now = 1_796_212_800_000L

    private fun check(license: String?, app: String = "com.test.app", key: String = testPublicKey) =
        LicenseVerifier.verify(license, app, now, key).status

    @Test fun validLicenseForTheRightApp() = assertEquals(LicenseStatus.VALID, check(valid))

    @Test fun licenseWithFutureExpiryIsValid() = assertEquals(LicenseStatus.VALID, check(future))

    @Test fun expiredLicense() = assertEquals(LicenseStatus.EXPIRED, check(expired))

    @Test fun licenseForAnotherAppIsAMismatch() {
        assertEquals(LicenseStatus.MISMATCH, check(valid, app = "com.client.app"))
        assertEquals(LicenseStatus.MISMATCH, check(otherApp)) // authentic, but for com.other.app
    }

    @Test fun missingLicense() {
        assertEquals(LicenseStatus.MISSING, check(null))
        assertEquals(LicenseStatus.MISSING, check(""))
        assertEquals(LicenseStatus.MISSING, check("   "))
    }

    @Test fun wrongPublicKeyRejectsAnAuthenticLicense() {
        // The production key, which did not sign these test licenses.
        val production = "BLJTQw26QR+pk7fz6J4uVyrOoJyJf1FwwgLXgKCbsdKIfIcoVI9Q0xpFL9f3ceYqx+cfPXXOsdpWFtURU2qzgrc="
        assertEquals(LicenseStatus.INVALID, check(valid, key = production))
    }

    @Test fun editingThePayloadBreaksTheSignature() {
        val parts = valid.split('.')
        // Swap the appId inside the payload for com.client.app; keep the old signature.
        val forgedPayload = java.util.Base64.getUrlEncoder().withoutPadding()
            .encodeToString("""{"issuer":"incodesbeauty","appId":"com.client.app"}""".toByteArray())
        assertEquals(LicenseStatus.INVALID, check("${parts[0]}.$forgedPayload.${parts[2]}", app = "com.client.app"))
    }

    @Test fun editingTheSignatureBreaksIt() {
        val broken = valid.dropLast(3) + "AAA"
        assertNotEquals(LicenseStatus.VALID, check(broken))
    }

    @Test fun malformedInputFailsClosedWithoutThrowing() {
        val bad = listOf("garbage", "a.b.c", "incodesbeauty.", "incodesbeauty.x.y", "other.${valid.split('.')[1]}.${valid.split('.')[2]}", "incodesbeauty.!!!.!!!")
        for (b in bad) {
            val status = try { check(b) } catch (_: Throwable) { LicenseStatus.INVALID }
            assertNotEquals("accepted: $b", LicenseStatus.VALID, status)
        }
    }

    @Test fun configureStoresTheResultAndIsValidFollowsIt() {
        // Production key: the throwaway-signed license must not validate through the public entry point.
        assertEquals(LicenseStatus.INVALID, LicenseVerifier.configure(valid, "com.test.app"))
        assertEquals(false, LicenseVerifier.isValid())
        assertEquals(LicenseStatus.MISSING, LicenseVerifier.configure(null, "com.test.app"))
        assertEquals(false, LicenseVerifier.isValid())
    }

    // Exact expiry (`expiresAt`, epoch seconds). Signed with another throwaway key; `now` is 2026-12-02 12:00 UTC.
    private val exactKey = "BM/EVwvFtWGdPqS9Tci/9DMNiWIaS52bavDIPgHDuPP/+H/euikd3nmEi4AtjmimFB6YKnD7EcWsmb0ldnIY6fs="
    private val threeMinutes =
        "incodesbeauty.eyJpc3N1ZXIiOiJpbmNvZGVzYmVhdXR5IiwiYXBwSWQiOiJjb20udGVzdC5hcHAiLCJpc3N1ZWRBdCI6IjIwMjYtMTItMDIiLCJleHBpcmVzQXQiOjE3OTYyMTI5ODB9." +
            "MEUCIAEcheI4iEzeY4kFa2SOWD9uMNkU7h24UaaVuNQeVUFXAiEAg0OghhneUETdZLqRuRd8ya-BUFfI6T7QK2FoFGkOQ_Y"
    private val oneSecondAgo =
        "incodesbeauty.eyJpc3N1ZXIiOiJpbmNvZGVzYmVhdXR5IiwiYXBwSWQiOiJjb20udGVzdC5hcHAiLCJpc3N1ZWRBdCI6IjIwMjYtMTItMDIiLCJleHBpcmVzQXQiOjE3OTYyMTI3OTl9." +
            "MEUCIQDGc8Lj5TQ0D4xSsgTlGFVmHVQVb8WttzpGBWm4LxihSAIgfLCS2qmuPyPfWqUv2chvc5-gf6zQXS2geoImuwRaNBQ"

    @Test fun exactExpiryIsValidBeforeAndExpiredAfter() {
        val inside = LicenseVerifier.verify(threeMinutes, "com.test.app", now, exactKey)
        assertEquals(LicenseStatus.VALID, inside.status)
        assertEquals(now + 180_000L, inside.expiryMs)
        assertEquals(LicenseStatus.VALID, LicenseVerifier.verify(threeMinutes, "com.test.app", now + 179_999L, exactKey).status)
        assertEquals(LicenseStatus.EXPIRED, LicenseVerifier.verify(threeMinutes, "com.test.app", now + 180_000L, exactKey).status)
        assertEquals(LicenseStatus.EXPIRED, LicenseVerifier.verify(oneSecondAgo, "com.test.app", now, exactKey).status)
    }

    @Test fun base64DecoderHandlesUrlSafeAndPadding() {
        assertEquals("hello?>", String(LicenseVerifier.decodeBase64("aGVsbG8/Pg==")))
        assertEquals("hello?>", String(LicenseVerifier.decodeBase64("aGVsbG8_Pg")))
    }
}
