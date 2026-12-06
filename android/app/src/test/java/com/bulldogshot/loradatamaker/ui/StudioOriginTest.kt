package com.bulldogshot.loradatamaker.ui

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StudioOriginTest {
    @Test
    fun acceptsOnlyTheExactLocalFullStudioOrigin() {
        assertTrue(isAllowedStudioOrigin("http://127.0.0.1:8787/"))
        assertTrue(isAllowedStudioOrigin("http://127.0.0.1:8787/api/state"))
    }

    @Test
    fun rejectsOtherHostsPortsSchemesAndCredentialBearingUrls() {
        val rejected = listOf(
            "http://localhost:8787/",
            "http://127.0.0.1:8788/",
            "https://127.0.0.1:8787/",
            "http://127.0.0.1/",
            "http://user:pass@127.0.0.1:8787/",
            "file:///data/user/0/com.example/private",
            "https://example.com/",
        )
        rejected.forEach { url ->
            assertFalse("Unexpectedly accepted $url", isAllowedStudioOrigin(url))
        }
    }
}
