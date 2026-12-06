package com.bulldogshot.loradatamaker

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RuntimeOperationGuardTest {
    @Test
    fun cancellationRequestStillBlocksUntilJobCompletes() {
        // Job.isActive can already be false while isCompleted remains false.
        assertTrue(
            shouldBlockRuntimeOperation(
                operationIncomplete = true,
                webUiIncomplete = false,
                webUiSessionPending = false,
                scraperSessionPending = false,
            ),
        )
    }

    @Test
    fun unreapedGuestSessionBlocksAfterCoroutineFinishes() {
        assertTrue(
            shouldBlockRuntimeOperation(
                operationIncomplete = false,
                webUiIncomplete = false,
                webUiSessionPending = true,
                scraperSessionPending = false,
            ),
        )
        assertTrue(
            shouldBlockRuntimeOperation(
                operationIncomplete = false,
                webUiIncomplete = false,
                webUiSessionPending = false,
                scraperSessionPending = true,
            ),
        )
    }

    @Test
    fun unreapedInstallerCommandBlocksAfterItsJobCompletes() {
        assertTrue(
            shouldBlockRuntimeOperation(
                operationIncomplete = false,
                webUiIncomplete = false,
                webUiSessionPending = false,
                scraperSessionPending = false,
                installerCommandPending = true,
            ),
        )
    }

    @Test
    fun fullyIdleServiceAcceptsANewOperation() {
        assertFalse(
            shouldBlockRuntimeOperation(
                operationIncomplete = false,
                webUiIncomplete = false,
                webUiSessionPending = false,
                scraperSessionPending = false,
            ),
        )
    }
}
