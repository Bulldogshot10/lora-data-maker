package com.bulldogshot.loradatamaker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class BackendStateTest {
    @Test
    fun initializeAndUpdateRemainObservable() {
        BackendState.initialize(false)
        assertEquals(BackendPhase.Missing, BackendState.status.value.phase)

        BackendState.set(BackendPhase.Installing, "Installing Debian")
        BackendState.appendLog("apt-get update")
        BackendState.appendLog("installed python3")

        assertEquals(BackendPhase.Installing, BackendState.status.value.phase)
        assertEquals("Installing Debian", BackendState.status.value.message)
        assertTrue(BackendState.status.value.logs.last().contains("installed python3"))
    }

    @Test
    fun scraperProgressAndFinishReturnToReady() {
        BackendState.beginScrape("a".repeat(32), 25)
        BackendState.updateScrapeProgress(7, 25, "downloaded 7/25")
        assertEquals(BackendPhase.Scraping, BackendState.status.value.phase)
        assertEquals(7, BackendState.status.value.scrapeDownloaded)

        BackendState.finishScrape("Scrape complete.")
        assertEquals(BackendPhase.Ready, BackendState.status.value.phase)
        assertEquals(null, BackendState.status.value.activeJobId)
    }

    @Test
    fun runtimeOperationPendingTracksGuestShutdownIndependentlyOfUiPhase() {
        BackendState.setRuntimeOperationPending(false)
        BackendState.initialize(true)
        BackendState.setRuntimeOperationPending(true)
        BackendState.set(BackendPhase.Failed, "Operation cancelled; waiting for process exit.")
        assertEquals(true, BackendState.status.value.runtimeOperationPending)

        BackendState.setRuntimeOperationPending(false)
        assertEquals(false, BackendState.status.value.runtimeOperationPending)
    }
}
