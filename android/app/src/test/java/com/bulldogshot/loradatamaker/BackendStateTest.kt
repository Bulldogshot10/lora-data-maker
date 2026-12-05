
package com.bulldogshot.loradatamaker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class BackendStateTest {
    @Test
    fun initializationAndStatusUpdatesRemainObservable() {
        BackendState.initialize(false)
        assertEquals(BackendPhase.Missing, BackendState.status.value.phase)

        BackendState.set(BackendPhase.Installing, "Installing Debian")
        BackendState.appendLog("apt-get update")
        BackendState.appendLog("installed python3")

        assertEquals(BackendPhase.Installing, BackendState.status.value.phase)
        assertEquals("Installing Debian", BackendState.status.value.message)
        assertTrue(BackendState.status.value.logs.last().contains("installed python3"))
    }
}
