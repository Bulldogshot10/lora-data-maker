package com.bulldogshot.loradatamaker

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

enum class BackendPhase { Checking, Missing, Installing, Ready, Starting, Running, Stopping, Failed }

data class BackendStatus(
    val phase: BackendPhase = BackendPhase.Checking,
    val message: String = "Checking the private Debian environment…",
    val logs: List<String> = emptyList(),
    val error: String? = null,
)

object BackendState {
    private val mutable = MutableStateFlow(BackendStatus())
    val status: StateFlow<BackendStatus> = mutable.asStateFlow()

    fun initialize(installed: Boolean) {
        if (mutable.value.phase in setOf(BackendPhase.Running, BackendPhase.Installing, BackendPhase.Starting)) return
        mutable.value = if (installed) {
            BackendStatus(BackendPhase.Ready, "Debian and the Python backend are installed.")
        } else {
            BackendStatus(BackendPhase.Missing, "Install the private Debian environment to begin.")
        }
    }

    fun set(phase: BackendPhase, message: String, error: String? = null) {
        mutable.update { it.copy(phase = phase, message = message, error = error) }
    }

    fun appendLog(value: String) {
        val cleaned = value.replace("\u0000", "").trimEnd()
        if (cleaned.isBlank()) return
        mutable.update { it.copy(logs = (it.logs + cleaned.lines()).takeLast(240)) }
    }

    fun clearLogs() {
        mutable.update { it.copy(logs = emptyList()) }
    }
}
