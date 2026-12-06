package com.bulldogshot.loradatamaker

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

enum class BackendPhase {
    Checking, Missing, Installing, Ready, Starting, Running, Scraping, Stopping, Failed,
}

data class BackendStatus(
    val phase: BackendPhase = BackendPhase.Checking,
    val message: String = "Checking the private Debian environment…",
    val logs: List<String> = emptyList(),
    val error: String? = null,
    val traceFile: String? = null,
    val activeJobId: String? = null,
    val scrapeDownloaded: Int = 0,
    val scrapeTarget: Int = 0,
    val runtimeReady: Boolean = false,
    val browserReady: Boolean = false,
    val engineReady: Boolean = false,
    val webUiActive: Boolean = false,
    val runtimeOperationPending: Boolean = false,
)

object BackendState {
    private val mutable = MutableStateFlow(BackendStatus())
    val status: StateFlow<BackendStatus> = mutable.asStateFlow()

    fun initialize(installed: Boolean) {
        if (mutable.value.runtimeOperationPending || mutable.value.phase in setOf(
                BackendPhase.Installing,
                BackendPhase.Starting,
                BackendPhase.Running,
                BackendPhase.Scraping,
            )
        ) return
        mutable.value = if (installed) {
            BackendStatus(
                phase = BackendPhase.Ready,
                message = "Debian, scraper, and core engines are installed.",
                runtimeReady = true,
                engineReady = true,
            )
        } else {
            BackendStatus(
                phase = BackendPhase.Missing,
                message = "Install the private Debian environment to begin.",
            )
        }
    }

    fun setRuntimeStatus(
        installed: Boolean,
        browserInstalled: Boolean,
        enginesInstalled: Boolean = installed,
    ) {
        mutable.update {
            it.copy(
                runtimeReady = installed,
                browserReady = browserInstalled,
                engineReady = enginesInstalled,
            )
        }
    }

    fun setRuntimeOperationPending(pending: Boolean) {
        mutable.update { it.copy(runtimeOperationPending = pending) }
    }

    fun setWebUiActive(active: Boolean, message: String? = null) {
        mutable.update {
            it.copy(
                webUiActive = active,
                phase = if (active) BackendPhase.Running else if (it.runtimeReady) BackendPhase.Ready else BackendPhase.Missing,
                message = message ?: if (active) "Full Studio is running at http://127.0.0.1:8787" else "Full Studio stopped.",
                error = null,
            )
        }
    }

    fun set(phase: BackendPhase, message: String, error: String? = null) {
        mutable.update { it.copy(phase = phase, message = message, error = error) }
    }

    fun beginScrape(jobId: String, target: Int) {
        mutable.update {
            it.copy(
                phase = BackendPhase.Scraping,
                message = "Starting Python scraper…",
                error = null,
                activeJobId = jobId,
                scrapeDownloaded = 0,
                scrapeTarget = target,
            )
        }
    }

    fun updateScrapeProgress(downloaded: Int, target: Int, message: String) {
        mutable.update {
            it.copy(
                phase = BackendPhase.Scraping,
                message = message,
                scrapeDownloaded = downloaded.coerceAtLeast(0),
                scrapeTarget = target.coerceAtLeast(0),
            )
        }
    }

    fun finishScrape(message: String, error: String? = null) {
        mutable.update {
            it.copy(
                phase = if (error == null) BackendPhase.Ready else BackendPhase.Failed,
                message = message,
                error = error,
                activeJobId = null,
            )
        }
    }

    fun setTraceFile(path: String?) {
        mutable.update { it.copy(traceFile = path) }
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
