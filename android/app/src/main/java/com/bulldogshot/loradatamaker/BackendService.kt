package com.bulldogshot.loradatamaker

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import id.or.oo.pr.engine.ProotLauncher
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.ensureActive
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.UUID
import kotlin.coroutines.coroutineContext

internal fun shouldBlockRuntimeOperation(
    operationIncomplete: Boolean,
    webUiIncomplete: Boolean,
    webUiSessionPending: Boolean,
    scraperSessionPending: Boolean,
    installerCommandPending: Boolean = false,
): Boolean =
    operationIncomplete || webUiIncomplete || webUiSessionPending ||
        scraperSessionPending || installerCommandPending

class BackendService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    @Volatile
    private var operation: Job? = null

    @Volatile
    private var webUiJob: Job? = null

    @Volatile
    private var webUiSession: ProotLauncher.Session? = null

    @Volatile
    private var scraperSession: ProotLauncher.Session? = null

    private val app: LoraDataMakerApplication
        get() = application as LoraDataMakerApplication

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    @Synchronized
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_WEB_STOP -> {
                webUiSession?.close()
                webUiJob?.cancel()
                BackendState.setWebUiActive(false, "Full Studio stopped.")
                stopServiceIfIdle()
                return START_NOT_STICKY
            }

            ACTION_WEB_START -> {
                if (hasRuntimeWorkInFlight()) {
                    BackendState.appendLog("Another PRoot operation or guest process is still shutting down.")
                    return START_NOT_STICKY
                }
                if (!app.runtime.isReady()) {
                    BackendState.set(BackendPhase.Missing, "Install All before opening Full Studio.")
                    BackendState.appendLog("Full Studio requires the complete PRoot and core engine setup.")
                    return START_NOT_STICKY
                }
                startAsForeground("Starting local Full Studio…")
                BackendState.setRuntimeOperationPending(true)
                webUiJob = scope.launch { runFullStudio() }
            }

            ACTION_STOP -> {
                operation?.cancel()
                webUiSession?.close()
                webUiJob?.cancel()
                BackendState.setWebUiActive(false, "Full Studio stopped.")

                scraperSession?.close()
                app.runtime.cancelCurrentCommand()
                if (BackendState.status.value.phase == BackendPhase.Scraping) {
                    BackendState.finishScrape("Scrape cancelled by user.")
                } else {
                    BackendState.set(
                        if (app.runtime.isReady()) BackendPhase.Ready else BackendPhase.Missing,
                        "Operation cancelled by user.",
                    )
                }
                BackendState.setRuntimeStatus(app.runtime.isReady(), app.runtime.isBrowserReady(), app.runtime.isEngineReady())
                BackendState.appendLog("Operation cancelled by user.")
                stopServiceIfIdle()
                return START_NOT_STICKY
            }

            ACTION_INSTALL -> {
                if (hasRuntimeWorkInFlight()) {
                    BackendState.appendLog("Another PRoot operation or guest process is still shutting down.")
                    return START_NOT_STICKY
                }
                startAsForeground("Installing Debian scraper runtime…")
                BackendState.setRuntimeOperationPending(true)
                operation = scope.launch { installScraperRuntime() }
            }

            ACTION_PIPELINE -> {
                if (hasRuntimeWorkInFlight()) {
                    BackendState.appendLog("Another PRoot operation or guest process is still shutting down.")
                    return START_NOT_STICKY
                }
                val datasetId = intent.getStringExtra(EXTRA_DATASET_ID).orEmpty()
                val datasetName = intent.getStringExtra(EXTRA_DATASET_NAME).orEmpty()
                val cliArguments = intent.getStringArrayListExtra(EXTRA_CLI_ARGUMENTS).orEmpty()
                startAsForeground("Running dataset pipeline…")
                BackendState.setRuntimeOperationPending(true)
                operation = scope.launch { runDatasetPipeline(datasetId, datasetName, cliArguments) }
            }

            ACTION_SCRAPE -> {
                if (hasRuntimeWorkInFlight()) {
                    BackendState.appendLog("Another PRoot operation or guest process is still shutting down.")
                    return START_NOT_STICKY
                }
                val datasetId = intent.getStringExtra(EXTRA_DATASET_ID).orEmpty()
                val query = intent.getStringExtra(EXTRA_QUERY).orEmpty()
                val backend = intent.getStringExtra(EXTRA_BACKEND).orEmpty()
                val count = intent.getIntExtra(EXTRA_COUNT, 100)
                startAsForeground("Starting Python scraper…")
                BackendState.setRuntimeOperationPending(true)
                operation = scope.launch {
                    runScraper(datasetId, query, backend, count)
                }
            }

            else -> {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf(startId)
            }
        }
        return START_NOT_STICKY
    }

    private suspend fun installScraperRuntime() {
        val trace = InstallTrace(this)
        BackendState.setTraceFile(trace.file.absolutePath)
        BackendState.clearLogs()
        trace.record("installer_start", "install", mapOf("distribution" to "debian"))

        try {
            BackendState.set(
                BackendPhase.Installing,
                "Installing PRoot, Debian, scraper, and all core engines…",
            )
            app.runtime.install(trace, BackendState::appendLog)
            coroutineContext.ensureActive()
            check(app.runtime.isReady()) {
                "Runtime readiness check failed after Debian verification: " +
                    app.runtime.readinessSummary()
            }

            BackendState.setRuntimeStatus(true, app.runtime.isBrowserReady(), app.runtime.isEngineReady())
            trace.record(
                "installer_ready",
                "install",
                mapOf(
                    "rootfs" to app.runtime.rootfs.absolutePath,
                    "browser_ready" to app.runtime.isBrowserReady(),
                ),
            )
            BackendState.set(
                BackendPhase.Ready,
                if (app.runtime.isBrowserReady()) {
                    "Debian, Python, Playwright, Chromium, OpenCV, libvips, ONNX Runtime, and llama.cpp are ready."
                } else {
                    "Core engines are installed. Chromium setup needs attention."
                },
            )
        } catch (cancelled: CancellationException) {
            trace.record("installer_cancelled", "install")
            BackendState.setRuntimeStatus(
                app.runtime.isReady(),
                app.runtime.isBrowserReady(),
                app.runtime.isEngineReady(),
            )
            BackendState.set(
                if (app.runtime.isReady()) BackendPhase.Ready else BackendPhase.Missing,
                "Installer cancelled by user.",
            )
            throw cancelled
        } catch (error: Exception) {
            trace.failure("install", error)
            BackendState.setRuntimeStatus(
                app.runtime.isReady(),
                app.runtime.isBrowserReady(),
                app.runtime.isEngineReady(),
            )
            BackendState.set(
                BackendPhase.Failed,
                "Debian scraper installation failed.",
                error.message ?: error.javaClass.simpleName,
            )
            BackendState.appendLog("ERROR: " + error.stackTraceToString())
        } finally {
            runCatching { trace.close() }
            app.runtime.pendingCommandSession()?.let { pending ->
                BackendState.appendLog(
                    "Installer PTY has not been reaped yet; new runtime operations remain blocked until it exits.",
                )
                monitorSessionExit(pending) {
                    app.runtime.releaseCommand(pending)
                }
            }
            if (operation === coroutineContext[Job]) operation = null
            stopServiceIfIdle()
        }
    }

    private suspend fun runFullStudio() {
        var session: ProotLauncher.Session? = null
        try {
            BackendState.clearLogs()
            BackendState.setWebUiActive(true, "Starting the local Full Studio server…")
            val runningSession = app.runtime.startWebUi(File(filesDir, "datasets"))
            session = runningSession
            webUiSession = runningSession
            BackendState.appendLog("Full Studio is starting at http://127.0.0.1:8787")

            val buffer = ByteArray(16 * 1024)
            val pending = StringBuilder()
            while (coroutineContext.isActive && runningSession.exitCode == null) {
                val read = runningSession.read(buffer)
                if (read > 0) {
                    pending.append(String(buffer, 0, read, Charsets.UTF_8))
                    var newline = pending.indexOf("\n")
                    while (newline >= 0) {
                        val line = pending.substring(0, newline).trimEnd('\r')
                        BackendState.appendLog(line)
                        if (line.contains("Uvicorn running on") || line.contains("Application startup complete")) {
                            BackendState.setWebUiActive(true, "Full Studio is ready at http://127.0.0.1:8787")
                        }
                        pending.delete(0, newline + 1)
                        newline = pending.indexOf("\n")
                    }
                } else {
                    delay(80)
                }
            }
            if (pending.isNotEmpty()) BackendState.appendLog(pending.toString())
            val exitCode = runningSession.exitCode
            if (coroutineContext.isActive) {
                BackendState.setWebUiActive(false, "Full Studio server exited with code ${exitCode ?: -1}.")
                BackendState.set(
                    if (app.runtime.isReady()) BackendPhase.Ready else BackendPhase.Missing,
                    "Full Studio server stopped.",
                    if (exitCode == 0) null else "WebUI exit code: ${exitCode ?: -1}",
                )
            }
        } catch (cancelled: CancellationException) {
            BackendState.setWebUiActive(false, "Full Studio stopped.")
            throw cancelled
        } catch (error: Exception) {
            BackendState.setWebUiActive(false, "Full Studio failed to start.")
            BackendState.set(BackendPhase.Failed, "Could not start Full Studio.", error.message)
            BackendState.appendLog("ERROR: " + error.stackTraceToString())
        } finally {
            val serverStopped = session?.let { closeSessionAndAwaitExit(it, "Full Studio") } ?: true
            if (serverStopped) {
                if (webUiSession === session) webUiSession = null
                session?.let { app.runtime.releaseCommand(it) }
            } else {
                BackendState.appendLog("WARNING: Full Studio process has not been reaped; new PRoot operations remain blocked.")
                session?.let { finished ->
                    monitorSessionExit(finished) {
                        if (webUiSession === finished) webUiSession = null
                        app.runtime.releaseCommand(finished)
                    }
                }
            }
            if (webUiJob === coroutineContext[Job]) webUiJob = null
            stopServiceIfIdle()
        }
    }

    private suspend fun runDatasetPipeline(
        datasetId: String,
        datasetName: String,
        cliArguments: List<String>,
    ) {
        var session: ProotLauncher.Session? = null
        try {
            check(app.runtime.isReady()) { "Install PRoot and all core engines first." }
            require(datasetId.matches(Regex("^[a-f0-9]{32}$"))) { "Select a valid dataset." }
            require(datasetName.isNotBlank()) { "Dataset name is missing." }
            require(cliArguments.isNotEmpty()) { "Select a pipeline operation." }

            BackendState.clearLogs()
            BackendState.set(BackendPhase.Starting, "Preparing dataset workspace…")
            val datasetDirectory = File(filesDir, "datasets/$datasetId")
            val runningSession = app.runtime.startDatasetCommand(
                datasetDirectory = datasetDirectory,
                datasetName = datasetName,
                cliArguments = cliArguments,
            )
            session = runningSession
            scraperSession = runningSession
            BackendState.set(
                BackendPhase.Running,
                "Running: " + cliArguments.joinToString(" "),
            )
            BackendState.appendLog("Dataset command started (PID ${runningSession.pid}).")

            val buffer = ByteArray(16 * 1024)
            val pending = StringBuilder()
            while (coroutineContext.isActive && runningSession.exitCode == null) {
                val read = runningSession.read(buffer)
                if (read > 0) {
                    pending.append(String(buffer, 0, read, Charsets.UTF_8))
                    var newline = pending.indexOf("\n")
                    while (newline >= 0) {
                        val line = pending.substring(0, newline).trimEnd('\r')
                        BackendState.appendLog(line)
                        pending.delete(0, newline + 1)
                        newline = pending.indexOf("\n")
                    }
                } else {
                    delay(60)
                }
            }
            if (pending.isNotEmpty()) BackendState.appendLog(pending.toString())
            val exitCode = runningSession.exitCode
            check(exitCode != null) { "Dataset command stopped without an exit status." }
            check(exitCode == 0) {
                "Dataset command exited with code $exitCode. See operation output."
            }

            BackendState.setRuntimeStatus(
                app.runtime.isReady(),
                app.runtime.isBrowserReady(),
                app.runtime.isEngineReady(),
            )
            BackendState.set(BackendPhase.Ready, "Dataset pipeline completed successfully.")
        } catch (cancelled: CancellationException) {
            BackendState.set(
                if (app.runtime.isReady()) BackendPhase.Ready else BackendPhase.Missing,
                "Dataset operation cancelled.",
            )
            throw cancelled
        } catch (error: Exception) {
            BackendState.set(BackendPhase.Failed, "Dataset pipeline failed.", error.message)
            BackendState.appendLog("ERROR: " + error.stackTraceToString())
        } finally {
            val commandStopped = session?.let { closeSessionAndAwaitExit(it, "Dataset pipeline") } ?: true
            if (commandStopped) {
                if (scraperSession === session) scraperSession = null
                session?.let { app.runtime.releaseCommand(it) }
            } else {
                BackendState.appendLog("WARNING: Dataset pipeline process has not been reaped; new PRoot operations remain blocked.")
                session?.let { finished ->
                    monitorSessionExit(finished) {
                        if (scraperSession === finished) scraperSession = null
                        app.runtime.releaseCommand(finished)
                    }
                }
            }
            if (operation === coroutineContext[Job]) operation = null
            stopServiceIfIdle()
        }
    }

    private suspend fun runScraper(
        datasetId: String,
        query: String,
        backend: String,
        count: Int,
    ) {
        var session: ProotLauncher.Session? = null
        val jobId = UUID.randomUUID().toString().replace("-", "").lowercase()

        try {
            check(app.runtime.isReady()) { "Install Debian and the Python scraper runtime first." }
            require(datasetId.matches(Regex("^[a-f0-9]{32}$"))) { "Select a valid dataset." }
            require(query.isNotBlank()) { "Enter a search query or page URL." }
            require(count in 1..2000) { "Image target must be between 1 and 2000." }

            val jobDirectory = app.runtime.prepareScraperJob(
                jobId = jobId,
                datasetId = datasetId,
                query = query,
                backend = backend,
                count = count,
            )
            BackendState.clearLogs()
            BackendState.beginScrape(jobId, count)
            BackendState.appendLog("Created scraper job " + jobId + ".")

            val runningSession = app.runtime.startScraperWorker(jobId)
            session = runningSession
            scraperSession = runningSession
            BackendState.appendLog("Python worker started (PID " + runningSession.pid + ").")

            val buffer = ByteArray(16 * 1024)
            val pending = StringBuilder()
            while (coroutineContext.isActive && runningSession.exitCode == null) {
                val read = runningSession.read(buffer)
                if (read > 0) {
                    pending.append(String(buffer, 0, read, Charsets.UTF_8))
                    var newline = pending.indexOf("\n")
                    while (newline >= 0) {
                        val line = pending.substring(0, newline).trimEnd('\r')
                        processWorkerEvent(line)
                        pending.delete(0, newline + 1)
                        newline = pending.indexOf("\n")
                    }
                } else {
                    delay(60)
                }
            }

            if (pending.isNotEmpty()) processWorkerEvent(pending.toString())
            val exitCode = runningSession.exitCode
            check(exitCode != null) { "Scraper worker stopped without an exit status." }
            check(exitCode == 0) {
                "Python scraper exited with code " + exitCode + ". See worker output."
            }

            val resultFile = File(jobDirectory, "result.json")
            check(resultFile.isFile && !Files.isSymbolicLink(resultFile.toPath())) {
                "Scraper finished without a safe result.json file."
            }
            val result = JSONObject(resultFile.readText(Charsets.UTF_8))
            check(
                result.optString("type") == "complete" &&
                    result.optString("job_id") == jobId,
            ) {
                "Scraper result does not match the active job."
            }
            check(!result.optBoolean("cancelled")) { "Scraper job was cancelled." }

            val downloadRoot = app.runtime.scraperDownloadsDirectory(jobDirectory)
            val downloaded = result.optJSONArray("downloaded")
                ?: error("Scraper result has no downloaded image list.")
            check(downloaded.length() <= MAX_SCRAPED_FILES) {
                "Scraper returned too many image files."
            }

            val acceptedFiles = mutableListOf<File>()
            var totalBytes = 0L
            for (index in 0 until downloaded.length()) {
                val item = downloaded.getJSONObject(index)
                val relative = item.getString("relative_path")
                check(
                    relative.isNotBlank() &&
                        !relative.startsWith("/") &&
                        !relative.contains("\\") &&
                        !relative.contains("/") &&
                        relative != "." &&
                        relative != "..",
                ) {
                    "Scraper returned an invalid relative image path."
                }

                val candidate = File(downloadRoot, relative)
                check(!Files.isSymbolicLink(candidate.toPath())) {
                    "Scraper output cannot be a symbolic link."
                }
                val file = candidate.canonicalFile
                check(file.parentFile == downloadRoot.canonicalFile && file.isFile) {
                    "Scraper output is missing or escapes its staging directory."
                }

                val expectedSize = item.optLong("file_size", -1L)
                check(expectedSize in 1..MAX_SCRAPED_IMAGE_BYTES && file.length() == expectedSize) {
                    "Scraped image size does not match the worker manifest."
                }
                totalBytes += expectedSize
                check(totalBytes <= MAX_SCRAPED_BATCH_BYTES) {
                    "Scraped images exceed the 2 GiB batch limit."
                }

                val expectedHash = item.optString("sha256")
                check(
                    expectedHash.matches(Regex("^[a-f0-9]{64}$")) &&
                        sha256(file) == expectedHash,
                ) {
                    "Scraped image checksum verification failed."
                }
                acceptedFiles.add(file)
            }

            BackendState.appendLog(
                "Verified " + acceptedFiles.size + " downloaded files. Importing with native C++…",
            )
            val imported = if (acceptedFiles.isEmpty()) {
                com.bulldogshot.loradatamaker.core.ImportSummary(0, 0)
            } else {
                app.nativeCore.importRawFiles(datasetId, acceptedFiles)
            }

            val failures = result.optJSONArray("failures")?.length() ?: 0
            BackendState.finishScrape(
                "Scrape complete. Imported " + imported.imported +
                    " images; skipped " + imported.skipped +
                    "; download failures " + failures + ".",
            )
            updateNotification("Scrape complete · " + imported.imported + " images imported")
        } catch (cancelled: CancellationException) {
            BackendState.finishScrape("Scrape cancelled by user.")
            throw cancelled
        } catch (error: Exception) {
            BackendState.finishScrape(
                "Scraper job failed.",
                error.message ?: error.javaClass.simpleName,
            )
            BackendState.appendLog("ERROR: " + error.stackTraceToString())
        } finally {
            val workerStopped = session?.let { closeSessionAndAwaitExit(it, "Python scraper worker") } ?: true
            if (workerStopped) {
                if (scraperSession === session) scraperSession = null
                runCatching { app.runtime.cleanupScraperJob(jobId) }
                    .onFailure {
                        BackendState.appendLog("WARNING: scraper staging cleanup failed: " + it.message)
                    }
            } else {
                BackendState.appendLog(
                    "WARNING: scraper worker did not exit after PTY close; staging was preserved to avoid deleting files while the worker may still be writing.",
                )
                session?.let { finished ->
                    monitorSessionExit(finished) {
                        if (scraperSession === finished) scraperSession = null
                        runCatching { app.runtime.cleanupScraperJob(jobId) }
                            .onFailure {
                                BackendState.appendLog("WARNING: deferred scraper staging cleanup failed: " + it.message)
                            }
                    }
                }
            }
            if (operation === coroutineContext[Job]) operation = null
            stopServiceIfIdle()
        }
    }

    private suspend fun closeSessionAndAwaitExit(
        session: ProotLauncher.Session,
        operationName: String,
        timeoutMillis: Long = 10_000L,
    ): Boolean = withContext(NonCancellable) {
        runCatching { session.close() }
            .onFailure {
                BackendState.appendLog("WARNING: " + operationName + " PTY close failed: " + it.message)
            }
        withTimeoutOrNull(timeoutMillis) {
            while (session.exitCode == null) delay(50)
            true
        } ?: false
    }

    private fun monitorSessionExit(session: ProotLauncher.Session, onReaped: () -> Unit) {
        scope.launch {
            while (session.exitCode == null) delay(100)
            runCatching(onReaped).onFailure {
                BackendState.appendLog("WARNING: deferred PTY cleanup failed: " + it.message)
            }
            stopServiceIfIdle()
        }
    }

    @Synchronized
    private fun hasRuntimeWorkInFlight(): Boolean = shouldBlockRuntimeOperation(
        operationIncomplete = operation?.isCompleted == false,
        webUiIncomplete = webUiJob?.isCompleted == false,
        webUiSessionPending = webUiSession != null,
        scraperSessionPending = scraperSession != null,
        installerCommandPending = app.runtime.hasPendingCommand(),
    )

    @Synchronized
    private fun stopServiceIfIdle() {
        if (!hasRuntimeWorkInFlight()) {
            BackendState.setRuntimeOperationPending(false)
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        } else {
            BackendState.setRuntimeOperationPending(true)
        }
    }

    private fun processWorkerEvent(line: String) {
        if (line.isBlank()) return
        val event = runCatching { JSONObject(line) }.getOrNull()
        if (event == null) {
            BackendState.appendLog(line)
            return
        }
        when (event.optString("type")) {
            "progress" -> BackendState.updateScrapeProgress(
                downloaded = event.optInt("downloaded"),
                target = event.optInt("target"),
                message = event.optString("message", "Scraping…"),
            )
            "log" -> BackendState.appendLog(
                "[" + event.optString("channel", "worker") + "] " +
                    event.optString("message"),
            )
            "fatal" -> BackendState.appendLog(
                "WORKER ERROR: " + event.optString("error") +
                    "\n" + event.optString("traceback"),
            )
            "started" -> BackendState.appendLog(
                "Worker started: " + event.optString("backend") +
                    " · " + event.optString("query"),
            )
            "complete" -> BackendState.appendLog(
                "Worker completed with " + event.optInt("downloaded_count") +
                    " downloaded file(s) and " + event.optInt("failure_count") + " failure(s).",
            )
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val size = input.read(buffer)
                if (size < 0) break
                digest.update(buffer, 0, size)
            }
        }
        return digest.digest().joinToString("") {
            "%02x".format(it.toInt() and 0xff)
        }
    }

    private fun startAsForeground(message: String) {
        val notification = buildNotification(message)
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun updateNotification(message: String) {
        getSystemService(NotificationManager::class.java)
            .notify(NOTIFICATION_ID, buildNotification(message))
    }

    private fun buildNotification(message: String): Notification =
        NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_sys_download_done)
            .setContentTitle("LoRA Data Maker")
            .setContentText(message)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .build()

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Debian scraper and setup",
                NotificationManager.IMPORTANCE_LOW,
            )
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    override fun onDestroy() {
        operation?.cancel()
        scraperSession?.close()
        webUiSession?.close()
        webUiJob?.cancel()
        app.runtime.cancelCurrentCommand()
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        const val ACTION_INSTALL = "com.bulldogshot.loradatamaker.INSTALL"
        const val ACTION_WEB_START = "com.bulldogshot.loradatamaker.WEB_START"
        const val ACTION_WEB_STOP = "com.bulldogshot.loradatamaker.WEB_STOP"
        const val ACTION_PIPELINE = "com.bulldogshot.loradatamaker.PIPELINE"
        const val ACTION_SCRAPE = "com.bulldogshot.loradatamaker.SCRAPE"
        const val ACTION_STOP = "com.bulldogshot.loradatamaker.STOP"
        const val EXTRA_DATASET_ID = "com.bulldogshot.loradatamaker.DATASET_ID"
        const val EXTRA_DATASET_NAME = "com.bulldogshot.loradatamaker.DATASET_NAME"
        const val EXTRA_CLI_ARGUMENTS = "com.bulldogshot.loradatamaker.CLI_ARGUMENTS"
        const val EXTRA_QUERY = "com.bulldogshot.loradatamaker.QUERY"
        const val EXTRA_BACKEND = "com.bulldogshot.loradatamaker.BACKEND"
        const val EXTRA_COUNT = "com.bulldogshot.loradatamaker.COUNT"
        private const val CHANNEL_ID = "debian_scraper_setup"
        private const val NOTIFICATION_ID = 8787
        private const val MAX_SCRAPED_FILES = 2_000
        private const val MAX_SCRAPED_IMAGE_BYTES = 100L * 1024L * 1024L
        private const val MAX_SCRAPED_BATCH_BYTES = 2L * 1024L * 1024L * 1024L
    }
}
