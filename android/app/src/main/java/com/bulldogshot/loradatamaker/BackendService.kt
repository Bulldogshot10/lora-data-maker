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
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.ensureActive
import java.net.HttpURLConnection
import java.net.URL
import kotlin.coroutines.coroutineContext

class BackendService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var operation: Job? = null
    private var backendSession: ProotLauncher.Session? = null
    private var outputReader: Job? = null

    private val app: LoraDataMakerApplication
        get() = application as LoraDataMakerApplication

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                BackendState.set(BackendPhase.Stopping, "Stopping the local Debian backend…")
                operation?.cancel()
                app.runtime.cancelCurrentCommand()
                outputReader?.cancel()
                backendSession?.close()
                backendSession = null
                BackendState.set(
                    if (app.runtime.isReady()) BackendPhase.Ready else BackendPhase.Missing,
                    "The local backend is stopped.",
                )
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf(startId)
                return START_NOT_STICKY
            }
            ACTION_INSTALL -> {
                startAsForeground("Installing Debian and the backend…")
                if (operation?.isActive != true) {
                    operation = scope.launch { installAndStart() }
                }
            }
            else -> {
                startAsForeground("Starting the local Debian backend…")
                if (operation?.isActive != true) {
                    operation = scope.launch { startBackend() }
                }
            }
        }
        return START_NOT_STICKY
    }

    private suspend fun installAndStart() {
        try {
            BackendState.clearLogs()
            BackendState.set(BackendPhase.Installing, "Installing a private Debian root filesystem…")
            app.runtime.install(BackendState::appendLog)
            coroutineContext.ensureActive()
            BackendState.set(BackendPhase.Ready, "Debian and the Python backend are ready.")
            startBackend()
        } catch (cancelled: CancellationException) {
            BackendState.initialize(app.runtime.isReady())
            throw cancelled
        } catch (error: Exception) {
            BackendState.set(
                BackendPhase.Failed,
                "Debian installation failed.",
                error.message ?: error.javaClass.simpleName,
            )
            BackendState.appendLog("ERROR: ${error.stackTraceToString()}")
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
    }

    private suspend fun startBackend() {
        try {
            check(app.runtime.isReady()) { "Debian and the backend are not installed." }
            BackendState.set(BackendPhase.Starting, "Starting FastAPI inside Debian PRoot…")
            val session = app.runtime.startBackend(app.webViewSessionToken)
            backendSession = session

            outputReader = scope.launch {
                val buffer = ByteArray(8192)
                while (isActive && session.exitCode == null) {
                    val count = session.read(buffer)
                    if (count > 0) {
                        BackendState.appendLog(String(buffer, 0, count, Charsets.UTF_8))
                    } else if (count < 0) {
                        delay(80)
                    }
                }
            }

            if (!waitForWebUi()) {
                val exit = session.exitCode
                error(
                    if (exit != null) "Backend exited with code $exit."
                    else "The WebUI did not become available on 127.0.0.1:8787."
                )
            }

            BackendState.set(BackendPhase.Running, "Debian backend is running at http://127.0.0.1:8787")
            updateNotification("LoRA Data Maker is running in Debian.")
            while (scope.isActive && session.exitCode == null) delay(500)

            val code = session.exitCode
            BackendState.set(
                if (code == 0) BackendPhase.Ready else BackendPhase.Failed,
                if (code == 0) "The backend stopped." else "The backend process exited.",
                if (code == 0) null else "Debian backend exit code: $code",
            )
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            BackendState.set(
                BackendPhase.Failed,
                "Could not start the local backend.",
                error.message ?: error.javaClass.simpleName,
            )
            BackendState.appendLog("ERROR: ${error.stackTraceToString()}")
        } finally {
            backendSession?.close()
            backendSession = null
            outputReader?.cancel()
            outputReader = null
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
    }

    private suspend fun waitForWebUi(): Boolean {
        repeat(90) {
            coroutineContext.ensureActive()
            val connection = runCatching {
                (URL(WEB_UI_URL).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 900
                    readTimeout = 900
                    requestMethod = "GET"
                }
            }.getOrNull()

            val available = if (connection == null) false else try {
                connection.connect()
                connection.responseCode == 200
            } catch (_: Exception) {
                false
            } finally {
                connection?.disconnect()
            }
            if (available) return true
            if (backendSession?.exitCode != null) return false
            delay(1000)
        }
        return false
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
                "Local Debian backend",
                NotificationManager.IMPORTANCE_LOW,
            )
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    override fun onDestroy() {
        operation?.cancel()
        app.runtime.cancelCurrentCommand()
        outputReader?.cancel()
        backendSession?.close()
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        const val ACTION_INSTALL = "com.bulldogshot.loradatamaker.INSTALL"
        const val ACTION_START = "com.bulldogshot.loradatamaker.START"
        const val ACTION_STOP = "com.bulldogshot.loradatamaker.STOP"
        const val WEB_UI_URL = "http://127.0.0.1:8787/"
        private const val CHANNEL_ID = "local_debian_backend"
        private const val NOTIFICATION_ID = 8787
    }
}
