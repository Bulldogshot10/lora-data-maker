package com.bulldogshot.loradatamaker

import android.content.Context
import android.os.SystemClock
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class InstallTrace(context: Context) : Closeable {
    private val directory = File(context.filesDir, "diagnostics").apply { mkdirs() }
    private val startedAt = SystemClock.elapsedRealtime()
    private val writer: BufferedWriter
    val file: File
    private var totalBytes = 0L

    init {
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss-SSS", Locale.US).format(Date())
        file = File(directory, "install-" + stamp + ".jsonl")
        writer = BufferedWriter(
            OutputStreamWriter(FileOutputStream(file, false), Charsets.UTF_8),
        )
        File(directory, "install-latest.txt").writeText(file.name, Charsets.UTF_8)
        record(
            "run_start",
            "install",
            mapOf(
                "trace_file" to file.absolutePath,
                "android_sdk" to android.os.Build.VERSION.SDK_INT,
                "abi" to android.os.Build.SUPPORTED_ABIS.firstOrNull().orEmpty(),
            ),
        )
    }

    @Synchronized
    fun record(event: String, stage: String, values: Map<String, Any?> = emptyMap()) {
        val entry = JSONObject()
            .put("timestamp", System.currentTimeMillis())
            .put("elapsed_ms", SystemClock.elapsedRealtime() - startedAt)
            .put("event", event)
            .put("stage", stage)
        values.forEach { (key, value) -> if (value != null) entry.put(key, value) }
        val line = entry.toString()
        val size = line.toByteArray(Charsets.UTF_8).size + 1
        if (totalBytes + size > MAX_BYTES && event == "pty_output") return
        writer.write(line)
        writer.newLine()
        writer.flush()
        totalBytes += size
    }

    fun stageStarted(stage: String, command: String): Long {
        val time = SystemClock.elapsedRealtime()
        record("stage_start", stage, mapOf("command" to command.take(1600)))
        return time
    }

    fun stageFinished(stage: String, exitCode: Int, startTime: Long) {
        record(
            if (exitCode == 0) "stage_success" else "stage_failure",
            stage,
            mapOf(
                "exit_code" to exitCode,
                "duration_ms" to (SystemClock.elapsedRealtime() - startTime),
            ),
        )
    }

    fun output(stage: String, text: String) {
        val normalized = text.replace("\u0000", "").trimEnd()
        if (normalized.isNotBlank()) {
            record("pty_output", stage, mapOf("text" to normalized.take(4000)))
        }
    }

    fun failure(stage: String, error: Throwable) {
        record(
            "exception",
            stage,
            mapOf(
                "type" to error.javaClass.name,
                "message" to (error.message ?: ""),
                "stack" to error.stackTraceToString().take(12000),
            ),
        )
    }

    override fun close() {
        record(
            "run_end",
            "install",
            mapOf("duration_ms" to (SystemClock.elapsedRealtime() - startedAt)),
        )
        writer.close()
    }

    companion object {
        private const val MAX_BYTES = 5L * 1024L * 1024L

        fun latestFile(context: Context): File? {
            val directory = File(context.filesDir, "diagnostics")
            val name = File(directory, "install-latest.txt")
            if (!name.isFile) return null
            val value = name.readText(Charsets.UTF_8).trim()
            if (value.isBlank() || File(value).name != value) return null
            return File(directory, value).takeIf { it.isFile }
        }
    }
}
