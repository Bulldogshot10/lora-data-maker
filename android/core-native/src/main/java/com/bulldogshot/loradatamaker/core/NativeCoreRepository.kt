package com.bulldogshot.loradatamaker.core

import android.content.Context
import android.database.Cursor
import android.net.Uri
import android.provider.OpenableColumns
import android.webkit.MimeTypeMap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.util.Locale
import java.util.UUID
import java.util.concurrent.atomic.AtomicLong

data class DatasetSummary(
    val id: String,
    val name: String,
    val createdAt: String,
    val rawCount: Int,
)

data class CoreCapabilities(
    val core: String,
    val datasetManager: String,
    val processingStatus: String,
    val opencvLinked: Boolean,
    val libvipsLinked: Boolean,
    val aiStatus: String,
    val onnxRuntimeLinked: Boolean,
    val llamaCppLinked: Boolean,
    val scraperRuntime: String,
)

data class ImportSummary(val imported: Int, val skipped: Int)

class NativeCoreRepository(context: Context) {
    private companion object {
        const val MAX_IMPORT_BYTES = 100L * 1024L * 1024L
        const val MAX_IMPORT_TOTAL_BYTES = 1024L * 1024L * 1024L
        const val MAX_IMPORT_FILE_COUNT = 2_000
    }

    private val appContext = context.applicationContext
    private val projectsRoot = File(appContext.filesDir, "datasets").apply { mkdirs() }
    private val nativeHandle = AtomicLong(0L)

    suspend fun initialize(): CoreCapabilities = withContext(Dispatchers.IO) {
        parseCapabilities(NativeCoreJni.nativeCapabilities(ensureInitialized()))
    }

    suspend fun listDatasets(): List<DatasetSummary> = withContext(Dispatchers.IO) {
        val response = JSONObject(NativeCoreJni.nativeListDatasets(ensureInitialized()))
        response.requireSuccess()
        val rows = response.optJSONArray("datasets") ?: return@withContext emptyList()
        buildList {
            for (index in 0 until rows.length()) {
                val row = rows.getJSONObject(index)
                add(
                    DatasetSummary(
                        id = row.getString("id"),
                        name = row.getString("name"),
                        createdAt = row.optString("created_at"),
                        rawCount = row.optInt("raw_count"),
                    ),
                )
            }
        }
    }

    suspend fun createDataset(name: String): DatasetSummary = withContext(Dispatchers.IO) {
        require(name.trim().isNotEmpty()) { "Dataset name cannot be empty." }
        val response = JSONObject(
            NativeCoreJni.nativeCreateDataset(ensureInitialized(), name.trim()),
        )
        response.requireSuccess()
        val row = response.getJSONObject("dataset")
        DatasetSummary(
            id = row.getString("id"),
            name = row.getString("name"),
            createdAt = row.optString("created_at"),
            rawCount = row.optInt("raw_count"),
        )
    }

    suspend fun importRawImages(datasetId: String, sourceUris: List<Uri>): ImportSummary =
        withContext(Dispatchers.IO) {
            require(sourceUris.isNotEmpty()) { "Choose at least one image." }
            require(sourceUris.size <= MAX_IMPORT_FILE_COUNT) {
                "Select no more than 2000 images in one batch."
            }
            val staging = File(appContext.cacheDir, "native-import-" + UUID.randomUUID().toString())
            check(staging.mkdirs()) { "Could not create the private image staging directory." }

            var aggregateBytes = 0L
            try {
                val stagedFiles = sourceUris.mapIndexed { index, uri ->
                    val mimeType = appContext.contentResolver.getType(uri)
                    val displayName = queryDisplayName(uri) ?: "image-" + index
                    val extension = resolveImageExtension(displayName, mimeType)
                    val target = File(
                        staging,
                        "image-" + index.toString().padStart(5, '0') + "." + extension,
                    )
                    val input = appContext.contentResolver.openInputStream(uri)
                        ?: error("Android could not open " + displayName)
                    input.use { source ->
                        FileOutputStream(target).use { output ->
                            val buffer = ByteArray(64 * 1024)
                            var fileBytes = 0L
                            while (true) {
                                val count = source.read(buffer)
                                if (count < 0) break
                                fileBytes += count
                                aggregateBytes += count
                                require(fileBytes <= MAX_IMPORT_BYTES) {
                                    "Image exceeds the 100 MiB limit: " + displayName
                                }
                                require(aggregateBytes <= MAX_IMPORT_TOTAL_BYTES) {
                                    "Selected images exceed the 1 GiB import limit."
                                }
                                output.write(buffer, 0, count)
                            }
                            require(fileBytes > 0L) { "Image is empty: " + displayName }
                        }
                    }
                    target
                }
                callNativeImport(datasetId, stagedFiles)
            } finally {
                staging.deleteRecursively()
            }
        }

    suspend fun importRawFiles(datasetId: String, sourceFiles: List<File>): ImportSummary =
        withContext(Dispatchers.IO) {
            require(sourceFiles.isNotEmpty()) { "No scraped images were returned." }
            require(sourceFiles.size <= MAX_IMPORT_FILE_COUNT) {
                "Scraper returned more than 2000 images in one batch."
            }
            require(sourceFiles.all {
                it.isFile && it.canRead() && !Files.isSymbolicLink(it.toPath())
            }) {
                "Scraper returned a missing, unreadable, or symbolic-link file."
            }
            val bytes = sourceFiles.sumOf { it.length() }
            require(sourceFiles.all { it.length() in 1..MAX_IMPORT_BYTES } &&
                bytes <= MAX_IMPORT_TOTAL_BYTES * 2L
            ) {
                "Scraped image batch exceeds the native import size limits."
            }
            callNativeImport(datasetId, sourceFiles)
        }

    private fun callNativeImport(datasetId: String, sourceFiles: List<File>): ImportSummary {
        val paths = sourceFiles.map { it.canonicalPath }.toTypedArray()
        val response = JSONObject(
            NativeCoreJni.nativeImportRawImages(ensureInitialized(), datasetId, paths),
        )
        response.requireSuccess()
        return ImportSummary(
            imported = response.optInt("imported"),
            skipped = response.optInt("skipped"),
        )
    }

    private fun queryDisplayName(uri: Uri): String? {
        var cursor: Cursor? = null
        return try {
            cursor = appContext.contentResolver.query(
                uri,
                arrayOf(OpenableColumns.DISPLAY_NAME),
                null,
                null,
                null,
            )
            if (cursor != null && cursor.moveToFirst()) {
                val column = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (column >= 0) cursor.getString(column) else null
            } else {
                null
            }
        } finally {
            cursor?.close()
        }
    }

    private fun resolveImageExtension(displayName: String, mimeType: String?): String {
        val supported = setOf("jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff", "avif")
        val fromName = File(displayName).extension.lowercase(Locale.ROOT)
        if (fromName in supported) return fromName
        val fromMime = mimeType?.takeIf { it.startsWith("image/") }?.let {
            MimeTypeMap.getSingleton().getExtensionFromMimeType(it)?.lowercase(Locale.ROOT)
        }
        require(fromMime != null && fromMime in supported) {
            "Unsupported image format: " + (mimeType ?: "unknown content type")
        }
        return fromMime
    }

    private fun ensureInitialized(): Long {
        nativeHandle.get().takeIf { it != 0L }?.let { return it }
        synchronized(nativeHandle) {
            nativeHandle.get().takeIf { it != 0L }?.let { return it }
            val handle = NativeCoreJni.nativeCreate(projectsRoot.canonicalPath)
            check(handle != 0L) { "Native C++ core could not be initialized." }
            nativeHandle.set(handle)
            return handle
        }
    }

    private fun parseCapabilities(json: String): CoreCapabilities {
        val response = JSONObject(json)
        response.requireSuccess()
        val processing = response.getJSONObject("processing")
        val ai = response.getJSONObject("ai")
        val scraper = response.getJSONObject("scraper")
        return CoreCapabilities(
            core = response.optString("core", "unknown"),
            datasetManager = response.optString("dataset_manager", "unknown"),
            processingStatus = processing.optString("status", "unknown"),
            opencvLinked = processing.optJSONObject("opencv")?.optBoolean("linked") == true,
            libvipsLinked = processing.optJSONObject("libvips")?.optBoolean("linked") == true,
            aiStatus = ai.optString("status", "unknown"),
            onnxRuntimeLinked = ai.optJSONObject("onnxruntime")?.optBoolean("linked") == true,
            llamaCppLinked = ai.optJSONObject("llama_cpp")?.optBoolean("linked") == true,
            scraperRuntime = scraper.optString("runtime", "unknown"),
        )
    }

    private fun JSONObject.requireSuccess() {
        if (!optBoolean("ok")) {
            throw IllegalStateException(
                optString("error").ifBlank { "Native core operation failed." },
            )
        }
    }
}
