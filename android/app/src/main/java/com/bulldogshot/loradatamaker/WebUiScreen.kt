package com.bulldogshot.loradatamaker

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.webkit.CookieManager
import android.webkit.DownloadListener
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

@Composable
fun WebUiScreen(onStop: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var webView by remember { mutableStateOf<WebView?>(null) }
    var canGoBack by remember { mutableStateOf(false) }
    var uploadCallback by remember { mutableStateOf<ValueCallback<Array<Uri>>?>(null) }

    val filePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        val callback = uploadCallback
        uploadCallback = null
        callback?.onReceiveValue(
            WebChromeClient.FileChooserParams.parseResult(result.resultCode, result.data),
        )
    }

    BackHandler(enabled = canGoBack) {
        webView?.let { current ->
            if (current.canGoBack()) {
                current.goBack()
                canGoBack = current.canGoBack()
            } else {
                canGoBack = false
            }
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            webView?.stopLoading()
            webView?.webChromeClient = null
            webView?.destroy()
            uploadCallback?.onReceiveValue(null)
            uploadCallback = null
        }
    }

    Column(Modifier.fillMaxSize()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(52.dp)
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("DEBIAN BACKEND · ONLINE", modifier = Modifier.weight(1f), style = MaterialTheme.typography.labelMedium)
            OutlinedButton(
                onClick = {
                    context.startActivity(Intent(context, LoginBrowserActivity::class.java))
                },
            ) { Text("Sign in") }
            Button(onClick = onStop) { Text("Stop") }
        }

        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { viewContext ->
                WebView(viewContext).apply {
                    webView = this
                    settings.javaScriptEnabled = true
                    settings.domStorageEnabled = true
                    settings.databaseEnabled = true
                    settings.allowFileAccess = false
                    // Android's document picker returns content:// URIs for file uploads.
                    // This WebView is restricted to the app's loopback-only WebUI.
                    settings.allowContentAccess = true
                    settings.javaScriptCanOpenWindowsAutomatically = false
                    settings.setSupportMultipleWindows(false)
                    settings.mixedContentMode = android.webkit.WebSettings.MIXED_CONTENT_NEVER_ALLOW
                    settings.safeBrowsingEnabled = true

                    webViewClient = object : WebViewClient() {
                        override fun onPageFinished(view: WebView?, url: String?) {
                            canGoBack = view?.canGoBack() == true
                        }

                        override fun shouldOverrideUrlLoading(
                            view: WebView?,
                            request: WebResourceRequest,
                        ): Boolean {
                            val uri = request.url
                            val local = uri.scheme == "http" &&
                                uri.host in setOf("127.0.0.1", "localhost") &&
                                (uri.port == -1 || uri.port == 8787)
                            if (local) return false

                            if (uri.scheme == "https" || uri.scheme == "http") {
                                runCatching {
                                    viewContext.startActivity(Intent(Intent.ACTION_VIEW, uri))
                                }
                            }
                            return true
                        }
                    }

                    webChromeClient = object : WebChromeClient() {
                        override fun onShowFileChooser(
                            webView: WebView?,
                            filePathCallback: ValueCallback<Array<Uri>>?,
                            fileChooserParams: FileChooserParams?,
                        ): Boolean {
                            if (filePathCallback == null || fileChooserParams == null) return false
                            uploadCallback?.onReceiveValue(null)
                            uploadCallback = filePathCallback
                            return try {
                                filePicker.launch(fileChooserParams.createIntent())
                                true
                            } catch (_: Exception) {
                                uploadCallback = null
                                filePathCallback.onReceiveValue(null)
                                false
                            }
                        }
                    }

                    setDownloadListener(DownloadListener { url, userAgent, disposition, mimeType, _ ->
                        scope.launch {
                            val result = saveLocalDownload(
                                viewContext,
                                url,
                                userAgent,
                                disposition,
                                mimeType,
                            )
                            Toast.makeText(viewContext, result, Toast.LENGTH_LONG).show()
                        }
                    })

                    loadUrl(BackendService.WEB_UI_URL)
                }
            },
        )
    }
}

private suspend fun saveLocalDownload(
    context: Context,
    rawUrl: String,
    userAgent: String?,
    contentDisposition: String?,
    mimeType: String?,
): String = withContext(Dispatchers.IO) {
    val uri = runCatching { Uri.parse(rawUrl) }.getOrNull()
        ?: return@withContext "Invalid download URL."
    if (uri.scheme != "http" || uri.host !in setOf("127.0.0.1", "localhost") ||
        (uri.port != -1 && uri.port != 8787)
    ) return@withContext "Only downloads from the local dataset server are allowed."

    val fileName = android.webkit.URLUtil.guessFileName(rawUrl, contentDisposition, mimeType)
        .replace(Regex("[^A-Za-z0-9._-]"), "_")
        .ifBlank { "lora-dataset.zip" }

    val connection = (URL(rawUrl).openConnection() as HttpURLConnection).apply {
        connectTimeout = 15_000
        readTimeout = 60_000
        requestMethod = "GET"
        userAgent?.let { setRequestProperty("User-Agent", it) }
        CookieManager.getInstance().getCookie(rawUrl)?.let { setRequestProperty("Cookie", it) }
    }

    try {
        connection.connect()
        check(connection.responseCode in 200..299) { "Download failed: HTTP ${connection.responseCode}" }

        if (Build.VERSION.SDK_INT >= 29) {
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
                put(MediaStore.MediaColumns.MIME_TYPE, mimeType ?: "application/zip")
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val item = context.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: error("Android could not create a Downloads entry.")
            try {
                context.contentResolver.openOutputStream(item, "w").use { output ->
                    checkNotNull(output) { "Could not open the Downloads file." }
                    connection.inputStream.use { input -> input.copyTo(output) }
                }
                val completed = ContentValues().apply {
                    put(MediaStore.MediaColumns.IS_PENDING, 0)
                }
                context.contentResolver.update(item, completed, null, null)
            } catch (error: Exception) {
                context.contentResolver.delete(item, null, null)
                throw error
            }
        } else {
            val directory = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS)
                ?: error("Downloads directory is unavailable.")
            directory.mkdirs()
            File(directory, fileName).outputStream().use { output ->
                connection.inputStream.use { input -> input.copyTo(output) }
            }
        }
        "Saved $fileName to Downloads."
    } catch (error: Exception) {
        "Download failed: ${error.message ?: error.javaClass.simpleName}"
    } finally {
        connection.disconnect()
    }
}
