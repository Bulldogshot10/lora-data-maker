package com.bulldogshot.loradatamaker

import android.app.Activity
import android.net.Uri
import android.os.Bundle
import android.text.InputType
import android.view.ViewGroup
import android.webkit.CookieManager
import android.webkit.WebChromeClient
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

class LoginBrowserActivity : Activity() {
    private lateinit var address: EditText
    private lateinit var browser: WebView
    private lateinit var status: TextView
    private val app: LoraDataMakerApplication
        get() = application as LoraDataMakerApplication

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(14, 12, 14, 10)
        }
        val header = TextView(this).apply {
            text = "SIGN IN TO A WEBSITE"
            textSize = 13f
            setPadding(0, 0, 0, 8)
        }
        root.addView(header)

        val addressRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        address = EditText(this).apply {
            hint = "https://example.com/login"
            singleLine = true
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
            setText(intent.getStringExtra(EXTRA_URL).orEmpty())
        }
        addressRow.addView(
            address,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )
        val go = Button(this).apply { text = "Go" }
        addressRow.addView(go)
        root.addView(addressRow)

        val actions = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        val useSession = Button(this).apply { text = "Use session" }
        actions.addView(
            useSession,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )
        val close = Button(this).apply { text = "Done" }
        actions.addView(close)
        root.addView(actions)

        status = TextView(this).apply {
            text = "Sign in normally, then tap Use session to share this site's cookies with the local scraper."
            textSize = 11f
            setPadding(0, 4, 0, 8)
        }
        root.addView(status)

        browser = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.databaseEnabled = true
            settings.safeBrowsingEnabled = true
            webViewClient = WebViewClient()
            webChromeClient = WebChromeClient()
        }
        root.addView(
            browser,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f,
            ),
        )
        setContentView(root)

        CookieManager.getInstance().setAcceptCookie(true)
        CookieManager.getInstance().setAcceptThirdPartyCookies(browser, true)

        go.setOnClickListener { navigate(address.text.toString()) }
        useSession.setOnClickListener { transferCookies() }
        close.setOnClickListener { finish() }

        intent.getStringExtra(EXTRA_URL)?.takeIf { it.isNotBlank() }?.let(::navigate)
    }

    private fun navigate(raw: String) {
        val parsed = Uri.parse(raw.trim())
        if (parsed.scheme != "https" || parsed.host.isNullOrBlank() ||
            parsed.userInfo != null
        ) {
            status.text = "Enter a full HTTPS URL. HTTP pages are not accepted."
            return
        }
        val target = parsed.toString()
        address.setText(target)
        browser.loadUrl(target)
    }

    private fun transferCookies() {
        val current = browser.url ?: address.text.toString()
        val parsed = Uri.parse(current)
        if (parsed.scheme != "https" || parsed.host.isNullOrBlank()) {
            status.text = "Open the signed-in HTTPS page first."
            return
        }

        CookieManager.getInstance().flush()
        val header = CookieManager.getInstance().getCookie(current).orEmpty()
        val cookies = JSONArray()
        header.split(';').forEach { rawPair ->
            val pair = rawPair.trim()
            val separator = pair.indexOf('=')
            if (separator <= 0) return@forEach
            val name = pair.substring(0, separator).trim()
            val value = pair.substring(separator + 1).trim()
            if (name.isNotEmpty()) {
                cookies.put(
                    JSONObject()
                        .put("name", name)
                        .put("value", value),
                )
            }
        }
        if (cookies.length() == 0) {
            status.text = "No cookies were found for this page. Sign in and retry."
            return
        }

        val pageUrl = Uri.parse(current).buildUpon()
            .clearQuery()
            .fragment(null)
            .build()
            .toString()
        status.text = "Transferring ${cookies.length()} cookie(s) to the app-private Debian browser profile…"
        lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                postSession(pageUrl, cookies)
            }
            status.text = result
            Toast.makeText(this@LoginBrowserActivity, result, Toast.LENGTH_LONG).show()
        }
    }

    private fun postSession(pageUrl: String, cookies: JSONArray): String {
        val connection = (URL("$LOCAL_API/api/android/browser-session")
            .openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 5_000
                readTimeout = 10_000
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("X-App-Session-Token", app.webViewSessionToken)
            }

        return try {
            val body = JSONObject()
                .put("url", pageUrl)
                .put("cookies", cookies)
                .toString()
                .toByteArray(Charsets.UTF_8)
            connection.outputStream.use { it.write(body) }
            val code = connection.responseCode
            if (code in 200..299) {
                val host = Uri.parse(pageUrl).host ?: "website"
                "Saved the session for $host. Return to the WebUI and run Playwright Site scraping."
            } else {
                val detail = connection.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                "Session transfer failed (HTTP $code): ${detail.take(160)}"
            }
        } catch (error: Exception) {
            "Session transfer failed: ${error.message ?: error.javaClass.simpleName}"
        } finally {
            connection.disconnect()
        }
    }

    override fun onDestroy() {
        browser.stopLoading()
        browser.webChromeClient = null
        browser.webViewClient = null
        browser.destroy()
        super.onDestroy()
    }

    companion object {
        const val EXTRA_URL = "com.bulldogshot.loradatamaker.LOGIN_URL"
        private const val LOCAL_API = "http://127.0.0.1:8787"
    }
}
