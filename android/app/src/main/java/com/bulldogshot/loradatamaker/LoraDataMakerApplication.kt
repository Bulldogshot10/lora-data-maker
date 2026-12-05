package com.bulldogshot.loradatamaker

import android.app.Application
import android.net.ConnectivityManager
import id.or.oo.pr.engine.ProotHost
import java.io.File
import java.security.SecureRandom
import java.net.Inet6Address

class LoraDataMakerApplication : Application(), ProotHost {
    override val prefixDir: File get() = File(filesDir, "usr")
    override val homeDir: File get() = File(filesDir, "home")

    @get:JvmName("getProotPackageName")
    override val packageName: String get() = super.getPackageName()

    @get:JvmName("getProotCacheDir")
    override val cacheDir: File get() = super.getCacheDir()

    override val dnsServers: List<String>
        get() {
            val manager = getSystemService(ConnectivityManager::class.java) ?: return emptyList()
            val network = manager.activeNetwork ?: return emptyList()
            val properties = manager.getLinkProperties(network) ?: return emptyList()
            val hasIpv6Route = properties.routes.any {
                it.destination.prefixLength == 0 && it.destination.address is Inet6Address
            }
            return properties.dnsServers
                .filter { hasIpv6Route || it !is Inet6Address }
                .mapNotNull { it.hostAddress }
        }

    val runtime: DebianRuntime by lazy { DebianRuntime(this, this) }

    val webViewSessionToken: String by lazy {
        val preferences = getSharedPreferences("android_browser_session", MODE_PRIVATE)
        preferences.getString("token", null)?.takeIf { it.length == 64 } ?: run {
            val bytes = ByteArray(32)
            SecureRandom().nextBytes(bytes)
            val generated = bytes.joinToString("") { byte -> "%02x".format(byte.toInt() and 0xff) }
            preferences.edit().putString("token", generated).apply()
            generated
        }
    }

    override fun onCreate() {
        super.onCreate()
        BackendState.initialize(runtime.isReady())
    }
}
