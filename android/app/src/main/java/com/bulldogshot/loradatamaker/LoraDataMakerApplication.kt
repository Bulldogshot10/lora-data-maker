package com.bulldogshot.loradatamaker

import android.app.Application
import android.net.ConnectivityManager
import com.bulldogshot.loradatamaker.core.NativeCoreRepository
import id.or.oo.pr.engine.ProotHost
import java.io.File
import java.net.Inet6Address

class LoraDataMakerApplication : Application(), ProotHost {
    override val prefixDir: File
        get() = File(filesDir, "usr")

    override val homeDir: File
        get() = File(filesDir, "home")

    @get:JvmName("getProotPackageName")
    override val packageName: String
        get() = super.getPackageName()

    @get:JvmName("getProotCacheDir")
    override val cacheDir: File
        get() = super.getCacheDir()

    override val dnsServers: List<String>
        get() {
            val manager = getSystemService(ConnectivityManager::class.java) ?: return emptyList()
            val network = manager.activeNetwork ?: return emptyList()
            val properties = manager.getLinkProperties(network) ?: return emptyList()
            val hasIpv6DefaultRoute = properties.routes.any {
                it.destination.prefixLength == 0 && it.destination.address is Inet6Address
            }
            return properties.dnsServers
                .filter { hasIpv6DefaultRoute || it !is Inet6Address }
                .mapNotNull { it.hostAddress }
        }

    val runtime: DebianRuntime by lazy { DebianRuntime(this, this) }
    val nativeCore: NativeCoreRepository by lazy { NativeCoreRepository(this) }

    override fun onCreate() {
        super.onCreate()
        BackendState.initialize(runtime.isReady())
        BackendState.setRuntimeStatus(runtime.isReady(), runtime.isBrowserReady(), runtime.isEngineReady())
        InstallTrace.latestFile(this)?.absolutePath?.let(BackendState::setTraceFile)
    }
}
