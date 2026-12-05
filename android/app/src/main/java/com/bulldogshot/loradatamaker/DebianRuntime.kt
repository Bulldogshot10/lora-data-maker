package com.bulldogshot.loradatamaker

import android.content.Context
import android.system.Os
import id.or.oo.pr.engine.ProotLauncher
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.util.zip.ZipInputStream

class DebianRuntime(
    private val context: Context,
    private val host: LoraDataMakerApplication,
) {
    private val launcher = ProotLauncher(host)
    @Volatile private var activeCommand: ProotLauncher.Session? = null
    @Volatile private var cancelRequested: Boolean = false
    private val legacyRootfs: File get() = File(host.prefixDir, "var/lib/pr/installed-rootfs/debian")
    private val ociRootfs: File get() = File(host.prefixDir, "var/lib/pr/containers/debian/rootfs")

    val rootfs: File
        get() = when {
            File(legacyRootfs, "etc/debian_version").isFile -> legacyRootfs
            File(ociRootfs, "etc/debian_version").isFile -> ociRootfs
            else -> legacyRootfs
        }

    fun isReady(): Boolean =
        File(rootfs, "opt/lora-data-maker/.ready").isFile &&
            File(rootfs, "opt/lora-data-maker/.venv/bin/python").isFile

    fun ensureNativeLinks() {
        val bin = File(host.prefixDir, "bin")
        check(bin.exists() || bin.mkdirs()) { "Cannot create the private PRoot binary directory." }
        val nativeDir = File(context.applicationInfo.nativeLibraryDir)
        val links = mapOf("proot" to "libproot.so", "pr-cli" to "libpr-cli.so")

        for ((name, library) in links) {
            val target = File(nativeDir, library)
            check(target.isFile) { "Missing bundled PRoot runtime: $library" }
            val link = File(bin, name)
            val correct = runCatching { link.canonicalFile == target.canonicalFile }.getOrDefault(false)
            if (correct) continue
            runCatching { Files.deleteIfExists(link.toPath()) }
            Os.symlink(target.absolutePath, link.absolutePath)
        }

        File(host.prefixDir, "tmp").mkdirs()
        File(host.prefixDir, "etc/pr").mkdirs()
        File(host.prefixDir, "var/lib/pr/installed-rootfs").mkdirs()
        File(host.prefixDir, "var/lib/pr/dlcache").mkdirs()
        host.homeDir.mkdirs()
        host.cacheDir.mkdirs()
    }

    fun install(onOutput: (String) -> Unit) {
        cancelRequested = false
        ensureNativeLinks()
        onOutput("Preparing bundled PRoot engine…")
        runCommand(listOf("install", "debian", "--override-alias", "debian"), onOutput)
            .requireSuccess("Debian installation")

        check(File(rootfs, "etc/debian_version").isFile) {
            "The Debian root filesystem was not created at the expected location."
        }

        onOutput("Extracting the Python backend bundled in this APK…")
        extractBackendArchive()

        onOutput("Installing Python and the FastAPI WebUI runtime…")
        val baseSetup = """
            set -e
            export DEBIAN_FRONTEND=noninteractive
            apt-get update
            apt-get install -y --no-install-recommends python3 python3-venv python3-pip ca-certificates curl libjpeg62-turbo zlib1g
            mkdir -p /root/lora-datasets /opt/lora-data-maker
            python3 -m venv /opt/lora-data-maker/.venv
            /opt/lora-data-maker/.venv/bin/python -m pip install --upgrade pip setuptools wheel
            /opt/lora-data-maker/.venv/bin/python -m pip install --no-cache-dir -e '/opt/lora-data-maker[web]'
            touch /opt/lora-data-maker/.ready
        """.trimIndent()
        runGuestScript(baseSetup, onOutput).requireSuccess("Python backend installation")

        onOutput("Installing optional ONNX tagger and image-quality packages…")
        val visionSetup = """
            /opt/lora-data-maker/.venv/bin/python -m pip install --no-cache-dir -e '/opt/lora-data-maker[tagger,quality]'
        """.trimIndent()
        val visionExit = runGuestScript(visionSetup, onOutput)
        if (visionExit != 0) {
            onOutput("Optional ONNX/OpenCV setup did not complete (exit $visionExit). The core backend remains installed.")
        }

        onOutput("Installing Debian headless Chromium…")
        val browserSetup = """
            set -e
            export DEBIAN_FRONTEND=noninteractive
            if apt-get install -y --no-install-recommends chromium chromium-driver; then
                ln -sf /usr/bin/chromium /usr/local/bin/chromium-browser
                /opt/lora-data-maker/.venv/bin/python -m pip install --no-cache-dir -e '/opt/lora-data-maker[playwright-linux,chromium]'
                chromium --version
                touch /opt/lora-data-maker/.browser-ready
            else
                echo 'Chromium package installation was unavailable. Non-browser dataset features are still ready.'
            fi
        """.trimIndent()
        val browserExit = runGuestScript(browserSetup, onOutput)
        if (browserExit != 0) {
            onOutput("Headless Chromium setup is unavailable (exit $browserExit). Browser scraping can be installed later.")
        }

        onOutput("Installing the pinned userspace WireGuard proxy…")
        val wireguardSetup = """
            set -e
            archive=/tmp/wireproxy_linux_arm64.tar.gz
            curl -fL --retry 3 --connect-timeout 15 \
              https://github.com/windtf/wireproxy/releases/download/v1.1.3/wireproxy_linux_arm64.tar.gz \
              -o "${'$'}archive"
            echo "370e00bd2167960d1ecd1c3c1439715bbaa94a0a110a2040468670c9af6021b6  ${'$'}archive" | sha256sum -c -
            mkdir -p /tmp/wireproxy-release
            tar -xzf "${'$'}archive" -C /tmp/wireproxy-release
            binary="${'$'}(find /tmp/wireproxy-release -type f -name wireproxy -print -quit)"
            test -n "${'$'}binary"
            install -m 0755 "${'$'}binary" /usr/local/bin/wireproxy
            wireproxy --version
            touch /opt/lora-data-maker/.wireguard-ready
            rm -rf /tmp/wireproxy-release "${'$'}archive"
        """.trimIndent()
        val wireguardExit = runGuestScript(wireguardSetup, onOutput)
        if (wireguardExit != 0) {
            onOutput("WireGuard proxy installation did not complete (exit $wireguardExit). Other dataset features remain available.")
        }

        onOutput("Installing the optional local GGUF VLM runtime (CPU/OpenBLAS)…")
        val vlmSetup = """
            set -e
            export DEBIAN_FRONTEND=noninteractive
            apt-get update
            apt-get install -y --no-install-recommends build-essential cmake pkg-config python3-dev libopenblas-dev
            export CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS"
            export CMAKE_BUILD_PARALLEL_LEVEL=2
            /opt/lora-data-maker/.venv/bin/python -m pip install --no-cache-dir -e '/opt/lora-data-maker[caption-vlm]'
            /opt/lora-data-maker/.venv/bin/python -c "import llama_cpp; print('llama-cpp-python', llama_cpp.__version__)"
            touch /opt/lora-data-maker/.llama-ready
        """.trimIndent()
        val vlmExit = runGuestScript(vlmSetup, onOutput)
        if (vlmExit != 0) {
            onOutput("Optional local GGUF VLM setup did not complete (exit $vlmExit). Gemini/OpenAI-compatible API captions and the remaining dataset features remain available.")
        }
    }

    fun startBackend(browserSessionToken: String): ProotLauncher.Session {
        cancelRequested = false
        ensureNativeLinks()
        check(isReady()) { "Install Debian and the backend before starting the WebUI." }

        val script = """
            set -e
            mkdir -p /root/lora-datasets
            export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            export LORA_DATA_MAKER_BROWSER_RUNTIME=playwright
            export LORA_DATA_MAKER_HEADLESS=1
            export CHROME_EXECUTABLE=/usr/bin/chromium
            export PYTHONUNBUFFERED=1
            export LORA_DATA_MAKER_ANDROID_BROWSER_SESSION_TOKEN=$browserSessionToken
            exec /opt/lora-data-maker/.venv/bin/python -c "from lora_data_maker.web import serve; serve(root='/root/lora-datasets', host='127.0.0.1', port=8787)"
        """.trimIndent()

        val args = listOf(
            File(host.prefixDir, "bin/pr-cli").absolutePath,
            "login", "debian", "--user", "root", "--",
            "/bin/bash", "-lc", script,
        )
        return launcher.startCustomSession(args, rows = 40, cols = 140)
            ?: error("Could not start the Debian backend process.")
    }

    fun runGuestScript(script: String, onOutput: (String) -> Unit): Int =
        runCommand(
            listOf("login", "debian", "--user", "root", "--", "/bin/bash", "-lc", script),
            onOutput,
        )

    private fun runCommand(args: List<String>, onOutput: (String) -> Unit): Int {
        if (cancelRequested) throw java.util.concurrent.CancellationException("Debian operation cancelled")
        val session = launcher.runCommand(args, rows = 40, cols = 140)
            ?: error("Could not start PRoot command: ${args.firstOrNull() ?: "unknown"}")
        activeCommand = session
        val buffer = ByteArray(8192)
        val pending = StringBuilder()
        try {
            while (true) {
                val count = session.read(buffer)
                if (count > 0) {
                    pending.append(String(buffer, 0, count, Charsets.UTF_8))
                    var newline = pending.indexOf("\n")
                    while (newline >= 0) {
                        onOutput(pending.substring(0, newline).trimEnd('\r'))
                        pending.delete(0, newline + 1)
                        newline = pending.indexOf("\n")
                    }
                }
                if (cancelRequested) {
                    session.close()
                    throw java.util.concurrent.CancellationException("Debian operation cancelled")
                }
                val exit = session.exitCode
                if (exit != null) {
                    if (pending.isNotEmpty()) onOutput(pending.toString())
                    return exit
                }
                if (count < 0) Thread.sleep(60)
            }
        } finally {
            session.close()
            if (activeCommand === session) activeCommand = null
        }
    }

    fun cancelCurrentCommand() {
        cancelRequested = true
        activeCommand?.close()
    }

    private fun extractBackendArchive() {
        val targetRoot = File(rootfs, "opt/lora-data-maker")
        val canonicalRoot = targetRoot.canonicalFile
        check(canonicalRoot.exists() || canonicalRoot.mkdirs()) { "Cannot create ${canonicalRoot.path}" }

        context.assets.open("lora-data-maker.zip").use { raw ->
            ZipInputStream(raw).use { zip ->
                var totalBytes = 0L
                while (true) {
                    val entry = zip.nextEntry ?: break
                    val output = File(canonicalRoot, entry.name).canonicalFile
                    val rootPrefix = canonicalRoot.path + File.separator
                    check(output.path == canonicalRoot.path || output.path.startsWith(rootPrefix)) {
                        "Invalid backend archive entry."
                    }
                    if (entry.isDirectory) {
                        output.mkdirs()
                    } else {
                        output.parentFile?.mkdirs()
                        FileOutputStream(output).use { stream ->
                            val buffer = ByteArray(32 * 1024)
                            while (true) {
                                val count = zip.read(buffer)
                                if (count < 0) break
                                totalBytes += count
                                check(totalBytes <= 100L * 1024L * 1024L) {
                                    "Bundled Python backend archive exceeded its size limit."
                                }
                                stream.write(buffer, 0, count)
                            }
                        }
                    }
                    zip.closeEntry()
                }
            }
        }
    }

    private fun Int.requireSuccess(stage: String) {
        check(this == 0) { "$stage failed with exit code $this." }
    }
}
