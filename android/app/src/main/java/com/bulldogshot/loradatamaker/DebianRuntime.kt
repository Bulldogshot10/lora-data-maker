package com.bulldogshot.loradatamaker

import android.content.Context
import android.system.Os
import id.or.oo.pr.engine.ProotLauncher
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.LinkOption
import java.security.MessageDigest
import java.util.UUID
import java.util.zip.ZipInputStream

internal fun pathEntryExistsWithoutFollowingLinks(file: File): Boolean =
    Files.exists(file.toPath(), LinkOption.NOFOLLOW_LINKS)

internal fun sha256Hex(input: InputStream): String {
    val digest = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(32 * 1024)
    while (true) {
        val count = input.read(buffer)
        if (count < 0) break
        digest.update(buffer, 0, count)
    }
    return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
}

internal fun fileMatchesSha256Marker(file: File, marker: File): Boolean = runCatching {
    if (!file.isFile || !marker.isFile ||
        Files.isSymbolicLink(file.toPath()) || Files.isSymbolicLink(marker.toPath())
    ) {
        return@runCatching false
    }
    val expected = marker.readText(Charsets.UTF_8).trim()
    if (!expected.matches(Regex("^[a-f0-9]{64}$"))) return@runCatching false
    val actual = file.inputStream().use(::sha256Hex)
    actual == expected
}.getOrDefault(false)

class DebianRuntime(
    private val context: Context,
    private val host: LoraDataMakerApplication,
) {
    private val launcher = ProotLauncher(host)
    private val bundledBackendSha256: String? by lazy {
        runCatching {
            context.assets.open("lora-data-maker.zip").use(::sha256Hex)
        }.getOrNull()
    }

    @Volatile
    private var activeCommand: ProotLauncher.Session? = null

    @Volatile
    private var cancelRequested = false

    private val legacyRootfs = File(host.prefixDir, "var/lib/pr/installed-rootfs/debian")
    private val ociRootfs = File(host.prefixDir, "var/lib/pr/containers/debian/rootfs")

    val rootfs: File
        get() = when {
            File(legacyRootfs, "etc/debian_version").isFile -> legacyRootfs
            File(ociRootfs, "etc/debian_version").isFile -> ociRootfs
            else -> legacyRootfs
        }

    private fun isBackendBundleCurrent(appRoot: File): Boolean {
        val expected = bundledBackendSha256 ?: return false
        val marker = File(appRoot, ".backend-bundle-sha256")
        if (!marker.isFile || Files.isSymbolicLink(marker.toPath())) return false
        return runCatching { marker.readText(Charsets.UTF_8).trim() == expected }
            .getOrDefault(false)
    }

    fun isEngineReady(): Boolean {
        val appRoot = File(rootfs, "opt/lora-data-maker")
        return File(appRoot, ".engines-ready").isFile &&
            fileMatchesSha256Marker(
                File(appRoot, "pyproject.toml"),
                File(appRoot, ".engine-deps-sha256"),
            ) &&
            isBackendBundleCurrent(appRoot)
    }

    /**
     * Check entries inside the Debian rootfs without following an absolute guest symlink
     * on the Android host. A Debian venv's bin/python commonly points to /usr/bin/python3
     * inside Debian; following that symlink from Android would incorrectly resolve it
     * against the Android filesystem instead of the PRoot rootfs.
     */
    fun isReady(): Boolean {
        val currentRootfs = rootfs
        val appRoot = File(currentRootfs, "opt/lora-data-maker")
        return File(appRoot, ".scraper-ready").isFile &&
            pathEntryExistsWithoutFollowingLinks(File(appRoot, ".venv/bin/python")) &&
            isEngineReady()
    }

    fun readinessSummary(): String {
        val currentRootfs = rootfs
        val appRoot = File(currentRootfs, "opt/lora-data-maker")
        return "rootfs=" + currentRootfs.absolutePath +
            ", scraperMarker=" + File(appRoot, ".scraper-ready").isFile +
            ", pythonPathEntry=" + pathEntryExistsWithoutFollowingLinks(File(appRoot, ".venv/bin/python")) +
            ", engineMarker=" + File(appRoot, ".engines-ready").isFile +
            ", engineDependencyFingerprint=" + fileMatchesSha256Marker(
                File(appRoot, "pyproject.toml"),
                File(appRoot, ".engine-deps-sha256"),
            ) +
            ", backendBundleFingerprint=" + isBackendBundleCurrent(appRoot)
    }

    fun isBrowserReady(): Boolean {
        val currentRootfs = rootfs
        return File(currentRootfs, "opt/lora-data-maker/.browser-ready").isFile &&
            pathEntryExistsWithoutFollowingLinks(File(currentRootfs, "usr/bin/chromium")) &&
            pathEntryExistsWithoutFollowingLinks(File(currentRootfs, "usr/bin/chromedriver"))
    }

    fun ensureNativeLinks() {
        val bin = File(host.prefixDir, "bin")
        check(bin.exists() || bin.mkdirs()) { "Cannot create the private PRoot binary directory." }
        val nativeDir = File(context.applicationInfo.nativeLibraryDir)
        val links = mapOf("proot" to "libproot.so", "pr-cli" to "libpr-cli.so")

        for ((name, library) in links) {
            val target = File(nativeDir, library)
            check(target.isFile) { "Missing bundled PRoot runtime: " + library }
            val link = File(bin, name)
            val correct = runCatching { link.canonicalFile == target.canonicalFile }.getOrDefault(false)
            if (correct) continue
            runCatching { Files.deleteIfExists(link.toPath()) }
            Os.symlink(target.absolutePath, link.absolutePath)
        }

        listOf(
            "tmp",
            "etc/pr",
            "var/lib/pr/installed-rootfs",
            "var/lib/pr/dlcache",
        ).forEach { relative ->
            val directory = File(host.prefixDir, relative)
            check(directory.exists() || directory.mkdirs()) {
                "Cannot create PRoot directory: " + directory.absolutePath
            }
        }
        host.homeDir.mkdirs()
        host.cacheDir.mkdirs()
    }

    fun install(trace: InstallTrace, onOutput: (String) -> Unit) {
        cancelRequested = false
        runLocalStage(trace, "prepare-native-runtime", "Create app-private PRoot paths and native links") {
            ensureNativeLinks()
        }

        if (File(rootfs, "etc/debian_version").isFile) {
            trace.record(
                "stage_reused",
                "debian-rootfs",
                mapOf("rootfs" to rootfs.absolutePath, "reason" to "Debian rootfs exists"),
            )
            onOutput("Reusing the existing Debian root filesystem…")
        } else {
            onOutput("Installing Debian through the bundled PRoot engine…")
            runCommand(
                listOf("install", "debian"),
                "pr-cli-install-debian",
                trace,
                onOutput,
            ).requireSuccess("Debian installation")
        }

        val rootfsCheck = trace.stageStarted(
            "verify-debian-rootfs",
            "Check app-private Debian /etc/debian_version",
        )
        if (!File(rootfs, "etc/debian_version").isFile) {
            trace.stageFinished("verify-debian-rootfs", 1, rootfsCheck)
            error("Debian root filesystem was not created at " + rootfs.absolutePath)
        }
        trace.stageFinished("verify-debian-rootfs", 0, rootfsCheck)

        onOutput("Extracting the Python scraper package from the APK…")
        runLocalStage(trace, "extract-python-backend", "Extract lora-data-maker.zip from APK assets") {
            extractBackendArchive()
        }

        onOutput("Checking the Python scraper environment…")
        val scraperMarker = File(rootfs, "opt/lora-data-maker/.scraper-ready")
        scraperMarker.delete()
        val pythonPath = File(rootfs, "opt/lora-data-maker/.venv/bin/python")
        val pythonCheck = if (pathEntryExistsWithoutFollowingLinks(pythonPath)) {
            runGuestScript(
                "verify-python-scraper",
                """
                    set -eu
                    /opt/lora-data-maker/.venv/bin/python -c "import PIL, requests, playwright; print('Python scraper imports OK')"
                    touch /opt/lora-data-maker/.scraper-ready
                """.trimIndent(),
                trace,
                onOutput,
                allowMissing = true,
            )
        } else {
            trace.record(
                "stage_skipped",
                "verify-python-scraper",
                mapOf("reason" to "Python virtual environment executable is absent"),
            )
            -1
        }
        val pythonAlreadyReady = pythonCheck == 0 && scraperMarker.isFile

        if (pythonAlreadyReady) {
            trace.record(
                "stage_reused",
                "install-python-scraper",
                mapOf("reason" to "Python and scraper imports passed"),
            )
            onOutput("Reusing the existing Python scraper environment…")
        } else {
            onOutput("Installing Debian Python and scraper dependencies…")
            val pythonSetup = """
                set -e
                export DEBIAN_FRONTEND=noninteractive
                rm -f /opt/lora-data-maker/.scraper-ready
                rm -rf /opt/lora-data-maker/.venv
                apt-get update
                apt-get install -y --no-install-recommends python3 python3-venv python3-pip python3-opencv python3-numpy ca-certificates curl libjpeg62-turbo zlib1g libopencv-dev libvips-dev libvips-tools libopenblas0 libgomp1
                python3 --version
                python3 -m venv --system-site-packages /opt/lora-data-maker/.venv
                /opt/lora-data-maker/.venv/bin/python -m pip install --upgrade pip setuptools wheel
                /opt/lora-data-maker/.venv/bin/python -m pip install --no-cache-dir -e '/opt/lora-data-maker[tagger,caption-onnx,playwright-linux,chromium]'
                /opt/lora-data-maker/.venv/bin/python -c "import PIL, requests, playwright; print('Python scraper dependencies OK')"
                touch /opt/lora-data-maker/.scraper-ready
            """.trimIndent()
            runGuestScript("install-python-scraper", pythonSetup, trace, onOutput)
                .requireSuccess("Python scraper installation")
        }

        val browserMarker = File(rootfs, "opt/lora-data-maker/.browser-ready")
        val browserBinariesPresent =
            pathEntryExistsWithoutFollowingLinks(File(rootfs, "usr/bin/chromium")) &&
                pathEntryExistsWithoutFollowingLinks(File(rootfs, "usr/bin/chromedriver"))
        val browserVerification = """
            set -eu
            test -x /usr/bin/chromium
            test -x /usr/bin/chromedriver
            chromium --version
            chromedriver --version
            /opt/lora-data-maker/.venv/bin/python - <<'PY'
            from playwright.sync_api import sync_playwright

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    headless=True,
                    executable_path="/usr/bin/chromium",
                    args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
                )
                try:
                    page = browser.new_page()
                    page.goto("about:blank")
                    print("Playwright Chromium smoke test passed")
                finally:
                    browser.close()
            PY
            touch /opt/lora-data-maker/.browser-ready
        """.trimIndent()
        val existingBrowserCheck = if (browserBinariesPresent) {
            runGuestScript(
                "verify-existing-chromium-playwright",
                browserVerification,
                trace,
                onOutput,
                allowMissing = true,
            )
        } else {
            trace.record(
                "stage_skipped",
                "verify-existing-chromium-playwright",
                mapOf("reason" to "Debian Chromium binaries are absent"),
            )
            -1
        }

        if (existingBrowserCheck == 0 && isBrowserReady()) {
            trace.record(
                "stage_reused",
                "install-chromium-and-playwright",
                mapOf("reason" to "Chromium and Playwright guest smoke test passed"),
            )
            onOutput("Reusing the verified Debian Chromium and Playwright runtime…")
        } else {
            browserMarker.delete()
            onOutput("Installing and smoke-testing Debian Chromium…")
            val browserSetup = """
                set -e
                export DEBIAN_FRONTEND=noninteractive
                apt-get update
                apt-get install -y --no-install-recommends chromium chromium-driver
                ln -sf /usr/bin/chromium /usr/local/bin/chromium-browser
                ln -sf /usr/bin/chromedriver /usr/local/bin/chromedriver
                $browserVerification
            """.trimIndent()
            val browserExit = runGuestScript(
                "install-chromium-and-playwright",
                browserSetup,
                trace,
                onOutput,
                allowMissing = true,
            )
            if (browserExit == 0 && isBrowserReady()) {
                onOutput("Debian Chromium and Playwright are ready.")
            } else {
                browserMarker.delete()
                onOutput("Chromium setup did not pass (exit $browserExit). Non-browser scraper backends remain available.")
            }
        }

        onOutput("Installing OpenCV, libvips, ONNX Runtime, and llama.cpp…")
        val engineSetup = """
            set -e
            export DEBIAN_FRONTEND=noninteractive
            apt-get update
            apt-get install -y --no-install-recommends python3-opencv python3-numpy python3-dev libopencv-dev libvips-dev libvips-tools libopenblas0 libopenblas-dev libgomp1 build-essential cmake ninja-build pkg-config ca-certificates curl
            export CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS"
            export CMAKE_BUILD_PARALLEL_LEVEL=2
            /opt/lora-data-maker/.venv/bin/python -m pip install --no-cache-dir -e '/opt/lora-data-maker[web,tagger,quality,caption-onnx,caption-vlm,playwright-linux,chromium]'
            /opt/lora-data-maker/.venv/bin/python -m pip check
            ENGINE_DEPS_SHA256="${'$'}(sha256sum /opt/lora-data-maker/pyproject.toml | cut -d ' ' -f1)"
            printf '%s\n' "${'$'}ENGINE_DEPS_SHA256" > /opt/lora-data-maker/.engine-deps-sha256.tmp
            mv /opt/lora-data-maker/.engine-deps-sha256.tmp /opt/lora-data-maker/.engine-deps-sha256
            WIREPROXY_ARCHIVE=/tmp/wireproxy-v1.1.2-linux-arm64.tar.gz
            WIREPROXY_DIR=/tmp/wireproxy-v1.1.2
            rm -rf "${'$'}WIREPROXY_DIR"
            mkdir -p "${'$'}WIREPROXY_DIR"
            curl -fL --retry 3 --connect-timeout 20 --max-time 180 \
              https://github.com/windtf/wireproxy/releases/download/v1.1.2/wireproxy_linux_arm64.tar.gz \
              -o "${'$'}WIREPROXY_ARCHIVE"
            echo "aa234db9ef0b2774cb04a79f391bd41c2ededd815fc1a1c720cfdc693c70898d  ${'$'}WIREPROXY_ARCHIVE" | sha256sum -c -
            tar -xzf "${'$'}WIREPROXY_ARCHIVE" -C "${'$'}WIREPROXY_DIR"
            WIREPROXY_BIN="$(find "${'$'}WIREPROXY_DIR" -type f -name wireproxy -perm /111 | head -n 1)"
            test -n "${'$'}WIREPROXY_BIN"
            install -m 0755 "${'$'}WIREPROXY_BIN" /usr/local/bin/wireproxy
            wireproxy --help >/dev/null
            rm -rf "${'$'}WIREPROXY_DIR" "${'$'}WIREPROXY_ARCHIVE"
            /opt/lora-data-maker/.venv/bin/python -c "import cv2, numpy, onnxruntime, llama_cpp; print('OpenCV', cv2.__version__); print('NumPy', numpy.__version__); print('ONNX Runtime', onnxruntime.__version__); print('llama-cpp-python', llama_cpp.__version__)"
            vips --version
            wireproxy --help >/dev/null
            LLAMA_ARCHIVE=/tmp/llama-b13007-bin-ubuntu-arm64.tar.gz
            curl -fL --retry 3 --connect-timeout 20 --max-time 900 \
              https://github.com/ggml-org/llama.cpp/releases/download/b13007/llama-b13007-bin-ubuntu-arm64.tar.gz \
              -o "${'$'}LLAMA_ARCHIVE"
            echo "6bc06e67255e09cea266148697c9d5f653e03c369d42cc527f6146ac138f44a2  ${'$'}LLAMA_ARCHIVE" | sha256sum -c -
            mkdir -p /opt/llama.cpp/b13007
            tar -xzf "${'$'}LLAMA_ARCHIVE" -C /opt/llama.cpp/b13007
            LLAMA_CLI="${'$'}(find /opt/llama.cpp/b13007 -type f -name llama-cli -perm /111 | head -n 1)"
            LLAMA_SERVER="${'$'}(find /opt/llama.cpp/b13007 -type f -name llama-server -perm /111 | head -n 1)"
            test -n "${'$'}LLAMA_CLI"
            test -n "${'$'}LLAMA_SERVER"
            LLAMA_LIB_DIR="${'$'}(dirname "${'$'}(find /opt/llama.cpp/b13007 -name 'libllama.so*' -print -quit)")"
            if [ -d "${'$'}LLAMA_LIB_DIR" ]; then
                printf '%s\\n' "${'$'}LLAMA_LIB_DIR" > /etc/ld.so.conf.d/llama-cpp.conf
                ldconfig
            fi
            ln -sf "${'$'}LLAMA_CLI" /usr/local/bin/llama-cli
            ln -sf "${'$'}LLAMA_SERVER" /usr/local/bin/llama-server
            if ldd "${'$'}LLAMA_CLI" 2>/dev/null | grep -q "not found"; then
                ldd "${'$'}LLAMA_CLI"
                exit 1
            fi
            llama-cli --version
            llama-server --version
            touch /opt/lora-data-maker/.engines-ready
            rm -f "${'$'}LLAMA_ARCHIVE"
        """.trimIndent()
        val engineMarker = File(rootfs, "opt/lora-data-maker/.engines-ready")
        val engineVerification = """
            set -eu
            ENGINE_DEPS_SHA256="${'$'}(sha256sum /opt/lora-data-maker/pyproject.toml | cut -d ' ' -f1)"
            RECORDED_ENGINE_DEPS_SHA256="${'$'}(cat /opt/lora-data-maker/.engine-deps-sha256 2>/dev/null || true)"
            if [ -n "${'$'}RECORDED_ENGINE_DEPS_SHA256" ] && [ "${'$'}RECORDED_ENGINE_DEPS_SHA256" != "${'$'}ENGINE_DEPS_SHA256" ]; then
                echo "Python dependency specification changed; repairing the core environment."
                exit 42
            fi
            /opt/lora-data-maker/.venv/bin/python -m pip check
            /opt/lora-data-maker/.venv/bin/python - <<'PY'
            import importlib.util

            required_modules = (
                "PIL", "requests", "playwright", "selenium", "cv2", "numpy",
                "onnxruntime", "llama_cpp", "fastapi", "httpx", "multipart",
                "uvicorn", "huggingface_hub", "transformers",
            )
            missing = [name for name in required_modules if importlib.util.find_spec(name) is None]
            if missing:
                raise SystemExit("Missing Python modules: " + ", ".join(missing))
            PY
            wireproxy --help >/dev/null
            vips --version >/dev/null
            llama-cli --version >/dev/null
            llama-server --version >/dev/null
            printf '%s\n' "${'$'}ENGINE_DEPS_SHA256" > /opt/lora-data-maker/.engine-deps-sha256.tmp
            mv /opt/lora-data-maker/.engine-deps-sha256.tmp /opt/lora-data-maker/.engine-deps-sha256
            touch /opt/lora-data-maker/.engines-ready
        """.trimIndent()
        val existingEngineCheck = if (engineMarker.isFile) {
            runGuestScript(
                "verify-existing-core-engines",
                engineVerification,
                trace,
                onOutput,
                allowMissing = true,
            )
        } else {
            trace.record(
                "stage_skipped",
                "verify-existing-core-engines",
                mapOf("reason" to "Core engine readiness marker is absent"),
            )
            -1
        }

        if (existingEngineCheck == 0 && isEngineReady()) {
            trace.record(
                "stage_reused",
                "install-core-engines",
                mapOf("reason" to "OpenCV, ONNX Runtime, WireProxy, libvips, and llama.cpp guest checks passed"),
            )
            onOutput("Reusing the verified OpenCV, libvips, ONNX Runtime, WireProxy, and llama.cpp engines…")
        } else {
            engineMarker.delete()
            onOutput("Installing or repairing the core engines…")
            runGuestScript("install-core-engines", engineSetup, trace, onOutput)
                .requireSuccess("Core engine installation")
            check(isEngineReady()) { "Core engine readiness marker was not created." }
        }

        // Verify from inside Debian, where absolute Python symlinks resolve in the
        // correct root filesystem rather than Android's host filesystem.
        val readinessVerification = """
            set -eu
            test -f /opt/lora-data-maker/.scraper-ready
            test -x /opt/lora-data-maker/.venv/bin/python
            test -f /opt/lora-data-maker/.engines-ready
            test "$(sha256sum /opt/lora-data-maker/pyproject.toml | cut -d ' ' -f1)" = "$(cat /opt/lora-data-maker/.engine-deps-sha256)"
            /opt/lora-data-maker/.venv/bin/python -m pip check
            /opt/lora-data-maker/.venv/bin/python -c "import PIL, requests, playwright, cv2, numpy, onnxruntime, llama_cpp, fastapi, httpx, multipart, uvicorn, huggingface_hub, transformers, selenium"
            wireproxy --help >/dev/null
            vips --version >/dev/null
            llama-cli --version >/dev/null
            llama-server --version >/dev/null
            echo "Debian runtime readiness verification passed."
        """.trimIndent()
        runGuestScript(
            "verify-installed-runtime",
            readinessVerification,
            trace,
            onOutput,
        ).requireSuccess("Installed runtime readiness verification")

        check(isReady()) {
            "Debian checks passed, but Android could not index runtime readiness entries: " +
                readinessSummary()
        }
    }

    fun prepareScraperJob(
        jobId: String,
        datasetId: String,
        query: String,
        backend: String,
        count: Int,
    ): File {
        require(jobId.matches(Regex("^[a-f0-9]{32}$"))) { "Invalid scraper job identifier." }
        require(datasetId.matches(Regex("^[a-f0-9]{32}$"))) { "Invalid dataset identifier." }
        require(query.isNotBlank() && query.length <= 1000) { "Search query or URL is invalid." }
        require(backend in setOf(
            "google",
            "duckduckgo",
            "chromium",
            "playwright-bing",
            "playwright-google",
            "playwright-site",
            "direct",
        )) { "Unsupported scraper backend." }
        require(count in 1..2000) { "Image target must be between 1 and 2000." }
        if (backend in setOf("chromium", "playwright-bing", "playwright-google", "playwright-site")) {
            check(isBrowserReady()) { "Install Debian Chromium before using this browser backend." }
        }

        val stagingRoot = File(rootfs, "opt/lora-data-maker/android-staging")
        check(stagingRoot.exists() || stagingRoot.mkdirs()) {
            "Could not create the scraper staging directory."
        }
        check(!Files.isSymbolicLink(stagingRoot.toPath())) {
            "Scraper staging directory cannot be a symbolic link."
        }

        val jobRoot = File(stagingRoot, jobId)
        check(jobRoot.exists() || jobRoot.mkdirs()) { "Could not create scraper job directory." }
        check(!Files.isSymbolicLink(jobRoot.toPath())) {
            "Scraper job directory cannot be a symbolic link."
        }
        check(File(jobRoot, "downloads").mkdirs()) { "Could not create scraper download directory." }
        check(File(jobRoot, "cache").mkdirs()) { "Could not create scraper cache directory." }

        val document = org.json.JSONObject()
            .put("schema_version", 1)
            .put("job_id", jobId)
            .put("dataset_id", datasetId)
            .put("backend", backend)
            .put("query", query.trim())
            .put("count", count)
            .put("timeout", 20.0)
            .put("retries", 2)
            .put("delay", 1.0)
            .put("max_scrolls", 30)
            .put("safe_search", false)
            .put("min_image_width", 256)
            .put("min_image_height", 256)
            .put("min_blur_score", 0.0)
            .put("known_urls", org.json.JSONArray())

        val jobFile = File(jobRoot, "job.json")
        val temporary = File(jobRoot, "job.json.tmp")
        FileOutputStream(temporary).use { stream ->
            stream.write(document.toString(2).toByteArray(Charsets.UTF_8))
            stream.fd.sync()
        }
        check(temporary.renameTo(jobFile)) { "Could not publish the scraper job." }
        return jobRoot
    }

    private fun ensureGuestMountPoint(relativePath: String) {
        require(relativePath.startsWith("mnt/") && !relativePath.contains("..")) {
            "Invalid PRoot bind mount destination."
        }
        val canonicalRoot = rootfs.canonicalFile
        val mountPoint = File(canonicalRoot, relativePath).canonicalFile
        check(
            mountPoint.path.startsWith(canonicalRoot.path + File.separator) &&
                !Files.isSymbolicLink(mountPoint.toPath()),
        ) { "PRoot bind mount destination is unsafe." }
        check(mountPoint.isDirectory || mountPoint.mkdirs()) {
            "Could not create PRoot bind mount destination: " + mountPoint.absolutePath
        }
    }

    fun startDatasetCommand(
        datasetDirectory: File,
        datasetName: String,
        cliArguments: List<String>,
    ): ProotLauncher.Session {
        check(isReady()) { "Install the complete Debian and core-engine runtime first." }
        require(datasetName.isNotBlank()) { "Dataset name is missing." }
        require(cliArguments.isNotEmpty()) { "Select a pipeline operation." }
        require(cliArguments.first() in setOf(
            "validate", "reconcile", "clean", "process", "tag", "clean-tags",
            "caption", "export", "pack", "build",
        )) { "Unsupported dataset command." }

        val canonicalRoot = File(context.filesDir, "datasets").canonicalFile
        val canonicalDataset = datasetDirectory.canonicalFile
        check(canonicalDataset.parentFile == canonicalRoot && canonicalDataset.isDirectory) {
            "Dataset path is outside the app-private dataset directory."
        }
        ensureNativeLinks()
        ensureGuestMountPoint("mnt/ldm-dataset")

        val guestRoot = "/mnt/ldm-dataset"
        val cli = "/opt/lora-data-maker/.venv/bin/lora-data-maker"
        val init = if (File(canonicalDataset, "config.toml").isFile) {
            ""
        } else {
            "$cli init $guestRoot --name ${shellQuote(datasetName)} --subject ${shellQuote(datasetName)} --trigger ${shellQuote(datasetName)}"
        }
        val args = cliArguments.joinToString(" ") { shellQuote(it) }
        val script = """
            set -e
            export PYTHONUNBUFFERED=1
            export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            $init
            if [ -d "$guestRoot/raw" ] && find "$guestRoot/raw" -maxdepth 1 -type f -print -quit | grep -q .; then
                $cli reconcile --path "$guestRoot"
            fi
            exec $cli $args --path $guestRoot
        """.trimIndent()

        val command = listOf(
            File(host.prefixDir, "bin/pr-cli").absolutePath,
            "login", "debian", "--user", "root",
            "--custom-bind", canonicalDataset.absolutePath + ":" + guestRoot,
            "--", "/bin/bash", "-lc", script,
        )
        val session = launcher.startCustomSession(command, rows = 40, cols = 32767)
            ?: error("Could not start the dataset pipeline command.")
        activeCommand = session
        return session
    }

    fun releaseCommand(session: ProotLauncher.Session) {
        session.close()
        if (activeCommand === session) activeCommand = null
    }

    fun pendingCommandSession(): ProotLauncher.Session? =
        activeCommand?.takeIf { it.exitCode == null }

    fun hasPendingCommand(): Boolean = pendingCommandSession() != null

    private fun awaitCommandExit(session: ProotLauncher.Session, timeoutMillis: Long) {
        val deadline = System.nanoTime() + timeoutMillis * 1_000_000L
        while (session.exitCode == null && System.nanoTime() < deadline) {
            try {
                Thread.sleep(50)
            } catch (interrupted: InterruptedException) {
                Thread.currentThread().interrupt()
                return
            }
        }
    }

    private fun shellQuote(value: String): String =
        "'" + value.replace("'", "'\\''") + "'"

    fun startWebUi(projectsDirectory: File): ProotLauncher.Session {
        check(isReady()) { "Install PRoot and all core engines before launching Full Studio." }
        val canonicalRoot = File(context.filesDir, "datasets").canonicalFile
        val requestedRoot = projectsDirectory.canonicalFile
        check(requestedRoot == canonicalRoot && requestedRoot.isDirectory) {
            "Workspace path is outside the app-private dataset directory."
        }
        ensureNativeLinks()
        ensureGuestMountPoint("mnt/ldm-workspace")

        val guestRoot = "/mnt/ldm-workspace"
        val cli = "/opt/lora-data-maker/.venv/bin/lora-data-maker"
        val prepareProjects = """
            /opt/lora-data-maker/.venv/bin/python - <<'PY'
            from pathlib import Path
            import subprocess
            root = Path("$guestRoot")
            cli = "$cli"
            for project in root.iterdir():
                name_file = project / "name.txt"
                if not project.is_dir() or not name_file.is_file():
                    continue
                name = name_file.read_text(encoding="utf-8").strip() or project.name
                if not (project / "config.toml").is_file():
                    subprocess.run(
                        [cli, "init", str(project), "--name", name, "--subject", name, "--trigger", name],
                        check=True,
                    )
                raw = project / "raw"
                if raw.is_dir() and any(path.is_file() and not path.is_symlink() for path in raw.iterdir()):
                    subprocess.run([cli, "reconcile", "--path", str(project)], check=True)
            PY
        """.trimIndent()
        val script = """
            set -e
            export PYTHONUNBUFFERED=1
            export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            $prepareProjects
            exec $cli web --path $guestRoot --host 127.0.0.1 --port 8787
        """.trimIndent()
        val command = listOf(
            File(host.prefixDir, "bin/pr-cli").absolutePath,
            "login", "debian", "--user", "root",
            "--custom-bind", canonicalRoot.absolutePath + ":" + guestRoot,
            "--", "/bin/bash", "-lc", script,
        )
        val session = launcher.startCustomSession(command, rows = 40, cols = 32767)
            ?: error("Could not start the local Full Studio server.")
        activeCommand = session
        return session
    }

    fun startScraperWorker(jobId: String): ProotLauncher.Session {
        require(jobId.matches(Regex("^[a-f0-9]{32}$"))) { "Invalid scraper job identifier." }
        check(isReady()) { "Install the Debian Python scraper runtime first." }
        ensureNativeLinks()
        val workerPath = "/opt/lora-data-maker/tools/android_scraper_worker.py"
        val jobPath = "/opt/lora-data-maker/android-staging/" + jobId + "/job.json"
        val script = """
            set -e
            export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            export LORA_DATA_MAKER_BROWSER_RUNTIME=playwright
            export LORA_DATA_MAKER_HEADLESS=1
            export CHROME_EXECUTABLE=/usr/bin/chromium
            export CHROME_USER_DATA_DIR=/root/.local/share/lora-data-maker/google-profile
            export CHROME_BING_USER_DATA_DIR=/root/.local/share/lora-data-maker/bing-profile
            export PYTHONUNBUFFERED=1
            exec /opt/lora-data-maker/.venv/bin/python $workerPath $jobPath
        """.trimIndent()
        val args = listOf(
            File(host.prefixDir, "bin/pr-cli").absolutePath,
            "login", "debian", "--user", "root", "--",
            "/bin/bash", "-lc", script,
        )
        return launcher.startCustomSession(args, rows = 40, cols = 32767)
            ?: error("Could not start the Python scraper worker.")
    }

    fun scraperDownloadsDirectory(jobRoot: File): File {
        val root = File(rootfs, "opt/lora-data-maker/android-staging").canonicalFile
        val job = jobRoot.canonicalFile
        check(job.parentFile == root && !Files.isSymbolicLink(jobRoot.toPath())) {
            "Scraper job directory escapes its staging root."
        }
        val downloads = File(job, "downloads")
        check(downloads.isDirectory && !Files.isSymbolicLink(downloads.toPath())) {
            "Scraper downloads directory is missing or unsafe."
        }
        return downloads
    }

    fun cleanupScraperJob(jobId: String) {
        require(jobId.matches(Regex("^[a-f0-9]{32}$"))) { "Invalid scraper job identifier." }
        val root = File(rootfs, "opt/lora-data-maker/android-staging").canonicalFile
        val job = File(root, jobId)
        check(job.canonicalFile.parentFile == root && !Files.isSymbolicLink(job.toPath())) {
            "Scraper cleanup path escapes the staging root."
        }
        if (job.exists()) check(job.deleteRecursively()) { "Could not clean scraper staging." }
    }

    fun runGuestScript(
        stage: String,
        script: String,
        trace: InstallTrace,
        onOutput: (String) -> Unit,
        allowMissing: Boolean = false,
    ): Int {
        return runCommand(
            listOf(
                "login", "debian", "--user", "root", "--",
                "/bin/bash", "-lc", script,
            ),
            stage,
            trace,
            onOutput,
            allowMissing,
        )
    }

    private fun runLocalStage(
        trace: InstallTrace,
        stage: String,
        description: String,
        action: () -> Unit,
    ) {
        val start = trace.stageStarted(stage, description)
        try {
            action()
            trace.stageFinished(stage, 0, start)
        } catch (error: Exception) {
            trace.failure(stage, error)
            trace.stageFinished(stage, 1, start)
            throw error
        }
    }

    private fun runCommand(
        args: List<String>,
        stage: String,
        trace: InstallTrace,
        onOutput: (String) -> Unit,
        allowMissing: Boolean = false,
    ): Int {
        if (cancelRequested) throw java.util.concurrent.CancellationException("Debian operation cancelled")
        val summary = args.joinToString(" ") { it.take(1200) }
        val start = trace.stageStarted(stage, summary)
        val session = if (args.firstOrNull() == "login") {
            launcher.startCustomSession(
                listOf(File(host.prefixDir, "bin/pr-cli").absolutePath) + args,
                rows = 40,
                cols = 32767,
            )
        } else {
            launcher.runCommand(args, rows = 40, cols = 32767)
        } ?: run {
            trace.record("process_spawn_failure", stage, mapOf("exit_code" to -1))
            trace.stageFinished(stage, -1, start)
            if (allowMissing) return -1
            error("Could not start PRoot command for stage " + stage)
        }

        activeCommand = session
        val buffer = ByteArray(16 * 1024)
        val pending = StringBuilder()
        try {
            while (true) {
                val read = session.read(buffer)
                if (read > 0) {
                    pending.append(String(buffer, 0, read, Charsets.UTF_8))
                    var newline = pending.indexOf("\n")
                    while (newline >= 0) {
                        val line = pending.substring(0, newline).trimEnd('\r')
                        trace.output(stage, line)
                        onOutput(line)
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
                    if (pending.isNotEmpty()) {
                        trace.output(stage, pending.toString())
                        onOutput(pending.toString())
                    }
                    trace.stageFinished(stage, exit, start)
                    return exit
                }
                if (read <= 0) Thread.sleep(50)
            }
        } catch (error: Exception) {
            trace.failure(stage, error)
            trace.stageFinished(stage, -1, start)
            throw error
        } finally {
            session.close()
            // Closing a PTY requests child shutdown; the independent waitpid reaper
            // sets exitCode asynchronously. Keep the command slot reserved if it
            // has not exited yet, even when this coroutine is being cancelled.
            awaitCommandExit(session, 10_000L)
            if (session.exitCode != null && activeCommand === session) {
                activeCommand = null
            }
        }
    }

    fun cancelCurrentCommand() {
        cancelRequested = true
        activeCommand?.close()
    }

    private fun extractBackendArchive() {
        val destinationRoot = File(rootfs, "opt/lora-data-maker")
        val canonicalRoot = destinationRoot.canonicalFile
        check(canonicalRoot.exists() || canonicalRoot.mkdirs()) { "Cannot create backend directory." }
        val bundleMarker = File(canonicalRoot, ".backend-bundle-sha256")
        val bundleMarkerTemp = File(canonicalRoot, ".backend-bundle-sha256.tmp")
        check(
            !Files.isSymbolicLink(bundleMarker.toPath()) &&
                !Files.isSymbolicLink(bundleMarkerTemp.toPath()),
        ) { "Refusing to replace a symlinked backend fingerprint marker." }
        if (bundleMarker.exists()) check(bundleMarker.delete()) {
            "Could not invalidate the previous backend bundle fingerprint."
        }
        if (bundleMarkerTemp.exists()) check(bundleMarkerTemp.delete()) {
            "Could not remove a stale backend fingerprint temporary file."
        }

        // Replace only APK-managed source and worker trees. Preserve the editable
        // metadata, virtualenv, Debian engines, and user datasets.
        for (relative in listOf("src/lora_data_maker", "tools")) {
            val managed = File(canonicalRoot, relative)
            val parent = managed.parentFile ?: error("Invalid backend path: " + relative)
            check(!Files.isSymbolicLink(parent.toPath()) && !Files.isSymbolicLink(managed.toPath())) {
                "Refusing to replace a symlinked backend path: " + relative
            }
            if (managed.exists()) {
                check(managed.deleteRecursively()) {
                    "Could not remove the previous APK-managed backend path: " + relative
                }
            }
        }

        context.assets.open("lora-data-maker.zip").use { input ->
            ZipInputStream(input).use { zip ->
                var totalBytes = 0L
                while (true) {
                    val entry = zip.nextEntry ?: break
                    val output = File(canonicalRoot, entry.name).canonicalFile
                    val prefix = canonicalRoot.path + File.separator
                    check(output.path == canonicalRoot.path || output.path.startsWith(prefix)) {
                        "Invalid backend archive entry."
                    }
                    if (entry.isDirectory) {
                        check(output.exists() || output.mkdirs()) { "Could not create backend folder." }
                    } else {
                        output.parentFile?.let { check(it.exists() || it.mkdirs()) }
                        FileOutputStream(output).use { stream ->
                            val buffer = ByteArray(32 * 1024)
                            while (true) {
                                val count = zip.read(buffer)
                                if (count < 0) break
                                totalBytes += count
                                check(totalBytes <= 100L * 1024L * 1024L) {
                                    "Bundled backend archive exceeded 100 MiB."
                                }
                                stream.write(buffer, 0, count)
                            }
                        }
                    }
                    zip.closeEntry()
                }
            }
        }

        check(File(canonicalRoot, "src/lora_data_maker/__init__.py").isFile) {
            "Bundled backend is missing the Python package entry point."
        }
        check(File(canonicalRoot, "tools/android_scraper_worker.py").isFile) {
            "Bundled backend is missing the Android scraper worker."
        }
        check(File(canonicalRoot, "pyproject.toml").isFile) {
            "Bundled backend is missing pyproject.toml."
        }

        val fingerprint = bundledBackendSha256
            ?: error("Could not calculate the bundled Python backend fingerprint.")
        FileOutputStream(bundleMarkerTemp).use { output ->
            output.write((fingerprint + "\n").toByteArray(Charsets.UTF_8))
            output.fd.sync()
        }
        check(bundleMarkerTemp.renameTo(bundleMarker)) {
            "Could not publish the bundled Python backend fingerprint."
        }
    }

    private fun Int.requireSuccess(stage: String) {
        check(this == 0) { stage + " failed with exit code " + this + "." }
    }
}
