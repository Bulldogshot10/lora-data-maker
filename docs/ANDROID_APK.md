# Standalone Android Native App

The Android app combines a Kotlin/Jetpack Compose shell, a C++20 dataset core, and the complete existing Python dataset workflow running inside an app-private Debian PRoot environment. No Termux installation or LAN server is required.

## Architecture

```text
Android APK
  ├── Kotlin / Jetpack Compose
  │     ├── Overview, Datasets, Scraper, Pipeline, Full Studio, Settings
  │     ├── Android document picker and download integration
  │     └── NativeCoreRepository
  │
  ├── C++20 / NDK core
  │     └── Dataset Manager + JNI
  │           ├── project metadata and native image index
  │           └── verified import into app-private datasets
  │
  └── App-private Debian PRoot
        ├── Python CLI and the existing main-branch WebUI
        │     ├── validate / reconcile / dedup / quality filters
        │     ├── resize / crop / face crop
        │     ├── WD14 / JoyTag and tag cleanup
        │     ├── deterministic / ONNX / local VLM / API captions
        │     ├── Kohya export and ZIP packaging
        │     ├── gallery / curation / project settings
        │     └── full scraper controls and WireGuard proxy settings
        ├── OpenCV, libvips, ONNX Runtime
        ├── llama-cpp-python and llama.cpp CLI/server
        ├── wireproxy
        └── Playwright / Chromium
```

The C++ Dataset Manager owns Android dataset folders, project metadata, image imports, and the native image index. The full existing Python pipeline is retained in Debian so that the main-branch feature set remains available while the C++ processing and AI adapters are developed.

**Runtime boundary:** OpenCV, libvips, ONNX Runtime, llama.cpp, and wireproxy are installed inside Debian PRoot for the retained Python workflow. They are not yet linked as Android NDK libraries to the native C++ Processing Engine / AI Engine. The native C++ adapter slots therefore remain pending; the Debian runtime is the working compatibility layer for the full main-branch workflow.

## Frontend

The Compose shell has Overview, Datasets, Scraper, Pipeline, Full Studio, and Settings screens. Navigation adapts between a bottom bar, rail, and drawer.

- **Datasets** creates app-private projects and imports images through Android's document picker. C++ validates paths, copies image files, and updates `images.jsonl`.
- **Scraper** runs the Android NDJSON worker in PRoot, verifies the result manifest and SHA-256 checksums, then imports accepted images through C++.
- **Pipeline** exposes one-tap dataset preparation plus individual validate, clean/dedup, process, tag, clean-tags, caption, export, and pack commands.
- **Full Studio** embeds the original main-branch WebUI in Android WebView. The server is launched locally inside Debian and bound to `127.0.0.1:8787. File upload and ZIP downloads are bridged to Android's file picker and Download Manager.

The Full Studio WebUI preserves the detailed main-branch settings and workflows, including date filters, SafeSearch, tagger presets, trigger/caption configuration, local and API VLM providers, quality filters, gallery curation, Kohya export, ZIP packaging, and WireGuard configuration.

The native Overview screen exposes Install All Core Engines and a direct Open Full Studio action. Full Studio is the complete main-branch interface, not a reduced Android reimplementation; the Compose screens are native shortcuts for common operations. WebView keeps filesystem URL access disabled while allowing content:// access only for files returned by the Android picker, so image, GGUF, and WireGuard configuration uploads work from the embedded UI.

Native-created datasets are mounted into Debian and initialized with a Python project config on first use, so existing imported images are visible to the Python pipeline. Both the native dataset UI and Full Studio operate on the same app-private dataset directories.

## Install All: Debian and core runtimes

The **Install All · PRoot + Core Engines** action provisions the full private runtime:

1. Create the PRoot prefix and native binary links.
2. Install Debian if it is not already present.
3. Extract the Python package and create the scraper / WebUI virtual environment.
4. Install Python web, tagging, image-quality, ONNX-caption, and local-VLM dependencies.
5. Install Debian Chromium and ChromiumDriver, then run a headless Playwright smoke test.
6. Install OpenCV, libvips, OpenBLAS, build tools, and the ONNX Runtime dependencies.
7. Build `llama-cpp-python` for the device, install the ARM64 llama.cpp CLI/server binaries, and run version checks.
8. Download the pinned Linux ARM64 `wireproxy` v1.1.2 release binary, verify its SHA-256 checksum, and run its help smoke test for the optional per-scrape WireGuard proxy.

The engine readiness marker is written only after the required installation checks pass. On subsequent launches the installer executes guest-side smoke tests for existing Python, Chromium/Playwright, WireProxy, libvips, ONNX Runtime, and llama.cpp before reusing their markers. A stale marker no longer bypasses validation; failed checks trigger repair. WireProxy is installed from its upstream ARM64 release archive rather than compiled inside PRoot; this avoids the Go toolchain auto-download/build path.

The installer creates a JSONL trace under app-private storage. Scraper and Settings screens provide **Share installer trace**. The trace records stage names, command summaries, start/end timestamps, duration, exit codes, PTY output, and exception stacks. Environment variables and API keys are not included.

Android checks virtual-environment executables as rootfs entries without following guest absolute symlinks on the Android host. The final installer stage then verifies the Python executable, import set, readiness markers, WireProxy, libvips, and llama.cpp from inside Debian/PRoot before reporting success. Browser packages are also reused only after a fresh Playwright launch smoke test. Scraper staging is removed from a `finally` block on success, failure, and cancellation, but only after the PTY child has exited and been reaped. If the worker does not exit within 10 seconds after PTY close, staging is preserved rather than deleted while a process may still be writing to it.

### Debian alias fix

The previous command `pr-cli install debian --override-alias debian` failed because the alias was already registered. The runtime now calls `pr-cli install debian` and reuses an existing Debian rootfs.

## Build

The pinned PRoot engine is a Git submodule at `android/vendor/proot-host`.

```bash
git clone https://github.com/Bulldogshot10/lora-data-maker.git
cd lora-data-maker
git checkout android/native-core
git submodule update --init android/vendor/proot-host
cd android
./gradlew :core-native:externalNativeBuildDebug :app:testDebugUnitTest :app:assembleDebug
```

Requirements:
- JDK 21
- Android SDK platform 37.1
- Android NDK 27.2.12479018
- CMake 3.22.1
- Gradle wrapper from the repository

The current target ABI is `arm64-v8a`. Version 0.3.0 builds to:

```text
android/app/build/outputs/apk/debug/app-debug.apk
```

GitHub Actions runs the Python tests, host-compiled C++ Dataset Manager tests, Android unit tests, and the ARM64 APK build.

## Storage

- Debian, Python environments, models, and runtime binaries live in Android app-private storage.
- Native datasets live under `filesDir/datasets/<dataset-id>`.
- Scraper staging lives inside Debian at `/opt/lora-data-maker/android-staging/<job-id>`.
- Full Studio binds the app-private datasets directory into Debian at `/mnt/ldm-workspace`.
- Uninstalling or clearing app data removes Debian and private datasets.

PRoot is user-space process/filesystem emulation under the app UID, not a hardware VM or Android root environment.

## Verification status

CI can verify source tests and APK assembly, but it cannot verify Debian downloads, ARM64 runtime linking, Chromium startup, WebView networking, file uploads, WireGuard routing, or model inference on a physical handset. Those require on-device smoke testing. A passing APK build must not be treated as proof of all guest runtimes working on a device.


## APK signing and updates

The GitHub Actions workflow currently builds a **debug** APK. On a fresh GitHub-hosted runner, Android Gradle Plugin can generate a new debug keystore. Different CI runs can therefore produce APKs with different signing certificate fingerprints. Android will reject an APK with a different certificate as an in-place update; uninstalling first removes the app-private Debian rootfs and datasets.

The workflow extracts the exact `V2 Signer: certificate SHA-256 digest` line from `apksigner` output and prints the APK certificate SHA-256 fingerprint in its run summary. Do not uninstall an existing app or clear its data to work around a signature mismatch. A stable update channel requires a persistent, privately stored signing keystore configured as an encrypted GitHub Actions secret; never commit a keystore or its password to this public repository. The currently installed build's private signing key cannot be reconstructed from its public APK certificate.


Backend extraction replaces the APK-managed `src/lora_data_maker` and `tools` trees instead of overlaying them, preventing removed modules from surviving an update. It preserves `src/lora_data_maker.egg-info`, the Python virtualenv, and user/runtime data. Core runtime reuse is tied to a SHA-256 fingerprint of `pyproject.toml`, `pip check`, and availability of required optional modules; a dependency-spec change triggers the repair-install path.


## End-to-end audit findings

The native Dataset Manager serializes dataset listing, creation, and image import because those operations share the project directory and `images.jsonl`. The Compose Datasets screen pauses create/import actions while a PRoot scraper, pipeline, or Full Studio session is active. The import flow clears its progress state even when the post-import dataset-list refresh fails.

The Android website-login cookie-transfer flow is not currently wired into this APK branch. The server-side API endpoint and Debian Playwright cookie-seed reader remain in the Python source, but there is no Android website-login screen, app session-token provisioning, or cookie-transfer POST action. Authenticated website session transfer must be treated as unavailable until that app-side flow is implemented and device-tested.


Installer cancellation keeps the runtime operation gate closed until the PRoot PTY child is actually reaped. The runtime retains an installer command handle when cancellation closes the PTY but the waitpid reaper has not yet reported exit; the service monitors that handle and only then releases the operation slot.


## Runtime bundle and dependency fingerprinting

The Android app compares the installed Debian backend against the exact lora-data-maker.zip asset shipped in the APK. The ZIP task uses deterministic entry ordering and timestamps. After a successful extraction, the installer writes the bundle SHA-256 marker. Startup readiness also compares the current backend bundle fingerprint and the extracted pyproject.toml against their recorded SHA-256 markers. A new APK with changed Python sources or dependency specifications therefore reports the runtime as needing Install All/repair instead of exposing stale backend files as ready. The fingerprint markers are published only after their corresponding extraction or dependency checks finish successfully.

Runtime operation state is tracked separately from the display phase. Install, scrape, pipeline, and Full Studio actions remain disabled until the foreground service confirms all PRoot jobs and child processes have exited and been reaped, even when a canceled or failed operation has already changed its display phase to Ready or Failed.


The runtime-operation pending state is stored in BackendStatus and updated by BackendState.setRuntimeOperationPending(). Overview, Datasets, Scraper, Pipeline and Full Studio use that shared state to keep operations disabled until PRoot sessions have exited and been reaped.
