# Standalone Android APK

The Android application runs the LoRA Data Maker backend inside a Debian PRoot guest stored in the application's private files directory. It does not install, launch, or depend on Termux.

## Runtime layout

- Android UI: Kotlin + Jetpack Compose.
- Linux runtime: the pinned [oonid/pr](https://github.com/oonid/pr) Android PRoot engine, built for arm64-v8a.
- Guest OS: Debian installed into the app-private PRoot prefix on first setup.
- Python backend: this repository's `src/lora_data_maker` package, bundled into the APK as an asset and installed into a Debian virtual environment.
- Web interface: the existing FastAPI WebUI, bound to `127.0.0.1:8787` and displayed in the app's WebView.
- Dataset and configuration storage: `/root/lora-datasets` plus the existing per-user Debian config/cache locations, all inside the app's private storage.
- Chromium: Debian's Chromium package, driven through upstream Playwright in headless mode for image-search and public website scraping.
- WireGuard: pinned linux/arm64 `wireproxy` binary, checksum-verified during first setup.

The Android app passes browser and dataset operations to the Python backend. It does not maintain a second implementation of the dataset pipeline.

## Build

The external PRoot engine is pinned as a git submodule at `android/vendor/proot-host`. Clone with submodules:

```bash
git clone https://github.com/Bulldogshot10/lora-data-maker.git
cd lora-data-maker
git checkout android/termux-companion
# Initialize the Android PRoot engine only. Its unrelated native vendor
# submodules are not required to compile the Android wrapper module.
git submodule update --init android/vendor/proot-host
cd android
./gradlew :app:testDebugUnitTest :app:assembleDebug
```

The APK is produced at:

```text
android/app/build/outputs/apk/debug/app-debug.apk
```

The Android build requires JDK 21, Android SDK platform 37, NDK 27.2.12479018, and CMake 3.22.1. The Gradle wrapper downloads the pinned Gradle distribution with its SHA-256 checksum.

## First launch

1. Install and open the APK.
2. Tap **Install Debian + backend**. The app downloads a Debian root filesystem and packages, installs the Python environment, then attempts the optional ONNX, Chromium, WireGuard, and local GGUF VLM runtimes.
3. When setup completes, the local WebUI starts automatically.
4. Use the existing WebUI to create datasets, upload images, scrape, validate, clean, process, tag, caption, export, and download ZIP archives.
5. The app's **Stop** action shuts down the backend service. Dataset files and installed packages remain in app-private storage.

First setup requires an internet connection and several gigabytes of free space for Debian, Python/ONNX dependencies, Chromium, WireGuard, the CPU/OpenBLAS llama-cpp-python build, model caches, and datasets. The local GGUF runtime is attempted as a best-effort native build with two parallel CMake jobs; if that build fails, the rest of the app remains usable and Gemini/OpenAI-compatible API captioning stays available.

## Android-specific behavior

- Target architecture is arm64-v8a. The APK does not include x86 or 32-bit ARM PRoot binaries.
- The WebView file picker is connected to Android's document picker. Content-provider access is enabled only on the loopback-only WebUI WebView so `content://` upload URIs work; filesystem `file://` access remains disabled. Existing image, GGUF, and WireGuard upload controls therefore use Android's document picker.
- WebUI downloads are written to Android's Downloads collection.
- The WebUI and browser listeners stay inside the app process or on loopback. The backend is not exposed on the LAN. Cookies transferred from Android WebView are stored as plaintext in app-private storage with owner-only file permissions and a 30-day local expiry; the transfer occurs only after the user presses **Use session**.
- Google/Bing image scraping and `playwright-site` use headless Debian Chromium. The APK includes a native Android sign-in WebView: sign in to an HTTPS page, tap **Use session**, and the app transfers the selected host's cookies to a private seed file that the Debian browser imports before capture. Cookie transfer is explicit and authenticated with an app-private token. This is not a full Chromium desktop session; sites that block embedded WebViews, require browser-bound passkeys, or bind sessions to device fingerprints may still reject it.
- The app doesn't start Android's global VPN. WireGuard remains the project's per-scrape userspace HTTP proxy for the supported Playwright Google/Bing path.
- Gemini and OpenAI-compatible VLM providers remain available through the existing API-key settings. The app attempts a CPU/OpenBLAS build of `llama-cpp-python` during first setup. This native build is best-effort; if it fails, API VLM captions and all non-local-VLM features remain available.
- Optional model runtimes can fail independently. Core dataset creation, upload, processing, deterministic captioning, export, and packaging do not depend on the optional browser, ONNX, or local VLM stacks.

## Security and data

The guest runs as the Android app UID, without Android root access. PRoot is user-space filesystem/process emulation, not a hardware virtual machine or security boundary. The WebUI remains loopback-only. API keys, WireGuard configs, WebView cookie seeds, browser profiles, datasets, and ONNX model caches remain under app-private storage; clearing app data or uninstalling removes them. Exported ZIP files are written to Android Downloads by explicit user action.

The Android module and its bundled PRoot runtime retain their respective upstream licenses. The Python project remains Apache-2.0. See `LICENSE`, `NOTICE`, and the upstream submodule's license map.

## Validation status

Latest automated validation is recorded below. A successful Linux build does not replace installation and runtime testing on a real arm64 Android device.

- GitHub Actions run [47510937940](https://github.com/Bulldogshot10/lora-data-maker/actions/runs/47510937940) completed successfully on 2026-12-05.
- `python -m compileall -q src tests`: passed.
- `pytest -q -m "not real_caption_runtime"`: 414 passed, 2 skipped, 1 deselected, 2 warnings.
- `:app:testDebugUnitTest`: passed.
- `:app:assembleDebug`: passed; the debug APK was uploaded as the `lora-data-maker-android-arm64-debug` artifact.
- The final APK is arm64-v8a debug only. Physical-device validation remains pending for Debian first boot, document-picker uploads, Downloads export, browser scraping, WireGuard routing, ONNX inference, and local GGUF VLM inference.
