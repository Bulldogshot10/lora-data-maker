# Standalone Android Native App

The Android application is being refactored into a native Kotlin/Jetpack Compose frontend with a C++20 core. Debian PRoot is the isolated environment for the Python scraper and headless browser. Termux and the previous FastAPI WebView frontend are not required.

## Architecture

```text
Android APK
  ├── Kotlin / Jetpack Compose / Material 3
  │     ├── adaptive navigation and native screens
  │     ├── ViewModel / StateFlow
  │     ├── Android document picker
  │     └── NativeCoreRepository
  │             └── JNI (paths/configuration, not image pixel buffers)
  │
  ├── Native C++ Core (C++20 / NDK)
  │     ├── Dataset Manager (implemented)
  │     ├── Processing Engine (adapter slots)
  │     │     ├── OpenCV (not linked)
  │     │     └── libvips (not linked)
  │     └── AI Engine (adapter slots)
  │           ├── ONNX Runtime (not linked)
  │           └── llama.cpp (not linked)
  │
  └── App-private Debian PRoot
        └── Python Scraper Worker
              ├── ScraperManager
              ├── Playwright / Chromium
              └── per-job staging + SHA-256 manifest
                       └── Android verifies files
                             └── C++ imports into dataset
```

C++ owns dataset folders, project metadata, and imports. Python only discovers/downloads images into a per-job staging folder. It does not write to active dataset folders or modify the native image index.

## Frontend

| Layer | Technology |
|---|---|
| UI | Kotlin + Jetpack Compose |
| Components | Material 3 |
| Adaptive navigation | Material 3 Adaptive Navigation Suite |
| Navigation | Navigation 3 |
| State | ViewModel + StateFlow |
| Async | Kotlin Coroutines |
| File access | Android Storage Access Framework |
| Native bridge | JNI |

The current screens are Overview, Datasets, Scraper, Pipeline, and Settings. The navigation adapts between a bottom bar, rail, and drawer as the window changes size.

## Native C++ core

The Android module lives in `android/core-native`.

Implemented in source:
- C++20 static engine and JNI shared library.
- Dataset Manager creates and lists projects.
- Creates app-private dataset directories and metadata.
- Imports supported images, updates `images.jsonl`, and rejects malformed dataset IDs and unsafe paths.
- Android picker content URIs are copied to app-private temporary files before file paths are sent through JNI.

Not linked in this APK:
- OpenCV and libvips processing.
- ONNX Runtime inference.
- llama.cpp inference.

The Processing Engine and AI Engine report `adapter_pending`; the UI does not claim those runtimes are ready.

## Python scraper worker

The APK installs Debian inside the app-private PRoot prefix and creates a Python virtual environment. The worker communicates over newline-delimited JSON (NDJSON).

Supported scraper backends:
- `playwright-google`
- `playwright-bing`
- `playwright-site`
- `chromium`
- `duckduckgo`
- `google`
- `direct`

Worker entry point: `tools/android_scraper_worker.py`.

The worker accepts a validated job JSON, emits progress/log events, writes the complete result to `result.json`, and writes image files only inside that job's staging folder. The result manifest records relative paths, file sizes, source URLs, content types, and SHA-256 checksums.

After the worker exits, Android:
1. Checks the job ID and result schema.
2. Rejects absolute/traversal paths, symbolic links, missing files, oversized images, and oversized batches.
3. Recomputes and verifies each SHA-256.
4. Imports verified files with the C++ Dataset Manager.
5. Removes staging after successful import; failed staging is preserved for inspection.

The PTY carries only progress/log/summary messages; the complete manifest stays on disk to avoid oversized terminal lines. Browser automation is headless. Interactive desktop Chromium sign-in is not included in this build.

## Debian installer and exit-code trace

Each install creates a structured JSONL trace in app-private storage:

```text
files/diagnostics/install-YYYYMMDD-HHMMSS-SSS.jsonl
```

The latest filename is saved in `install-latest.txt`. The Scraper and Settings screens provide **Share installer trace**.

The trace includes:
- stage name and command summary;
- start/end timestamps and duration;
- exact exit code, including PRoot spawn failures;
- PTY terminal output;
- exception type, message, and stack trace.

PRoot commands run under a PTY, so stdout/stderr are recorded as a combined terminal stream. Trace output is bounded and does not include environment variables or API keys.

### Confirmed Debian install bug

The old command was:

```bash
pr-cli install debian --override-alias debian
```

The pinned upstream installer rejects this because `debian` is already a registered distribution alias. It returns `distribution with alias 'debian' already exists` before downloading the root filesystem.

The Android runtime now uses:

```bash
pr-cli install debian
```

It also reuses an already-installed root filesystem on retry, verifies the Python environment by importing its dependencies, and marks Chromium ready only after the Playwright headless smoke test succeeds.

This is a deterministic source-level correction. A device trace is still required to establish whether this was the only failure on a particular handset.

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
- Android SDK platform 37
- Android NDK 27.2.12479018
- CMake 3.22.1
- Gradle 9.8.2 via the checked-in wrapper

The current target ABI is `arm64-v8a`. The debug APK output is:

```text
android/app/build/outputs/apk/debug/app-debug.apk
```

The GitHub Actions workflow runs Python tests, a host-compiled C++ Dataset Manager test, Android unit tests, and the arm64 APK build.

## Storage

- Debian and its private home live inside Android app-private storage.
- Native datasets live under `filesDir/datasets/<dataset-id>`.
- Scraper jobs live inside Debian at `/opt/lora-data-maker/android-staging/<job-id>`.
- No Android root, Termux installation, LAN server, or external storage permission is required for the current dataset import.
- Clearing app data or uninstalling removes Debian and private datasets.

PRoot is user-space process/filesystem emulation under the app UID, not a hardware VM or Android root environment.

## Current implementation status

| Feature | Status |
|---|---|
| Native Compose UI + adaptive navigation | Implemented in source |
| C++ JNI core + Dataset Manager | Implemented in source |
| Android picker image import | Implemented in source |
| Python NDJSON scraper worker | Implemented in source |
| Debian PRoot bootstrap and trace | Implemented in source |
| Chromium / Playwright setup smoke test | Implemented in source |
| Scrape → checksum verification → native import | Implemented in source |
| OpenCV processing | Not linked |
| libvips processing | Not linked |
| ONNX Runtime inference | Not linked |
| llama.cpp inference | Not linked |
| Full native process/tag/caption/export pipeline | Not implemented |

CI success must be followed by arm64 handset verification. No physical-device result should be inferred from a successful Linux build.
