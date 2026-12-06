# Project Goal and Handoff

Last reviewed: 2026-12-06. README and `docs/ROADMAP.md` now describe the current v2.x feature surface, including WebUI workflows and the optional Playwright WireGuard proxy.

## Goal
Deliver a Termux-first and Linux-compatible dataset preparation toolkit for LoRA training: scrape, validate, deduplicate, quality-filter, crop/resize, tag or caption, export, and package datasets. Model training and image generation are outside this project's scope.

## Feature inventory

### Implemented / present in current project documentation and source
- CLI and WebUI, configuration loading, manifest-backed per-image state, resumable stages, incremental processing, and raw/manifest reconciliation.
- Scrapers for Google Images through local Chromium/CDP authentication, direct URLs, and documented Bing date filtering.
- Image validation, format/orientation handling, exact SHA-256 deduplication, perceptual near-duplicate detection, and quality filtering with rejection metadata.
- Processing/cropping/resizing, optional face-aware processing, standardized outputs, and preservation of raw source images.
- WD14-compatible ONNX tagging with documented `sweetspot` and `potato` presets, pinned artifacts, and SHA-256 verification.
- Deterministic tag cleaning, subject injection, trigger handling, and caption writing.
- Local/API VLM captioning paths, build orchestration through packaging, plain/Kohya-style exports, and ZIP packaging with a manifest.
- Unit/integration coverage and offline end-to-end acceptance tests exist in `tests/`; Termux-specific manual validation is documented.

### Partial / needs verification
- Full authenticated Google scraping and interactive Chromium/CDP behavior must be tested on the target Termux/X11 device; mocks or CI smoke tests alone do not prove the live login flow.
- Termux/device performance benchmarks were explicitly deferred in `docs/ROADMAP.md`; record actual device, model, timings, and memory use when run.
- Reconcile the older phase roadmap with current v2.5.1 behavior so it does not mislabel newer features as missing.

### Not implemented / deferred
- Direct-device benchmark phase is explicitly deferred until target Android/Termux hardware testing.
- Training LoRA weights and generating images are non-goals for this repository.

### Standalone Android branch status (android/native-core)
- **CI verified on the parent audit checkpoint:** Python/native tests, NDK build, Android unit tests, APK assembly, signer report, and artifact upload passed. The final fingerprint/pending-UI patch needs its own CI run.
- **Implemented in source, awaiting fresh CI/device verification:** native DatasetManager concurrency locking, PRoot child-reap gating, backend ZIP/dependency freshness markers, and Compose action gating during runtime shutdown.
- **Needs physical-device verification:** first install and APK upgrade repair, cancellation and immediate restart, scraper/import, dataset pipeline, Full Studio, picker uploads, Downloads exports, WireGuard, and model inference.
- **Not implemented in the APK:** Android website-login WebView, per-install session token, and explicit website-cookie transfer POST. The Python endpoint/consumer alone does not make this app feature available.


## Handoff notes for the next agent
1. Read `docs/ARCHITECTURE.md`, `docs/CLI.md`, `docs/CONFIG.md`, `docs/INSTALL_TERMUX.md`, and `docs/TROUBLESHOOTING.md` for the relevant change.
2. Preserve raw-image immutability, deterministic manifest transitions, resumability, and audit reasons.
3. Exercise both core-smoke and WebUI-smoke workflows when relevant; inspect the real failing step instead of guessing from the final CI badge.
4. Never log credentials/cookies or commit login state. Keep secrets in the intended local credential mechanism.
5. Update this file and `docs/ROADMAP.md` together when planned phases or shipped capabilities change.

## Validation
Relevant checks are defined in `.github/workflows/core-smoke.yml`, `.github/workflows/web-smoke.yml`, and `tests/`. No fresh CI pass or live-device run is claimed here.

## Session checkpoint / handoff (2026-10-25)

### Current task and scope
Fix Playwright-Termux scraping on the current `main` branch, specifically the user-reported Google/X11 run where `Page.navigate` times out and the scraper then scrolls with zero candidates. Do not create or switch branches. Keep changes limited to scraper/browser behavior, regression tests, and directly related documentation.

### Progress and changed files
- `src/lora_data_maker/scrapers/playwright.py`: expanded Playwright-Termux usage for persistent Google/Bing Chromium profiles, locator-based dynamic result waits and lazy-load polling, request/response monitoring, and blocking common analytics URLs. Google parsing prefers source URLs (`ou` / `imgres?imgurl=`) and explicit source URL attributes rather than arbitrary thumbnail `img/src`. Added navigation-ack timeout recovery by checking live browser state, Google challenge/consent/blocked-page detection, and live DOM source-URL extraction.
- `src/lora_data_maker/scrapers/existing_chromium.py`: supports passing an explicit headless choice through the environment-based Google browser configuration.
- `src/lora_data_maker/scrapers/manager.py`: applies Google-only dimension/blur quality gates and removes quality-rejected URLs from the archive so those URLs can be reconsidered.
- `src/lora_data_maker/scrapers/archive.py`: added `discard(url)` for removing a rejected source URL from the persistent archive.
- `tests/test_scraper.py`: added/updated regression cases for Google original URLs, quality rejection, persistent Bing profile, network control, dynamic locator waits, CDP navigation timeout recovery, blocked-page handling, `imgres` extraction, and live DOM URL extraction.
- Related docs updated: `README.md`, `docs/INSTALL_TERMUX.md`, `docs/TROUBLESHOOTING.md`, and `RELEASE_NOTES.md` to describe the new scraping behavior.

### Feature inventory
**Implemented in source, needs runtime verification**
- Playwright-Termux network request/response monitoring and common analytics URL blocking.
- Persistent provider-specific browser profiles and configurable headless mode.
- Dynamic result-card waits and scroll/lazy-load polling via adapter locator APIs.
- Google source-URL extraction plus pre-ingestion quality screening.
- Recovery from a delayed `Page.navigate` acknowledgement when the live browser has navigated, and a manual-wait path for recognized Google consent/verification/blocked pages.

**Partial / needs verification**
- Current Google/X11 failure is not yet confirmed fixed on the user's actual Android/Termux device. Google changes result markup frequently; test the live DOM path and inspect the returned page URL/title/body text if zero candidates persist.
- The blur threshold (100) and minimum dimensions (384x384) are heuristics and may need calibration against a representative image set.
- The persistent authenticated browser and WireGuard-specific browser profile behavior require device-side confirmation.

**Not implemented / not claimed**
- No successful live scrape or device test is claimed.
- No full test-suite or CI pass is claimed for these latest commits.
- No claim that Google verification can be bypassed; the intended behavior is to wait for a person to complete it.

### Bugs and errors observed
User's exact runtime log included:
`Playwright google navigation failed: Timeout waiting for CDP command: Page.navigate`
followed by `scroll=1/30 candidates=0` through `scroll=4/30 candidates=0`, and finally `Google image search returned no parseable original image URLs`.
The new code attempts to check the actual page state after that specific CDP acknowledgement timeout, but this remains a hypothesis-driven fix until reproduced/verified on device.

### Validation
- Inspected the root `AGENTS.md`, current `goal.md`, relevant scraper sources, adapter APIs, tests, and troubleshooting/install documentation.
- Confirmed the newly added regression-test definitions are present on `main`.
- GitHub combined-status lookup for the checked commit returned no status entries; no fresh CI pass or live-device run was available/verified in this session.
- Tests not yet run locally: `python -m compileall -q src tests`; focused scraper tests; full `pytest -q -m "not real_caption_runtime"`; live WebUI scrape on Termux/X11 with and without WireGuard.

### Next steps
1. Read root `AGENTS.md` and `goal.md` before continuing. The required root `agent.md` was queried at the repository root but GitHub returned 404; locate it if it exists under a different path, otherwise proceed only using available root and docs guidance.
2. Pull latest `main` into a local checkout and run `python -m compileall -q src tests`.
3. Run focused tests in `tests/test_scraper.py` for navigation timeout recovery, blocked verification pages, original URL extraction, network callbacks, and quality filtering. Resolve actual test failures before saying the behavior is fixed.
4. Run the core smoke test suite and inspect its real logs/status.
5. Re-test on Termux/X11. If it still returns zero candidates, capture the current URL, document title, a safely redacted short visible body excerpt, the relevant DOM `a[href]` and `data-*` attribute names (not session cookies/tokens), and network error summary to adapt the parser to the actual page structure.


## Session checkpoint / handoff (2026-10-25, Google Images URL-mode fix)

### Current task and scope
On the user-selected `main` branch, fix the reported Playwright Google/X11 timeout in which `Page.navigate` acknowledgement times out, the browser records substantial network activity, and `_goto()` ultimately reports that it never reached a Google search/consent page. Keep the change limited to Google Images URL compatibility, regression coverage, troubleshooting guidance, and this handoff. No branch was created or switched.

### Progress and changed files
- `src/lora_data_maker/scrapers/playwright.py`: Google Images URL generation and its default startup URL now use `udm=2`; navigation readiness accepts both `udm=2` and legacy `tbm=isch` so redirects/session URLs remain compatible.
- `src/lora_data_maker/scrapers/existing_chromium.py`: the default Google startup URL now uses `udm=2` too.
- `tests/test_scraper.py`: URL-builder and default-profile assertions updated to `udm=2`; browser launch URL expectations updated; the navigation-acknowledgement regression test exercises both modern and legacy Google Images URLs.
- `docs/TROUBLESHOOTING.md`: documented the new URL mode and the false-timeout failure mode this compatibility handles.
- `goal.md`: checkpoint added; prior project goal and unresolved device-validation notes retained.

### Feature inventory
**Implemented in source, pending test execution**
- Google Images navigation recognizes current `udm=2` and legacy `tbm=isch` URL modes.
- Google Images URL builder requests `udm=2`.
- Regression coverage exists for both URL forms when the `Page.navigate` CDP acknowledgement times out.

**Needs verification**
- Python compile check and focused scraper tests have not been executed in this environment.
- Live Google scraping on the user's Termux/X11 device has not been verified; this fix targets the URL-mode mismatch indicated by the current detector, not an independently reproduced device session.
- No CI pass or successful live scrape is claimed.

### Bugs and errors
The user reported `scrape: browser network summary requests=145 responses=144` followed by `Playwright google search failed after 4 attempts: Playwright google navigation timed out after 20s (Google did not reach a Google search/consent page; last URL=...)`. The URL suffix was truncated in the provided log, so the precise final URL could not be confirmed. A root cause consistent with the source and current Google URL conventions was that `_goto()` accepted only `tbm=isch` even though Google Images uses `udm=2`; the patch handles both.

### Validation
- Read root `AGENTS.md` and `goal.md`; checked the root listing and confirmed the required `agent.md` file is absent from `main` (GitHub returned 404).
- Inspected the Google URL builder, navigation-readiness logic, source-URL extraction, regression-test definitions, and troubleshooting guidance.
- A local `git clone` attempt could not proceed because this environment could not resolve `github.com`; therefore local pytest/compile checks were not run.
- No live-device test or successful CI run was available in this session.

### Next steps
1. In a checkout of `main`, run `python -m compileall -q src tests`.
2. Run `pytest -q tests/test_scraper.py -k "playwright_google_builds_direct_google_images_url or recovers_when_page_navigate_ack_times_out"` and then the broader scraper test file.
3. Re-run the Google scraper on Termux/X11. If the timeout persists, capture the complete final URL from the error and inspect the current document title/body marker plus relevant source-link attributes; do not infer that the live-device bug is fixed from mock tests alone.


## Documentation follow-up (2026-10-25)

The user restored the required root `agent.md` after the previous checkpoint. It is now present on `main` (blob SHA: `943c50dca0ac2eb15f8b57825aa7568be94d9ee8`) and has been read. The earlier checkpoint's note that `agent.md` was missing records the situation at that earlier inspection; that documentation blocker is resolved as of this follow-up. No source-code or runtime status is changed by this documentation update.


## Session checkpoint / handoff (2026-10-25, Google thumbnail fallback)

### Scope
On the existing main branch, fix the reported case where Playwright Google exhausts retries with no parseable original image URLs. Preserve original-source URLs as the first choice, try click-based browser automation on rendered Google result cards, then download card thumbnail URLs only when source extraction and browser-assisted recovery both fail. Do not create or switch branches.

### Changes
- src/lora_data_maker/scrapers/playwright.py: add browser-assisted result-card clicks and repeated source URL parsing; add live DOM thumbnail extraction with a result-card-scoped HTML fallback; mark thumbnail results with google_thumbnail_fallback and original_url_unavailable metadata; improve the final no-candidate diagnostic.
- src/lora_data_maker/scrapers/manager.py: bypass the original-source dimensions/blur quality gate only for results explicitly marked as thumbnail fallback so the requested thumbnail can actually be retained.
- tests/test_scraper.py: add regressions for browser click recovery, live DOM thumbnail extraction, HTML thumbnail fallback, end-to-end candidate metadata, and quality-gate bypass for marked fallback thumbnails.
- README.md, docs/TROUBLESHOOTING.md, and RELEASE_NOTES.md: document the new source-first recovery order and thumbnail fallback behavior.

### Feature status
Implemented in source: original URL parsing remains first; on no original candidates the scraper attempts browser interaction; if that does not recover original URLs, it extracts thumbnail URLs and marks them explicitly; manager retains those marked thumbnails without applying the source-image quality gate.

Needs verification: compileall and pytest have not been run in this environment; live Termux/X11 Google scraping has not been tested. The fallback depends on current Google result-card markup and should be validated against real page DOM.

### Validation
- Read AGENTS.md, agent.md, goal.md, relevant scraper/manager/downloader source, existing tests, README, troubleshooting docs, and release notes.
- Added regression tests but did not execute them in this environment; no CI or device success is claimed.
- This fallback applies when original URL parsing yields no candidates; it does not switch to thumbnails merely because an already-parsed original image URL later fails to download.

### Next steps
1. In Termux, run python -m compileall -q src tests.
2. Run python -m pytest -q tests/test_scraper.py -k "browser_click_recovery or thumbnail_fallback or does_not_fallback_to_rendered_thumbnails".
3. Run python -m pytest -q tests/test_scraper.py and inspect any actual failing traceback before adjusting code.
4. Repeat the original Google/X11 query. Confirm logs show browser-assisted clicks, then a marked thumbnail fallback if original URLs still cannot be recovered; confirm the fallback image is downloaded and appears in the raw dataset.


## Session checkpoint / handoff (2026-10-25, Playwright evaluate execution fix)

### User-reported failure after previous patch
The user retried the updated scraper and still saw no results:
`Playwright google search failed after 4 attempts: Playwright google image search returned no parseable original or fallback thumbnail image URLs`.
They report the scraper continues scrolling and produces no candidate.

### Root-cause finding
Inspection of the pinned `playwright-termux` Page.evaluate implementation shows it wraps source strings beginning with `() =>` as a function expression but does not invoke that function. The previous code passed arrow-function strings for live source extraction, click recovery, and thumbnail DOM scanning. Those expressions could therefore return no serializable array / no truthy click result, leaving fallback dependent on the narrow HTML card selectors. This explains why the prior fallback could fail despite being called.

### Changes in this follow-up
- src/lora_data_maker/scrapers/playwright.py: converted live source extraction, browser-click recovery, and thumbnail scanning scripts to immediately invoked arrow expressions (`(() => {...})()`). Browser click recovery also probes eligible image elements when known card classes are absent. Thumbnail extraction now scans all live `img` nodes, checks known Google thumbnail hosts and named/rendered images, filters obvious branding, and prints explicit counts/failure diagnostics. The rendered-HTML fallback also accepts known thumbnail hosts or named images with explicit dimensions.
- tests/test_scraper.py: added assertions that DOM and click scripts are immediate invocations and a regression for a thumbnail in unknown result-card markup.
- goal.md: recorded the user's observed failure and the concrete adapter-level cause; runtime validation remains pending.

### Feature status
**Implemented in source, needs verification:** live source extraction, browser click recovery, and thumbnail DOM scanning now execute as JavaScript expressions instead of returning arrow-function objects; generic thumbnail fallback is less dependent on Google CSS class names.

**Needs verification:** compileall, focused pytest, full scraper tests, and live Termux/X11 Google scraping have not run in this environment. The user's current device session is the authoritative check for whether the original case is fixed.

### Next steps
1. Pull latest main on Termux.
2. Run `python -m compileall -q src tests`.
3. Run `python -m pytest -q tests/test_scraper.py -k "browser_click_recovery or thumbnail_fallback or live_dom_when_outer_html_has_none"`.
4. Re-run the original query. Logs should now show whether browser click recovery runs and either how many live DOM/HTML thumbnails were extracted or an explicit "found no usable image URLs" diagnostic. If still empty, inspect a safe dump of current image src hostnames/alt/dimensions and result-link href patterns from the live DOM, excluding cookies/tokens.


## Session checkpoint / handoff (2026-10-25, cross-provider Playwright audit)

### User scope
Audit both Playwright Google and Playwright Bing because repeated narrow fixes did not resolve scraping. Identify source/adapter conflicts and repeatable bugs, not just add more selectors/retries. Target branch: main; no new branch.

### Audit findings and fixes in this commit
- Google fallback order was unsafe: browser automation clicked a result before caching thumbnail URLs. If the click navigated to a preview/detail URL, the later fallback inspected the wrong DOM. The search loop now caches thumbnails before clicking, tries to recover the original URL, and only selects the cached thumbnails if original recovery fails.
- Google original URL parsing now reads imgurl/mediaurl from the current /imgres URL. Browser-click recovery restores the search grid after navigation away so later scrolls do not remain on a detail page.
- Google browser recovery previously caught ScraperCancelledError through its ScraperError handler. Cancellation is now re-raised.
- Google and Bing dynamic result counts now have a DOM-based fallback when provider CSS classes stop matching.
- Bing parsing accepts structured image payloads when the iusc class changes, and selects turl as a marked fallback when murl is unavailable or points to a Bing cache URL.
- Added regression tests for Google /imgres extraction, thumbnail caching before clicks, cancellation propagation, Bing class changes, Bing turl fallback, and selector-independent DOM counts.
- docs/TROUBLESHOOTING.md updated with the current recovery order.

### Feature status
**Implemented in source, needs verification:** Google source-first -> browser recovery -> cached thumbnail flow; Google search-page restoration after result clicks; cancellation propagation; selector-independent DOM counts; Bing structured payload parsing and turl fallback.

**Needs verification:** Live Termux/X11 runs of both Google and Bing. Core smoke for audit commit `ebad4504a22fbeccaf7b36a5b1844da7ddad3fee` completed: compileall passed; pytest reported 372 passed, 2 failed, 2 skipped, 1 deselected. All failures were the same two pre-existing clean/quality tests below; no scraper test failed.

### CI baseline failure discovered
- Core smoke for ab688ce6a2ed1663623fdf41eb40c94f4c59c7f8 failed at Run tests: 366 passed, 2 failed, 2 skipped, 1 deselected. Compileall passed.
- The same two tests failed on the immediately preceding commit c2072848874d453d7c18588ea876eae892137891, so these failures predate this audit patch:
  - tests/test_clean.py::test_clean_exact_duplicate_and_quality_filter: expected exact_duplicates=1, but CleanSummary reported exact_duplicates=0 and quality_rejected=4.
  - tests/test_clean.py::test_clean_quality_rejection_happens_before_perceptual_dedup: expected the sharp fixture to be validated, but it was rejected.
- These are outside Playwright scope and remain a separate red-CI blocker. Do not claim the whole suite is green.

### Next steps
1. Check the core smoke run for this commit and inspect its exact failure summary.
2. Fix any new scraper-specific regression from its traceback; run tests/test_scraper.py focused and full.
3. Re-run Playwright Google on Termux/X11. Logs should show pre-click thumbnail caching, browser click attempts, and either recovered originals or selected cached thumbnails.
4. Run Playwright Bing with a normal murl and missing/invalid murl payloads; verify turl fallback downloads and metadata marks the fallback.
5. Diagnose the two already-failing tests in tests/test_clean.py separately after scraper validation.


### Validation update (2026-10-25)
- GitHub Actions core smoke for `ebad4504a22fbeccaf7b36a5b1844da7ddad3fee`: `python -m compileall -q src tests` passed; pytest reported 372 passed, 2 failed, 2 skipped, 1 deselected.
- Only failures: `tests/test_clean.py::test_clean_exact_duplicate_and_quality_filter` and `tests/test_clean.py::test_clean_quality_rejection_happens_before_perceptual_dedup`. Both also failed in earlier commits `c2072848874d453d7c18588ea876eae892137891` and `ab688ce6a2ed1663623fdf41eb40c94f4c59c7f8`; they are not caused by the current Playwright audit.
- Added a regression test for click navigation to Google `/imgres?imgurl=`, recovering the original source from the current URL, and restoring the search query. Core smoke for follow-up commit `46cbb92db80829057645165b11450ca8ee447640` completed: compileall passed; pytest reported 373 passed, 2 failed, 2 skipped, 1 deselected. The new regression passed; the same two pre-existing clean/quality failures remain.
- No live Termux/X11 run has been performed; do not claim the user's device failure is fixed until tested there.


## Session checkpoint / handoff (2026-10-25, clean quality-test threshold correction)

### User request
Resolve the remaining red CI tests after the Playwright Google/Bing audit. Target the existing `main` branch. Do not create or switch branches.

### Root cause
The CI log for run [40192945319](https://github.com/Bulldogshot10/lora-data-maker/actions/runs/40192945319) showed the two failures were both in `tests/test_clean.py` and happened before duplicate detection: test fixtures passed `blur_threshold=1000`. The current `laplacian_variance` implementation downsamples images to 256px and removes the one-pixel border before computing variance; with Pillow 12.3.0, the synthetic sharp fixture scores about 70.8 while the blurred fixture scores about 0.48. Therefore 1000 rejected every fixture, so exact dedup never saw eligible records and the sharp image in the order-of-operations test was also rejected.

### Change made
- `tests/test_clean.py`: corrected the two fixture thresholds from 1000 to 10. This keeps the sharp synthetic fixture valid while rejecting its blurred counterpart, matching what the tests are trying to verify.
- No production quality or deduplication behavior was changed to mask a bad test expectation.
- This is a regression-test calibration correction; it does not claim that the live Playwright Google/Bing device workflow has been validated.

### Validation status
- Inspected the exact failing CI log and reproduced the sharp/blurred Laplacian variance values with Pillow 12.3.0 in this environment.
- The failing tests and full core-smoke suite must be rerun against the resulting commit; results are pending at the time of this checkpoint.
- Compile/test runs are still the authoritative gate for this change. Live Termux/X11 Google and Bing behavior remains a separate device-verification item.

### Next steps
1. Confirm the commit triggers core-smoke and read its actual job log.
2. If the focused clean tests and full `pytest -q -m "not real_caption_runtime"` pass, record the exact counts and current commit below.
3. Keep the live Termux/X11 Google/Bing validation marked as needing verification until a device run is observed.


### Validation update (2026-10-25, clean test fix confirmed)

- Commit tested: `c568b54947a5f15ea865d08d2a65f15d9d0c2aaf` (`Fix clean quality test blur thresholds`).
- GitHub Actions core smoke run [40193793585](https://github.com/Bulldogshot10/lora-data-maker/actions/runs/40193793585) completed with **success**.
- `python -m compileall -q src tests`: passed.
- `pytest -q -m "not real_caption_runtime"`: **375 passed, 2 skipped, 1 deselected**, 1 warning. All CLI, documentation, and init/inspect smoke steps also passed.
- The two previous failures in `tests/test_clean.py` are resolved by calibrating the synthetic fixture threshold from 1000 to 10; exact deduplication and quality rejection now run on the intended eligible fixtures.
- Remaining verification boundary: CI's mocked/unit coverage is green, but live Google and Bing scraping on the user's Termux/X11 device is still **needs verification**. Do not represent the device-side scraper workflow as proven until it has been run there.
- Current state: no known failing test remains in the non-`real_caption_runtime` core suite. The two skips and one deselection are reported by the configured test command and are not failures.


## Session checkpoint / handoff (2026-10-25, Google original-image recovery and date filters)

### Scope
On the existing `main` branch, fix the Google Images scraper's tendency to choose thumbnail URLs when original image URLs are present after clicking a result, audit the original-vs-thumbnail extraction path, and enable date filtering for Playwright Google in the CLI, config, and WebUI. No branch was created or switched.

### Findings from source audit and online research
- The original URL parser matched only quoted `"ou"`/`'ou'` keys. Current Google Images payloads can be JavaScript object literals using unquoted `ou:`, so this was a concrete extraction gap.
- Click-based recovery waited a fixed 600 ms, then ran the same source parser. The live DOM path read source links and explicit data attributes but did not inspect a large image displayed in the clicked viewer. The recovery flow now polls briefly and inspects explicit source attributes and large non-grid viewer images before falling back to thumbnails.
- Google officially documents `after:` and `before:` operators for date-limiting indexed pages; Google Search Community also points to these operators for image search. The Google Images-specific legacy `tbs=cdr` date-range behavior varies across layouts, so this implementation uses operators inside the Google Images query.
- Google date range semantics are **indexed result-page dates**, not the image's guaranteed EXIF capture date.

### Changes committed
- `src/lora_data_maker/scrapers/playwright.py`: accepts unquoted `ou:` fields; after result clicks, polls for preview hydration and inspects explicit source attributes plus large non-grid viewer images; prevents generic `googleusercontent.com` cache/preview URLs discovered via viewer image src from being promoted to an original URL; accepts custom dates for Google and appends `after:`/`before:` operators.
- `src/lora_data_maker/scrapers/manager.py`: allows date ranges for Playwright Google and forwards them to the scraper; other backends still reject unsupported date filtering.
- `src/lora_data_maker/cli.py`: help text reflects Google and Bing support.
- `src/lora_data_maker/web.py`: date controls support Playwright Google and Bing with provider-specific explanatory text; API validation permits Google.
- `tests/test_scraper.py`: adds coverage for unquoted `ou`, viewer image extraction, rejecting Google-hosted viewer cache URLs as originals, Google query date operators, and manager date forwarding; adjusts old expectations that Google date filtering was unsupported.
- `tests/test_web_scrape.py`: adds a WebUI settings test for saving a Google custom date range.
- `README.md`, `docs/CLI.md`, `docs/CONFIG.md`, and `docs/TROUBLESHOOTING.md`: document the recovery and date-filter behavior.

### Validation update (2026-10-25)
- Latest core smoke run [40196435697](https://github.com/Bulldogshot10/lora-data-maker/actions/runs/40196435697) completed with **success** on commit `caa2b599c1847ea0a316b061b0dfc89cc8bc6a36`.
- `python -m compileall -q src tests`: passed.
- `pytest -q -m "not real_caption_runtime"`: **381 passed, 2 skipped, 1 deselected**, 1 warning. CLI, documentation, and init/inspect smoke checks also passed.
- Two earlier checks were corrected from actual CI traces: the date-query test now decodes URL query parameters before assertion, and the WebUI's unsupported-backend validation message retains its established compatibility wording.
- Live Google DOM in the user's Termux/X11 session is still **needs verification**. CI mocks cover the targeted extraction/parser/date-wiring paths but cannot prove that the user's current Google viewer exposes a full-resolution source URL.
- Google date filtering is wired through the CLI, config, manager, and WebUI using documented `after:`/`before:` query operators. These operators filter indexed result-page dates, not guaranteed original photo capture dates, and still need a live Google Images check.

### Next steps
1. Pull latest `main` on Termux.
2. Test a Google query and confirm logs show `ou` extraction or live preview DOM recovery before thumbnail fallback.
3. Test a custom Google date range and confirm the browser query contains the encoded `after:` and `before:` operators and results are filtered as expected.
4. If the session still only obtains thumbnails, capture safe DOM diagnostics after a tile click (source-attribute presence, preview image source host/dimensions, viewer link href patterns, current URL and title). Do not include cookies, tokens, or logged-in session details.


## Session checkpoint / handoff (2026-10-25, root-cause Google payload parser follow-up)

### User report
The earlier Google original-image recovery changes and green CI still did not change the user's live Termux:X11 behavior: `playwright-google` continued saving thumbnails only. The prior click/viewer-based recovery was insufficient; don't close this issue based on mock tests alone.

### Root cause found through online source research
Google Images can embed original image URLs inside `AF_initDataCallback` script payloads as positional arrays shaped like `["https://source.example/image.jpg", height, width]`, not necessarily `ou: "..." fields and not in result-image `img.src`. The scraper previously searched named `ou` keys, links with `imgurl`, explicit data attributes, and the clicked viewer. It could miss original URLs already present in the result HTML, then deterministically fall back to thumbnails. Background reference: [Google Images scraping research (July 26, 2026)](https://status.scrapebadger.com/blog/how-to-scrape-google-images-with-python-in-2026), especially its AF_initDataCallback and URL-dimension tuple sections.

### Changes committed in `73aa5069b07fc0d3e8a59c25d675440dcd0f7802`
- `src/lora_data_maker/scrapers/playwright.py`: parse URL + two dimension tuples from embedded Google payloads after normalizing JSON-escaped slashes, without relying on brittle nested array indices; reject Google-owned thumbnail/cache URLs from this tuple path; log the tuple-source count and the total original/source candidates before thumbnail fallback.
- `tests/test_scraper.py`: regression test mirrors an AF_initDataCallback payload containing plain and escaped original URLs, encrypted-tbn thumbnails, googleusercontent previews, and Google UI assets. The test asserts only the two external source URLs survive.
- `docs/TROUBLESHOOTING.md`: documents the payload tuple extraction path ahead of viewer clicking/fallback.
- This retains earlier date-filter support for Playwright Google.

### Validation update (2026-10-25)
- GitHub Actions [core smoke run 40197339993](https://github.com/Bulldogshot10/lora-data-maker/actions/runs/40197339993) completed with **success** on `73aa5069b07fc0d3e8a59c25d675440dcd0f7802`.
- `python -m compileall -q src tests`: passed.
- `pytest -q -m "not real_caption_runtime"`: **382 passed, 2 skipped, 1 deselected**, 1 warning. CLI, documentation, init/inspect, and all other core-smoke steps passed.
- The new regression test passed, which shows the semantic tuple parser now extracts the original source URLs from the tested AF_initDataCallback shape and rejects the tested Google thumbnail/cache hosts.
- **Live Termux:X11 status: needs verification.** This environment cannot exercise the user's visible Chromium session. CI proves the source parser on a representative fixture; it does not prove Google returns that payload in the user's current session.
- Google date filtering remains wired through CLI/config/manager/WebUI with `after:` and `before:` query operators; live behavior remains subject to on-device confirmation and reflects indexed result-page dates, not guaranteed photo capture dates.

### Next steps
1. Pull latest `main` on Termux.
2. Re-run the original query and look for `Google original URL payload tuples yielded N source candidate(s)` before the fallback log. Confirm the resulting downloads are from original source hosts rather than Google thumbnail/cache hosts.
3. Test a Google custom date range separately.
4. If tuple count is zero, capture a bounded safe diagnostic: `AF_initDataCallback` occurrence count, dimensional URL tuple count before host filtering, and a few source hostnames/dimension values. Do not dump full page content, cookies, tokens, or logged-in session state.
5. If original URLs are extracted but saved image dimensions are still thumbnail-sized, trace the original URL and downloaded image dimensions through downloader/manager independently.


## Session checkpoint / handoff (2026-10-25, authenticated Playwright website capture)

### User request and scope
On the existing main branch, add a Playwright start mode that opens a visible browser without scraping so the user can sign into a website, then scrape images from authenticated pages with sequential scrolling and optional CSS-selector scoping, reusing the existing dataset crop/resize pipeline. Do not create/switch branches or open a PR.

### Changes in this commit
- Added src/lora_data_maker/scrapers/site.py: dedicated persistent website profile and CDP port, manual login-browser startup helper, HTTP(S) page URL validation, rendered-image DOM extraction, lazy-load scrolling, optional CSS selector, per-page metadata, and in-memory CDP cookie capture for authenticated image downloads.
- Added the playwright-site backend to the built-in scraper registry and manager. Browser cookies are copied into the per-run requests cookie jar only while downloading; no cookie data is written to files, config, manifest, logs, or the repository.
- Added CLI command lora-data-maker playwright-browser --url URL and --selector CSS for scrape playwright-site URL.
- Added tests/test_playwright_site.py and updated README/CLI/Termux instructions.
- Crop/resize remains the existing processing stage and uses project configuration; the website scrape writes files into raw/.

### Feature status
Implemented in source, needs verification: dedicated persistent browser profile; no-scrape browser launch; generic HTTP(S) page scraper; lazy-scroll DOM capture; CSS-selector scoping; in-memory browser-cookie transfer for protected image downloads.

Needs verification: compileall, focused tests, full core test suite, live Termux:X11 login and protected-image download, and confirmation that the target site exposes usable image elements/original URLs. The code has not yet been run on the user's device in this session.

Not implemented: automatic interactive natural-language agent actions on arbitrary websites; current controls are URL + CSS selector, and image cropping uses the existing dataset processing configuration.

### Validation
- Read root AGENTS.md, agent.md, goal.md, relevant scraper/CLI/adapter source, tests, README, CLI docs, and Termux install docs before implementation.
- Automated tests were added but have not been executed locally in this connector-only environment. No CI or live-device pass is claimed.

### Next steps
1. Pull the updated main branch and run python -m compileall -q src tests.
2. Run python -m pytest -q tests/test_playwright_site.py tests/test_scraper.py.
3. Test lora-data-maker playwright-browser --url https://example.com/login in Termux:X11, complete login, then run lora-data-maker scrape playwright-site https://example.com/gallery --count 20.
4. Check that protected image downloads succeed with session cookies and that validate/process apply the configured crop/resize. If image elements are not selected, inspect the page and retry with an accurate CSS --selector.

### Review follow-up (2026-10-25, site-scroll/error handling)
- Manual source review found that the first version jumped directly to the bottom of long pages. Changed the website scraper to scroll one viewport at a time so intermediate lazy-loaded images have a chance to load before the next capture pass.
- Generic page-evaluation/CDP exceptions are now converted to ScraperError and run through the configured retry/error path rather than escaping as an unhandled CLI exception.
- Added unit coverage for viewport-sized scrolling and for transferring browser cookies into the in-memory HTTP cookie jar without writing project files.
- Validation remains pending: GitHub Actions status currently returns no checks for the feature commit, and local git clone failed because this environment cannot resolve github.com (Could not resolve host: github.com). No test pass is claimed. After pulling the new main, run python -m compileall -q src tests and python -m pytest -q tests/test_playwright_site.py tests/test_scraper.py.

### Documentation and CLI API consistency follow-up (2026-10-25)
- Updated the README backend list and configuration guide to include playwright-site, clarified the CLI positional argument help for website URLs, and exported PlaywrightSiteScraper from the scraper package API.
- Added a parser regression test covering the standalone login-browser command and the site backend with CSS selector options.
- Test execution remains blocked in this environment by the failed GitHub DNS lookup noted above; the automatic core-smoke workflow is expected to run on push, but its result must be checked before claiming CI validation.

## Session checkpoint / handoff (2026-10-27, docs and WebUI minor fixes)

### Requested scope
Update README to match current features; refresh `docs/ROADMAP.md`, `docs/ARCHITECTURE.md`, and other stale docs; fix WebUI checkbox sizing; allow scraping without requiring VLM API credentials; include a practical WireGuard setup guide in README. Target branch: existing `main`; do not create or switch branches.

### Changes in this update
- `README.md`: refreshed the feature inventory and WebUI description; added a Playwright WireGuard guide with Termux `wireproxy` setup, client `.conf` guidance, WebUI controls, separate proxied browser profiles, troubleshooting, and CLI limitation.
- `docs/ROADMAP.md`: aligned the roadmap with current v2.x features; separated implemented-in-source status from target-device verification.
- `docs/ARCHITECTURE.md`: documented stage/configuration boundaries, deterministic-vs-API VLM validation requirements, explicit checkbox/radio sizing, and the narrow WebUI WireGuard proxy boundary.
- `src/lora_data_maker/web.py`: explicit checkbox/radio sizing; VLM API model selection remains validated when API captioning is selected, but credential entry can happen later and deterministic captions/scraping remain independent of API credentials. A first CI run caught and corrected an overly strict saved-key check at settings-save time.
- `tests/test_web_scrape.py`: regression tests cover saving scraper settings without VLM API credentials when deterministic captions are selected, and saving API VLM provider settings before entering its key through the dedicated credential control.
- `tests/test_web.py`: asserts that the embedded UI includes explicit checkbox/radio sizing.
- `goal.md`: added this checkpoint while preserving earlier project history.

### Feature status
**Implemented in source; tests pending:** checkbox/radio intrinsic sizing; API model validation scoped to API VLM captioning while allowing credentials to be added later; README WireGuard guide and roadmap/architecture synchronization.

**Needs verification:** compile check; focused WebUI tests and the core test suite; current GitHub Actions status; live Termux/X11 Google/Bing scraping with WireGuard enabled, including proxy startup/shutdown, routing, and the separate browser profile.

**Known boundaries:** WireGuard proxy is wired to WebUI Playwright Google/Bing jobs only; the current CLI has no WireGuard config argument. The private key in the stored config is plaintext protected by OS file permissions, not encrypted. No live-device validation is claimed.

### Next steps
1. Run `python -m compileall -q src tests` and rerun `tests/test_web_scrape.py tests/test_web.py` after correcting the regression test to match the existing deferred-credential UX.
2. Run `pytest -q tests/test_web_scrape.py tests/test_web.py`.
3. Run `pytest -q -m "not real_caption_runtime"` and record the exact counts.
4. Test WireGuard-enabled Playwright scraping on Termux; verify `wireproxy --version`, proxy start/stop, and actual route without exposing credentials.
5. Check Actions status for the exact commit before claiming CI success.


## Session checkpoint / handoff (2026-11-24, Playwright download recovery)

### User request
Fix frequent Playwright image failures where originals are rejected for resolution/quality or cannot be downloaded. Target repository: `Bulldogshot10/lora-data-maker`, branch: `main`. Work directly on main; do not create a branch or PR.

### Changes prepared in source
- `src/lora_data_maker/scrapers/playwright.py`: capture Chromium cookies and browser User-Agent in memory; retain Google result thumbnail URLs alongside original candidates; retain Bing thumbnail URLs alongside original-source candidates.
- `src/lora_data_maker/scrapers/manager.py`: synchronize the captured browser cookies/User-Agent into the in-memory requests session; send the result-page Referer for Playwright Google and Bing; retry a paired thumbnail after original download failure or Google original quality rejection; use more permissive default scrape-time Google gates (256x256, blur threshold 0).
- `src/lora_data_maker/scrapers/downloader.py`: add browser-like Sec-Fetch headers to referer-bearing image requests.
- `src/lora_data_maker/cli.py`, `src/lora_data_maker/web.py`, `src/lora_data_maker/config.py`, `config.example.toml`: expose minimum source width, minimum source height, and blur threshold in scraper config and the WebUI.
- `tests/test_scraper.py`, `tests/test_web.py`: add regression coverage for original-to-thumbnail download fallback, browser cookie/User-Agent synchronization, image request headers, and WebUI config persistence.
- `docs/CONFIG.md`, `docs/TROUBLESHOOTING.md`: document the new behavior and configuration.

### Validation status
- Source changes and test changes were prepared as Git blobs/trees against the observed main head `aeeff2b9a63370dedd501bfa2e2938fa2478fe39`.
- No local Python test run or Termux device run has been performed in this session.
- CI must be checked after the commit. Live Google/Bing behavior still needs device verification.

### Next steps
1. Complete the source/test/docs commit and move `main` only if its head still matches the expected base SHA.
2. Run `python -m compileall -q src tests`.
3. Run focused tests: `pytest -q tests/test_scraper.py -k "thumbnail_after_original_download_failure or syncs_browser_cookies or sends_referer"` and `pytest -q tests/test_web.py -k "web_routes_and_state"`.
4. Run the full core suite `pytest -q -m "not real_caption_runtime"` and inspect actual CI logs.
5. On Termux/X11, test both `playwright-google` and `playwright-bing`, including sources that return 403 and Google originals with small dimensions. Confirm cookie values are never logged or persisted.


### Follow-up correction (2026-11-24)
- The first push triggered core smoke run `45331330553`. Dependency installation succeeded, but `python -m compileall -q src tests` failed with `IndentationError: unindent does not match any outer indentation level (manager.py, line 330)`; tests were skipped by the workflow.
- Root cause: the first candidate-loop replacement left a duplicate portion of the previous manager loop between two outer exception handlers. That stale block has been removed. The intended outer `ScraperCancelledError` / `ScraperError` handlers remain.
- Follow-up fix is committed separately. Re-run core smoke and inspect results; do not mark implementation validated until compile and tests complete.


### Second CI result and follow-up (2026-11-24)
- Follow-up run `45331534705` passed `python -m compileall -q src tests`.
- Pytest result: `397 passed, 2 failed, 2 skipped, 1 deselected`.
- One scraper failure was an outdated test that relied on the old default blur threshold of 100. It is updated to explicitly set `min_blur_score=100.0`, so it continues testing the enabled quality-gate path while the product default remains disabled.
- The other failure was a stale assertion against the VLM prompt's output-format wording. The prompt is adjusted to explicitly say “comma-separated caption on one line”, matching the existing intended output contract.
- Both follow-up changes are committed in the next commit; rerun core smoke to verify the complete suite.


### Third CI result and follow-up (2026-11-24)
- Workflow run `45331702608`: compile passed; pytest reported `398 passed, 1 failed, 2 skipped, 1 deselected`.
- The remaining failure is the final stale VLM prompt assertion for the phrase `dataset pipeline adds it automatically`. The prompt currently says the pipeline injects the configured trigger and class noun; its wording is updated to include the test's explicit phrase without changing the meaning.
- The Playwright-specific quality-gate test now passes, along with the new original-to-thumbnail recovery and browser-session tests.
- Re-run core smoke after this prompt wording alignment. Termux live-scrape verification remains outstanding.


### Fourth CI result and follow-up (2026-11-24)
- Workflow run `45331851538`: compile passed; pytest reported `398 passed, 1 failed, 2 skipped, 1 deselected`.
- The remaining failure is another exact-phrase assertion in the existing VLM prompt test for stable hair/eye identity. The character identity instructions are aligned with the asserted phrase while retaining the current allowance for visibly varied hair styling.
- Re-run core smoke after this final wording alignment.


### Fifth CI result and follow-up (2026-11-24)
- Workflow run `45331996261`: compile passed; pytest again reported `398 passed, 1 failed, 2 skipped, 1 deselected`.
- The final assertion failure was case-sensitive: the test expects the stable-trait phrase in lowercase, while the prompt began the line with uppercase `Do`. The prompt now uses a lowercase phrase following a `Stable identity policy:` label.
- Re-run core smoke after this capitalization alignment.


## Session checkpoint / handoff (2026-12-05, standalone Android Debian PRoot APK)

### User scope
The user explicitly requested a new branch and a full Android APK for this repository, then pivoted from a Termux companion to a standalone Android APK that owns its Debian PRoot environment and does not require Termux. Target repository: `Bulldogshot10/lora-data-maker`. Target branch: `android/termux-companion` (branch name retained after the architecture pivot). The target ABI is arm64-v8a. The existing Python dataset pipeline remains the canonical backend.

### Architecture and changes prepared
- Added the Android Gradle application and a recursive Git submodule pin to `oonid/pr` commit `4ee28730225dddce0d942f84fbc2ad9431a68241`, using its Android PRoot engine and arm64 native libraries.
- Added a Kotlin/Compose application shell, app-private Debian prefix/home, native PRoot symlink setup, Debian bootstrap, backend source ZIP extraction, Python virtual environment, FastAPI/WebUI launch, foreground service lifecycle, log state, and cancellation of active PRoot commands.
- Added a WebView host for the existing WebUI, Android document-picker uploads, and download-to-Downloads integration.
- Added an Android HTTPS sign-in WebView with explicit cookie-transfer action. Cookies are sent to a local-only FastAPI endpoint authenticated by an app-private random token, then stored in host-scoped app-private files and imported into the Debian Playwright profile.
- Added a Debian Chromium adapter based on upstream Python Playwright, retaining the existing scraper interface and the project's Google/Bing/site scraper parsing.
- Added installation steps for Debian Chromium/Chromedriver, optional ONNX tagger/quality dependencies, and the pinned linux/arm64 Wireproxy v1.1.3 binary with SHA-256 verification.
- Added Python regression tests for Debian Chromium/session-cookie handling and the Android cookie-transfer endpoint; added an Android unit test for backend state.
- Added Android build documentation and a GitHub Actions workflow that will compile/test Python and build/test the debug APK.

### Feature inventory
**Implemented in source, not yet validated**
- Standalone arm64 Android app scaffold and PRoot engine dependency.
- Private Debian rootfs installation and Python/WebUI setup flow.
- Existing WebUI hosted inside Android WebView.
- Android file selection for WebUI uploads and ZIP export download.
- Headless Debian Chromium adapter for Playwright image search and website capture.
- Explicit HTTPS WebView cookie transfer to a private Debian browser profile.
- Optional checksum-pinned Wireproxy install.
- Android/Python tests and an APK CI workflow definition.

**Partial / not installed by default**
- Local `llama-cpp-python` GGUF VLM runtime is not built or installed by the APK bootstrap; Gemini and OpenAI-compatible API VLM routes remain in the Python backend.
- Optional ONNX/OpenCV installation is best-effort and may fail independently on a target Debian arm64/Python combination. The core backend should still remain usable.
- Authenticated website scraping uses a user-confirmed WebView cookie transfer rather than a full Chromium desktop profile. Sites that block embedded WebViews, require passkeys unavailable in WebView, or bind sessions to device fingerprints may reject it.

**Needs verification**
- Gradle build and Android unit tests.
- Python compile and full non-real-runtime test suite on the Android feature branch.
- GitHub Actions build artifact from this exact branch head.
- First install on a real arm64 Android device, Debian rootfs/bootstrap, foreground service survival, WebView/file picker/download.
- Full scrape → validate → clean → process → tag/caption → export → ZIP pipeline.
- ONNX tagger/quality runtime, Debian Chromium Google/Bing scraping, WebView login-cookie transfer, and Wireproxy routing on device.

**Not implemented**
- 32-bit ARM and x86 APK variants.
- Local llama.cpp VLM native build.
- A full interactive Linux Chromium window. Chromium runs headless; Android's WebView provides the human login UI.

### Important implementation notes
- PRoot is user-space Linux process/filesystem emulation under the Android app UID, not a hardware VM or a security boundary.
- The WebUI stays on loopback at `127.0.0.1:8787`; the app does not expose it on the LAN or start Android's global VPN.
- Android cookie seeds are plaintext in app-private storage with mode 0600 and a local expiry; the bridge requires an app-private token and HTTPS source URLs.
- First setup requires a network connection and several GB of free storage for Debian packages, Python dependencies, browser runtime, model caches, and datasets.
- The APK is arm64-v8a only.
- The PRoot engine's component licenses remain those of the pinned upstream repository; see `NOTICE` and the submodule license map.

### Validation actually performed
- Inspected the repository instructions, `goal.md`, README, architecture, CLI, Termux install/test docs, source, tests, and CI workflows before implementation.
- Inspected the pinned PRoot upstream implementation, engine build files, ProotHost/ProotLauncher, native library layout, bootstrap directory creation, and Gradle wrapper.
- Corrected source issues found by review: backend archive now includes README.md required by project metadata; MainActivity's foreground service calls/imports; SecureRandom import; PRoot bootstrap directory; Android cookie JSON contract; and cancellation between PRoot commands.
- No Gradle build, pytest run, GitHub Actions run, emulator run, or physical-device run has been executed yet. Do not claim that an APK has successfully built or that runtime features work until CI/device evidence is available.

### Next steps
1. Complete the branch tree/commit for the Android files, submodule gitlink, backend adapter, tests, docs, and this checkpoint.
2. Inspect GitHub Actions for the new branch commit. Fix failures from the actual logs, then rerun.
3. If CI passes, retrieve the exact APK artifact and report its link/size.
4. Install on a real arm64 Android device and execute the validation matrix above. Update this checkpoint with exact test/build/device results.


### Follow-up audit correction (2026-12-05)
- The Debian cookie seed now uses the root HTTPS origin for the same host, so a session captured on `/login` is also available when scraping a different path such as `/gallery`. A regression assertion covers the root-origin cookie URL.
- The Android build checkout now initializes only the top-level `android/vendor/proot-host` submodule. The upstream PRoot repository contains unrelated nested vendor submodules (including Samba, Bionic, and musl); its Android engine module builds from the checked-in native JNI libraries and PTY JNI CMake source, so those nested repositories are not required. Build docs match this non-recursive checkout.
- The setup UI now exposes a cancel action during Debian installation/startup.
- No Gradle/Python/device validation has completed yet. The first workflow attempt was cancelled by a follow-up push while still in checkout; validate the newest commit's Actions run.


### Python CI result and fix (2026-12-05, run 47508487539)
- Checkout of the pinned top-level PRoot submodule succeeded; Python dependency installation succeeded; `python -m compileall -q src tests` succeeded.
- Core pytest result: **411 passed, 3 failed, 2 skipped, 1 deselected**.
- Exact failures:
  1. `tests/test_debian_chromium.py::test_debian_chromium_applies_user_confirmed_webview_cookie_seed`: missing `json` import in the new browser adapter.
  2. `tests/test_debian_chromium.py::test_android_cookie_seed_path_is_scoped_to_https_hostname`: missing `re` import in the same module.
  3. `tests/test_playwright_site.py::test_site_scraper_reuses_browser_session_and_captures_cookies`: the production `PlaywrightSiteScraper` call did not pass `page_url` to `create_site_browser`, so the Android session seed could not be selected.
- Fixes prepared: import `json` and `re`; add optional `page_url` to the site-browser factory; pass the page URL through from the scraper; use the same-host cookie seed path for Debian Playwright.
- Gradle build and Android unit tests were skipped because the Python test step failed. No APK artifact or device test exists yet.

- Follow-up run `47508641516`: compile passed; pytest reported **413 passed, 1 failed, 2 skipped, 1 deselected**. The remaining failure was `test_android_cookie_seed_path_is_scoped_to_https_hostname`: the path helper accepted a URL containing embedded username/password. The helper now rejects URL credentials, matching the input policy on the Android login screen and the website scraper.


### Android SDK workflow correction (2026-12-05)
- Workflow run `47508743476` on `a547e8d5e22865b2722df006ab5d51807aa7b3d1`: Python compile and core test step passed; Java setup passed; Android SDK setup failed in `android-actions/setup-android@v3` while running `sdkmanager tools`, with the exact error `Warning: Failed to find package 'tools'`.
- The SDK action is updated to v4 and explicitly requests `platform-tools`, avoiding the removed legacy `tools` SDK package. Gradle build and Android tests have not yet run.

### Gradle and WebView audit follow-up (2026-12-05)
- Workflow run `47508977970` passed Python compile/core tests, Java, Android SDK, Gradle setup, and PRoot submodule verification, then failed during Gradle configuration at `android/app/build.gradle.kts:39`: AGP 9 rejects adding a `Provider<Directory>` directly via Android `SourceSet.assets.srcDir`. The app now passes the resolved generated asset directory as a `File`; the ZIP-producing task remains a `preBuild` dependency.
- Static UI review also found that `DisposableEffect(webView)` would dispose/destroy the WebView when the factory first assigns it, and BackHandler was keyed to a non-observable `canGoBack()` call. Changed disposal to a stable effect and added Compose state updated by `WebViewClient.onPageFinished`.
- The Android Gradle build has not passed yet; rerun after these fixes.

### Compose API-level metadata fix (2026-12-05)
- Workflow run `47509219809` passed Python compile/core tests, SDK setup, PRoot checkout and native library verification, but ` :app:checkDebugAarMetadata` failed because Compose BOM `2026.11.01` resolves Compose 1.13.0 artifacts requiring compile API **37.1**. The app still compiled against API 37.0.
- Updated the app module to the AGP minor API DSL `compileSdk { version = release(37) { minorApiLevel = 1 } }`; workflow SDK packages now explicitly include `platforms;android-37.1`, NDK 27.2.12479018 and CMake 3.22.1. Target SDK remains 35 and min SDK remains 28.
- Gradle compilation and APK packaging remain unverified until the next run.


### Kotlin compile corrections (2026-12-05, run 47509489819)
- Run #21 passed Python compile/core tests, Java/SDK/Gradle setup, PRoot submodule checkout, and native PRoot library verification, then failed at `:app:compileDebugKotlin`.
- Compiler diagnostics: shell variables `archive` and `binary` inside the Wireproxy raw string were interpreted as Kotlin interpolation; `EditText.singleLine` is unresolved; `lifecycleScope` was used on plain `android.app.Activity`; and teardown attempted to assign null to the non-null WebViewClient setter in both WebView surfaces.
- Fixes: escape shell dollar signs via `${'$'}` literals; convert the login screen to `ComponentActivity`; call `setSingleLine(true)`; remove null assignments to WebViewClient during teardown.
- The next CI run must confirm compilation, unit tests, and APK packaging. No successful APK artifact or on-device runtime test is claimed yet.


### Local GGUF VLM bootstrap parity (2026-12-05)
- Added a best-effort first-run install for the existing `caption-vlm` extra inside Debian: `build-essential`, `cmake`, `pkg-config`, `python3-dev`, `libopenblas-dev`, then `llama-cpp-python` with `GGML_BLAS=ON`, `GGML_BLAS_VENDOR=OpenBLAS`, and two parallel CMake jobs.
- The step logs a non-fatal message if compilation fails; deterministic captions, Gemini/OpenAI-compatible API captions, and the core dataset pipeline remain available. This does not prove local GGUF inference on device; a first-run ARM64 validation using an actual GGUF/mmproj pair is still needed.
- CI compile/test and APK build are being rerun after this bootstrap change.

### Android document-picker upload correction (2026-12-05)
- Run #23 on commit `0105898d4fea4cdad18a27ea0860ed62b525e5b4` passed the Python compile/core suite, Android unit tests, `:app:assembleDebug`, and artifact upload. The local GGUF VLM bootstrap is compiled into the app as a best-effort first-run step.
- Static audit found the main WebUI WebView explicitly disabled content-provider URL access even though Android's file picker returns `content://` URIs. The setting is now enabled only on the WebView restricted to the loopback-only local UI; filesystem file access remains disabled. This is required for image/GGUF/WireGuard file uploads through Android's document picker.
- Rebuild CI after this final WebView upload fix. No physical-device upload or first-boot test is claimed.


## Final validation update (2026-12-05, standalone Android APK)

### Final branch and build
- Source branch: `android/termux-companion`, APK source commit: `490bf15868b8a90c12c93c64514afb421f0fc619`.
- GitHub Actions run **47510937940** completed successfully: [Android APK build](https://github.com/Bulldogshot10/lora-data-maker/actions/runs/47510937940).
- Python validation: `python -m compileall -q src tests` passed; `pytest -q -m "not real_caption_runtime"` returned **414 passed, 2 skipped, 1 deselected, 2 warnings**.
- Android validation: `:app:testDebugUnitTest` passed; `:app:assembleDebug` passed; Gradle reported `BUILD SUCCESSFUL` (65 actionable tasks).
- Artifact: `lora-data-maker-android-arm64-debug`, GitHub artifact ID `15929102247`, archive SHA-256 `73612dc0ad537be38100480abc96cf711753d167f8deec8ced3aa35661ecbecb`, expires 2026-12-19.
- Extracted APK: **36,555,735 bytes**, SHA-256 `ccfd304e9305275884b4452595a5f895b8bd817a544f3ed1e5e72148b6085b61`. The ZIP verified successfully; APK signing block v2 is present. The package contains `libpr-cli.so`, `libproot.so`, `libproot-loader.so`, `libptyjni.so`, and the bundled Python backend ZIP.
- The final APK includes Debian PRoot, the existing Python backend, headless Debian Chromium/Playwright, the authenticated Android WebView cookie-transfer bridge, the userspace Wireproxy bootstrap, and best-effort CPU/OpenBLAS local GGUF VLM bootstrap.

### Remaining verification
- No physical Android device or emulator run was performed. First-boot Debian installation, app-private storage behavior, document-picker upload, Downloads export, live Google/Bing/website scraping, WireGuard route, ONNX inference, and local GGUF inference still require validation on an arm64 handset.
- The local `llama-cpp-python` CPU/OpenBLAS compile is deliberately best-effort. If it fails on the handset, the deterministic and Gemini/OpenAI-compatible API caption paths remain usable.
- The APK is a **debug** build for **arm64-v8a only**; a Play Store/release-signed build and other ABIs are not included.


## Session checkpoint / handoff (2026-12-05, Android launcher icon and main-branch feature access)

### Current task and scope
The user requested the supplied launcher icon, a visible Install All Core Engines action, and full access to the feature set in the repository's main branch from the standalone Android APK. Target repository: Bulldogshot10/lora-data-maker. Work target: existing android/native-core branch; no new branch was created.

### Findings
- GitHub compare confirms android/native-core is 55 commits ahead of main and 0 commits behind; the Python backend source already contains the main-branch feature implementation.
- The Android Gradle app bundles src/** and tools/** into the app-private Debian backend ZIP.
- Full Studio already launches the bundled main-branch WebUI on loopback in Android WebView. This is the feature-complete interface for advanced project settings, gallery curation, scraper controls/date filters/SafeSearch, WireGuard, WD14/JoyTag presets, deterministic/local/API VLM captions, model uploads, quality filters, crop/resize, Kohya export, and ZIP packaging.
- The native Compose screens are intentionally shorter workflows and do not duplicate every detailed WebUI form.

### Changes in this task
- android/app/src/main/res/mipmap-nodpi/ic_launcher_foreground.webp: replaced with the icon supplied in this conversation, resized for the launcher resource.
- WorkspaceScreens.kt: added an Overview quick action for Install All Core Engines, a direct Full Studio action, an installer action on the not-yet-installed Full Studio screen, and enabled Android picker-backed content:// access while keeping ordinary WebView filesystem access disabled.
- WorkspaceApp.kt: wired the Overview actions to the existing installer service and Full Studio route/start action.
- docs/ANDROID_APK.md: documented the full main-branch feature surface and the Android picker upload bridge.

### Feature inventory
Implemented in source; build/CI pending
- Supplied launcher artwork is wired to the existing adaptive launcher icon resource.
- Overview exposes Install All Core Engines without requiring navigation to Pipeline.
- Overview can navigate to and launch Full Studio directly.
- Full Studio retains the original main-branch WebUI, with access to the complete bundled Python workflow.
- WebView allows picker-provided content:// URIs for uploads while allowFileAccess remains disabled.

Partial / needs verification
- Native Compose screens remain streamlined entry points. The complete advanced configuration and gallery experience is provided by Full Studio's embedded main-branch WebUI rather than duplicated as native Compose forms.
- The new code has not yet passed a fresh Android CI build or physical-device test.
- First-install Debian bootstrap, file uploads for images/GGUF/WireGuard, ZIP downloads, live scraping, WireGuard routing, and model inference still need handset verification.

Not implemented / deferred
- A separate native Compose reimplementation of every main-branch WebUI control is not part of this change; Full Studio embeds the existing complete UI.
- Native NDK linkage of OpenCV/libvips/ONNX/llama.cpp adapters remains separate from the working Debian PRoot runtime.

### Validation
- Read AGENTS.md, agent.md, goal.md, docs/ANDROID_APK.md, the Android Compose screens, the Android service/runtime bootstrap, and the main-branch WebUI API/controls.
- Confirmed android/native-core contains all current main commits (compare status: ahead 55, behind 0).
- Existing branch CI run 47527020737 passed before this task. This does not validate the new changes.
- A local Git clone/build could not be started because this environment could not resolve github.com. No build/test pass is claimed for this change; a fresh GitHub Actions run must be inspected after commit.

### Next steps
1. Inspect the new android/native-core GitHub Actions run and its actual logs; require Python/native tests, Android unit tests, and :app:assembleDebug to pass before treating the APK build as validated.
2. Download the resulting APK artifact and verify the adaptive icon on a launcher.
3. Install on an arm64 Android handset; test fresh Install All, Full Studio startup, image/GGUF/WireGuard picker uploads, ZIP download, and scraper/pipeline actions.
4. Update this checkpoint with the exact CI run, artifact checksum, and device-test results.

## Session checkpoint / handoff (2026-12-06, Android core installer SIGSEGV)

### User report and exact evidence
The user uploaded install trace \`install-20261206-055939-261(1).jsonl\`. Install completed these stages successfully: native runtime preparation, existing Debian rootfs verification, Python backend extraction and import verification, Chromium/ChromiumDriver setup, and Playwright Chromium smoke test. Python dependency installation inside \`install-core-engines\` also completed successfully.
The exact failure:
\`\`\`
go: github.com/windtf/wireproxy@v1.1.2 requires go >= 1.26.0; switching to go1.26.11
/bin/bash: line 8: 4680 Segmentation fault GOBIN=/usr/local/bin go install github.com/windtf/wireproxy/cmd/wireproxy@v1.1.2
...
stage_failure stage=install-core-engines exit_code=139
Core engine installation failed with exit code 139.
\`\`\`
Exit 139 is consistent with SIGSEGV. The trace directly identifies the crashing process as \`go install\` after Go auto-selected/downloaded toolchain 1.26.11. The trace does not establish the deeper Go/PRoot runtime cause; do not invent one.

### Root-cause fix prepared
- Upstream WireProxy v1.1.2 publishes a prebuilt Linux ARM64 archive, so compiling it under Debian PRoot is unnecessary.
- Release asset: \`https://github.com/windtf/wireproxy/releases/download/v1.1.2/wireproxy_linux_arm64.tar.gz\`.
- SHA-256 from the GitHub release asset metadata: \`aa234db9ef0b2774cb04a79f391bd41c2ededd815fc1a1c720cfdc693c70898d\`.
- \`DebianRuntime.kt\`: remove \`golang-go\` from apt dependencies and replace \`go install\` with a pinned archive download, SHA-256 verification, executable discovery/installation to \`/usr/local/bin/wireproxy\`, and \`wireproxy --help\` smoke test. The installer still treats the WireProxy executable check as required before writing the overall engines-ready marker.
- \`docs/ANDROID_APK.md\`: document the prebuilt ARM64 release binary and checksum verification.

### Feature status
**Implemented in source; fresh CI and device validation pending**
- Core engine bootstrap no longer uses Go auto toolchain switching or compiles WireProxy under PRoot.
- WireProxy remains pinned at v1.1.2; its optional WireGuard proxy functionality remains available after the smoke test passes.
- The download is integrity-checked against the release asset SHA-256 before extraction.

**Needs verification**
- The prebuilt archive download/extraction, execution under the handset's Debian PRoot, and the full core-engine readiness marker still require a new physical-device install retry.
- No claim is made that the full engine bootstrap now passes on the user's phone solely because the source was changed.

### Validation
- Parsed the uploaded JSONL install trace and identified the exact last successful action and failing shell command.
- Confirmed via the upstream GitHub release API that WireProxy v1.1.2 publishes a Linux ARM64 archive with SHA-256 \`aa234db9ef0b2774cb04a79f391bd41c2ededd815fc1a1c720cfdc693c70898d\`.
- No handset install retry or fresh Android CI run has yet validated this change. Run the Android workflow and inspect its actual steps before reporting build success.

### Next steps
1. Run the \`android/native-core\` Android Native Core workflow on this change. Require Python/native tests, \`:app:testDebugUnitTest\`, and \`:app:assembleDebug\` to pass.
2. Download/install the new APK on the user's arm64 handset and retry Install All.
3. Confirm \`wireproxy --help\`, OpenCV/ONNX/llama.cpp smoke tests, and the \`.engines-ready\` marker all pass. Update this checkpoint with the exact install-trace result.
4. If installation still fails, use the new trace's last \`pty_output\` and \`stage_failure\` entries; do not conflate this prior Go crash with any later failure.


## Session checkpoint / handoff (2026-12-06, Kotlin interpolation fix after WireProxy installer patch)

### Build failure observed
GitHub Actions run #42, ID 47580433980, commit c1cbe628a8f1c75d8c8a196432a8ecaaa19f55b2, passed Python compile/tests and C++ DatasetManager tests but failed at Gradle task :app:compileDebugKotlin.
Exact diagnostic from job 145863628496:
\`Unresolved reference 'WIREPROXY_DIR'\`
Location: \`android/app/src/main/java/com/bulldogshot/loradatamaker/DebianRuntime.kt:192\`.
The failure was introduced by the previous patch: shell variables inside Kotlin's triple-quoted \`engineSetup\` string were left as raw \`$WIREPROXY_...\` templates, so the Kotlin compiler interpreted them as Kotlin interpolation.

### Fix in this update
- Escaped every WireProxy shell variable in the Kotlin raw string with Kotlin's literal-dollar form \`$WIREPROXY_...\`.
- Shell command semantics are preserved; only Kotlin interpolation is prevented.
- No installer behavior or WireProxy version/checksum changed.

### Validation
- Retrieved and inspected the full Android job log; exact failure confirmed at \`:app:compileDebugKotlin\`.
- Source-level check confirms no unescaped \`$WIREPROXY_...\` variables remain in \`engineSetup\`.
- Fresh Gradle/CI validation is pending; do not claim APK build success until \`:app:testDebugUnitTest\` and \`:app:assembleDebug\` complete successfully.

### Next steps
1. Inspect the new workflow run for this commit.
2. Verify Python/native tests and Android unit tests/APK assembly pass.
3. Download the ARM64 debug APK artifact and verify checksum/package.
4. Retry Install All on-device and confirm WireProxy, OpenCV, ONNX Runtime, llama.cpp and \`.engines-ready\`.


## Session checkpoint / handoff (2026-12-06, Android Debian readiness-marker false negative)

### Evidence from the user's latest install trace
- Debian rootfs installation and verification completed successfully.
- \`install-python-scraper\` completed with exit code 0; its output explicitly ends with \`Python scraper dependencies OK\`. Its script writes \`/opt/lora-data-maker/.scraper-ready\` after that import check.
- Chromium/Playwright installation completed with exit code 0; output explicitly includes \`Playwright Chromium smoke test passed\`.
- \`install-core-engines\` completed with exit code 0. WireProxy archive checksum passed, and OpenCV, NumPy, ONNX Runtime, llama-cpp-python, libvips, llama-cli, and llama-server version checks all passed.
- The exception stack points to \`BackendService.installScraperRuntime(BackendService.kt:157)\`, the final \`app.runtime.isReady()\` check, not to any failed installation stage.
- \`DebianRuntime.isReady()\` used Android-host \`File.isFile()\` on \`/opt/lora-data-maker/.venv/bin/python\`. Python venv executables on Debian are commonly symlinks to absolute guest paths such as \`/usr/bin/python3\`; resolving that absolute link from Android's host filesystem incorrectly tests \`/usr/bin/python3\` on Android instead of inside the Debian rootfs. The install trace has already proven the interpreter works inside Debian.

### Fix in this update
- Added \`pathEntryExistsWithoutFollowingLinks\`, based on \`Files.exists(path, LinkOption.NOFOLLOW_LINKS)\`, so Android checks for the guest symlink entry without resolving its target against the Android filesystem.
- Updated \`isReady()\` and \`isBrowserReady()\` to use that rootfs-entry check for executable paths while continuing to require regular readiness marker files.
- Added a final \`verify-installed-runtime\` stage that checks markers, executes Python imports, and smoke-tests WireProxy, libvips, and llama.cpp from inside Debian/PRoot.
- Changed the final service error to report each readiness predicate and selected rootfs path rather than mislabeling every failure as a missing Python marker.
- Added JVM tests for guest symlink entry handling and regular readiness marker handling.
- Documented the host-vs-guest symlink distinction and final verification stage.

### Validation
- The full user-provided JSONL trace was parsed (4,117 events); all install stage results and the exception stack were inspected.
- This is a source-level diagnosis supported by the trace and the exact failing predicate. The symlink target itself cannot be inspected on the user's phone from the trace file alone.
- JVM tests, Gradle compilation, APK assembly, and on-device Install All retry must pass before declaring the issue resolved. No passing result is claimed yet.

### Next steps
1. Run the Android Native Core workflow on this commit and inspect Python/native tests, \`:app:testDebugUnitTest\`, and \`:app:assembleDebug\`.
2. Confirm the new \`verify-installed-runtime\` stage appears in the next device trace and ends in \`stage_success\`.
3. Confirm installer reaches \`installer_ready\` and writes \`.engines-ready\`; then test Full Studio and one scraper launch.


## Session checkpoint / handoff (2026-12-06, full Android end-to-end audit and hardening)

### Scope and baseline
- Audited branch \`android/native-core\` at base commit \`d490b491b4bfa3368542a549ac53b75c5a64b85a\`; no branch switch or reset.
- Read repo instructions, Android app/service/runtime, Compose navigation and WebView, native C++/JNI Dataset Manager, Python worker, build configuration, CI workflow, and Android architecture documentation.
- Compared Android branch against \`main\`: Android branch already contains all \`main\` commits; Python WebUI/backend is bundled and exposed in Full Studio.
- CI run #44 at base commit \`d490b49\` was green: Python tests, host C++ DatasetManager tests, Android NDK build, app JVM tests, and ARM64 debug APK assembly.
- The user-provided trace \`DOC-20261206-WA0000.bin\` (4,117 events, timestamp 2026-12-06 06:42:48 WIB) came from the pre-\`d490b49\` APK commit \`1b0c44e\`. It shows first-time Debian install, Python scraper install, Chromium/Playwright smoke test, and core engine install all succeeded; the final old generic readiness exception came from \`BackendService.kt\` before the symlink readiness patch was present in the installed APK. That trace is not a test of the #44 build.

### Confirmed audit findings and patches in this update
- **Scraper staging leak on error/cancel:** \`runScraper\` cleaned its private Debian job directory only on success. Cleanup moved to \`finally\`, so completed, failed, and cancelled jobs all attempt cleanup; cleanup failures are logged without masking the original job result.
- **Repeated Chromium install:** installer previously ran apt install + Playwright smoke test on every Install All retry. It now performs a guest-side Chromium/ChromeDriver/Playwright verification first, adopts a working installation, and installs/repairs packages only if verification fails.
- **Stale engine readiness marker:** installer previously trusted \`.engines-ready\` without checking the executables/imports. It now verifies Python OpenCV/NumPy/ONNX/llama-cpp, WireProxy, libvips, and llama.cpp inside Debian before reusing the marker; failed checks clear the marker and enter the repair path.
- **Fresh-install Python trace noise:** installer previously attempted the Python verification command even when \`.venv/bin/python\` did not exist, recording an expected exit 127. It now skips that probe when the venv path entry is absent and records \`stage_skipped\`; if a guest Python entry exists, it verifies imports and only then writes \`.scraper-ready\`. A failed venv is removed before recreating it.
- **WebView origin not pinned to exact endpoint:** navigation/download handling previously accepted any localhost/127.0.0.1 port. It now accepts only \`http://127.0.0.1:8787\` with no URL credentials. New JVM tests cover accepted and rejected origins.
- **WebView reconnect/lifecycle:** \`pageLoaded\` could survive a stop/restart because it was \`rememberSaveable\`; the reload loop now resets it on each server-state transition and the AndroidView \`onRelease\` stops/destroys the WebView and clears pending picker callbacks.
- **Service teardown:** explicitly closes/cancels the WebUI process/session when Android destroys the foreground service.
- **Runtime status after failure/cancel:** failure/cancellation status now preserves \`engineReady\` independently of the complete runtime flag.
- **C++ signed-char warnings:** changed byte conversion loops to convert each \`char\` explicitly to \`unsigned char\`; byte semantics are unchanged.
- **CI signing visibility:** added a step to print the APK certificate SHA-256 fingerprint into logs and the run summary.
- Updated Android documentation and this checkpoint.

### Critical release/update finding — no safe key migration yet
- Extracted and inspected APK signing blocks (v2) from previous CI artifacts.
- Run #43 artifact \`15959801150\` (commit \`1b0c44e\`, likely the APK that produced the user's 06:42 trace) has signer certificate SHA-256 \`0bc9802952f4e1fe24b6983ba3349c4c21d9a5f2052ce4f11983600e8dc03a98\`.
- Run #44 artifact \`15961981828\` (commit \`d490b49\`) has signer certificate SHA-256 \`73b0de7d485315e8fcac91054b395b5c398a2b90456ee648039375e26513b8ef\`.
- Earlier CI artifacts also had different fingerprints: run #41 \`15936870217\` = \`fbdf29599e9a0ee210930b160e547989d1393d3553898d6c1b6ffc67ba74e4bc\`; artifact \`15929102247\` = \`93ee03a807a6cab54b5c1cc0edb08622f45d4e618253cf31ad95288ebb967a51\`.
- The current workflow builds debug APKs with a runner-local debug keystore that changes between fresh GitHub-hosted runners. Android will reject an APK whose signer certificate differs from the installed package. The private key for run #43 is not present in the repo or artifact and cannot be reconstructed from its public APK certificate. **Do not tell the user to uninstall or overwrite their installed build to install a different CI artifact; app-private Debian/data would be lost.**
- The new workflow fingerprint step surfaces the identity. A stable future update channel still needs a persistent signing keystore stored as a GitHub Actions secret. This patch does not create or migrate that private signing key.

### Validation to run for this audit commit
- Python compile/tests and host C++ native tests.
- Android Kotlin unit tests including \`StudioOriginTest\`, \`:core-native:externalNativeBuildDebug\`, and \`:app:assembleDebug\`.
- Inspect complete logs, artifact existence, APK SHA-256, and signer fingerprint.
- CI cannot verify real PRoot re-use, browser smoke, service cancellation cleanup, WebView downloads, or on-device upgrade signatures. Physical handset verification remains required. Do not claim the user's runtime issue is resolved from APK build alone.

### Further review items / not yet proven
- Physical handset rootfs layout when both legacy and OCI Debian rootfs directories coexist; new user trace points to the OCI layout, but does not prove whether a stale legacy rootfs also exists.
- A stable signing key and safe one-time migration from the installed run #43 APK.
- WebView authentication/cookie bridge behavior, document-picker upload for GGUF/WireGuard, ZIP download through DownloadManager, live browser scraping, WireGuard routing, and actual inference.
- Native C++ Processing/AI modules still report adapter slots pending; full feature workflows remain routed through the Python Debian runtime and Full Studio.

### Next steps
1. Inspect audit commit's CI jobs and actual Gradle logs.
2. Confirm APK artifact and certificate fingerprint are captured.
3. Before asking the user to install any new artifact, settle a stable signing/migration plan. Never recommend uninstalling the currently installed app.
4. Ask the user to retry only when the new signed APK can be installed without losing app data, or provide a tested data-export/import migration plan.
5. Add any additional findings from new CI logs or handset trace to this checkpoint.


## Session checkpoint / handoff (2026-12-06, wait for scraper PTY reap before deleting staging)

### Additional lifecycle race found during full audit
- The bundled PRoot submodule's \`ProotLauncher.Session.close()\` closes the PTY master and returns; a separate daemon reaper thread calls \`waitPidBlocking(pid)\` and updates \`exitCode\` asynchronously.
- The app's initial audit patch moved scraper staging cleanup to \`finally\`, but it closed the session and immediately deleted the staging directory. On cancellation/error that could race the still-exiting worker and delete files while it was finishing a write.
- This finding is based on direct inspection of the pinned PRoot submodule source at commit \`4ee28730225dddce0d942f84fbc2ad9431a68241\`.

### Fix in this update
- Added \`closeSessionAndAwaitExit\` in \`BackendService\`, running under \`NonCancellable\` so cancellation cannot interrupt child-exit waiting.
- It closes the PTY, then waits up to 10 seconds for the session reaper to set \`exitCode\`.
- Scraper staging is deleted only after the child has exited/reaped. If the timeout expires, the staging directory is preserved and a warning is logged, avoiding deletion while a worker may still write.
- Updated Android documentation and this checkpoint.

### Validation
- This is source-level lifecycle hardening. No physical cancellation stress test has been run on a handset yet.
- Fresh CI must pass Kotlin compilation, unit tests, native build, and APK assembly before claiming build validation. A physical cancel-during-download test remains required.

### Next steps
1. Inspect the current run #45 CI for commit \`af0cb18\`.
2. Inspect the new CI run triggered by this commit, including APK signer report and artifact.
3. Perform a device test that cancels an active scraper; verify PTY exit/reap is observed before staging deletion.
4. Preserve the existing installed APK/data until a signing-compatible update or backup/migration path exists.


## Session checkpoint / handoff (2026-12-06, CI signer fingerprint parser correction)

### Run #45 result
- Workflow run \`47590308648\` for commit \`af0cb188707795952141d28e4bff468a5f81a0de\` completed Gradle successfully:
  - \`:core-native:externalNativeBuildDebug\` passed.
  - \`:app:compileDebugKotlin\` passed.
  - \`:app:testDebugUnitTest\` passed, including the new \`StudioOriginTest\`.
  - \`:app:assembleDebug\` passed; log ended \`BUILD SUCCESSFUL\`.
- The overall job failed only in the post-build **Report APK signing certificate** step. The step's sed parser expected \`Signer #1 certificate SHA-256 digest\`, but the actual apksigner output is \`V2 Signer: certificate SHA-256 digest\`.
- The APK from that run was therefore not uploaded. Observed signer fingerprint in the log: \`6bceac7a0bedc29724128628bfa8c2025f2d0aeda83dad8c9c768d185728c476\`.

### Fix in this update
- Changed the CI parser to extract the exact \`V2 Signer: certificate SHA-256 digest:\` line using awk.
- No APK source/build behavior changed.

### Next steps
1. Inspect the new workflow run: require all Android build/test steps, signer report, and APK artifact upload to succeed.
2. Record the signer SHA-256 for that artifact.
3. Do not recommend installing it over the current user APK while the signing fingerprint differs; plan stable signing/migration first.


## Session checkpoint / handoff (2026-12-06, remove stale Python package files and fingerprint dependency spec)

### Confirmed update conflict
- Gradle bundles the current \`src/**\` and \`tools/**\` files into \`lora-data-maker.zip\`.
- \`extractBackendArchive()\` previously overlaid those files on the existing Debian source tree. It did not remove modules deleted/renamed in a new APK, so stale Python files could remain importable across app updates.
- The engine marker was independent of the dependency declaration in \`pyproject.toml\`; a future optional-dependency change could reuse an older environment if the small smoke-test imports still passed.

### Fix in this update
- Extraction now removes only \`src/lora_data_maker\` and \`tools\` before unpacking the APK's app-managed source. It preserves editable metadata in \`src/lora_data_maker.egg-info\`, \`.venv\`, engine runtimes, user datasets, and other app data.
- After unpack, it requires \`src/lora_data_maker/__init__.py\`, \`tools/android_scraper_worker.py\`, and \`pyproject.toml\` to exist.
- Core engine install records the SHA-256 fingerprint of \`pyproject.toml\` at \`.engine-deps-sha256\` only after pip install and \`pip check\`.
- Existing engine reuse checks the fingerprint when present, executes \`pip check\`, validates the required optional Python modules, and backfills the fingerprint for earlier healthy environments where it is absent.
- A changed dependency declaration or missing optional module routes the installer through core dependency repair instead of trusting the old readiness marker.

### Compatibility evidence
- The Android trace-producing commit \`1b0c44e\`, audit commit \`af0cb18\`, and current base \`f03844b\` all have the same \`pyproject.toml\` blob SHA: \`87b9c642f4a31e576b9925219be18079c6d91ab7\`. Thus the legacy no-fingerprint installation observed in the user's trace was built from the same dependency declaration; after the comprehensive module checks pass, the marker can be safely backfilled without forcing an unnecessary llama.cpp rebuild.

### Validation
- Source-level checks confirm all shell variables in the Kotlin raw strings are escaped and the archive validation anchors are present.
- CI compilation/tests/APK build for this commit remain pending. No on-device extraction/update test is claimed.

### Next steps
1. Inspect the current workflow run #47, including the signer report and artifact upload.
2. Inspect the new CI run for this commit and fix any actual compiler/test failure.
3. On a handset, validate backend update extraction, engine dependency fingerprint backfill, subsequent no-download reuse, and Full Studio.
4. Do not ask the user to uninstall the existing APK; signing migration remains a separate data-preservation requirement.


## Session checkpoint / handoff (2026-12-06, correct Kotlin raw-string dollar escaping in engine dependency checks)

- The dependency fingerprint patch added shell command substitutions and shell variables inside Kotlin triple-quoted strings.
- Source inspection caught that several new lines used a backslash-prefixed Kotlin literal-dollar expression. In Kotlin raw strings the backslash does not escape dollar interpolation; it would add a literal backslash to the guest shell script and prevent the intended command substitution or variable expansion.
- This is a source bug even though Gradle compilation can still pass. Do not use artifacts from runs #47 or #48 as the final runtime patch; neither contains this follow-up correction.

### Fix
- Replaced every backslash-prefixed literal-dollar template in DebianRuntime.kt with the correct Kotlin literal-dollar expression, without the backslash.
- Confirmed no backslash-prefixed templates remain and that the source still contains literal-dollar templates for guest shell variables.

### Validation
- This is source-level correction only. A new Android CI run must compile, test, assemble, report signer, and upload before a new APK is considered usable.


## Session checkpoint / handoff (2026-12-06, serialize PRoot service actions until process exit)

- Full Studio and global Stop previously nulled job/session references immediately after cancel/close. `Job.isActive` becomes false on cancellation request, before the coroutine `finally` finishes and before the PRoot child is necessarily reaped.
- Dataset pipeline and WebUI finalizers previously released PTY handles without awaiting the reaper. That could allow a new Install/Pipeline/Scrape to overlap the tail of a cancelled guest process.

### Fix in this update
- Start actions now use a shared in-flight guard that checks both incomplete jobs and retained PRoot session handles.
- Stop actions request cancellation and PTY close but keep references until their finalizers see process exit.
- Full Studio and dataset pipeline wait for PTY exit/reap before releasing their command slots.
- Scraper, pipeline and WebUI sessions that exceed the 10-second wait remain referenced and block new PRoot operations; a monitor clears them only after the reaper reports exit. Scraper staging is deleted only after the child exit is confirmed.
- Foreground service shutdown is centralized and occurs only when all jobs are complete and no guest session remains.

### Validation
- Source-level concurrency hardening. New CI must pass Python/native tests, app JVM tests, NDK build, APK assembly, signer report and artifact upload. Physical handset stop/restart and cancel-during-download stress tests remain required.


## Session checkpoint / handoff (2026-12-06, test and serialize runtime start guard)

- Added a pure `shouldBlockRuntimeOperation` predicate and JVM regression tests for three states: cancellation requested but job incomplete; coroutine complete but guest PTY unreaped; and fully idle.
- Marked `BackendService.onStartCommand` synchronized so a concurrent finalizer calling `stopServiceIfIdle` cannot race between the idle check and a new start request.
- The actual guard still checks `Job.isCompleted`, not `isActive`, plus retained WebUI/scraper session handles.

### Validation
- Run #50 initially failed before Kotlin compilation because Gradle could not resolve Kotlin Gradle plugin `2.4.21`; the same commit series with the same plugin version passed in run #49. The Android job is being retried to distinguish a transient repository/network resolution failure from a persistent configuration issue.
- This new test/synchronization patch requires its own fresh CI run before being considered validated.


## Session checkpoint / handoff (2026-12-06, end-to-end Android/native dataset concurrency and UI-state fixes)

### Confirmed issues
- Kotlin calls native repository methods from `Dispatchers.IO`; `DatasetManager` had no mutex even though listing, creation, and image import access shared directories and `images.jsonl`.
- Dataset create/import actions remained enabled while scraper, dataset pipeline, or Full Studio could be using the same app-private workspace.
- `WorkspaceViewModel.importImages()` could leave `importingDatasetId` stuck forever when image import succeeded but the subsequent `listDatasets()` refresh threw inside the original `Result.onSuccess` callback.
- The current Android branch does not wire the previously documented website-login WebView/cookie transfer into the APK. The Python endpoint and cookie-seed reader remain, but the Android UI, per-install token, and POST caller are absent.

### Patch prepared
- Added a mutex to `DatasetManager` around list/create/import and a multithreaded regression with concurrent imports and reads; the test expects all 33 image files and all 33 JSONL rows to survive.
- Added `-pthread` to the host C++ test compile command.
- Dataset UI create/import controls now pause while the PRoot runtime or Full Studio is active; the picker result checks the state again before starting import.
- Refactored `WorkspaceViewModel.importImages()` so refresh failure after a successful import clears the spinner and reports that images were imported but the list refresh failed. Cancellation also clears the state and propagates.
- Documented the missing Android website-login/cookie transfer path explicitly as unavailable.

### Validation status
- Baseline before this patch: run #51 (`47591970499`, head `3a800fa0f78434984ae2ec6dfae5fc11a3189ace`) succeeded. Python tests: **422 passed, 2 skipped, 1 deselected**. Native DatasetManager test passed. NDK external build, Android unit tests, APK assembly, signer report, and artifact upload passed.
- Baseline APK artifact ID: `15962749653`. APK V2 certificate SHA-256: `63403e21e955b1199235df8e8f32172618e6bef8dc3318c5214bac161e8c61fa`.
- The concurrency/import-state patch has not yet been committed or run through CI at the time of this checkpoint. Do not mark it validated until a fresh CI run passes.
- Physical-device verification remains outstanding for installer reuse, runtime cancellation/restart, scrape/import, Full Studio, file picker uploads/downloads, WireGuard, and actual inference.

### Next steps
1. Commit the prepared blobs as a single commit on the existing `android/native-core` branch using an expected-HEAD lease.
2. Inspect the fresh CI run logs; require Python tests, concurrent native test, NDK build, app unit tests, APK assemble, signer report, and artifact upload to pass.
3. Keep Android website-login/cookie transfer marked not implemented until the app-side UI/token/transfer flow is restored and device-tested.
4. Do not uninstall or clear app data to work around debug certificate mismatch.


## Session checkpoint / handoff (2026-12-06, retain installer process slot until PTY child is reaped)

### Additional lifecycle defect found
- The pinned PRoot engine's `Session.close()` closes/wakes the PTY and its independent reaper thread sets `exitCode` asynchronously. Its instrumentation tests confirm that close wakes blocked readers/writers and the child is eventually reaped.
- Installer commands run through `DebianRuntime.runCommand()`, which previously cleared `activeCommand` in `finally` immediately after `session.close()`. On cancellation this could happen before `exitCode` was set. The service start guard tracked the coroutine but not that installer-owned PTY, so a second runtime operation could begin while the old guest process was still exiting.

### Fix prepared
- `runCommand()` now closes the PTY and waits up to 10 seconds for the reaper before releasing the command slot. If the child remains alive, the command handle is retained.
- Exposed `pendingCommandSession()` / `hasPendingCommand()` so BackendService includes an unreaped installer command in its start guard.
- Installer finalization registers a session-exit monitor and only releases the handle after `exitCode` is set.
- Extended the runtime operation guard unit test to cover a canceled installer coroutine whose PRoot child is still unreaped.

### Validation
- PRoot engine source is pinned at `oonid/pr` commit `4ee28730225dddce0d942f84fbc2ad9431a68241`. Its `Session.close()` implementation wakes in-flight I/O and an independent waitpid thread records child exit. Upstream Android instrumentation tests cover closing blocked readers/writers and verifying the child is reaped.
- The lifecycle patch and regression test still require a fresh Android CI run. Device stress testing of cancel-during-`apt`/`pip` and immediate restart remains outstanding.


## Session checkpoint / handoff (2026-12-06, backend bundle freshness and runtime operation UI gate)

### Additional end-to-end defects confirmed
- LoraDataMakerApplication.onCreate() used readiness markers only. The installer fingerprinted pyproject.toml when Install All was run, but the app did not compare the previously extracted backend with the new APK's lora-data-maker.zip at startup. After an APK update, changed Python modules could remain stale while the UI still showed READY until the user manually ran Install All.
- Even after dependency fingerprinting, the app should reject a READY state when the currently installed pyproject.toml differs from the saved engine dependency hash.
- In the brief interval after cancellation/error changes the visible phase to Ready/Failed but before PRoot child reaping, service-side operation rejection was correct but some Compose buttons could still appear active.

### Patch prepared
- Added an exact SHA-256 fingerprint for the packaged backend ZIP. The Gradle ZIP task fixes entry order and timestamps for deterministic archives.
- The installer invalidates the old backend fingerprint before replacing managed source trees, validates required entry points, then atomically publishes the new bundle fingerprint.
- isEngineReady() now requires both .engines-ready and an exact pyproject.toml dependency hash match. It also verifies the extracted backend ZIP fingerprint against the asset packaged in this APK.
- isReady() now depends on that complete engine/backend freshness result. A changed APK bundle cannot silently reuse stale Python source; it reports the runtime as needing Install All/repair.
- Added JVM tests for matching/mismatching/missing/symlinked fingerprint markers.
- Added BackendStatus.runtimeOperationPending; the service sets it after foreground start is accepted and clears it only after no job/session/installer PTY remains. Compose Overview, Datasets, Scraper, Pipeline and Full Studio actions use this flag. Pipeline also requires runtimeReady, not only the core-engine marker.
- BackendState.initialize() preserves a pending operation state instead of replacing it during reinitialization.
- The previous audit patches in the same final batch cover native DatasetManager locking/concurrent import regression, dataset-edit pause during active PRoot sessions, import spinner recovery, and installer PTY process reaping.

### Validation baseline
- Parent commit 32024380953ac447b837c0b55810a01e9d28c9c8 completed CI run #53 (47600669496) with SUCCESS.
- Python suite: 422 passed, 2 skipped, 1 deselected. Native concurrent DatasetManager test: passed. Android job: :core-native:externalNativeBuildDebug, :app:testDebugUnitTest, and :app:assembleDebug passed. APK signer report and artifact upload passed.
- Parent APK artifact ID 15966552612; artifact ZIP SHA-256 7b76e970d3b116ba727ef41a1bbc6d022e2e3d7358e3810d693490dc7f152a7c; certificate SHA-256 d45d7926f051416b1b9f7909773ec3f043605572fe3e0283552db8542f159d98.
- The fingerprint and pending-UI patches prepared after #53 still need their own fresh CI build/test run. Do not attribute #53 to those later changes.
- Physical arm64 device testing remains outstanding, including APK upgrade detection, Install All/repair, cancellation and immediate restart, scrape/import, pipeline, Full Studio, WebView uploads/downloads, WireGuard, and real model inference.

### Next steps
1. Commit the full staged audit changes to the existing android/native-core branch using an expected-HEAD lease.
2. Inspect the new CI run logs end-to-end; require Python/native tests, Android unit tests, NDK build, APK assembly, signer report, and artifact upload to pass.
3. Validate runtime fingerprint repair and PTY cancellation/reap on a physical handset before marking device behavior complete.
4. Keep website-login cookie transfer marked unavailable until the Android login/token/POST flow is implemented and tested.


## Session checkpoint / handoff (2026-12-06, final BackendState and Compose pending-state consistency correction)

- Final source review found that BackendService had been updated to call setRuntimeOperationPending(), and BackendState.initialize() referenced runtimeOperationPending, but the field/setter had been dropped from the final BackendState merge. That would have failed Android compilation and left the operation-state contract incomplete. The corrected BackendStatus now declares the Boolean field and BackendState provides its StateFlow update setter.
- Completed UI gating for Overview installer and Full Studio navigation, Dataset create/import, Scraper launch/retry, Pipeline controls, and Full Studio start/install. The screens now use the same runtimeOperationPending value as the foreground service. Full Studio, Scraper, and Datasets also display an explicit shutdown-in-progress message.
- This correction is committed separately and requires CI validation. Do not use the parent run #54 as validation for this follow-up.
