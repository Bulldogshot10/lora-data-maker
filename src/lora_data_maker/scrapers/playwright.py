from __future__ import annotations

import html
import json
import os
import re
import socket
import threading
import time
from datetime import date
from pathlib import Path
from html.parser import HTMLParser
from typing import Iterator
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from .base import ImageResult, Scraper, ScraperCancelledError, ScraperError
from .existing_chromium import ExistingChromium



class _BingResultParser(HTMLParser):
    """Extract Bing image metadata from individual cards in the main result grid."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.payloads: list[str] = []
        self._fallback_payloads: list[str] = []
        self._element_stack: list[tuple[str, bool, bool]] = []
        self._result_container_depth = 0
        self._has_result_container = False
        self._card_stack: list[dict[str, object]] = []
        self.result_cards: list[dict[str, object]] = []
        self._card_order = 0

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        tag = tag.lower()
        attr_map = {
            key.lower(): value
            for key, value in attrs
            if value is not None
        }
        classes = attr_map.get("class", "").split()
        is_result_container = (
            "dgControl_list" in classes
            or attr_map.get("id") == "mmComponent_images_2"
        )
        if is_result_container:
            self._has_result_container = True
            self._result_container_depth += 1

        is_result_card = tag == "li" and self._result_container_depth > 0
        self._element_stack.append((tag, is_result_container, is_result_card))

        if is_result_card:
            self._card_order += 1
            self._card_stack.append(
                {"payload": None, "text": [], "order": self._card_order}
            )

        if self._card_stack and self._result_container_depth:
            parts = self._card_stack[-1]["text"]
            if isinstance(parts, list):
                for key in ("title", "alt", "aria-label"):
                    value = attr_map.get(key)
                    if value:
                        parts.append(value)

        if tag != "a":
            return

        payload = attr_map.get("m")
        if not payload:
            return
        if "iusc" not in classes:
            # Bing occasionally changes result-card classes while keeping its
            # structured metadata attribute. Accept only image-shaped payloads.
            try:
                data = json.loads(html.unescape(payload))
            except (TypeError, ValueError):
                return
            if not isinstance(data, dict) or not any(
                isinstance(data.get(key), str)
                for key in ("murl", "turl", "thumbnail")
            ):
                return

        if self._result_container_depth:
            self.payloads.append(payload)
            if self._card_stack:
                self._card_stack[-1]["payload"] = payload
        else:
            # Legacy fallback is kept for the URL-only helper's lightweight
            # fixtures. The actual scraper consumes result_cards only.
            self._fallback_payloads.append(payload)

    def handle_data(self, data: str) -> None:
        if self._card_stack and self._result_container_depth and data.strip():
            parts = self._card_stack[-1]["text"]
            if isinstance(parts, list):
                parts.append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        for index in range(len(self._element_stack) - 1, -1, -1):
            if self._element_stack[index][0] != tag:
                continue
            removed = self._element_stack[index:]
            self._result_container_depth -= sum(
                1 for _, is_container, _ in removed if is_container
            )
            card_count = sum(1 for _, _, is_card in removed if is_card)
            del self._element_stack[index:]

            for _ in range(card_count):
                if not self._card_stack:
                    break
                card = self._card_stack.pop()
                payload = card.get("payload")
                if isinstance(payload, str) and payload:
                    raw_text = card.get("text")
                    text = " ".join(raw_text) if isinstance(raw_text, list) else ""
                    self.result_cards.append(
                        {
                            "payload": payload,
                            "text": text,
                            "order": card.get("order", 0),
                        }
                    )
            break

    @property
    def result_payloads(self) -> list[str]:
        if self._has_result_container:
            return self.payloads
        return self._fallback_payloads

    def ordered_result_cards(self) -> list[dict[str, object]]:
        if self.result_cards:
            return sorted(
                self.result_cards,
                key=lambda item: int(item.get("order", 0)),
            )

        # Bing sometimes changes the surrounding grid/card markup while keeping
        # the stable a.iusc metadata attribute. Fall back to those URLs, but
        # let the title/description relevance filter decide which ones survive.
        raw_payloads = (
            self.payloads
            if self._has_result_container
            else self._fallback_payloads
        )
        return [
            {"payload": payload, "text": "", "order": index}
            for index, payload in enumerate(raw_payloads, start=1)
        ]

class PlaywrightImagesScraper(Scraper):
    """Image-search scraper driven by Termux-native Chromium through Playwright.

    The Termux-specific Playwright implementation controls the native Chromium
    package through CDP, so no glibc Playwright browser binary is downloaded.
    """

    PROVIDERS = ("bing", "google")
    BING_URL = "https://www.bing.com/images/search"
    GOOGLE_URL = "https://www.google.com/search"
    GOOGLE_IMAGES_URL = "https://www.google.com/search?udm=2"

    def __init__(
        self,
        *,
        provider: str = "bing",
        timeout: float = 20.0,
        retries: int = 2,
        delay: float = 1.0,
        max_scrolls: int = 30,
        date_from: str | None = None,
        date_to: str | None = None,
        proxy_url: str | None = None,
        safe_search: bool = False,
    ) -> None:
        if provider not in self.PROVIDERS:
            raise ValueError(
                f"unknown Playwright provider {provider!r}; "
                f"expected one of {', '.join(self.PROVIDERS)}"
            )
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if retries < 0:
            raise ValueError("retries cannot be negative")
        if delay < 0:
            raise ValueError("delay cannot be negative")
        if max_scrolls <= 0:
            raise ValueError("max_scrolls must be greater than zero")

        if not isinstance(safe_search, bool):
            raise ValueError("safe_search must be a boolean")

        self.provider = provider
        self.proxy_url = proxy_url
        self.cancel_event: threading.Event | None = None
        self.safe_search = safe_search
        self.timeout = timeout
        self.retries = retries
        self.delay = delay
        self.max_scrolls = max_scrolls
        self.date_from, self.date_to = self._normalize_date_range(date_from, date_to)
        self.cookies: list[dict[str, object]] = []
        self.browser_user_agent: str | None = None

    def search(self, query: str, *, limit: int) -> Iterator[ImageResult]:
        if not query.strip():
            raise ScraperError("Playwright image-search query cannot be empty")
        if limit <= 0:
            return

        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                results = self._search_once(query, limit)
                if results:
                    for result in results:
                        yield result
                    return
                url_kind = (
                    "original or fallback thumbnail"
                    if self.provider == "google"
                    else "original"
                )
                raise ScraperError(
                    f"Playwright {self.provider} image search returned no "
                    f"parseable {url_kind} image URLs"
                )
            except ScraperCancelledError:
                raise
            except ScraperError as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                print(
                    f"scrape: playwright provider={self.provider} "
                    f"retry={attempt + 1}/{self.retries}: {exc}",
                    flush=True,
                )
                time.sleep(min(max(self.delay, 0.25) * (2**attempt), 15.0))

        raise ScraperError(
            f"Playwright {self.provider} search failed after "
            f"{self.retries + 1} attempts: {last_error}"
        ) from last_error

    @staticmethod
    def _headless_requested() -> bool:
        """Headless defaults to true on ordinary Linux without a display, visible on Termux."""
        value = os.environ.get("LORA_DATA_MAKER_HEADLESS", "").strip().lower()
        if value:
            if value in {"1", "true", "yes", "on"}:
                return True
            if value in {"0", "false", "no", "off"}:
                return False
        is_termux = bool(os.environ.get("TERMUX_VERSION")) or (
            "/data/data/com.termux/files/" in os.environ.get("PREFIX", "")
        )
        return not is_termux and not bool(os.environ.get("DISPLAY", "").strip())

    @staticmethod
    def _data_home() -> Path:
        data_home = os.environ.get("XDG_DATA_HOME", "").strip()
        return (
            Path(data_home).expanduser()
            if data_home
            else Path.home() / ".local" / "share"
        )

    def _create_browser(self, initial_url: str | None = None):
        from .existing_chromium import ExistingChromium

        headless = self._headless_requested()
        executable = os.environ.get("CHROME_EXECUTABLE", "").strip() or None

        browser_runtime = os.environ.get("LORA_DATA_MAKER_BROWSER_RUNTIME", "").strip().lower()
        if browser_runtime in {"playwright", "debian"}:
            from .debian_chromium import DebianChromium

            if self.proxy_url:
                profile = (
                    self._data_home()
                    / "lora-data-maker"
                    / f"playwright-{self.provider}-wireguard-profile"
                )
            elif self.provider == "google":
                configured = os.environ.get("CHROME_USER_DATA_DIR", "").strip()
                profile = (
                    Path(configured).expanduser()
                    if configured
                    else self._data_home() / "lora-data-maker" / "google-profile"
                )
            else:
                configured = os.environ.get("CHROME_BING_USER_DATA_DIR", "").strip()
                profile = (
                    Path(configured).expanduser()
                    if configured
                    else self._data_home() / "lora-data-maker" / "bing-profile"
                )
            try:
                return DebianChromium(
                    user_data_dir=profile,
                    timeout=self.timeout,
                    executable=executable or "/usr/bin/chromium",
                    initial_url=initial_url or (
                        self.GOOGLE_IMAGES_URL
                        if self.provider == "google"
                        else self.BING_URL
                    ),
                    proxy_server=self.proxy_url,
                    headless=headless,
                )
            except ValueError as exc:
                raise ScraperError(str(exc)) from exc

        if self.proxy_url:
            # WireGuard gets a dedicated persistent profile and dynamic CDP port:
            # session cookies survive across runs, while proxy routing stays isolated.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
                server.bind(("127.0.0.1", 0))
                port = int(server.getsockname()[1])
            profile = (
                self._data_home()
                / "lora-data-maker"
                / f"playwright-{self.provider}-wireguard-profile"
            )
            try:
                return ExistingChromium(
                    user_data_dir=profile,
                    port=port,
                    timeout=min(max(self.timeout, 0.5), 5.0),
                    auto_launch=True,
                    executable=executable,
                    initial_url=initial_url or (
                        self.GOOGLE_IMAGES_URL
                        if self.provider == "google"
                        else self.BING_URL
                    ),
                    proxy_server=self.proxy_url,
                    headless=headless,
                    shutdown_on_close=True,
                )
            except ValueError as exc:
                raise ScraperError(str(exc)) from exc

        if self.provider == "google":
            try:
                return ExistingChromium.from_environment(
                    timeout=self.timeout,
                    initial_url=initial_url or self.GOOGLE_IMAGES_URL,
                    headless=headless,
                )
            except ValueError as exc:
                raise ScraperError(str(exc)) from exc

        # Bing also uses a named profile instead of Chromium's throwaway temp
        # profile, so cookies, language settings, and consent persist between runs.
        profile_value = os.environ.get("CHROME_BING_USER_DATA_DIR", "").strip()
        profile = (
            Path(profile_value).expanduser()
            if profile_value
            else self._data_home() / "lora-data-maker" / "bing-profile"
        )
        raw_port = os.environ.get("CHROME_BING_DEBUG_PORT", "9223").strip()
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise ScraperError(
                f"CHROME_BING_DEBUG_PORT must be an integer, got {raw_port!r}"
            ) from exc
        auto_launch_value = os.environ.get("CHROME_AUTO_LAUNCH", "1").strip().lower()
        auto_launch = auto_launch_value not in {"0", "false", "no", "off"}
        try:
            return ExistingChromium(
                user_data_dir=profile,
                port=port,
                timeout=min(max(self.timeout, 0.5), 5.0),
                auto_launch=auto_launch,
                executable=executable,
                initial_url=initial_url or self.BING_URL,
                headless=headless,
            )
        except ValueError as exc:
            raise ScraperError(str(exc)) from exc

    @staticmethod
    def _read_browser_cookies(page) -> list[dict[str, object]]:
        """Read Chromium cookies into memory for matching HTTP image requests."""
        try:
            response = page.session.send("Network.getAllCookies", {})
        except Exception:
            return []
        values = response.get("cookies", []) if isinstance(response, dict) else []
        cookies: list[dict[str, object]] = []
        for item in values:
            if not isinstance(item, dict):
                continue
            name, value = item.get("name"), item.get("value")
            domain = item.get("domain")
            if (
                not isinstance(name, str) or not name
                or not isinstance(value, str)
                or not isinstance(domain, str) or not domain
            ):
                continue
            cookies.append({
                "name": name,
                "value": value,
                "domain": domain,
                "path": item.get("path", "/"),
                "secure": bool(item.get("secure", False)),
                "expires": item.get("expires"),
            })
        return cookies

    def _capture_browser_session(self, page) -> None:
        """Keep browser session state in memory only; never persist cookies."""
        self.cookies = self._read_browser_cookies(page)
        try:
            user_agent = page.evaluate("navigator.userAgent")
        except Exception:
            user_agent = None
        self.browser_user_agent = (
            user_agent.strip()
            if isinstance(user_agent, str) and user_agent.strip()
            else None
        )
        print(
            "scrape: Playwright browser session captured "
            f"({len(self.cookies)} cookies; values are not logged)",
            flush=True,
        )

    def _search_once(self, query: str, limit: int) -> list[ImageResult]:
        search_url = self._build_url(query)
        print(
            f"scrape: playwright provider={self.provider} query={query}",
            flush=True,
        )

        stage = "creating browser"
        try:
            browser = self._create_browser(search_url)
            with browser as browser:
                stage = "opening page"
                page = browser.new_page()
                try:
                    stage = "waiting for matching search results"
                    try:
                        page.bring_to_front()
                    except Exception:
                        pass
                    cleanup_network = self._setup_page_network_controls(page)
                    stage = "waiting for matching search results"
                    self._goto(page, search_url)
                    self._wait_for_dynamic_results(page)

                    seen: set[str] = set()
                    results: list[ImageResult] = []
                    stagnant_rounds = 0
                    previous_count = 0

                    for scroll_no in range(1, self.max_scrolls + 1):
                        stage = f"reading result page HTML (scroll {scroll_no})"
                        try:
                            page_html = page.content()
                        except Exception as exc:
                            if results:
                                print(
                                    f"scrape: playwright provider={self.provider} "
                                    f"could not read next page state; keeping "
                                    f"{len(results)} candidates: {exc}",
                                    flush=True,
                                )
                                break
                            raise ScraperError(
                                f"could not read rendered result HTML: {exc}"
                            ) from exc

                        candidate_details: dict[str, dict[str, object]] = {}
                        candidate_metadata: dict[str, dict[str, object]] = {}
                        if self.provider == "bing":
                            extracted = self._extract_bing_results(page_html, query)
                            candidate_details = {
                                str(item["image_url"]): item for item in extracted
                            }
                            candidates = list(candidate_details)
                        else:
                            try:
                                candidates = self._extract_google_original_urls_from_page(
                                    page,
                                    page_html,
                                )
                                # Cache the visible result thumbnails even when original
                                # URLs are available. The manager can use the matching
                                # preview if the original host refuses the download.
                                thumbnail_candidates = self._extract_google_thumbnail_urls_from_page(
                                    page,
                                    page_html,
                                )
                                print(
                                    "scrape: Google cached "
                                    f"{len(thumbnail_candidates)} result thumbnail(s) "
                                    "for download fallback",
                                    flush=True,
                                )
                                if candidates:
                                    print(
                                        "scrape: Google extracted "
                                        f"{len(candidates)} original/source candidate(s)",
                                        flush=True,
                                    )
                                else:
                                    print(
                                        "scrape: Google original URLs were not parseable; "
                                        "trying browser-assisted result recovery",
                                        flush=True,
                                    )
                                    candidates = self._recover_google_original_urls_with_browser(
                                        page,
                                        page_html,
                                        search_url=search_url,
                                    )
                                    used_thumbnail_fallback = False
                                    if not candidates:
                                        if not thumbnail_candidates:
                                            try:
                                                current_html = page.content() or page_html
                                            except Exception:
                                                current_html = page_html
                                            thumbnail_candidates = self._extract_google_thumbnail_urls_from_page(
                                                page,
                                                current_html,
                                            )
                                        candidates = thumbnail_candidates
                                        used_thumbnail_fallback = bool(candidates)
                                    if used_thumbnail_fallback and candidates:
                                        candidate_metadata = {
                                            image_url: {
                                                "image_source": "google_thumbnail_fallback",
                                                "google_thumbnail_fallback": True,
                                                "original_url_unavailable": True,
                                            }
                                            for image_url in candidates
                                        }
                                        print(
                                            "scrape: Google original URL extraction and "
                                            "browser-assisted recovery failed; "
                                            f"downloading {len(candidates)} rendered "
                                            "thumbnail(s) as fallback",
                                            flush=True,
                                        )
                                if candidates and thumbnail_candidates and not (
                                    candidate_metadata
                                    and any(
                                        item.get("google_thumbnail_fallback")
                                        for item in candidate_metadata.values()
                                    )
                                ):
                                    for candidate_index, image_url in enumerate(candidates):
                                        if candidate_index < len(thumbnail_candidates):
                                            candidate_metadata.setdefault(image_url, {})[
                                                "thumbnail_url"
                                            ] = thumbnail_candidates[candidate_index]
                            except ScraperError as exc:
                                if not self._is_google_verification_error(exc):
                                    raise
                                candidates = self._wait_for_google_verification(
                                    page,
                                    query=query,
                                    initial_html=page_html,
                                    initial_url=self._current_page_url(page),
                                )

                        for image_url in candidates:
                            if image_url in seen:
                                continue
                            seen.add(image_url)
                            results.append(
                                ImageResult(
                                    image_url=image_url,
                                    query=query,
                                    page_url=search_url,
                                    rank=len(results) + 1,
                                    metadata={
                                        "provider": self.provider,
                                        "playwright": True,
                                        "scroll": scroll_no,
                                        **(
                                            {
                                                "title": candidate_details[image_url].get("title", ""),
                                                "description": candidate_details[image_url].get("description", ""),
                                                "query_terms_matched": candidate_details[image_url].get("matched_terms", 0),
                                                "query_terms_total": candidate_details[image_url].get("query_terms_total", 0),
                                                **(
                                                    {"thumbnail_url": candidate_details[image_url].get("thumbnail_url")}
                                                    if isinstance(candidate_details[image_url].get("thumbnail_url"), str)
                                                    else {}
                                                ),
                                            }
                                            if image_url in candidate_details
                                            else {}
                                        ),
                                        **(
                                            {
                                                "image_source": "bing_thumbnail_fallback",
                                                "bing_thumbnail_fallback": True,
                                                "original_url_unavailable": True,
                                            }
                                            if (
                                                image_url in candidate_details
                                                and candidate_details[image_url].get("thumbnail_fallback")
                                            )
                                            else {}
                                        ),
                                        **candidate_metadata.get(image_url, {}),
                                    },
                                )
                            )
                            if len(results) >= limit:
                                return results

                        print(
                            f"scrape: playwright provider={self.provider} "
                            f"scroll={scroll_no}/{self.max_scrolls} "
                            f"candidates={len(results)}",
                            flush=True,
                        )

                        if len(results) == previous_count:
                            stagnant_rounds += 1
                        else:
                            stagnant_rounds = 0
                        previous_count = len(results)

                        if stagnant_rounds >= 4:
                            break

                        stage = f"scrolling result page (scroll {scroll_no})"
                        try:
                            prior_dom_count = self._result_dom_count(page)
                            page.evaluate(
                                "window.scrollTo(0, "
                                "Math.max(document.documentElement?.scrollHeight || 0, "
                                "document.body?.scrollHeight || 0))"
                            )
                            if prior_dom_count:
                                self._wait_for_dynamic_growth(
                                    page,
                                    prior_count=prior_dom_count,
                                    timeout=min(max(self.delay, 0.5) + 0.5, 2.0),
                                )
                            elif self.delay:
                                stage = f"waiting after scroll {scroll_no}"
                                page.wait_for_timeout(
                                    int(max(self.delay, 0.5) * 1000)
                                )
                        except Exception as exc:
                            # A scroll helper failure must not discard valid image
                            # URLs already extracted from the current result grid.
                            print(
                                f"scrape: playwright provider={self.provider} "
                                f"scroll failed; keeping {len(results)} candidates: "
                                f"{type(exc).__name__}: {exc}",
                                flush=True,
                            )
                            break

                    return results
                finally:
                    try:
                        self._capture_browser_session(page)
                    except Exception as exc:
                        print(
                            "scrape: could not capture browser session state: "
                            f"{type(exc).__name__}: {exc}",
                            flush=True,
                        )
                    try:
                        cleanup_network()
                    except Exception:
                        pass
                    try:
                        page.close()
                    except Exception:
                        pass
        except ScraperError:
            raise
        except Exception as exc:
            raise ScraperError(
                f"Playwright {self.provider} browser error during {stage}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    TRACKING_URL_PATTERNS = (
        "*://www.google-analytics.com/*",
        "*://*.google-analytics.com/*",
        "*://*.googletagmanager.com/*",
        "*://*.doubleclick.net/*",
        "*://*.googlesyndication.com/*",
        "*://*.googleadservices.com/*",
        "*://*.clarity.ms/*",
        "*://*.hotjar.com/*",
    )

    def _setup_page_network_controls(self, page):
        """Use playwright-termux Network events and block analytics, not search or image resources."""
        network = getattr(page, "network", None)
        if network is None:
            return lambda: None

        stats = {"requests": 0, "responses": 0, "errors": {}}

        def on_request(request):
            stats["requests"] += 1

        def on_response(response):
            stats["responses"] += 1
            try:
                status = int(response.status or 0)
                host = (urlparse(response.url or "").hostname or "").lower()
            except (TypeError, ValueError):
                return
            if status < 400:
                return
            stats["errors"][status] = stats["errors"].get(status, 0) + 1
            if status in {403, 429, 503}:
                print(
                    f"scrape: browser network HTTP {status} from {host or 'unknown host'}",
                    flush=True,
                )

        request_registered = False
        response_registered = False
        try:
            network.on_request(on_request)
            request_registered = True
            network.on_response(on_response)
            response_registered = True
            # Network.setBlockedURLs is a Chromium CDP control exposed by the
            # adapter session. Keep image/script/document/captcha traffic intact.
            page.session.send(
                "Network.setBlockedURLs",
                {"urls": list(self.TRACKING_URL_PATTERNS)},
            )
            print(
                "scrape: Playwright network monitor enabled; analytics requests blocked",
                flush=True,
            )
        except Exception as exc:
            print(
                f"scrape: network controls partially unavailable: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

        def cleanup():
            if request_registered:
                try:
                    network.off_request(on_request)
                except Exception:
                    pass
            if response_registered:
                try:
                    network.off_response(on_response)
                except Exception:
                    pass
            if stats["requests"] or stats["responses"]:
                errors = ", ".join(
                    f"HTTP {status}: {count}"
                    for status, count in sorted(stats["errors"].items())
                )
                print(
                    "scrape: browser network summary "
                    f"requests={stats['requests']} responses={stats['responses']}"
                    + (f" errors=({errors})" if errors else ""),
                    flush=True,
                )
            try:
                network.disable()
            except Exception:
                pass

        return cleanup

    def _result_selector(self) -> str:
        return "a.iusc" if self.provider == "bing" else "div.isv-r"

    def _result_dom_count(self, page) -> int:
        """Count provider results with a selector-independent DOM fallback."""
        try:
            locator = page.locator(self._result_selector())
            count = locator.count()
            if count is not None and int(count) > 0:
                return int(count)
        except Exception:
            pass

        if self.provider == "bing":
            expression = """(() => Array.from(document.querySelectorAll('a[m]'))
                .filter(anchor => {
                    try {
                        const data = JSON.parse(anchor.getAttribute('m') || '{}');
                        return data && (
                            typeof data.murl === 'string' ||
                            typeof data.turl === 'string' ||
                            typeof data.thumbnail === 'string'
                        );
                    } catch (_) {
                        return false;
                    }
                }).length)()"""
        else:
            expression = """(() => {
                const cardSelectors = [
                    'div.isv-r', 'div.eA0Zlc', 'div.H8Rx8c',
                    'div.wXeWr', 'div[data-ri]', 'div[role="listitem"]'
                ].join(',');
                return Array.from(document.querySelectorAll('img')).filter(image => {
                    const src = image.currentSrc ||
                        image.getAttribute('data-src') ||
                        image.getAttribute('data-lazy-src') ||
                        image.getAttribute('src') || '';
                    if (!/^https?:\\/\\//i.test(src)) return false;
                    const host = (() => {
                        try { return new URL(src).hostname.toLowerCase(); }
                        catch (_) { return ''; }
                    })();
                    const knownThumb =
                        /encrypted-tbn[0-9]*\\.gstatic\\.com$/.test(host) ||
                        /(^|\\.)googleusercontent\\.com$/.test(host);
                    const rect = image.getBoundingClientRect();
                    const namedVisible = !!(image.getAttribute('alt') || '').trim() &&
                        rect.width >= 48 && rect.height >= 48;
                    return knownThumb || !!image.closest(cardSelectors) || namedVisible;
                }).length;
            })()"""
        try:
            count = page.evaluate(expression)
            return int(count) if count is not None else 0
        except Exception:
            return 0

    def _wait_for_dynamic_results(self, page) -> int:
        """Wait briefly for the provider's dynamic result grid using Locator APIs."""
        selector = self._result_selector()
        count = self._result_dom_count(page)
        if count:
            return count
        try:
            page.wait_for_selector(
                selector,
                timeout=int(min(max(self.timeout, 0.5), 3.0) * 1000),
                state="attached",
            )
        except Exception:
            # Google can expose valid ou payloads before its cards finish rendering,
            # and verification pages intentionally have no result-card selector.
            pass
        count = self._result_dom_count(page)
        if count:
            print(
                f"scrape: Playwright waited for dynamic {self.provider} results "
                f"({count} DOM cards)",
                flush=True,
            )
        return count

    def _wait_for_dynamic_growth(
        self,
        page,
        *,
        prior_count: int,
        timeout: float,
    ) -> int:
        """After scrolling, wait for lazy-loaded cards instead of sleeping blindly."""
        deadline = time.monotonic() + max(0.0, timeout)
        current_count = self._result_dom_count(page)
        while current_count <= prior_count and time.monotonic() < deadline:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise ScraperCancelledError("scrape cancelled")
            time.sleep(0.1)
            current_count = self._result_dom_count(page)
        if current_count > prior_count:
            print(
                f"scrape: Playwright dynamic grid grew {prior_count}->{current_count}",
                flush=True,
            )
        return current_count

    @staticmethod
    def _is_google_verification_error(error: BaseException) -> bool:
        return "Google returned a consent/verification page" in str(error)

    @staticmethod
    def _current_page_url(page) -> str:
        try:
            value = page.evaluate("location.href")
            if isinstance(value, str) and value:
                page._url = value
                return value
        except Exception:
            pass
        return str(getattr(page, "_url", "") or getattr(page, "url", "") or "")

    def _wait_for_google_verification(
        self,
        page,
        *,
        query: str,
        initial_html: str,
        initial_url: str = "",
    ) -> list[str]:
        """Wait on the same visible browser until a person clears Google's challenge."""
        print(
            "scrape: Google consent/verification detected. "
            "Search paused, not retrying. Complete the challenge in the open "
            "Chromium window; scraping will continue automatically.",
            flush=True,
        )
        page_html = initial_html
        next_notice = time.monotonic() + 15.0

        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise ScraperCancelledError(
                    "scrape cancelled while waiting for Google verification"
                )
            try:
                candidates = self._extract_google_original_urls_from_page(
                    page,
                    page_html,
                    fallback_url=initial_url,
                )
            except ScraperError as exc:
                if not self._is_google_verification_error(exc):
                    raise
                candidates = []

            if candidates:
                print(
                    "scrape: Google verification cleared; resuming the same search.",
                    flush=True,
                )
                return candidates

            now = time.monotonic()
            if now >= next_notice:
                current_url = str(getattr(page, "_url", "") or "")
                print(
                    "scrape: still waiting for Google verification to finish; "
                    "complete it in Chromium to continue"
                    + (f" (current URL: {current_url})" if current_url else ""),
                    flush=True,
                )
                next_notice = now + 15.0

            time.sleep(1.0)
            try:
                page_html = page.content()
            except Exception:
                # Browser/DOM transitions can briefly make CDP content reads fail.
                # Keep the verification wait alive and try again instead of
                # turning a transient read failure into a search retry.
                continue

    def _goto(self, page, url: str) -> None:
        """Navigate and distinguish slow cards from redirects or blocked pages."""
        timeout = max(float(self.timeout), 0.1)
        navigation_timeout = min(timeout, 5.0)
        requested_url = urlparse(url)
        requested_query = parse_qs(requested_url.query).get("q", [""])[0]
        result_grace = min(2.0, max(0.35, timeout * 0.1))
        redirect_grace = min(3.0, max(0.75, timeout * 0.1))
        ready_without_results_since: float | None = None
        ready_url_without_results: str | None = None
        unexpected_page_since: float | None = None
        last_unexpected_url: str | None = None
        navigation_ack_error: Exception | None = None
        try:
            navigation = page.session.send(
                "Page.navigate",
                {"url": url},
                timeout=navigation_timeout,
            )
        except Exception as exc:
            # The page may already have navigated even if Chromium's command
            # acknowledgement arrived late. Poll the live DOM before treating
            # this as a failed search attempt and launching another browser.
            if "Timeout waiting for CDP command: Page.navigate" not in str(exc):
                raise ScraperError(
                    f"Playwright {self.provider} navigation failed: {exc}"
                ) from exc
            navigation_ack_error = exc
            print(
                f"scrape: Playwright {self.provider} Page.navigate acknowledgement "
                "timed out; checking the live browser before retrying",
                flush=True,
            )
            navigation = {}

        if navigation.get("errorText"):
            raise ScraperError(
                f"Playwright {self.provider} navigation failed: "
                f"{navigation['errorText']}"
            )

        deadline = time.monotonic() + timeout
        last_error: Exception | None = None

        while time.monotonic() < deadline:
            try:
                expression = (
                    "[document.readyState, location.href, "
                    "document.querySelectorAll('a.iusc').length, "
                    "document.title, (document.body?.innerText || '').slice(0, 2000)]"
                    if self.provider == "bing"
                    else (
                        "[document.readyState, location.href, document.title, "
                        "(document.body?.innerText || '').slice(0, 1200)]"
                    )
                )
                result = page.session.send(
                    "Runtime.evaluate",
                    {
                        "expression": expression,
                        "returnByValue": True,
                    },
                    timeout=min(1.0, max(deadline - time.monotonic(), 0.1)),
                )
                value = result.get("result", {}).get("value")
                if isinstance(value, list) and len(value) >= 2:
                    current_url = str(value[1])
                    current = urlparse(current_url)
                    ready_state = str(value[0]).lower()

                    if self.provider == "bing":
                        current_query = parse_qs(current.query).get("q", [""])[0]
                        same_query = (
                            " ".join(current_query.split()).casefold()
                            == " ".join(requested_query.split()).casefold()
                        )
                        current_host = (current.hostname or "").lower()
                        on_bing_host = (
                            current_host == "bing.com"
                            or current_host.endswith(".bing.com")
                        )
                        on_expected_page = (
                            current.scheme in {"http", "https"}
                            and on_bing_host
                            and current.path == requested_url.path
                            and bool(requested_query)
                            and same_query
                        )
                        dom_ready = ready_state in {"interactive", "complete"}
                        result_grid_ready = (
                            len(value) >= 3
                            and isinstance(value[2], (int, float))
                            and value[2] > 0
                        )

                        if on_expected_page and dom_ready:
                            unexpected_page_since = None
                            last_unexpected_url = None
                            page._url = current_url
                            if result_grid_ready:
                                return

                            title = str(value[3]) if len(value) >= 4 else ""
                            body_text = (
                                str(value[4]).casefold() if len(value) >= 5 else ""
                            )
                            block_markers = (
                                "verify you are human",
                                "unusual traffic",
                                "enter the characters you see",
                                "captcha",
                                "automated requests",
                                "access denied",
                                "temporarily blocked",
                            )
                            if any(marker in body_text for marker in block_markers):
                                raise ScraperError(
                                    "Bing returned a verification/block page instead "
                                    "of image results "
                                    f"(title={title!r}, URL={current_url})"
                                )

                            now = time.monotonic()
                            if ready_without_results_since is None:
                                ready_without_results_since = now
                                ready_url_without_results = current_url
                            elif now - ready_without_results_since >= result_grace:
                                print(
                                    "scrape: playwright provider=bing "
                                    "page is ready but no a.iusc result anchors "
                                    f"appeared after {result_grace:g}s; "
                                    "continuing to result parsing",
                                    flush=True,
                                )
                                return
                        else:
                            ready_without_results_since = None
                            ready_url_without_results = None
                            if dom_ready and current_url not in {"", "about:blank"}:
                                now = time.monotonic()
                                if unexpected_page_since is None:
                                    unexpected_page_since = now
                                    last_unexpected_url = current_url
                                else:
                                    last_unexpected_url = current_url
                                    if now - unexpected_page_since >= redirect_grace:
                                        raise ScraperError(
                                            "Bing did not remain on the requested "
                                            "image-search page; possible redirect, "
                                            "consent, or verification page. "
                                            f"Expected query={requested_query!r}, "
                                            f"current URL={current_url}"
                                        )
                            else:
                                unexpected_page_since = None
                                last_unexpected_url = None
                    elif (
                        ready_state in {"interactive", "complete"}
                        and current_url not in {"", "about:blank"}
                    ):
                        current_host = (current.hostname or "").lower()
                        on_google_host = (
                            current_host == "google.com"
                            or current_host.endswith(".google.com")
                        )
                        current_params = parse_qs(current.query)
                        # Google has moved Images mode from the legacy
                        # tbm=isch parameter to udm=2. Accept both because
                        # existing profiles and redirects may still use either.
                        image_search_mode = (
                            current_params.get("udm", [""])[0] == "2"
                            or current_params.get("tbm", [""])[0] == "isch"
                        )
                        is_google_search_page = (
                            on_google_host
                            and current.path == requested_url.path
                            and image_search_mode
                            and (
                                not requested_query
                                or " ".join(
                                    current_params.get("q", [""])[0].split()
                                ).casefold()
                                == " ".join(requested_query.split()).casefold()
                            )
                        )
                        is_google_challenge = on_google_host and (
                            current.path.startswith("/sorry")
                            or current.path.startswith("/interstitial")
                            or current_host == "consent.google.com"
                        )
                        body_text = (
                            str(value[3]).casefold()
                            if len(value) >= 4
                            else ""
                        )
                        normalized_body = " ".join(body_text.split())
                        has_challenge_text = any(
                            marker in normalized_body
                            for marker in (
                                "unusual traffic",
                                "automated queries",
                                "verify you are human",
                                "not a robot",
                                "request blocked",
                                "access denied",
                                "captcha",
                                "blocked",
                            )
                        )
                        if (
                            is_google_search_page
                            or is_google_challenge
                            or (on_google_host and has_challenge_text)
                        ):
                            page._url = current_url
                            if navigation_ack_error is not None:
                                print(
                                    "scrape: Playwright Google navigation recovered "
                                    f"from delayed CDP acknowledgement at {current_url}",
                                    flush=True,
                                )
                            # Verification/consent pages are returned to the
                            # extractor so the same visible tab can wait for a
                            # manual completion instead of restarting Chromium.
                            return
                        unexpected_page_since = (
                            unexpected_page_since or time.monotonic()
                        )
                        last_unexpected_url = current_url
            except ScraperError:
                raise
            except Exception as exc:
                last_error = exc

            time.sleep(0.05)

        if self.provider == "bing" and ready_url_without_results:
            # The correct search document became ready; missing image anchors
            # are a result-page issue, not a navigation timeout.
            page._url = ready_url_without_results
            print(
                "scrape: playwright provider=bing page is ready but contains "
                "no a.iusc result anchors; continuing to result parsing",
                flush=True,
            )
            return

        if self.provider == "bing" and last_unexpected_url:
            raise ScraperError(
                "Playwright Bing did not reach the requested image-search page; "
                f"expected query={requested_query!r}, "
                f"last URL={last_unexpected_url}"
            ) from last_error

        detail = (
            " (Bing did not reach the requested image-search URL; last URL="
            f"{current_url if 'current_url' in locals() else 'unknown'})"
            if self.provider == "bing"
            else (
                " (Google did not reach a Google search/consent page; last URL="
                f"{current_url if 'current_url' in locals() else 'unknown'})"
                if self.provider == "google"
                else ""
            )
        )
        cause = last_error or navigation_ack_error
        raise ScraperError(
            f"Playwright {self.provider} navigation timed out after "
            f"{timeout:g}s{detail}"
            + (f": {cause}" if cause else "")
        )

    @staticmethod
    def _normalize_date_range(
        date_from: str | None,
        date_to: str | None,
    ) -> tuple[str | None, str | None]:
        date_from = date_from or None
        date_to = date_to or None
        if date_from is None and date_to is None:
            return None, None
        if not date_from or not date_to:
            raise ValueError("date_from and date_to must be provided together")
        try:
            start = date.fromisoformat(date_from)
            end = date.fromisoformat(date_to)
        except (TypeError, ValueError) as exc:
            raise ValueError("dates must use YYYY-MM-DD format") from exc
        if start < date(1970, 1, 1) or end < date(1970, 1, 1):
            raise ValueError("Bing date filtering supports dates from 1970 onward")
        if start > end:
            raise ValueError("date_from must be on or before date_to")
        return start.isoformat(), end.isoformat()

    def _build_url(self, query: str) -> str:
        if self.provider == "bing":
            # Bing's "moderate" filters explicit imagery; "off" allows it.
            params = {
                "q": query,
                "form": "HDRSC2",
                "adlt": "moderate" if self.safe_search else "off",
            }
            if self.date_from is not None and self.date_to is not None:
                epoch = date(1970, 1, 1)
                start_day = (date.fromisoformat(self.date_from) - epoch).days
                # Bing's end day is exclusive; add one day to include date_to.
                end_day = (date.fromisoformat(self.date_to) - epoch).days + 1
                params["filters"] = f'ex1:"ez5_{start_day}_{end_day}"'
            return f"{self.BING_URL}?{urlencode(params)}"
        # Use Google's after:/before: operators; legacy tbs=cdr is not consistent
        # across current Google Images layouts.
        date_query = query
        if self.date_from is not None and self.date_to is not None:
            date_query = f"{query} after:{self.date_from} before:{self.date_to}"
        params = {
            "q": date_query,
            "udm": "2",
            "hl": "en",
            "safe": "active" if self.safe_search else "off",
        }
        return f"{self.GOOGLE_URL}?{urlencode(params)}"

    @staticmethod
    def _query_terms(query: str) -> list[str]:
        words = re.findall(r"[^\W_]+", query.casefold(), flags=re.UNICODE)
        stopwords = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for",
            "from", "in", "into", "is", "of", "on", "or", "the", "to",
            "with", "photo", "photos", "image", "images", "picture", "pictures",
        }
        if len(words) <= 1:
            return list(dict.fromkeys(words))
        return list(dict.fromkeys(word for word in words if word not in stopwords)) or list(dict.fromkeys(words))

    @staticmethod
    def _extract_bing_results(
        page_html: str,
        query: str,
    ) -> list[dict[str, object]]:
        """Extract main-grid Bing cards and reject cards whose text doesn't match the query."""
        parser = _BingResultParser()
        try:
            parser.feed(page_html)
        except Exception:
            return []

        query_terms = PlaywrightImagesScraper._query_terms(query)
        if not query_terms:
            return []

        results: list[dict[str, object]] = []
        seen: set[str] = set()
        rejected = 0
        import json

        for card in parser.ordered_result_cards():
            raw_payload = card.get("payload")
            if not isinstance(raw_payload, str):
                continue
            try:
                data = json.loads(html.unescape(raw_payload))
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue

            source_url = data.get("murl")
            image_url: str | None = None
            thumbnail_fallback = False
            if isinstance(source_url, str) and source_url.startswith(("http://", "https://")):
                source_host = (urlparse(source_url).hostname or "").lower().rstrip(".")
                if not (
                    source_host == "bing.com"
                    or source_host.endswith(".bing.com")
                    or source_host == "bing.net"
                    or source_host.endswith(".bing.net")
                ):
                    image_url = source_url

            thumbnail_url = (
                data.get("turl")
                or data.get("thumbnail")
                or data.get("thumbnailUrl")
            )
            if not isinstance(thumbnail_url, str) or not thumbnail_url.startswith(
                ("http://", "https://")
            ):
                thumbnail_url = None

            if image_url is None:
                if thumbnail_url is None:
                    continue
                thumbnail_parsed = urlparse(thumbnail_url)
                thumbnail_host = (thumbnail_parsed.hostname or "").lower().rstrip(".")
                if (
                    not thumbnail_host
                    or thumbnail_host == "bing.com"
                    or thumbnail_host.endswith(".bing.com")
                    or thumbnail_parsed.username is not None
                    or thumbnail_parsed.password is not None
                ):
                    continue
                image_url = thumbnail_url
                thumbnail_fallback = True

            if image_url in seen:
                continue

            title = str(data.get("t") or data.get("title") or "").strip()
            description = str(data.get("desc") or data.get("description") or "").strip()
            card_text = str(card.get("text") or "")
            searchable_text = " ".join((title, description, card_text)).casefold()
            result_words = set(re.findall(r"[^\W_]+", searchable_text, flags=re.UNICODE))
            # Basic plural tolerance for English titles.
            normalized_result_words = set(result_words)
            normalized_result_words.update(
                word[:-1] for word in result_words if len(word) > 4 and word.endswith("s")
            )
            matched_terms = [
                term for term in query_terms
                if term in normalized_result_words
                or (len(term) > 4 and term.endswith("s") and term[:-1] in normalized_result_words)
            ]
            required_matches = (
                1 if len(query_terms) == 1
                else max(2, (3 * len(query_terms) + 4) // 5)
            )

            # Do not silently fall back to arbitrary out-of-grid URLs or images
            # with no textual evidence connecting them to the requested query.
            if len(matched_terms) < required_matches:
                rejected += 1
                continue

            seen.add(image_url)
            results.append(
                {
                    "image_url": image_url,
                    "title": title,
                    "description": description,
                    "matched_terms": len(matched_terms),
                    "query_terms_total": len(query_terms),
                    "thumbnail_fallback": thumbnail_fallback,
                    "thumbnail_url": thumbnail_url if thumbnail_url != image_url else None,
                }
            )

        print(
            f"scrape: playwright provider=bing relevance "
            f"accepted={len(results)} rejected={rejected} "
            f"query_terms={len(query_terms)}",
            flush=True,
        )
        return results

    @staticmethod
    def _extract_bing_urls(page_html: str) -> list[str]:
        parser = _BingResultParser()
        try:
            parser.feed(page_html)
        except Exception:
            return []

        urls: list[str] = []
        seen: set[str] = set()

        import json

        for raw_payload in parser.result_payloads:
            try:
                data = json.loads(html.unescape(raw_payload))
            except (TypeError, ValueError):
                continue

            image_url = data.get("murl") if isinstance(data, dict) else None
            if not isinstance(image_url, str):
                continue
            if not image_url.startswith(("http://", "https://")):
                continue
            host = (urlparse(image_url).hostname or "").lower().rstrip(".")
            if (
                host == "bing.com"
                or host.endswith(".bing.com")
                or host == "bing.net"
                or host.endswith(".bing.net")
            ):
                continue
            if image_url in seen:
                continue
            seen.add(image_url)
            urls.append(image_url)

        return urls

    def _extract_google_original_urls_from_page(
        self,
        page,
        page_html: str,
        *,
        fallback_url: str = "",
    ) -> list[str]:
        """Read original URLs from rendered Google markup and live DOM attributes."""
        page_url = self._current_page_url(page) or fallback_url
        parsed_page_url = urlparse(page_url)
        page_query = parse_qs(parsed_page_url.query)
        current_page_sources = (
            page_query.get("imgurl", [])
            or page_query.get("mediaurl", [])
        )
        page_source_urls = []
        page_source_seen: set[str] = set()
        for value in current_page_sources:
            candidate = html.unescape(str(value)).strip()
            if self._valid_image_candidate(candidate, page_source_seen):
                page_source_seen.add(candidate)
                page_source_urls.append(candidate)
        if page_source_urls:
            return page_source_urls

        try:
            candidates = self._extract_google_original_urls(
                page_html,
                page_url=page_url,
            )
        except ScraperError:
            # Verification detection must reach the caller so it can wait on
            # this same browser rather than quietly falling through to DOM data.
            raise
        if candidates:
            return candidates

        # Some Google UI versions keep the original URL in a live result-link
        # attribute instead of inline "ou" JSON. Query the rendered DOM using
        # playwright-termux Page.evaluate; never scrape arbitrary img/src values.
        try:
            values = page.evaluate(
                """(() => {
                    const linkedSources = Array.from(
                        document.querySelectorAll('a[href]')
                    )
                        .map(a => a.href)
                        .filter(href => /[?&](imgurl|mediaurl)=/i.test(href));
                    const explicitSources = Array.from(document.querySelectorAll(
                        '[data-ou], [data-original-url], [data-image-url], [data-iurl]'
                    )).map(el =>
                        el.getAttribute('data-ou') ||
                        el.getAttribute('data-original-url') ||
                        el.getAttribute('data-image-url') ||
                        el.getAttribute('data-iurl')
                    ).filter(Boolean);
                    return linkedSources.concat(explicitSources);
                })()"""
            )
        except Exception as exc:
            print(
                "scrape: Google live source-link inspection failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return []
        if not isinstance(values, list):
            print(
                "scrape: Google live source-link inspection returned "
                f"{type(values).__name__}, expected a list",
                flush=True,
            )
            values = []

        seen: set[str] = set()
        output: list[str] = []
        for raw in values:
            if not isinstance(raw, str) or not raw.strip():
                continue
            raw = html.unescape(raw.strip())
            parsed = urlparse(raw)
            query = parse_qs(parsed.query)
            nested_sources = query.get("imgurl", []) or query.get("mediaurl", [])
            if nested_sources:
                raw_candidates = nested_sources
            else:
                raw_candidates = [raw]

            for candidate in raw_candidates:
                candidate = html.unescape(str(candidate)).strip()
                if self._valid_image_candidate(candidate, seen):
                    seen.add(candidate)
                    output.append(candidate)
        if output:
            return output

        # Some current Google Images layouts show a full-size image in the viewer
        # without exposing an /imgres?imgurl= link. Inspect source attrs and large
        # viewer images, excluding the result-grid thumbnails and Google UI.
        try:
            viewer_values = page.evaluate(
                """(() => {
                    const cards = [
                        'div.isv-r', 'div.eA0Zlc', 'div.H8Rx8c',
                        'div.wXeWr', 'div[data-ri]', 'div[role="listitem"]'
                    ].join(',');
                    const output = [];
                    const seen = new Set();
                    const add = value => {
                        if (typeof value !== 'string') return;
                        value = value.trim();
                        if (!/^https?:\\/\\//i.test(value) || seen.has(value)) return;
                        let host = '';
                        try { host = new URL(value).hostname.toLowerCase(); } catch (_) { return; }
                        if (
                            host === 'google.com' || host.endsWith('.google.com') ||
                            host === 'gstatic.com' || host.endsWith('.gstatic.com') ||
                            host === 'googleusercontent.com' || host.endsWith('.googleusercontent.com') ||
                            /(^|\\.)encrypted-tbn[0-9]*\\.gstatic\\.com$/.test(host)
                        ) return;
                        seen.add(value);
                        output.push(value);
                    };
                    const attrs = ['data-ou', 'data-original-url', 'data-image-url', 'data-iurl'];
                    for (const element of document.querySelectorAll(
                        '[data-ou], [data-original-url], [data-image-url], [data-iurl]'
                    )) {
                        for (const attr of attrs) add(element.getAttribute(attr));
                    }
                    const previewClasses = 'img.sFlh5c, img.n3VNCb, img[class*="preview"]';
                    for (const image of document.querySelectorAll('img')) {
                        if (image.closest(cards)) continue;
                        const rect = image.getBoundingClientRect();
                        const isPreview = image.matches(previewClasses);
                        const isLargeImage =
                            image.naturalWidth >= 384 && image.naturalHeight >= 384 &&
                            rect.width >= 160 && rect.height >= 160;
                        if (!isPreview && !isLargeImage) continue;
                        const sources = [
                            image.getAttribute('data-ou'),
                            image.getAttribute('data-original-url'),
                            image.getAttribute('data-image-url'),
                            image.getAttribute('data-iurl'),
                            image.getAttribute('data-src'),
                            image.getAttribute('data-lazy-src'),
                            image.currentSrc,
                            image.getAttribute('src')
                        ];
                        for (const source of sources) add(source);
                    }
                    return output;
                })()"""
            )
        except Exception as exc:
            print(
                "scrape: Google preview-image inspection failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            viewer_values = []

        if isinstance(viewer_values, list):
            for raw in viewer_values:
                if not isinstance(raw, str) or not raw.strip():
                    continue
                raw = html.unescape(raw.strip())
                parsed = urlparse(raw)
                query = parse_qs(parsed.query)
                nested_sources = query.get("imgurl", []) or query.get("mediaurl", [])
                for candidate in nested_sources or [raw]:
                    candidate = html.unescape(str(candidate)).strip()
                    if self._valid_google_viewer_candidate(candidate, seen):
                        seen.add(candidate)
                        output.append(candidate)
        if output:
            print(
                "scrape: Google recovered source URL(s) from live preview DOM "
                f"({len(output)} candidate(s))",
                flush=True,
            )
        return output

    def _restore_google_results_page(self, page, search_url: str) -> bool:
        """Restore the query result grid if a result click navigated away from it."""
        current_url = self._current_page_url(page)
        current = urlparse(current_url)
        requested = urlparse(search_url)
        current_host = (current.hostname or "").lower()
        on_google_host = (
            current_host == "google.com" or current_host.endswith(".google.com")
        )
        current_params = parse_qs(current.query)
        requested_query = " ".join(
            parse_qs(requested.query).get("q", [""])[0].split()
        ).casefold()
        current_query = " ".join(current_params.get("q", [""])[0].split()).casefold()
        is_images_search = (
            on_google_host
            and current.path == requested.path
            and (
                current_params.get("udm", [""])[0] == "2"
                or current_params.get("tbm", [""])[0] == "isch"
            )
            and current_query == requested_query
        )
        if is_images_search:
            return False

        print(
            "scrape: Playwright Google result click left the search grid; "
            "restoring the query before continuing",
            flush=True,
        )
        try:
            self._goto(page, search_url)
            return True
        except ScraperCancelledError:
            raise
        except ScraperError as exc:
            if self._is_google_verification_error(exc):
                raise
            print(
                "scrape: could not restore Google search after result click: "
                f"{exc}",
                flush=True,
            )
            return False

    def _recover_google_original_urls_with_browser(
        self,
        page,
        page_html: str,
        *,
        max_clicks: int = 3,
        search_url: str | None = None,
    ) -> list[str]:
        """Click rendered Google image cards and re-inspect the live browser DOM."""
        click_script = """(() => {
            const selectors = [
                'div.isv-r',
                'div.eA0Zlc',
                'div.H8Rx8c',
                'div.wXeWr',
                'div[data-ri]',
                'div[role="listitem"]'
            ].join(',');
            const cards = Array.from(document.querySelectorAll(selectors));
            const card = cards.find(el =>
                !el.hasAttribute('data-ldm-google-probed') &&
                el.querySelector('img')
            );
            if (card) {
                card.setAttribute('data-ldm-google-probed', '1');
                const image = card.querySelector('img');
                (image || card).click();
                return true;
            }

            // Google's result-card classes change. Probe a likely result image
            // directly if the current page no longer uses a known card selector.
            const imgs = Array.from(document.querySelectorAll('img'));
            const image = imgs.find(img => {
                if (img.hasAttribute('data-ldm-google-probed')) return false;
                const src = img.currentSrc ||
                    img.getAttribute('data-src') ||
                    img.getAttribute('src') || '';
                if (!/^https?:\\/\\//i.test(src)) return false;
                if (/googlelogo|google\\.com\\/images\\/branding|favicon|sprite/i.test(src)) {
                    return false;
                }
                const host = (() => {
                    try { return new URL(src).hostname.toLowerCase(); }
                    catch (_) { return ''; }
                })();
                const knownThumb =
                    /encrypted-tbn[0-9]*\\.gstatic\\.com$/.test(host) ||
                    /(^|\\.)googleusercontent\\.com$/.test(host);
                const alt = (img.getAttribute('alt') || '').trim();
                const rect = img.getBoundingClientRect();
                return knownThumb || (alt && rect.width >= 48 && rect.height >= 48);
            });
            if (!image) return false;
            image.setAttribute('data-ldm-google-probed', '1');
            (image.closest('a') || image).click();
            return true;
        })()"""
        current_html = page_html
        for attempt in range(1, max_clicks + 1):
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise ScraperCancelledError(
                    "scrape cancelled during Google browser-assisted recovery"
                )
            try:
                clicked = page.evaluate(click_script)
                if not clicked:
                    break
                print(
                    "scrape: Playwright Google browser-assisted recovery "
                    f"clicked result {attempt}/{max_clicks}",
                    flush=True,
                )
                page.wait_for_timeout(600)
                candidates = []
                for poll in range(4):
                    if poll:
                        page.wait_for_timeout(350)
                    try:
                        current_html = page.content()
                    except Exception:
                        current_html = page_html
                    candidates = self._extract_google_original_urls_from_page(
                        page,
                        current_html,
                    )
                    if candidates:
                        break
                if candidates:
                    print(
                        "scrape: browser-assisted Google result inspection recovered "
                        f"{len(candidates)} original image URL(s)",
                        flush=True,
                    )
                    if search_url:
                        self._restore_google_results_page(page, search_url)
                    return candidates
                if search_url and self._restore_google_results_page(page, search_url):
                    # Navigation cleared the DOM's probed markers. Use cached
                    # pre-click thumbnails instead of clicking the first result again.
                    break
            except ScraperCancelledError:
                raise
            except ScraperError as exc:
                if self._is_google_verification_error(exc):
                    raise
                print(
                    "scrape: Google browser-assisted source inspection failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    "scrape: Google browser-assisted click failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                break
        return []

    def _extract_google_thumbnail_urls_from_page(
        self,
        page,
        page_html: str,
    ) -> list[str]:
        """Collect result-card thumbnails only after original-source recovery fails."""
        thumbnail_script = """(() => {
            const selector = [
                'div.isv-r',
                'div.eA0Zlc',
                'div.H8Rx8c',
                'div.wXeWr',
                'div[data-ri]',
                'div[role="listitem"]',
                'a[href*="/imgres"]',
                'a[href*="imgurl="]'
            ].join(',');
            const roots = Array.from(document.querySelectorAll(selector));
            const urls = [];
            const seen = new Set();
            const images = Array.from(document.querySelectorAll('img'));
            for (const image of images) {
                const srcset = (image.getAttribute('srcset') || '')
                    .split(',')[0].trim().split(/\\s+/)[0];
                const sources = [
                    image.currentSrc,
                    image.getAttribute('data-src'),
                    image.getAttribute('data-lazy-src'),
                    image.getAttribute('src'),
                    srcset
                ];
                const url = sources.find(value =>
                    typeof value === 'string' &&
                    /^https?:\\/\\//i.test(value.trim())
                );
                if (!url) continue;
                const cleanUrl = url.trim();
                if (/googlelogo|google\\.com\\/images\\/branding|favicon|sprite/i.test(cleanUrl)) {
                    continue;
                }
                const host = (() => {
                    try { return new URL(cleanUrl).hostname.toLowerCase(); }
                    catch (_) { return ''; }
                })();
                const knownThumb =
                    /encrypted-tbn[0-9]*\\.gstatic\\.com$/.test(host) ||
                    /(^|\\.)googleusercontent\\.com$/.test(host);
                const inResultCard =
                    !!image.closest(selector) ||
                    !!image.closest('a[href*="/imgres"], a[href*="imgurl="]');
                const alt = (image.getAttribute('alt') || '').trim();
                const rect = image.getBoundingClientRect();
                if (!inResultCard && !knownThumb &&
                    !(alt && rect.width >= 48 && rect.height >= 48)) {
                    continue;
                }
                if (!seen.has(cleanUrl)) {
                    seen.add(cleanUrl);
                    urls.push(cleanUrl);
                }
            }
            return urls.slice(0, 100);
        })()"""
        values = None
        try:
            values = page.evaluate(thumbnail_script)
        except Exception as exc:
            print(
                "scrape: Google live thumbnail DOM read failed; "
                "checking rendered HTML instead: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

        seen: set[str] = set()
        output: list[str] = []
        if isinstance(values, list):
            for value in values:
                if not isinstance(value, str):
                    continue
                value = html.unescape(value.strip())
                if self._valid_google_thumbnail_candidate(value, seen):
                    seen.add(value)
                    output.append(value)
        if output:
            print(
                "scrape: Google thumbnail fallback extracted "
                f"{len(output)} image URL(s) from the live DOM",
                flush=True,
            )
            return output

        print(
            "scrape: Google live DOM thumbnail scan returned no candidates; "
            "checking rendered result HTML",
            flush=True,
        )

        class ThumbnailParser(HTMLParser):
            _result_classes = {"isv-r", "eA0Zlc", "H8Rx8c", "wXeWr"}

            def __init__(self):
                super().__init__(convert_charrefs=True)
                self.stack: list[tuple[str, bool]] = []
                self.card_depth = 0
                self.urls: list[str] = []

            def handle_starttag(self, tag, attrs):
                values = {
                    key.lower(): value
                    for key, value in attrs
                    if value is not None
                }
                classes = set(values.get("class", "").split())
                href = values.get("href", "")
                is_result = (
                    (tag.lower() == "div" and bool(classes & self._result_classes))
                    or "data-ri" in values
                    or values.get("role", "").lower() == "listitem"
                    or (
                        tag.lower() == "a"
                        and ("/imgres" in href or "imgurl=" in href)
                    )
                )
                self.stack.append((tag.lower(), is_result))
                if is_result:
                    self.card_depth += 1
                if tag.lower() != "img":
                    return
                srcset = values.get("srcset", "").split(",")[0].strip().split()
                value = next(
                    (
                        values.get(name, "").strip()
                        for name in ("src", "data-src", "data-lazy-src")
                        if values.get(name, "").strip().startswith(("http://", "https://"))
                    ),
                    srcset[0] if srcset and srcset[0].startswith(("http://", "https://")) else "",
                )
                if not value:
                    return
                parsed_host = (urlparse(value).hostname or "").lower().rstrip(".")
                known_thumbnail_host = (
                    parsed_host.startswith("encrypted-tbn")
                    and parsed_host.endswith(".gstatic.com")
                ) or parsed_host.endswith(".googleusercontent.com")
                alt = values.get("alt", "").strip()
                try:
                    width = int(values.get("width", "0"))
                    height = int(values.get("height", "0"))
                except ValueError:
                    width = height = 0
                if (
                    self.card_depth
                    or known_thumbnail_host
                    or (alt and width >= 48 and height >= 48)
                ):
                    self.urls.append(value)

            def handle_startendtag(self, tag, attrs):
                self.handle_starttag(tag, attrs)
                self.handle_endtag(tag)

            def handle_endtag(self, tag):
                tag = tag.lower()
                for index in range(len(self.stack) - 1, -1, -1):
                    if self.stack[index][0] != tag:
                        continue
                    removed = self.stack[index:]
                    self.card_depth -= sum(1 for _, is_result in removed if is_result)
                    del self.stack[index:]
                    break

        current_html = page_html
        try:
            current_html = page.content() or page_html
        except Exception:
            pass
        parser = ThumbnailParser()
        try:
            parser.feed(current_html)
        except Exception:
            pass
        for value in parser.urls:
            value = html.unescape(value.strip())
            if self._valid_google_thumbnail_candidate(value, seen):
                seen.add(value)
                output.append(value)
        if output:
            print(
                "scrape: Google thumbnail fallback extracted "
                f"{len(output)} image URL(s) from rendered HTML",
                flush=True,
            )
        else:
            print(
                "scrape: Google thumbnail fallback found no usable image URLs "
                "in live DOM or rendered HTML",
                flush=True,
            )
        return output

    @staticmethod
    def _valid_google_thumbnail_candidate(value: str, seen: set[str]) -> bool:
        if not value.startswith(("http://", "https://")) or value in seen:
            return False
        parsed = urlparse(value)
        host = (parsed.hostname or "").lower().rstrip(".")
        if not host or parsed.username is not None or parsed.password is not None:
            return False
        # Allow actual thumbnail hosts such as gstatic and googleusercontent,
        # but never collect Google UI artwork hosted on google.com itself.
        if host == "google.com" or host.endswith(".google.com"):
            return False
        return True

    @staticmethod
    def _extract_google_original_urls(
        page_html: str,
        *,
        page_url: str = "",
    ) -> list[str]:
        """Extract original/source URLs, not Google's cached thumbnail URLs."""
        urls: list[str] = []
        seen: set[str] = set()

        # Newer Google Images payloads expose ou (original) and tu (thumbnail).
        # Prefer ou and never treat arbitrary img/src values as training images.
        original_pattern = re.compile(
            r"""(?<![\w$])(?:["']ou["']|\bou\b)\s*:\s*(["'])((?:\\.|(?!\1).)*)\1"""
        )
        # Google may serialize JavaScript object literals as ou: "..." instead
        # of strict JSON keys ("ou": "..."); accept both forms.
        for match in original_pattern.finditer(page_html):
            raw = match.group(2)
            value = html.unescape(
                PlaywrightImagesScraper._decode_json_string(raw)
            ).strip().rstrip(",;")
            if not PlaywrightImagesScraper._valid_image_candidate(value, seen):
                continue
            seen.add(value)
            urls.append(value)

        # Modern AF_initDataCallback payloads may store originals as positional
        # arrays instead of object fields: [URL, original_height, original_width].
        # Match the semantic URL + dimensions tuple rather than brittle array
        # indices. Normalize JSON-escaped forward slashes before parsing.
        tuple_search_html = page_html.replace(r"\/", "/")
        image_tuple_pattern = re.compile(
            r"""\[\s*(["'])(https?://[^"'\[\]]+?)\1\s*,\s*(\d{1,5})\s*,\s*(\d{1,5})\s*\]"""
        )
        tuple_urls: list[str] = []
        for match in image_tuple_pattern.finditer(tuple_search_html):
            value = html.unescape(match.group(2)).strip().rstrip(",;")
            host = (urlparse(value).hostname or "").lower().rstrip(".")
            # Similar tuples may describe Google's cached thumbnails. Do not
            # promote Google-hosted preview URLs based on dimensions alone.
            if host == "googleusercontent.com" or host.endswith(".googleusercontent.com"):
                continue
            if not PlaywrightImagesScraper._valid_image_candidate(value, seen):
                continue
            seen.add(value)
            tuple_urls.append(value)
        if tuple_urls:
            print(
                "scrape: Google original URL payload tuples yielded "
                f"{len(tuple_urls)} source candidate(s)",
                flush=True,
            )
            urls.extend(tuple_urls)

        # Some Google Images variants expose the source image in the result link
        # rather than a serialized "ou" field: /imgres?imgurl=<original URL>.
        class SourceLinkParser(HTMLParser):
            def handle_starttag(self, tag, attrs):
                values = {
                    key.lower(): value
                    for key, value in attrs
                    if value is not None
                }
                for name in ("data-ou", "data-original-url", "data-image-url", "data-iurl"):
                    value = values.get(name, "").strip()
                    if value and PlaywrightImagesScraper._valid_image_candidate(value, seen):
                        seen.add(value)
                        urls.append(value)

                if tag.lower() != "a":
                    return
                href = values.get("href", "")
                if not href:
                    return
                absolute = urljoin("https://www.google.com/", html.unescape(href))
                parsed = urlparse(absolute)
                params = parse_qs(parsed.query)
                source_values = params.get("imgurl", []) or params.get("mediaurl", [])
                for source in source_values:
                    value = html.unescape(source).strip()
                    if PlaywrightImagesScraper._valid_image_candidate(value, seen):
                        seen.add(value)
                        urls.append(value)

        try:
            SourceLinkParser().feed(page_html)
        except Exception:
            pass

        if urls:
            return urls

        parsed_page = urlparse(page_url)
        page_host = (parsed_page.hostname or "").lower()
        on_google_host = (
            page_host == "google.com"
            or page_host.endswith(".google.com")
        )
        url_challenge = on_google_host and (
            parsed_page.path.startswith("/sorry")
            or parsed_page.path.startswith("/interstitial")
            or page_host == "consent.google.com"
        )

        # Detect visible challenge pages only after checking actual source URLs.
        challenge_markup = re.sub(
            r"(?is)<(script|style|noscript)\b[^>]*>.*?</\1\s*>",
            " ",
            page_html,
        )
        visible_text = html.unescape(
            re.sub(r"(?s)<[^>]+>", " ", challenge_markup)
        ).casefold()
        normalized_text = " ".join(visible_text.split())
        challenge_markers = (
            "our systems have detected unusual traffic",
            "detected unusual traffic from your computer network",
            "before you continue to google",
            "automated queries",
            "unusual traffic",
            "consent.google.com",
            "verify you are human",
            "confirm you are not a robot",
            "not a robot",
            "request blocked",
            "your request has been blocked",
            "webpage blocked",
            "access denied",
            "captcha",
        )
        short_block_page = (
            on_google_host
            and len(normalized_text) <= 240
            and any(
                marker in normalized_text
                for marker in (
                    "blocked",
                    "access denied",
                    "verify you are human",
                    "not a robot",
                    "unusual traffic",
                )
            )
        )
        if url_challenge or short_block_page or any(
            marker in normalized_text for marker in challenge_markers
        ):
            raise ScraperError(
                "Google returned a consent/verification page; "
                "complete it in the visible Chromium window"
            )

        return []

    @staticmethod
    def _decode_json_string(value: str) -> str:
        import json

        try:
            return json.loads(f'"{value}"')
        except (TypeError, ValueError):
            return html.unescape(value).replace(r"\/", "/")

    @staticmethod
    def _valid_google_viewer_candidate(value: str, seen: set[str]) -> bool:
        """Reject Google-hosted cache/preview URLs discovered through viewer image src."""
        if not PlaywrightImagesScraper._valid_image_candidate(value, seen):
            return False
        host = (urlparse(value).hostname or "").lower().rstrip(".")
        # Googleusercontent URLs often point to Google's resized/cached preview.
        # Explicit original-source attributes are handled by the source-first path.
        # Do not promote a generic viewer image src to an original URL.
        return not (
            host == "googleusercontent.com"
            or host.endswith(".googleusercontent.com")
        )

    @staticmethod
    def _valid_image_candidate(value: str, seen: set[str]) -> bool:
        if not value.startswith(("http://", "https://")):
            return False
        host = (urlparse(value).hostname or "").lower().rstrip(".")
        if (
            host == "google.com"
            or host.endswith(".google.com")
            or host == "gstatic.com"
            or host.endswith(".gstatic.com")
        ):
            return False
        if value in seen:
            return False
        return True
