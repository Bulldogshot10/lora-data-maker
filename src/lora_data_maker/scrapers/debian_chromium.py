from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class _CdpSession:
    """Expose the small CDP surface used by the scraper over Playwright's context."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def send(self, method: str, params: dict[str, object] | None = None, **_kwargs: object) -> dict[str, Any]:
        return self._session.send(method, params or {})


class _PageAdapter:
    """Keep the scraper's page.session contract while using upstream Playwright."""

    def __init__(self, page: Any, context: Any) -> None:
        self._page = page
        self.session = _CdpSession(context.new_cdp_session(page))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._page, name)



def webview_cookie_session_path(page_url: str | None) -> Path | None:
    """Return the app-private cookie seed file for a user-confirmed HTTPS host."""
    from urllib.parse import urlsplit

    if not page_url:
        return None
    parsed = urlsplit(page_url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    hostname = parsed.hostname.encode("idna").decode("ascii").lower()
    if not re.fullmatch(r"[a-z0-9.-]{1,253}", hostname):
        return None
    return (
        Path.home()
        / ".config"
        / "lora-data-maker"
        / "android-browser-sessions"
        / f"{hostname}.json"
    )

class DebianChromium:
    """Persistent headless Chromium launched by upstream Playwright inside Debian PRoot.

    This backend is intended for the standalone Android APK's Debian guest. It
    deliberately uses the distro's Chromium package rather than downloading a
    second browser bundle. PRoot shares the Android network namespace; Chromium
    therefore runs with its sandbox disabled and remains scoped to the app UID.
    """

    def __init__(
        self,
        *,
        user_data_dir: Path | str,
        timeout: float = 20.0,
        executable: str | None = None,
        initial_url: str = "about:blank",
        proxy_server: str | None = None,
        headless: bool = True,
        cookie_seed_file: Path | str | None = None,
    ) -> None:
        if not str(user_data_dir).strip():
            raise ValueError("user_data_dir must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        self.user_data_dir = Path(user_data_dir).expanduser()
        self.timeout = float(timeout)
        self.executable = executable or "/usr/bin/chromium"
        self.initial_url = initial_url
        self.proxy_server = self._validate_proxy(proxy_server) if proxy_server else None
        self.headless = bool(headless)
        self.cookie_seed_file = Path(cookie_seed_file).expanduser() if cookie_seed_file else None
        self._playwright_manager: Any = None
        self._playwright: Any = None
        self._context: Any = None

    @staticmethod
    def _validate_proxy(value: str) -> str:
        from urllib.parse import urlsplit

        parsed = urlsplit(value)
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError("proxy_server must be a local HTTP proxy URL") from exc
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost"}
            or port is None
            or not 1 <= port <= 65535
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("proxy_server must be a local HTTP proxy URL")
        return value.rstrip("/")

    def __enter__(self) -> "DebianChromium":
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                'Debian Chromium automation requires the "playwright-linux" extra.'
            ) from exc

        if not Path(self.executable).is_file():
            raise RuntimeError(
                f"Chromium executable was not found at {self.executable!r}. "
                "Install Debian's chromium package inside the app runtime."
            )

        self.user_data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._playwright_manager = sync_playwright()
        self._playwright = self._playwright_manager.start()
        launch_options: dict[str, Any] = {
            "user_data_dir": str(self.user_data_dir),
            "executable_path": self.executable,
            "headless": self.headless,
            "timeout": int(max(self.timeout, 1.0) * 1000),
            "args": [
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--disable-software-rasterizer",
                "--disable-background-networking",
                "--disable-extensions",
                "--no-first-run",
                "--no-default-browser-check",
            ],
        }
        if self.proxy_server:
            launch_options["proxy"] = {"server": self.proxy_server}

        try:
            self._context = self._playwright.chromium.launch_persistent_context(**launch_options)
            self._apply_cookie_seed()
        except Exception:
            self._playwright_manager.stop()
            self._playwright_manager = None
            self._playwright = None
            raise
        return self


    def _apply_cookie_seed(self) -> None:
        """Apply the user-confirmed Android WebView cookies to this isolated profile."""
        seed = self.cookie_seed_file
        if seed is None or not seed.is_file() or self._context is None:
            return
        try:
            document = json.loads(seed.read_text(encoding="utf-8"))
            cookies = document.get("cookies", []) if isinstance(document, dict) else []
            valid = [
                item for item in cookies
                if isinstance(item, dict)
                and isinstance(item.get("name"), str)
                and isinstance(item.get("value"), str)
                and isinstance(item.get("url"), str)
                and item["url"].startswith("https://")
            ]
            if valid:
                self._context.add_cookies(valid)
        except Exception as exc:
            raise RuntimeError(
                f"could not load the saved Android browser session: {type(exc).__name__}"
            ) from exc

    def new_page(self) -> _PageAdapter:
        if self._context is None:
            raise RuntimeError("Debian Chromium is not running.")
        page = self._context.new_page()
        return _PageAdapter(page, self._context)

    def close(self) -> None:
        context, self._context = self._context, None
        if context is not None:
            try:
                context.close()
            except Exception:
                pass
        manager, self._playwright_manager = self._playwright_manager, None
        self._playwright = None
        if manager is not None:
            try:
                manager.stop()
            except Exception:
                pass

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
