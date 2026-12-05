from __future__ import annotations

import sys
import types

import pytest

from lora_data_maker.scrapers.debian_chromium import DebianChromium


class FakePage:
    pass


class FakeContext:
    def __init__(self):
        self.closed = False
        self.page = FakePage()
        self.cdp_target = object()
        self.cdp_calls = []
        self.added_cookies = []

    def add_cookies(self, cookies):
        self.added_cookies.extend(cookies)

    def new_page(self):
        return self.page

    def new_cdp_session(self, page):
        assert page is self.page
        return self.cdp_target

    def close(self):
        self.closed = True


class FakeChromium:
    def __init__(self):
        self.options = None
        self.context = FakeContext()

    def launch_persistent_context(self, **kwargs):
        self.options = kwargs
        return self.context


class FakePlaywright:
    def __init__(self):
        self.chromium = FakeChromium()


class FakeManager:
    def __init__(self, playwright):
        self.playwright = playwright
        self.stopped = False

    def start(self):
        return self.playwright

    def stop(self):
        self.stopped = True


def install_fake_playwright(monkeypatch):
    playwright = FakePlaywright()
    manager = FakeManager(playwright)
    package = types.ModuleType("playwright")
    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = lambda: manager
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)
    return playwright, manager


def test_debian_chromium_launches_persistent_headless_context(monkeypatch, tmp_path):
    playwright, manager = install_fake_playwright(monkeypatch)
    executable = tmp_path / "chromium"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    browser = DebianChromium(
        user_data_dir=tmp_path / "profile",
        executable=str(executable),
        timeout=7,
        headless=True,
    )
    with browser:
        page = browser.new_page()
        assert page._page is playwright.chromium.context.page
        assert page.session._session is playwright.chromium.context.cdp_target
        options = playwright.chromium.options
        assert options["user_data_dir"] == str(tmp_path / "profile")
        assert options["executable_path"] == str(executable)
        assert options["headless"] is True
        assert "--no-sandbox" in options["args"]
        assert "--disable-dev-shm-usage" in options["args"]
        assert "proxy" not in options

    assert playwright.chromium.context.closed
    assert manager.stopped


def test_debian_chromium_applies_only_validated_loopback_proxy(monkeypatch, tmp_path):
    playwright, _manager = install_fake_playwright(monkeypatch)
    executable = tmp_path / "chromium"
    executable.write_text("binary", encoding="utf-8")

    browser = DebianChromium(
        user_data_dir=tmp_path / "profile",
        executable=str(executable),
        proxy_server="http://127.0.0.1:19090",
    )
    browser.__enter__()
    try:
        assert playwright.chromium.options["proxy"] == {
            "server": "http://127.0.0.1:19090"
        }
    finally:
        browser.close()


@pytest.mark.parametrize(
    "value",
    [
        "https://127.0.0.1:8080",
        "http://0.0.0.0:8080",
        "http://user:password@127.0.0.1:8080",
        "http://127.0.0.1",
    ],
)
def test_debian_chromium_rejects_non_local_or_invalid_proxy(value, tmp_path):
    with pytest.raises(ValueError):
        DebianChromium(user_data_dir=tmp_path / "profile", proxy_server=value)


def test_debian_chromium_requires_real_chromium_binary(tmp_path):
    browser = DebianChromium(
        user_data_dir=tmp_path / "profile",
        executable=str(tmp_path / "missing-chromium"),
    )
    with pytest.raises(RuntimeError, match="Chromium executable was not found"):
        browser.__enter__()


def test_debian_chromium_applies_user_confirmed_webview_cookie_seed(monkeypatch, tmp_path):
    import json

    playwright, _manager = install_fake_playwright(monkeypatch)
    executable = tmp_path / "chromium"
    executable.write_text("binary", encoding="utf-8")
    seed = tmp_path / "example.com.json"
    cookie = {
        "name": "sessionid",
        "value": "secret-session-value",
        "url": "https://example.com/gallery",
        "path": "/",
        "secure": True,
        "expires": 1_900_000_000,
    }
    seed.write_text(json.dumps({"cookies": [cookie]}), encoding="utf-8")

    browser = DebianChromium(
        user_data_dir=tmp_path / "profile",
        executable=str(executable),
        cookie_seed_file=seed,
    )
    browser.__enter__()
    try:
        assert playwright.chromium.context.added_cookies == [cookie]
    finally:
        browser.close()


def test_android_cookie_seed_path_is_scoped_to_https_hostname(tmp_path, monkeypatch):
    from lora_data_maker.scrapers.debian_chromium import webview_cookie_session_path

    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    expected = (
        tmp_path / ".config" / "lora-data-maker" / "android-browser-sessions"
        / "www.example.com.json"
    )
    assert webview_cookie_session_path("https://www.example.com/login") == expected
    assert webview_cookie_session_path("http://www.example.com/login") is None
    assert webview_cookie_session_path("https://user:pass@example.com/") is None
