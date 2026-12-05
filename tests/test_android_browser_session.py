from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from lora_data_maker.config import write_default_config
from lora_data_maker.dataset import DatasetProject
from lora_data_maker.paths import ProjectPaths
from lora_data_maker.web import create_app


def make_project(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    paths = ProjectPaths.from_root(root)
    paths.create_directories()
    write_default_config(paths.config, name="test", subject="person", trigger="person")
    DatasetProject.create(paths)
    return root


def test_android_browser_session_requires_the_app_token(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("LORA_DATA_MAKER_ANDROID_BROWSER_SESSION_TOKEN", raising=False)
    client = TestClient(create_app(make_project(tmp_path)))
    response = client.post(
        "/api/android/browser-session",
        json={"url": "https://example.com/gallery", "cookies": [{"name": "sid", "value": "x"}]},
    )
    assert response.status_code == 404

    monkeypatch.setenv("LORA_DATA_MAKER_ANDROID_BROWSER_SESSION_TOKEN", "expected-app-token")
    response = client.post(
        "/api/android/browser-session",
        headers={"X-App-Session-Token": "wrong-token"},
        json={"url": "https://example.com/gallery", "cookies": [{"name": "sid", "value": "x"}]},
    )
    assert response.status_code == 403


def test_android_browser_session_is_saved_in_private_host_scoped_file(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LORA_DATA_MAKER_ANDROID_BROWSER_SESSION_TOKEN", "test-app-token")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    client = TestClient(create_app(
        make_project(tmp_path),
        api_key_store_path=tmp_path / "credentials" / "api-keys.json",
        wireguard_store_dir=tmp_path / "credentials" / "wireguard",
    ))

    response = client.post(
        "/api/android/browser-session",
        headers={"X-App-Session-Token": "test-app-token"},
        json={
            "url": "https://www.example.com/gallery",
            "cookies": [
                {"name": "sessionid", "value": "secret-cookie-value"},
                {"name": "theme", "value": "dark"},
            ],
        },
    )

    assert response.status_code == 200
    assert response.json() == {"saved": 2, "host": "www.example.com"}
    destination = (
        tmp_path / ".config" / "lora-data-maker" / "android-browser-sessions"
        / "www.example.com.json"
    )
    stored = json.loads(destination.read_text(encoding="utf-8"))
    assert stored["url"] == "https://www.example.com/gallery"
    assert [item["name"] for item in stored["cookies"]] == ["sessionid", "theme"]
    assert stored["cookies"][0]["value"] == "secret-cookie-value"
    assert stored["cookies"][0]["url"] == "https://www.example.com/"
    assert "path" not in stored["cookies"][0]
    assert destination.stat().st_mode & 0o777 == 0o600


def test_android_browser_session_rejects_http_and_oversized_cookie_values(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LORA_DATA_MAKER_ANDROID_BROWSER_SESSION_TOKEN", "test-app-token")
    client = TestClient(create_app(make_project(tmp_path)))
    headers = {"X-App-Session-Token": "test-app-token"}

    http_url = client.post(
        "/api/android/browser-session",
        headers=headers,
        json={"url": "http://example.com/", "cookies": [{"name": "sid", "value": "x"}]},
    )
    assert http_url.status_code == 400

    oversized = client.post(
        "/api/android/browser-session",
        headers=headers,
        json={"url": "https://example.com/", "cookies": [{"name": "sid", "value": "x" * 17000}]},
    )
    assert oversized.status_code == 400
