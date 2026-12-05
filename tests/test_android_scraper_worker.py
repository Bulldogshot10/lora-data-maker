from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest

WORKER_PATH = Path(__file__).resolve().parents[1] / "tools" / "android_scraper_worker.py"
SPEC = importlib.util.spec_from_file_location("android_scraper_worker", WORKER_PATH)
assert SPEC is not None and SPEC.loader is not None
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)
load_job = WORKER.load_job
resolve_job_file = WORKER.resolve_job_file
run_job = WORKER.run_job


def make_job(tmp_path: Path, *, job_id: str = "a" * 32) -> tuple[Path, Path]:
    staging_root = tmp_path / "staging"
    job_root = staging_root / job_id
    job_root.mkdir(parents=True)
    job_file = job_root / "job.json"
    job_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "job_id": job_id,
                "backend": "playwright-google",
                "query": "portrait photography",
                "count": 12,
            }
        ),
        encoding="utf-8",
    )
    return job_file, staging_root


def test_worker_accepts_job_only_inside_private_staging(tmp_path):
    job_file, root = make_job(tmp_path)
    job, job_root = load_job(job_file, root)
    assert job["job_id"] == job_root.name
    assert Path(job["_output_dir"]) == job_root / "downloads"


def test_worker_rejects_path_outside_staging(tmp_path):
    job_file, root = make_job(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(job_file.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="inside the Android scraper staging root"):
        resolve_job_file(outside, root)


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"backend": "unknown"}, "unsupported scraper backend"),
        ({"query": " "}, "query must contain"),
        ({"count": 0}, "count must be an integer"),
        ({"count": True}, "count must be an integer"),
        ({"known_urls": ["x"] * 50_001}, "known_urls must be an array"),
    ],
)
def test_worker_rejects_invalid_job_fields(tmp_path, changes, expected):
    job_file, root = make_job(tmp_path)
    document = json.loads(job_file.read_text(encoding="utf-8"))
    document.update(changes)
    job_file.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        load_job(job_file, root)


def test_worker_emits_progress_and_persists_download_manifest(tmp_path):
    job_file, root = make_job(tmp_path)
    job, job_root = load_job(job_file, root)
    downloads = Path(job["_output_dir"])
    downloads.mkdir(parents=True)

    class FakeDownload:
        def __init__(self, path: Path):
            self.path = path
            self.url = "https://example.test/image.jpg"
            self.sha256 = "f" * 64
            self.file_size = path.stat().st_size
            self.content_type = "image/jpeg"

    class FakeManager:
        def __init__(self, **_kwargs):
            self.cancelled = False
            self.last_search_error = None

        def run(self, query, *, count, known_urls, progress, cancel_event):
            target = downloads / "0001.jpg"
            target.write_bytes(b"sample-image")
            progress(1, count, "downloaded 1/12")
            return [FakeDownload(target)], []

    output = io.StringIO()
    exit_code = run_job(job, job_root, output, scraper_factory=FakeManager)
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    completed = next(event for event in events if event["type"] == "complete")
    saved = json.loads((job_root / "result.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert any(event["type"] == "progress" for event in events)
    assert completed["downloaded_count"] == 1
    assert "downloaded" not in completed
    assert saved["downloaded"][0]["relative_path"] == "0001.jpg"
    assert saved["downloaded"][0]["sha256"] == "f" * 64
