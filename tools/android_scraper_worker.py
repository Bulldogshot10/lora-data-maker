#!/usr/bin/env python3
"""NDJSON worker for the standalone Android Debian scraper runtime."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, TextIO

STAGING_ROOT = Path("/opt/lora-data-maker/android-staging")
JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
BACKENDS = {
    "google",
    "duckduckgo",
    "chromium",
    "playwright-bing",
    "playwright-google",
    "playwright-site",
    "direct",
}


def emit_event(output: TextIO, value: dict[str, Any]) -> None:
    output.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    output.flush()


class LogRedirect:
    """Capture Python print output as structured worker log events."""

    def __init__(self, output: TextIO, channel: str) -> None:
        self.output = output
        self.channel = channel
        self.pending = ""

    def write(self, value: str) -> int:
        if not value:
            return 0
        self.pending += value.replace("\x00", "")
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            if line.strip():
                emit_event(
                    self.output,
                    {"type": "log", "channel": self.channel, "message": line.rstrip("\r")[:4000]},
                )
        return len(value)

    def flush(self) -> None:
        if self.pending.strip():
            emit_event(
                self.output,
                {
                    "type": "log",
                    "channel": self.channel,
                    "message": self.pending.rstrip("\r")[:4000],
                },
            )
        self.pending = ""


def resolve_job_file(
    raw_path: str | Path,
    staging_root: str | Path = STAGING_ROOT,
) -> tuple[Path, Path]:
    root_candidate = Path(staging_root)
    file_candidate = Path(raw_path)
    if root_candidate.is_symlink() or file_candidate.is_symlink() or file_candidate.parent.is_symlink():
        raise ValueError("staging root, job directory, and job file cannot be symbolic links")

    root = root_candidate.resolve()
    job_file = file_candidate.resolve()
    try:
        job_file.relative_to(root)
    except ValueError as exc:
        raise ValueError("job file must be inside the Android scraper staging root") from exc

    if job_file.name != "job.json" or not job_file.is_file():
        raise ValueError("job file must be a regular file named job.json")
    job_id = job_file.parent.name
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError("job directory must use a 32-character lowercase hexadecimal identifier")
    return job_file, job_file.parent


def load_job(
    raw_path: str | Path,
    staging_root: str | Path = STAGING_ROOT,
) -> tuple[dict[str, Any], Path]:
    job_file, job_root = resolve_job_file(raw_path, staging_root)
    if job_file.stat().st_size > 1024 * 1024:
        raise ValueError("job definition exceeds the 1 MiB size limit")

    job = json.loads(job_file.read_text(encoding="utf-8"))
    if not isinstance(job, dict):
        raise ValueError("job root must be a JSON object")
    if job.get("schema_version") != 1:
        raise ValueError("unsupported scraper job schema version")
    if job.get("job_id") != job_root.name:
        raise ValueError("job_id does not match its staging directory")

    backend = job.get("backend")
    if not isinstance(backend, str) or backend not in BACKENDS:
        raise ValueError("unsupported scraper backend")
    query = job.get("query")
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise ValueError("query must contain between 1 and 1000 characters")
    count = job.get("count", 100)
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 2000:
        raise ValueError("count must be an integer between 1 and 2000")

    known_urls = job.get("known_urls", [])
    if not isinstance(known_urls, list) or len(known_urls) > 50_000:
        raise ValueError("known_urls must be an array with at most 50000 entries")
    if any(not isinstance(item, str) or len(item) > 8192 for item in known_urls):
        raise ValueError("known_urls contains an invalid URL entry")

    output_dir = job_root / "downloads"
    cache_dir = job_root / "cache"
    for directory in (output_dir, cache_dir):
        if directory.is_symlink():
            raise ValueError("job output directories cannot be symbolic links")
    job["_output_dir"] = str(output_dir)
    job["_cache_dir"] = str(cache_dir)
    return job, job_root


def run_job(
    job: dict[str, Any],
    job_root: Path,
    output: TextIO,
    scraper_factory=None,
) -> int:
    from lora_data_maker.scrapers.manager import ScraperManager

    manager_factory = scraper_factory or ScraperManager
    output_dir = Path(job["_output_dir"])
    cache_dir = Path(job["_cache_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    cancelled = threading.Event()

    def request_cancel(_signum: int, _frame: Any) -> None:
        cancelled.set()

    old_term = signal.signal(signal.SIGTERM, request_cancel)
    old_int = signal.signal(signal.SIGINT, request_cancel)

    try:
        manager = manager_factory(
            backend=job["backend"],
            output_dir=output_dir,
            cache_dir=cache_dir,
            timeout=float(job.get("timeout", 20.0)),
            retries=int(job.get("retries", 2)),
            delay=float(job.get("delay", 1.0)),
            user_agent=job.get("user_agent"),
            max_scrolls=int(job.get("max_scrolls", 30)),
            date_from=job.get("date_from"),
            date_to=job.get("date_to"),
            proxy_url=job.get("proxy_url"),
            safe_search=bool(job.get("safe_search", False)),
            min_image_width=int(job.get("min_image_width", 256)),
            min_image_height=int(job.get("min_image_height", 256)),
            min_blur_score=float(job.get("min_blur_score", 0.0)),
            selector=job.get("selector"),
        )

        def progress(downloaded: int, target: int, message: str) -> None:
            emit_event(
                output,
                {
                    "type": "progress",
                    "job_id": job["job_id"],
                    "downloaded": downloaded,
                    "target": target,
                    "message": message[:1000],
                },
            )

        emit_event(
            output,
            {
                "type": "started",
                "job_id": job["job_id"],
                "backend": job["backend"],
                "query": job["query"],
                "target": job["count"],
            },
        )

        stdout_redirect = LogRedirect(output, "stdout")
        stderr_redirect = LogRedirect(output, "stderr")
        with contextlib.redirect_stdout(stdout_redirect), contextlib.redirect_stderr(stderr_redirect):
            downloads, failures = manager.run(
                job["query"],
                count=job["count"],
                known_urls=job.get("known_urls", []),
                progress=progress,
                cancel_event=cancelled,
            )
        stdout_redirect.flush()
        stderr_redirect.flush()

        manifest: list[dict[str, Any]] = []
        for item in downloads:
            if item.path.is_symlink():
                raise RuntimeError("scraper returned a symbolic-link output")
            resolved = item.path.resolve()
            try:
                relative = resolved.relative_to(output_dir.resolve())
            except ValueError as exc:
                raise RuntimeError("scraper returned a file outside its staging directory") from exc
            if not resolved.is_file():
                raise RuntimeError("scraper returned a missing output file")
            manifest.append(
                {
                    "relative_path": relative.as_posix(),
                    "filename": resolved.name,
                    "url": item.url,
                    "sha256": item.sha256,
                    "file_size": item.file_size,
                    "content_type": item.content_type,
                }
            )

        failure_rows = [
            {"url": getattr(image, "image_url", "")[:2048], "error": str(reason)[:1000]}
            for image, reason in failures[:2000]
        ]
        complete = {
            "type": "complete",
            "job_id": job["job_id"],
            "cancelled": bool(manager.cancelled or cancelled.is_set()),
            "downloaded": manifest,
            "failures": failure_rows,
            "last_search_error": (manager.last_search_error or "")[:2000],
        }

        destination = job_root / "result.json"
        temporary = job_root / "result.json.tmp"
        temporary.write_text(
            json.dumps(complete, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, destination)
        emit_event(
            output,
            {
                "type": "complete",
                "job_id": job["job_id"],
                "cancelled": complete["cancelled"],
                "downloaded_count": len(manifest),
                "failure_count": len(failure_rows),
                "last_search_error": complete["last_search_error"],
            },
        )
        return 0 if manifest or not manager.last_search_error else 1
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    output = sys.stdout
    if len(args) != 1:
        emit_event(
            output,
            {
                "type": "fatal",
                "error": "usage: android_scraper_worker.py <private-staging-job.json>",
            },
        )
        return 2
    try:
        job, job_root = load_job(args[0])
        return run_job(job, job_root, output)
    except Exception as error:
        emit_event(
            output,
            {
                "type": "fatal",
                "error": type(error).__name__ + ": " + str(error)[:2000],
                "traceback": traceback.format_exc()[-12000:],
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
