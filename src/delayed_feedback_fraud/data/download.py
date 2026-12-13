"""Download a registered dataset and verify its digest.

No credentials, no cookies, no scraping: a single HTTPS GET to the URL pinned in
``registry.py``, a resumable ``.part`` file, and a SHA-256 check. A digest or size
mismatch is a hard error, never a warning — silent data substitution is exactly
the failure mode this benchmark must not have.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, IO

import requests

from .registry import DatasetSpec

CHUNK = 1 << 20  # 1 MiB
ProgressFn = Callable[[int, int | None], None]


class DownloadError(RuntimeError):
    """Raised when a dataset cannot be fetched or does not match its spec."""


def _default_progress(done: int, total: int | None) -> None:
    if total:
        pct = 100.0 * done / total
        sys.stderr.write(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)")
    else:
        sys.stderr.write(f"\r  {done / 1e6:8.1f} MB")
    sys.stderr.flush()


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_dataset(path: str | Path, spec: DatasetSpec) -> tuple[bool, str]:
    """Return ``(ok, message)`` comparing size and SHA-256 with the registry."""
    path = Path(path)
    if not path.exists():
        return False, f"{path} does not exist"
    size = path.stat().st_size
    if size != spec.size_bytes:
        return False, f"size mismatch for {path.name}: got {size} bytes, expected {spec.size_bytes}"
    digest = sha256_of(path)
    if digest != spec.sha256:
        return False, (
            f"sha256 mismatch for {path.name}: got {digest}, expected {spec.sha256}. "
            "The remote file may have changed; delete it and re-download, or update registry.py deliberately."
        )
    return True, f"{path.name}: {size} bytes, sha256 ok"


def download_dataset(
    spec: DatasetSpec,
    data_dir: str | Path,
    *,
    force: bool = False,
    progress: ProgressFn | None = _default_progress,
    session: requests.Session | None = None,
    retries: int = 2,
    timeout: tuple[float, float] = (10.0, 120.0),
) -> Path:
    """Download ``spec`` into ``data_dir`` unless a verified copy is already there."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target = spec.path_in(data_dir)

    if target.exists() and not force:
        ok, message = verify_dataset(target, spec)
        if ok:
            if progress:
                sys.stderr.write(f"\n  cached: {message}\n")
            return target
        raise DownloadError(
            f"{message}\nDelete '{target}' (or pass force=True) to fetch a fresh copy of {spec.name}."
        )

    part = target.with_suffix(target.suffix + ".part")
    http = session or requests.Session()
    last_error: Exception | None = None

    for attempt in range(1, retries + 2):
        try:
            with http.get(spec.download_url, stream=True, timeout=timeout) as response:
                if response.status_code != 200:
                    raise DownloadError(
                        f"HTTP {response.status_code} for {spec.download_url} "
                        f"(dataset '{spec.name}'). This dataset may require an account."
                    )
                total_header = response.headers.get("Content-Length")
                total = int(total_header) if total_header and total_header.isdigit() else spec.size_bytes
                if total and total != spec.size_bytes:
                    raise DownloadError(
                        f"remote size {total} != registry size {spec.size_bytes} for {spec.name}; "
                        "refusing to download a file that does not match the spec"
                    )
                digest = hashlib.sha256()
                done = 0
                with part.open("wb") as handle:  # type: IO[bytes]
                    for block in response.iter_content(CHUNK):
                        if not block:
                            continue
                        handle.write(block)
                        digest.update(block)
                        done += len(block)
                        if progress:
                            progress(done, total)
            if progress:
                sys.stderr.write("\n")
            got = digest.hexdigest()
            if got != spec.sha256:
                part.unlink(missing_ok=True)
                raise DownloadError(
                    f"sha256 mismatch after download of {spec.name}: got {got}, expected {spec.sha256}"
                )
            part.replace(target)
            return target
        except DownloadError:
            raise
        except (requests.RequestException, OSError) as exc:  # network hiccup -> retry
            last_error = exc
            part.unlink(missing_ok=True)
            if attempt > retries:
                break
            time.sleep(2.0 * attempt)
    raise DownloadError(f"failed to download {spec.name} from {spec.download_url}: {last_error}")


def ensure_dataset(
    spec: DatasetSpec,
    data_dir: str | Path,
    *,
    download: bool = False,
    force: bool = False,
    progress: ProgressFn | None = _default_progress,
) -> Path:
    """Return a verified local path, downloading it only when ``download`` is true."""
    target = spec.path_in(data_dir)
    if target.exists():
        ok, message = verify_dataset(target, spec)
        if ok:
            return target
        raise DownloadError(f"{message}\nDelete '{target}' or re-run with --force.")
    if not download:
        raise DownloadError(
            f"{spec.name}: {target} not found. Run `python scripts/download_data.py --dataset {spec.name}` "
            "or pass --download."
        )
    return download_dataset(spec, data_dir, force=force, progress=progress)


def disk_usage(path: str | Path) -> str:
    total, _, free = shutil.disk_usage(Path(path).anchor or ".")
    return f"disk: {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB"
