"""Download helpers. Everything is written to the cache directory (outside git) with a manifest.

Sources (all public; licences in docs/sources.md):
- data.gov.sg v1 real-time API (Singapore Open Data Licence): pm25, psi and five weather endpoints
- data.gov.sg dataset downloads (same licence): historical 1-hr PM2.5, historical 24-hr PSI, annual
  air pollutant statistics, planning-area boundaries
- NOAA NCEI Integrated Surface Database (ISD), Changi Airport
- EDGAR v8.1 air pollutant emissions (EU JRC, CC BY 4.0)
- GECCO Industrial Challenge 2018 water quality data (Zenodo, CC BY 4.0)
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from . import config

UA = {"User-Agent": "sg-env-monitoring-qa/0.1 (public-data research script)"}
V1 = "https://api.data.gov.sg/v1/environment/"
DATASET_API = "https://api-open.data.gov.sg/v1/public/api/datasets/"

_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update(UA)
        _local.s = s
    return s


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(url: str, params: dict | None = None, retries: int = 6, timeout: int = 120) -> requests.Response:
    """GET with exponential backoff on 429/5xx and network errors. Returns the last response."""
    delay = 2.0
    last = None
    for attempt in range(retries):
        try:
            r = _session().get(url, params=params, timeout=timeout)
            last = r
            if r.status_code == 429 or r.status_code >= 500:
                # v1 answers 500 for dates before its coverage; do not hammer it
                if r.status_code >= 500 and attempt >= 2:
                    return r
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            return r
        except requests.RequestException:
            time.sleep(delay)
            delay = min(delay * 2, 60)
    if last is None:
        raise RuntimeError(f"no response from {url}")
    return last


def daterange(start: str, end: str):
    d = dt.date.fromisoformat(start)
    e = dt.date.fromisoformat(end)
    while d <= e:
        yield d
        d += dt.timedelta(days=1)


def v1_path(endpoint: str, day: dt.date, midnight: bool = False) -> Path:
    suffix = "T0000" if midnight else ""
    return config.CACHE / "datagov_v1" / endpoint / f"{day.year}" / f"{day.isoformat()}{suffix}.json.gz"


def fetch_v1(endpoint: str, day: dt.date, midnight: bool = False) -> dict:
    """One day (date=) or the 00:00 reading (date_time=) of a v1 endpoint, cached as gzip JSON.

    The v1 `date` query returns readings from 00:01 to 23:59 of the day, so the 00:00 hourly
    reading of air-quality endpoints is only reachable through `date_time` (documented in
    docs/methods.md, "API quirks").
    """
    path = v1_path(endpoint, day, midnight)
    if path.exists():
        return {"endpoint": endpoint, "day": day.isoformat(), "midnight": midnight, "status": "cached",
                "bytes": path.stat().st_size}
    params = {"date_time": f"{day.isoformat()}T00:00:00"} if midnight else {"date": day.isoformat()}
    r = get(V1 + endpoint, params=params)
    rec = {"endpoint": endpoint, "day": day.isoformat(), "midnight": midnight, "status": r.status_code,
           "bytes": len(r.content)}
    if r.status_code == 200:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wb", compresslevel=6) as f:
            f.write(r.content)
        tmp.replace(path)
        rec["sha256"] = sha256_bytes(r.content)
    return rec


def fetch_v1_range(endpoint: str, start: str, end: str, midnight: bool, workers: int = 3,
                   log_every: int = 200) -> list[dict]:
    days = list(daterange(start, end))
    out = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_v1, endpoint, d, False) for d in days]
        if midnight:
            futs += [ex.submit(fetch_v1, endpoint, d, True) for d in days]
        for i, fu in enumerate(as_completed(futs), 1):
            out.append(fu.result())
            if i % log_every == 0:
                print(f"[{endpoint}] {i}/{len(futs)} done, {time.time() - t0:.0f} s", flush=True)
    log = config.CACHE / "datagov_v1" / endpoint / "fetch_log.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["retrieved_at", "endpoint", "day", "midnight", "status", "bytes", "sha256"])
        if new:
            w.writeheader()
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        for rec in sorted(out, key=lambda r: (r["day"], r["midnight"])):
            if rec["status"] == "cached":
                continue
            w.writerow({"retrieved_at": now, **{k: rec.get(k, "") for k in w.fieldnames if k != "retrieved_at"}})
    return out


def fetch_dataset(dataset_id: str, name: str, ext: str = ".csv") -> Path:
    """data.gov.sg dataset download (initiate, poll, then S3). Cached; manifest entry written."""
    dest = config.CACHE / "datagov_datasets" / f"{name}{ext}"
    if dest.exists():
        return dest
    js0 = get(DATASET_API + dataset_id + "/initiate-download").json().get("data", {})
    # file ("blob") datasets such as GeoJSON return the URL at once; tables are prepared first
    url = js0.get("url") if "status" not in js0 and js0.get("url") and ".csv" not in js0.get("url", "") else None
    for _ in range(30):
        if url:
            break
        time.sleep(6)  # dataset downloads are limited to 2 calls per 10 s without an API key
        r = get(DATASET_API + dataset_id + "/poll-download")
        js = r.json().get("data", {})
        if js.get("status") == "DOWNLOAD_SUCCESS" or (js.get("url") and "status" not in js):
            url = js["url"]
            break
    if url is None:
        raise RuntimeError(f"download of {dataset_id} did not complete")
    r = get(url)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    meta = get("https://api-production.data.gov.sg/v2/public/api/datasets/" + dataset_id + "/metadata").json()
    _manifest_add("datagov_datasets", {
        "name": name, "dataset_id": dataset_id, "file": dest.name, "bytes": len(r.content),
        "sha256": sha256_bytes(r.content),
        "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "title": meta.get("data", {}).get("name"), "last_updated": meta.get("data", {}).get("lastUpdatedAt"),
        "coverage_start": meta.get("data", {}).get("coverageStart"),
        "coverage_end": meta.get("data", {}).get("coverageEnd"),
    })
    return dest


def fetch_url(url: str, rel: str, group: str) -> Path:
    """Generic cached download of a single file into CACHE/<group>/<rel>."""
    dest = config.CACHE / group / rel
    if dest.exists():
        return dest
    r = get(url, timeout=600)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    _manifest_add(group, {"url": url, "file": rel, "bytes": len(r.content), "sha256": sha256_bytes(r.content),
                          "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    return dest


_mlock = threading.Lock()


def _manifest_add(group: str, entry: dict) -> None:
    p = config.CACHE / group / "manifest.json"
    with _mlock:
        p.parent.mkdir(parents=True, exist_ok=True)
        items = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        items = [e for e in items if e.get("file") != entry.get("file")] + [entry]
        p.write_text(json.dumps(items, indent=1), encoding="utf-8")


def load_v1(endpoint: str, day: dt.date, midnight: bool = False) -> dict | None:
    p = v1_path(endpoint, day, midnight)
    if not p.exists():
        return None
    with gzip.open(p, "rb") as f:
        return json.loads(f.read().decode("utf-8"))
