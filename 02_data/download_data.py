"""
Download the StatsBomb open-data subset frozen in 02_data/config_frozen.json.

Design notes
------------
* Only ``competitions.json``, ``matches/{cid}/{sid}.json`` and ``events/{match_id}.json``
  are fetched. Lineups / 360 frames are not needed for the pre-shot path features.
* Downloads are resumable: an existing non-empty file is skipped.
* Three mirrors are tried in order for every file; a JSON parse check guards against
  truncated bodies returned by a proxy.
* Raw data stay under 02_data/raw and must never be redistributed (see data_source_log.md).

Usage
-----
python 02_data/download_data.py            # matches + events
python 02_data/download_data.py --stage matches
python 02_data/download_data.py --max-matches 40   # smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "02_data"
RAW = DATA / "raw"
MATCH_DIR = RAW / "matches"
EVENT_DIR = RAW / "events"
META_DIR = RAW / "meta"
LOG = ROOT / "09_logs" / "download.log"
USER_AGENT = "Mozilla/5.0 (compatible; research-pipeline/1.0)"


def log(msg: str) -> None:
    line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def fetch(path: str, timeout: int, bases: list[str], retries: int = 3) -> bytes:
    """Fetch ``path`` relative to the repo root, trying every mirror."""
    last_err: Exception | None = None
    for attempt in range(retries):
        for base in bases:
            url = base + path
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = resp.read()
                if not body:
                    raise ValueError("empty body")
                return body
            except Exception as exc:  # noqa: BLE001 - any transport error triggers a mirror hop
                last_err = exc
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed after {retries} rounds: {path} ({last_err})")


def fetch_json(path: str, timeout: int, bases: list[str], retries: int = 3):
    body = fetch(path, timeout, bases, retries)
    try:
        return json.loads(body.decode("utf-8")), body
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"invalid JSON for {path}: {exc}") from exc


def write_atomic(dest: Path, body: bytes) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(body)
    os.replace(tmp, dest)


def repo_commit(bases: list[str]) -> str:
    """Best-effort upstream commit hash for reproducibility records."""
    for url in (
        "https://api.github.com/repos/hudl/open-data/commits/master",
        "https://gh-proxy.com/https://api.github.com/repos/hudl/open-data/commits/master",
    ):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return f"{payload['sha']}|{payload['commit']['committer']['date']}"
        except Exception:  # noqa: BLE001
            continue
    return "unavailable"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["matches", "events", "all"], default="all")
    ap.add_argument("--max-matches", type=int, default=0)
    args = ap.parse_args()

    cfg = json.loads((DATA / "config_frozen.json").read_text(encoding="utf-8"))
    bases = cfg["repo"].get("download_bases") or [cfg["repo"]["raw_base"], *cfg["repo"]["mirror_bases"]]
    timeout = cfg["download"]["timeout_seconds"]
    retries = cfg["download"]["retries"]
    threads = cfg["download"]["threads"]
    comps = cfg["competitions"]

    for d in (MATCH_DIR, EVENT_DIR, META_DIR):
        d.mkdir(parents=True, exist_ok=True)

    log("=== download start ===")

    # ---- stage 0: competition index + reproducibility metadata -----------------
    comp_path = RAW / "competitions.json"
    if not comp_path.exists() or comp_path.stat().st_size == 0:
        body = fetch("data/competitions.json", timeout, bases, retries)
        write_atomic(comp_path, body)
    meta = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "upstream_commit": repo_commit(bases),
        "competitions": [c["key"] for c in comps],
        "raw_base": cfg["repo"]["raw_base"],
        "mirrors": cfg["repo"]["mirror_bases"],
    }
    (META_DIR / "download_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"upstream commit: {meta['upstream_commit']}")

    # ---- stage 1: match metadata ---------------------------------------------
    match_ids: dict[str, list[int]] = {}
    if args.stage in ("matches", "all"):
        def get_matches(comp: dict):
            dest = MATCH_DIR / f"{comp['competition_id']}_{comp['season_id']}.json"
            if dest.exists() and dest.stat().st_size > 0:
                matches = json.loads(dest.read_text(encoding="utf-8"))
            else:
                matches, body = fetch_json(
                    f"data/matches/{comp['competition_id']}/{comp['season_id']}.json",
                    timeout, bases, retries,
                )
                write_atomic(dest, body)
            return comp["key"], [m["match_id"] for m in matches], len(matches)

        with ThreadPoolExecutor(max_workers=min(threads, len(comps))) as ex:
            futs = [ex.submit(get_matches, c) for c in comps]
            for fut in as_completed(futs):
                key, ids, n = fut.result()
                match_ids[key] = ids
                log(f"matches {key}: {n}")
    else:
        for comp in comps:
            dest = MATCH_DIR / f"{comp['competition_id']}_{comp['season_id']}.json"
            matches = json.loads(dest.read_text(encoding="utf-8"))
            match_ids[comp["key"]] = [m["match_id"] for m in matches]

    all_ids = sorted({mid for ids in match_ids.values() for mid in ids})
    (META_DIR / "match_index.json").write_text(
        json.dumps(match_ids, indent=2), encoding="utf-8"
    )
    log(f"unique matches across competitions: {len(all_ids)}")
    if args.max_matches:
        all_ids = all_ids[: args.max_matches]

    # ---- stage 2: event files -------------------------------------------------
    if args.stage in ("events", "all"):
        todo = [mid for mid in all_ids if not (EVENT_DIR / f"{mid}.json").exists()
                or (EVENT_DIR / f"{mid}.json").stat().st_size == 0]
        log(f"events to fetch: {len(todo)} (already local: {len(all_ids) - len(todo)})")

        def get_events(mid: int):
            dest = EVENT_DIR / f"{mid}.json"
            for attempt in range(retries):
                try:
                    erts, body = fetch_json(f"data/events/{mid}.json", timeout, bases, 1)
                    if not isinstance(erts, list) or not erts:
                        raise ValueError("empty event list")
                    write_atomic(dest, body)
                    return mid, len(erts), None
                except Exception as exc:  # noqa: BLE001
                    if attempt == retries - 1:
                        return mid, 0, str(exc)
                    time.sleep(2 + attempt * 2)
            return mid, 0, "unreachable"

        done = fail = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futs = {ex.submit(get_events, mid): mid for mid in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                mid, n, err = fut.result()
                if err:
                    fail += 1
                    log(f"FAIL events {mid}: {err}")
                else:
                    done += 1
                if i % 100 == 0 or i == len(todo):
                    el = time.time() - t0
                    rate = i / el if el else 0
                    log(f"progress {i}/{len(todo)} ok={done} fail={fail} "
                        f"{rate:.2f} files/s eta={(len(todo)-i)/rate/60:.1f} min"
                        if rate else f"progress {i}/{len(todo)}")
        log(f"events done: ok={done} fail={fail}")

    log("=== download finished ===")

    # ---- summary --------------------------------------------------------------
    n_events = len(list(EVENT_DIR.glob("*.json")))
    size_gb = sum(f.stat().st_size for f in EVENT_DIR.glob("*.json")) / 1024**3
    log(f"local event files={n_events} raw_size={size_gb:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
