#!/usr/bin/env python3
"""
mammalSearch/fetch_sightings.py

Polls the iNaturalist public API for Orcinus orca (orca/SRKW) observations
in the Salish Sea corridor, writes a MUTE-compatible sightings.yaml, and
maintains a rolling log.

Source: https://api.inaturalist.org/v1/observations
No authentication required.

Run:  python3 fetch_sightings.py
Stop: Ctrl+C

Output files (this directory):
  sightings.yaml  — updated on every poll
  search.log      — timestamped activity log
"""

import json
import logging
import signal
import sys
import time
import urllib.request
import urllib.parse
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

# ── Configuration ──────────────────────────────────────────────────────────────

API_URL    = "https://api.inaturalist.org/v1/observations"
TAXON_NAME = "Orcinus orca"   # orca / SRKW

# Bounding box: full Salish Sea corridor (Vancouver → Pacific)
BBOX = dict(nelat=50.0, nelng=-122.0, swlat=47.5, swlng=-125.0)

STALE_DAYS = 3       # demo window — production would be ~3 hours
POLL_SEC   = 60      # seconds between polls
PER_PAGE   = 100

HERE     = Path(__file__).parent
OUT_YAML = HERE / "sightings.yaml"
LOG_FILE = HERE / "search.log"
VAN_TZ   = ZoneInfo("America/Vancouver")

# ── Logging ────────────────────────────────────────────────────────────────────

log = logging.getLogger("mammalSearch")
log.setLevel(logging.DEBUG)
_fmt = logging.Formatter("%(asctime)s [%(levelname)-7s] %(message)s",
                         datefmt="%Y-%m-%d %H:%M:%S")
_fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
_fh.setFormatter(_fmt)
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
log.addHandler(_fh)
log.addHandler(_sh)

# ── API fetch ──────────────────────────────────────────────────────────────────

def fetch_observations(d1: str) -> list:
    """Return list of raw observation dicts from iNaturalist."""
    params = urllib.parse.urlencode({
        "taxon_name": TAXON_NAME,
        "d1":         d1,              # earliest date (YYYY-MM-DD)
        "order_by":   "observed_on",
        "order":      "desc",
        "per_page":   PER_PAGE,
        **BBOX,
    })
    url = f"{API_URL}?{params}"
    log.debug(f"GET {url}")
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "MUTE-mammalSearch/1.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = resp.read().decode("utf-8")
    data = json.loads(body)
    return data.get("results", [])

# ── Record parser ──────────────────────────────────────────────────────────────

_first_seen = False

def _dump_fields(rec: dict):
    log.info("── First record fields (verification) ──")
    for k, v in rec.items():
        snippet = str(v)[:80].replace("\n", " ")
        log.info(f"  {k!r:30s} → {snippet!r}")
    log.info("─────────────────────────────────────────")

def parse_record(raw: dict) -> "dict | None":
    global _first_seen
    if not _first_seen:
        _first_seen = True
        _dump_fields(raw)

    try:
        # Position — iNaturalist gives "lat,lon" string in location field
        loc_str = raw.get("location") or ""
        if not loc_str:
            # fallback: try geojson
            geo = raw.get("geojson") or {}
            coords = geo.get("coordinates")
            if coords:
                lon, lat = float(coords[0]), float(coords[1])
            else:
                log.warning(f"  skipped (no position): iNat#{raw.get('id','?')}")
                return None
        else:
            lat_s, lon_s = loc_str.split(",", 1)
            lat, lon = float(lat_s), float(lon_s)

        # Timestamp — prefer time_observed_at (has time), fall back to observed_on (date only)
        ts_raw = raw.get("time_observed_at") or raw.get("observed_on") or ""
        try:
            # time_observed_at is ISO with offset, e.g. "2026-06-24T23:13:37-07:00"
            ts = datetime.fromisoformat(ts_raw)
            ts_van = ts.astimezone(VAN_TZ)
            sighted_at = ts_van.strftime("%Y-%m-%d %H:%M PDT")
        except Exception:
            sighted_at = ts_raw or "unknown"

        # Description — combine place, observer notes, and quality grade
        parts = []
        place = raw.get("place_guess") or ""
        if place:
            parts.append(place)
        desc = (raw.get("description") or "").strip()
        if desc:
            parts.append(desc[:120])
        quality = raw.get("quality_grade") or ""
        if quality == "research":
            parts.append("research-grade")
        taxon_name = (raw.get("taxon") or {}).get("name") or TAXON_NAME
        description = " — ".join(parts) if parts else taxon_name

        return {
            "lat":         round(lat, 6),
            "lon":         round(lon, 6),
            "direction":   None,   # iNaturalist does not record direction
            "speed_kmh":   None,
            "sighted_at":  sighted_at,
            "species":     0,      # SRKW → species 0 in MUTE
            "description": description,
            "_id":         raw.get("id"),
        }
    except Exception as e:
        log.warning(f"  parse error on iNat#{raw.get('id','?')}: {e}")
        return None

# ── YAML writer ────────────────────────────────────────────────────────────────

def write_yaml(entries: list, updated_at: datetime, raw_count: int):
    bbox_str = (f"{BBOX['swlat']}–{BBOX['nelat']}°N  "
                f"{BBOX['swlng']}–{BBOX['nelng']}°E")
    lines = [
        f"# Generated by mammalSearch/fetch_sightings.py",
        f"# Last updated : {updated_at.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"# Source       : iNaturalist API  ({TAXON_NAME})",
        f"# Area         : {bbox_str}",
        f"# Window       : last {STALE_DAYS} day(s)",
        f"# API returned : {raw_count} record(s)  |  written: {len(entries)}",
        f"# Do not hand-edit — overwritten every {POLL_SEC}s",
        "",
        "sightings:",
    ]
    if not entries:
        lines.append("  []  # no observations in the current window")
    else:
        for e in entries:
            dir_str  = e["direction"] if e["direction"] else "null"
            desc_str = e["description"].replace('"', "'")
            lines += [
                f"  - lat: {e['lat']}",
                f"    lon: {e['lon']}",
                f"    direction: {dir_str}",
                f"    speed_kmh: null",
                f'    sighted_at: "{e["sighted_at"]}"',
                f"    species: {e['species']}",
                f'    description: "{desc_str}"',
                "",
            ]
    OUT_YAML.write_text("\n".join(lines), encoding="utf-8")

# ── Main loop ──────────────────────────────────────────────────────────────────

def main():
    log.info("═" * 56)
    log.info("  mammalSearch — iNaturalist SRKW observer")
    log.info("═" * 56)
    log.info(f"  Taxon   : {TAXON_NAME}")
    log.info(f"  Area    : SW({BBOX['swlat']},{BBOX['swlng']}) → NE({BBOX['nelat']},{BBOX['nelng']})")
    log.info(f"  Window  : last {STALE_DAYS} day(s)")
    log.info(f"  Output  : {OUT_YAML}")
    log.info(f"  Log     : {LOG_FILE}")
    log.info(f"  Polling : every {POLL_SEC}s  |  Ctrl+C to stop")
    log.info("─" * 56)

    def _stop(sig, frame):
        log.info("Interrupted — shutting down cleanly.")
        sys.exit(0)

    signal.signal(signal.SIGINT,  _stop)
    signal.signal(signal.SIGTERM, _stop)

    poll_num = 0
    while True:
        poll_num += 1
        d1 = (datetime.now(tz=timezone.utc) - timedelta(days=STALE_DAYS)).strftime("%Y-%m-%d")
        log.info(f"Poll #{poll_num}  —  d1={d1}")

        entries   = []
        raw_count = 0

        try:
            raw_records = fetch_observations(d1)
            raw_count   = len(raw_records)
            log.info(f"  API returned {raw_count} record(s)")

            seen_ids = set()
            for r in raw_records:
                entry = parse_record(r)
                if entry is None:
                    continue
                rid = entry.pop("_id")
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                entries.append(entry)
                log.info(
                    f"  ✓ [{entry['sighted_at']}]  "
                    f"{entry['lat']:.4f}°N {entry['lon']:.4f}°E  "
                    f"— {entry['description'][:60]}"
                )

            skipped = raw_count - len(entries)
            if skipped:
                log.warning(f"  {skipped} record(s) skipped (no position or parse error)")

        except urllib.error.URLError as e:
            log.error(f"  Network error: {e.reason}")
        except json.JSONDecodeError as e:
            log.error(f"  Invalid JSON from API: {e}")
        except Exception as e:
            log.error(f"  Unexpected error: {e}", exc_info=True)

        updated_at = datetime.now(tz=VAN_TZ)
        write_yaml(entries, updated_at, raw_count)
        log.info(f"  Wrote {len(entries)} sighting(s) → {OUT_YAML.name}")
        log.info(f"  Sleeping {POLL_SEC}s...")
        time.sleep(POLL_SEC)

if __name__ == "__main__":
    main()
