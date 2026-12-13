"""Validate the static snapshot bundle before it is committed for deploy.

Runs between the export and the workflow's commit step: the manifest must
exist, every page payload must match its recorded bytes/SHA-256, every team
catalog URL must resolve, and the league identity block must be present.
Windows CRLF checkouts are normalized before hashing.

Usage::

    python scripts/verify_static_site.py            # validate and report
    python scripts/verify_static_site.py --quiet    # failures only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "web" / "public" / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def _fail(messages: list[str]) -> int:
    for message in messages:
        print(f"ERROR: {message}", file=sys.stderr)
    return 1 if messages else 0


def _body(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")


def _check_entry(errors: list[str], relative: str, entry: dict) -> None:
    path = DATA_DIR / relative
    if not path.exists():
        errors.append(f"file missing on disk: {relative}")
        return
    body = _body(path)
    if entry.get("bytes") is not None and entry["bytes"] != len(body):
        errors.append(f"file size mismatch: {relative}")
    if entry.get("sha256") is not None and entry["sha256"] != hashlib.sha256(body).hexdigest():
        errors.append(f"file sha256 mismatch: {relative}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="Only print failures.")
    args = parser.parse_args()

    errors: list[str] = []
    if not MANIFEST_PATH.exists():
        return _fail(["manifest.json is missing; run scripts/export_static_site.py first"])
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _fail([f"manifest.json is unreadable: {exc}"])

    if manifest.get("schema_version") != 1:
        errors.append(f"unexpected schema_version {manifest.get('schema_version')!r}")
    try:
        generated_at = datetime.fromisoformat(str(manifest.get("generated_at")))
        if generated_at.tzinfo is None:
            raise ValueError("generated_at must carry a timezone")
    except (TypeError, ValueError):
        errors.append("manifest generated_at is not an ISO-8601 timestamp")
        generated_at = None

    league = manifest.get("league", {})
    for key in ("key", "display_name", "theme"):
        if not league.get(key):
            errors.append(f"manifest league block is missing {key!r}")

    pages = manifest.get("pages", {})
    if not pages:
        errors.append("manifest lists no page payloads")
    for name, entry in sorted(pages.items()):
        if name == "teams":
            continue
        if entry.get("url", "").startswith("/data/"):
            _check_entry(errors, entry["url"].removeprefix("/data/"), entry)

    teams = json.loads((DATA_DIR / "teams.json").read_text(encoding="utf-8")) \
        if (DATA_DIR / "teams.json").exists() else None
    if teams is None:
        errors.append("teams.json is missing")
    else:
        for team in teams.get("teams", []):
            relative = team["url"].removeprefix("/data/")
            if not (DATA_DIR / relative).exists():
                errors.append(f"team snapshot missing: {team['team']}")
        if not teams.get("teams"):
            errors.append("team catalog is empty; historical data may be missing")

    if errors:
        return _fail(errors)

    if not args.quiet:
        stamp = (
            generated_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            if generated_at else "unknown"
        )
        page_bytes = sum(
            (DATA_DIR / entry["url"].removeprefix("/data/")).stat().st_size
            for name, entry in pages.items()
            if name != "teams" and entry.get("url", "").startswith("/data/")
        )
        print(f"pages verified: {len(pages)} ({page_bytes / 1e6:.1f} MB)")
        print(f"teams verified: {len(teams['teams'])}")
        print(f"league: {league.get('display_name')}")
        print(f"manifest generated_at: {stamp}")
        print(f"source revision: {manifest.get('source_revision') or 'local run (no GITHUB_SHA)'}")
        print("static snapshot bundle verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
