"""Publish today's scheduled EPL forecasts with verified pre-match prices only."""

import csv
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

SPORT = "EPL"
MODEL_VERSION = "1.0.0"
PREDS_PATH = Path("data_files/upcoming_predictions.csv")
OUT_PATH = Path("data_files/best_bets_today.json")
ODDS_URL = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds"
LEAGUE_TZ = ZoneInfo("Europe/London")
EV_THRESHOLD = 0.03  # preserve the existing minimum probability edge
KICKOFF_TOLERANCE = timedelta(minutes=5)
MAX_QUOTE_AGE = timedelta(minutes=30)
MAX_FORECAST_AGE = timedelta(hours=24)
OUTCOMES = {
    "Home Win": "HomeWin_Prob",
    "Draw": "Draw_Prob",
    "Away Win": "AwayWin_Prob",
}
REQUIRED = {
    "fixture_id", "kickoff_utc", "Status", "HomeTeam", "AwayTeam",
    "PredictionGeneratedAt", *OUTCOMES.values(),
}
ALIASES = {
    "afcbournemouth": "bournemouth",
    "brightonandhovealbion": "brighton",
    "brightonhovealbion": "brighton",
    "coventry": "coventrycity",
    "hull": "hullcity",
    "ipswich": "ipswichtown",
    "leedsunited": "leeds",
    "mancity": "manchestercity",
    "manunited": "manchesterunited",
    "newcastleunited": "newcastle",
    "nottmforest": "nottinghamforest",
    "tottenhamhotspur": "tottenham",
    "westhamunited": "westham",
    "wolverhamptonwanderers": "wolves",
}


def _team_key(value):
    key = re.sub(r"[^a-z0-9]", "", str(value or "").lower())
    return ALIASES.get(key, key)


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
        return parsed if isfinite(parsed) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _american(price):
    return round((price - 1) * 100) if price >= 2 else round(-100 / (price - 1))


def _tier(rounded_edge):
    # Grid's edge-v1 thresholds, not the retired exporter's incompatible tiers.
    return "Elite" if rounded_edge >= 0.06 else "Strong"


def _load_forecasts(path, now):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED.issubset(reader.fieldnames or ()):
            raise ValueError("Upcoming prediction schema is incomplete")
        rows = list(reader)
    fixture_counts = Counter(row["fixture_id"] for row in rows)
    target = now.astimezone(LEAGUE_TZ).date()
    forecasts = []
    for row in rows:
        start = _timestamp(row["kickoff_utc"])
        generated = _timestamp(row["PredictionGeneratedAt"])
        probabilities = {name: _number(row[column]) for name, column in OUTCOMES.items()}
        if (
            not row["fixture_id"] or fixture_counts[row["fixture_id"]] != 1
            or not _team_key(row["HomeTeam"]) or not _team_key(row["AwayTeam"])
            or _team_key(row["HomeTeam"]) == _team_key(row["AwayTeam"])
            or str(row["Status"] or "").strip().upper() != "STATUS_SCHEDULED"
            or start is None or start <= now or start.astimezone(LEAGUE_TZ).date() != target
            or generated is None or not now - MAX_FORECAST_AGE <= generated <= now
            or any(p is None or not 0 <= p <= 1 for p in probabilities.values())
            or abs(sum(probabilities.values()) - 1) > 0.002
        ):
            continue
        forecasts.append((row, start, probabilities))
    return forecasts


def fetch_odds(api_key):
    query = urlencode({"regions": "uk", "markets": "h2h", "oddsFormat": "decimal"})
    # Use the documented header so the credential cannot end up in the URL.
    request = Request(f"{ODDS_URL}?{query}", headers={"x-api-key": api_key})
    with urlopen(request, timeout=15) as response:
        body = response.read(5_000_001)
    if len(body) > 5_000_000:
        raise ValueError("Odds response exceeds size limit")
    events = json.loads(body)
    if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
        raise ValueError("Odds provider did not return a list of events")
    return events


def _list(value):
    return value if isinstance(value, list) else []


def _best_quotes(events, row, start, now):
    home, away = _team_key(row["HomeTeam"]), _team_key(row["AwayTeam"])
    matches = []
    for event in events:
        provider_start = _timestamp(event.get("commence_time"))
        if (
            event.get("sport_key") == "soccer_epl"
            and isinstance(event.get("id"), str) and event["id"].strip()
            and _team_key(event.get("home_team")) == home
            and _team_key(event.get("away_team")) == away
            and provider_start and provider_start > now
            and abs(provider_start - start) <= KICKOFF_TOLERANCE
        ):
            matches.append(event)
    if len(matches) != 1:
        return {}
    event = matches[0]
    best = {}
    outcome_keys = {home: "Home Win", away: "Away Win", "draw": "Draw"}
    for book in _list(event.get("bookmakers")):
        if not isinstance(book, dict) or not isinstance(book.get("key"), str) or not book["key"].strip():
            continue
        markets = [m for m in _list(book.get("markets")) if isinstance(m, dict) and m.get("key") == "h2h"]
        if len(markets) != 1:
            continue
        market = markets[0]
        observed = _timestamp(market.get("last_update") or book.get("last_update"))
        if observed is None or not now - MAX_QUOTE_AGE <= observed <= now:
            continue
        outcome_rows = _list(market.get("outcomes"))
        if len(outcome_rows) != 3 or any(not isinstance(o, dict) for o in outcome_rows):
            continue
        prices = {outcome_keys.get(_team_key(o.get("name"))): _number(o.get("price")) for o in outcome_rows}
        if prices.keys() != OUTCOMES.keys() or any(p is None or not 1 < p <= 1000 for p in prices.values()):
            continue
        for selection, price in prices.items():
            quote = (price, observed, book["key"], event["id"])
            if selection not in best or quote > best[selection]:
                best[selection] = quote
    return best


def _make_bets(forecasts, events, now):
    index = defaultdict(list)
    for event in events:
        index[(_team_key(event.get("home_team")), _team_key(event.get("away_team")))].append(event)
    bets, priced = [], 0
    for row, start, probabilities in forecasts:
        pair = (_team_key(row["HomeTeam"]), _team_key(row["AwayTeam"]))
        quotes = _best_quotes(index[pair], row, start, now)
        priced += bool(quotes)
        for selection, (price, observed, bookmaker, quote_event_id) in quotes.items():
            probability = probabilities[selection]
            edge = probability - 1 / price
            if edge < EV_THRESHOLD:
                continue
            edge = round(edge, 4)
            selection_id = selection.lower().replace(" ", "-")
            game_time = start.isoformat()
            quote_time = observed.isoformat()
            prediction_id = f"{row['fixture_id']}:full-time-1x2:{MODEL_VERSION}:{selection_id}"
            bets.append({
                "event_id": row["fixture_id"], "prediction_id": prediction_id,
                "model_id": f"epl:{MODEL_VERSION}", "model_version": MODEL_VERSION,
                "market_id": "match-result-full-time", "selection_id": selection_id,
                "outcome_probabilities": probabilities,
                "quote_id": f"the-odds-api:{quote_event_id}:{bookmaker}:h2h:{selection_id}:{quote_time}",
                "quote_source": "the-odds-api", "bookmaker": bookmaker,
                "quote_observed_at": quote_time, "quote_timestamp_utc": quote_time,
                "odds_decimal": price, "scheduled_start": game_time,
                "scheduled_start_utc": game_time, "event_status": "scheduled",
                "game_date": start.astimezone(LEAGUE_TZ).date().isoformat(),
                "game_time": game_time,
                "game": f"{row['AwayTeam']} @ {row['HomeTeam']}",
                "home_team": row["HomeTeam"], "away_team": row["AwayTeam"],
                "bet_type": "Match Result", "pick": selection,
                "confidence": round(probability, 4), "edge": edge,
                "tier": _tier(edge), "odds": _american(price), "line": None,
                "league": "Premier League",
            })
    return sorted(bets, key=lambda bet: (-bet["edge"], bet["prediction_id"])), priced


def _write(now, status, odds_status, notes, forecast_count=0, priced_count=0, bets=()):
    payload = {
        "meta": {
            "sport": SPORT, "generated_at": now.isoformat(),
            "model_version": MODEL_VERSION, "season": str(now.astimezone(LEAGUE_TZ).year),
            "status": status, "odds_status": odds_status, "notes": notes,
            "forecast_count": forecast_count, "priced_fixture_count": priced_count,
            "unpriced_fixture_count": forecast_count - priced_count,
            "total_bets": len(bets), "tier_definition": "edge-v1", "lookahead_days": 0,
        },
        "bets": list(bets),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=OUT_PATH.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.close()
            temp_path.replace(OUT_PATH)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"[{SPORT}] Wrote {len(bets)} bets -> {OUT_PATH} ({status}: {notes})")


def main(*, now=None):
    started = now or datetime.now(timezone.utc)
    try:
        forecasts = _load_forecasts(PREDS_PATH, started)
    except FileNotFoundError:
        _write(started, "pipeline_pending", "not_requested", "Missing upcoming_predictions.csv; run scripts/precompute_predictions.py.")
        return
    except (OSError, ValueError, csv.Error):
        _write(started, "pipeline_failed", "not_requested", "Could not read the current EPL forecast cache.")
        return
    if not forecasts:
        _write(started, "no_picks", "not_requested", "No eligible scheduled EPL forecasts remain today.")
        return
    api_key = os.environ.get("ODDS_API_KEY", "").strip()
    if not api_key:
        _write(started, "pipeline_pending", "not_configured", "EPL forecasts are unpriced: no enabled The Odds API key.", len(forecasts))
        return
    try:
        events = fetch_odds(api_key)
    except (OSError, ValueError):
        # HTTP errors embed the request URL; never echo provider exceptions or bodies.
        _write(now or datetime.now(timezone.utc), "pipeline_failed", "fetch_failed", "EPL odds request failed; all unverified prices withheld.", len(forecasts))
        return
    ended = now or datetime.now(timezone.utc)
    forecasts = [f for f in forecasts if f[1] > ended]
    if not forecasts:
        _write(ended, "no_picks", "not_needed", "No eligible EPL fixtures remain before kickoff.")
        return
    bets, priced = _make_bets(forecasts, events, ended)
    if not priced:
        _write(ended, "pipeline_pending", "no_verified_quotes", "No reliably matched, recent pre-match EPL odds.", len(forecasts))
        return
    notes = "Qualified EPL picks." if bets else "No verified EPL prices cleared the 3% minimum edge."
    _write(ended, "ok" if bets else "no_picks", "partial" if priced < len(forecasts) else "verified",
           notes, len(forecasts), priced, bets)


if __name__ == "__main__":
    main()
