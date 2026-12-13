"""Build the semantic JSON payloads consumed by the React site.

This exporter replaces the Streamlit UI layer for static hosting: it reads the
league's committed data artifacts and calls the shared core's non-UI functions
(risk scoring, goal-market enrichment) to produce one JSON file per page plus
per-team deep-dive files. No Streamlit code runs anywhere — the React
application renders these payloads with its own components.

Outputs (under web/public/data):
    manifest.json     league identity + theme + page catalog + file hashes
    overview.json     fixtures table + dataset metrics
    predictions.json  full per-match predictions with risk assessments
    standings.json    league table computed from historical results
    teams.json        team index + data dictionary
    teams/<slug>.json per-team metrics + curated match log
    statistics.json   league summary, top scorers, referee analysis
    model-lab.json    latest evaluation metrics + history
    raw-data.json     data-file inventory
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pitch_oracle_core.predictions import add_goal_market_predictions
from pitch_oracle_core.risk import (
    HIGH_RISK_MAX,
    LOW_RISK_MAX,
    MODERATE_RISK_MAX,
    calculate_prediction_risk,
    get_prediction_guidance,
    get_risk_category,
)

HISTORICAL_CANDIDATES = (
    "combined_historical_data_with_calculations_new.csv",
    "combined_historical_data_with_calculations.csv",
    "combined_historical_data.csv",
)

TEAM_VIEWS = {
    "Results": ("Match date", "Opponent", "Venue", "Result", "Score",
                "Shots", "Shots on target"),
    "Performance": ("Match date", "Opponent", "Venue", "Result",
                    "Rolling xG (L5)", "Venue form points (L5)",
                    "Rolling goal difference (L5)", "Rest days"),
    "Discipline": ("Match date", "Opponent", "Venue", "Result", "Corners",
                   "Fouls", "Yellow cards", "Red cards"),
}

TEAM_DICTIONARY = (
    ("Match date", "Calendar date of the completed fixture.", "MatchDate", "All"),
    ("Opponent", "The selected team's opponent.", "HomeTeam / AwayTeam", "All"),
    ("Venue", "Whether the selected team played at home or away.", "Team role", "All"),
    ("Result", "Win, draw, or loss from the selected team's perspective.", "FullTimeResult", "All"),
    ("Score", "Full-time score with the selected team's goals shown first.",
     "FullTimeHomeGoals / FullTimeAwayGoals", "Results"),
    ("Shots", "Total shots attempted by the selected team.",
     "HomeShots / AwayShots", "Results"),
    ("Shots on target", "Selected-team shots that were on target.",
     "HomeShotsOnTarget / AwayShotsOnTarget", "Results"),
    ("Rolling xG (L5)", "Pre-match average expected-goals proxy over the previous "
     "five matches in the same venue role.", "HomexG_Avg_L5 / AwayxG_Avg_L5", "Performance"),
    ("Venue form points (L5)", "Points earned over the previous five home or away "
     "matches, out of 15.", "HomeTeamPointsLast5 / AwayTeamPointsLast5", "Performance"),
    ("Rolling goal difference (L5)", "Average goals scored minus goals conceded over "
     "the previous five matches in the same venue role.",
     "HomeGoalDiff_Avg_L5 / AwayGoalDiff_Avg_L5", "Performance"),
    ("Rest days", "Days since the selected team's previous fixture.",
     "HomeRestDays / AwayRestDays", "Performance"),
    ("Corners", "Corners won by the selected team.", "HomeCorners / AwayCorners", "Discipline"),
    ("Fouls", "Fouls committed by the selected team.", "HomeFouls / AwayFouls", "Discipline"),
    ("Yellow cards", "Yellow cards shown to the selected team.",
     "HomeYellowCards / AwayYellowCards", "Discipline"),
    ("Red cards", "Red cards shown to the selected team.",
     "HomeRedCards / AwayRedCards", "Discipline"),
)


def read_csv(data_dir: Path, filename: str) -> pd.DataFrame:
    """Delimiter-sniffing CSV reader mirroring the core's tolerant loader."""
    target = data_dir / filename
    if not target.exists():
        return pd.DataFrame()
    try:
        with open(target, "r", encoding="utf-8-sig", errors="replace") as stream:
            header = stream.readline()
        delimiter = "\t" if header.count("\t") > header.count(",") else ","
        return pd.read_csv(target, sep=delimiter, low_memory=False)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


def historical_frame(data_dir: Path) -> pd.DataFrame:
    for filename in HISTORICAL_CANDIDATES:
        frame = read_csv(data_dir, filename)
        if not frame.empty:
            return frame
    return pd.DataFrame()


def clean(value):
    """JSON-safe scalar conversion: NaN/NaT become None."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def records(frame: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Ordered, JSON-safe records limited to the requested columns."""
    if frame is None or frame.empty:
        return []
    present = [column for column in columns if column in frame.columns]
    return [
        {column: clean(row[column]) for column in present}
        for _, row in frame.iterrows()
    ]


# ── overview ──────────────────────────────────────────────────────────────────

def build_overview(data_dir: Path) -> dict:
    upcoming = read_csv(data_dir, "upcoming_fixtures.csv")
    historical = historical_frame(data_dir)
    fixtures = records(
        upcoming, ["Date", "Time", "HomeTeam", "AwayTeam", "Status"]
    )
    return {
        "metrics": {
            "upcoming": len(upcoming),
            "historical": len(historical),
            "refreshed": datetime.now().strftime("%b %d, %Y"),
        },
        "fixtures": [
            {
                "date": row.get("Date"),
                "kickoff": row.get("Time"),
                "home": row.get("HomeTeam"),
                "away": row.get("AwayTeam"),
                "status": (
                    str(row.get("Status")).replace("STATUS_", "").title()
                    if row.get("Status") else None
                ),
            }
            for row in fixtures
        ],
    }


# ── predictions ──────────────────────────────────────────────────────────────

def prediction_weather(row: pd.Series) -> str:
    def first(*keys):
        for key in keys:
            value = row.get(key)
            if value is None or pd.isna(value):
                continue
            if str(value).strip() not in {"", "Unknown", "nan"}:
                return value
        return None

    parts = []
    if (condition := first("WeatherDescription", "WeatherCondition", "Weather", "Forecast")) is not None:
        parts.append(str(condition))
    if (temperature := first("Temperature", "TemperatureC", "ForecastTemperature")) is not None:
        parts.append(f"{float(temperature):.1f}°C")
    if (precipitation := first("Precipitation", "PrecipitationMm", "ForecastPrecipitation")) is not None:
        parts.append(f"{float(precipitation):.1f} mm rain")
    if (wind := first("WindSpeed", "WindSpeedMs", "ForecastWindSpeed")) is not None:
        parts.append(f"{float(wind):.1f} m/s wind")
    if (humidity := first("Humidity", "HumidityPct", "ForecastHumidity")) is not None:
        parts.append(f"{float(humidity):.0f}% humidity")
    if parts:
        return " · ".join(parts)
    match_date = pd.to_datetime(row.get("Date", row.get("MatchDate")), errors="coerce")
    if pd.notna(match_date) and match_date.normalize() > pd.Timestamp.now().normalize() + pd.Timedelta(days=16):
        return "Available closer to kickoff"
    return "Forecast temporarily unavailable"


def prediction_commentary(row: pd.Series) -> str:
    probabilities = {
        "Home win": float(row["HomeWin_Prob"]),
        "Draw": float(row["Draw_Prob"]),
        "Away win": float(row["AwayWin_Prob"]),
    }
    outcome, confidence = max(probabilities.items(), key=lambda item: item[1])
    home, away = row.get("HomeTeam", "Home"), row.get("AwayTeam", "Away")
    if outcome == "Home win":
        pick = f"{home} to win"
    elif outcome == "Away win":
        pick = f"{away} to win"
    else:
        pick = "a draw"
    lines = [
        f"**Model lean:** {pick} ({confidence:.1%})",
        f"**Risk level:** {row.get('Risk_Category', 'Unavailable')}",
    ]
    referee = row.get("Referee")
    if pd.notna(referee) and str(referee).strip():
        career = []
        for key, label in (
            ("RefereeCareerGames", "career matches"),
            ("RefereeCareerYellow", "yellow cards"),
            ("RefereeCareerRed", "red cards"),
        ):
            value = row.get(key)
            if pd.notna(value) and float(value) > 0:
                career.append(f"{float(value):.0f} {label}")
        referee_line = f"**Referee:** {referee}"
        if career:
            referee_line += f" ({', '.join(career)})"
        lines.append(referee_line)
    bet = row.get("BetRecommendation")
    if pd.notna(bet):
        bet_line = f"**Bet recommendation:** {bet}"
        reason = row.get("BetReason")
        if pd.notna(reason):
            bet_line += f" — {reason}"
        lines.append(bet_line)
    markets = []
    for label, key, fmt in (
        ("Expected total goals", "ExpectedTotalGoals", "{:.2f}"),
        ("Over 2.5", "Over2_5Prob", "{:.1%}"),
        ("Under 2.5", "Under2_5Prob", "{:.1%}"),
        ("BTTS", "BTTSProb", "{:.1%}"),
    ):
        value = row.get(key)
        if pd.notna(value):
            markets.append(f"{label}: {fmt.format(float(value))}")
    lines.append(f"**Goal outlook:** {' · '.join(markets) if markets else 'Unavailable'}")
    lines.append(f"**Expected weather:** {prediction_weather(row)}")
    return "\n".join(lines)


def build_predictions(data_dir: Path) -> dict:
    frame = read_csv(data_dir, "upcoming_predictions.csv")
    if frame.empty:
        frame = read_csv(data_dir, "upcoming_fixtures.csv")
    if frame.empty:
        return {"matches": [], "teams": []}

    add_goal_market_predictions(frame)

    assignments = read_csv(data_dir, "referees.csv")
    if not assignments.empty:
        date_column = "Date" if "Date" in assignments.columns else assignments.columns[0]
        assignments[date_column] = pd.to_datetime(
            assignments[date_column], errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        referee_columns = [
            "Referee", "RefereeCareerGames", "RefereeCareerYellow", "RefereeCareerRed",
        ]
        for column in referee_columns:
            if column not in assignments.columns:
                assignments[column] = pd.NA
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        frame = frame.merge(
            assignments[["HomeTeam", "AwayTeam", "Date", *referee_columns]],
            on=["HomeTeam", "AwayTeam", "Date"], how="left",
        )
        frame["Referee"] = frame["Referee"].fillna("Not yet assigned")
    else:
        frame["Referee"] = "Not yet assigned"
        for column in ("RefereeCareerGames", "RefereeCareerYellow", "RefereeCareerRed"):
            frame[column] = pd.NA

    # Risk assessment via the shared core, exactly as the Streamlit page did.
    probability_columns = ["HomeWin_Prob", "Draw_Prob", "AwayWin_Prob"]
    if set(probability_columns).issubset(frame.columns):
        probabilities = frame[probability_columns].apply(pd.to_numeric, errors="coerce")
        assessments = []
        for values in probabilities.itertuples(index=False, name=None):
            try:
                risk, confidence = calculate_prediction_risk(values)
                category, _ = get_risk_category(risk)
                recommendation, _ = get_prediction_guidance(values, risk)
            except ValueError:
                risk, confidence, category, recommendation = float("nan"), float("nan"), "Unavailable", "Unavailable"
            assessments.append((confidence, risk, category, recommendation))
        frame[["Confidence_Score", "Risk_Score", "Risk_Category", "Recommendation"]] = assessments

    teams = sorted(
        set(frame.get("HomeTeam", pd.Series(dtype=str)).dropna())
        | set(frame.get("AwayTeam", pd.Series(dtype=str)).dropna())
    )

    matches = []
    for _, row in frame.iterrows():
        home = row.get("HomeTeam")
        away = row.get("AwayTeam")
        probabilities = {
            "home": clean(row.get("HomeWin_Prob")),
            "draw": clean(row.get("Draw_Prob")),
            "away": clean(row.get("AwayWin_Prob")),
        }
        numeric = {
            key: value for key, value in probabilities.items() if value is not None
        }
        picked = max(numeric, key=numeric.get) if numeric else None
        matches.append({
            "date": row.get("Date"),
            "kickoff": row.get("Time"),
            "home": home,
            "away": away,
            "status": (
                str(row.get("Status")).replace("STATUS_", "").title()
                if row.get("Status") else None
            ),
            "probabilities": probabilities,
            "picked": picked,
            "modelPick": row.get("PredictedResult"),
            "modelLean": row.get("ModelLean"),
            "leanProbability": row.get("ModelLeanProbability"),
            "confidence": clean(row.get("Confidence_Score")),
            "riskScore": clean(row.get("Risk_Score")),
            "riskCategory": row.get("Risk_Category"),
            "recommendation": row.get("Recommendation"),
            "betRecommendation": row.get("BetRecommendation"),
            "betReason": row.get("BetReason"),
            "goalOutlook": {
                "expectedTotal": clean(row.get("ExpectedTotalGoals")),
                "over25": clean(row.get("Over2_5Prob")),
                "under25": clean(row.get("Under2_5Prob")),
                "btts": clean(row.get("BTTSProb")),
            },
            "referee": {
                "name": row.get("Referee"),
                "careerGames": clean(row.get("RefereeCareerGames")),
                "careerYellow": clean(row.get("RefereeCareerYellow")),
                "careerRed": clean(row.get("RefereeCareerRed")),
            },
            "commentary": prediction_commentary(row),
        })

    return {
        "matches": matches,
        "teams": teams,
        "riskBands": {
            "low": LOW_RISK_MAX,
            "moderate": MODERATE_RISK_MAX,
            "high": HIGH_RISK_MAX,
        },
        "methodology": (
            f"Low risk (0–{LOW_RISK_MAX:.0f}): more decisive model prediction. "
            f"Moderate risk ({LOW_RISK_MAX:.0f}–{MODERATE_RISK_MAX:.0f}): usable lean "
            f"with meaningful uncertainty. High risk ({MODERATE_RISK_MAX:.0f}–"
            f"{HIGH_RISK_MAX:.0f}): ambiguous outcome probabilities. Critical risk "
            f"(>{HIGH_RISK_MAX:.0f}): close to a three-way toss-up. Risk combines the "
            "leading probability with its margin over the runner-up. It describes "
            "model ambiguity, not betting value."
        ),
    }


# ── standings ────────────────────────────────────────────────────────────────

def build_standings(historical: pd.DataFrame) -> dict:
    required = {"HomeTeam", "AwayTeam", "FullTimeHomeGoals", "FullTimeAwayGoals"}
    if not required.issubset(historical.columns):
        return {"table": []}
    rows: dict[str, dict] = {}
    for _, match in historical.iterrows():
        try:
            home, away = match["HomeTeam"], match["AwayTeam"]
            hg, ag = int(match["FullTimeHomeGoals"]), int(match["FullTimeAwayGoals"])
        except (TypeError, ValueError):
            continue
        for team in (home, away):
            rows.setdefault(
                team, {"played": 0, "wins": 0, "draws": 0, "losses": 0, "gf": 0, "ga": 0, "points": 0}
            )
        rows[home]["played"] += 1; rows[away]["played"] += 1
        rows[home]["gf"] += hg; rows[home]["ga"] += ag
        rows[away]["gf"] += ag; rows[away]["ga"] += hg
        if hg > ag:
            rows[home]["wins"] += 1; rows[away]["losses"] += 1; rows[home]["points"] += 3
        elif ag > hg:
            rows[away]["wins"] += 1; rows[home]["losses"] += 1; rows[away]["points"] += 3
        else:
            rows[home]["draws"] += 1; rows[away]["draws"] += 1
            rows[home]["points"] += 1; rows[away]["points"] += 1
    table = [
        {"team": team, "gd": stats["gf"] - stats["ga"], **stats}
        for team, stats in rows.items()
    ]
    table.sort(key=lambda row: (row["points"], row["gd"], row["gf"]), reverse=True)
    for position, row in enumerate(table, start=1):
        row["pos"] = position
    return {"table": table}


# ── team deep dive ───────────────────────────────────────────────────────────

def team_match_log(historical: pd.DataFrame, team: str) -> list[dict]:
    matches = historical[
        (historical.get("HomeTeam") == team) | (historical.get("AwayTeam") == team)
    ].copy()
    if matches.empty:
        return []
    matches["_match_date"] = pd.to_datetime(matches.get("MatchDate"), errors="coerce")
    matches = matches.sort_values("_match_date", ascending=False, kind="stable")

    def number(match: pd.Series, key: str):
        value = match.get(key)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    rows = []
    for _, match in matches.iterrows():
        is_home = match.get("HomeTeam") == team
        prefix, other = ("Home", "Away") if is_home else ("Away", "Home")
        raw_result = match.get("FullTimeResult")
        if raw_result == "D":
            result = "D"
        elif (is_home and raw_result == "H") or (not is_home and raw_result == "A"):
            result = "W"
        elif raw_result in {"H", "A"}:
            result = "L"
        else:
            result = None
        goals_for = number(match, f"FullTime{prefix}Goals")
        goals_against = number(match, f"FullTime{other}Goals")
        score = (
            f"{int(goals_for)}–{int(goals_against)}"
            if goals_for is not None and goals_against is not None else "—"
        )
        rows.append({
            "Match date": clean(match.get("MatchDate")),
            "Opponent": match.get(f"{other}Team", "—"),
            "Venue": "Home" if is_home else "Away",
            "Result": result,
            "Score": score,
            "Shots": number(match, f"{prefix}Shots"),
            "Shots on target": number(match, f"{prefix}ShotsOnTarget"),
            "Rolling xG (L5)": number(match, f"{prefix}xG_Avg_L5"),
            "Venue form points (L5)": number(match, f"{prefix}TeamPointsLast5"),
            "Rolling goal difference (L5)": number(match, f"{prefix}GoalDiff_Avg_L5"),
            "Rest days": number(match, f"{prefix}RestDays"),
            "Corners": number(match, f"{prefix}Corners"),
            "Fouls": number(match, f"{prefix}Fouls"),
            "Yellow cards": number(match, f"{prefix}YellowCards"),
            "Red cards": number(match, f"{prefix}RedCards"),
        })
    return rows


def team_metrics(historical: pd.DataFrame, team: str) -> dict:
    home = historical[historical.get("HomeTeam") == team]
    away = historical[historical.get("AwayTeam") == team]
    goals_for = (
        pd.to_numeric(home.get("FullTimeHomeGoals"), errors="coerce").sum()
        + pd.to_numeric(away.get("FullTimeAwayGoals"), errors="coerce").sum()
    )
    goals_against = (
        pd.to_numeric(home.get("FullTimeAwayGoals"), errors="coerce").sum()
        + pd.to_numeric(away.get("FullTimeHomeGoals"), errors="coerce").sum()
    )
    return {
        "matches": int(len(home) + len(away)),
        "goalsFor": int(goals_for),
        "goalsAgainst": int(goals_against),
    }


def build_team_payload(historical: pd.DataFrame, team: str) -> dict:
    return {
        "team": team,
        "metrics": team_metrics(historical, team),
        "views": {view: list(columns) for view, columns in TEAM_VIEWS.items()},
        "log": team_match_log(historical, team),
    }


# ── statistics ───────────────────────────────────────────────────────────────

def build_statistics(data_dir: Path, historical: pd.DataFrame) -> dict:
    if historical.empty:
        return {"available": False}
    home_goals = pd.to_numeric(historical.get("FullTimeHomeGoals"), errors="coerce")
    away_goals = pd.to_numeric(historical.get("FullTimeAwayGoals"), errors="coerce")
    total = len(historical)
    results = (
        historical["FullTimeResult"].value_counts()
        if "FullTimeResult" in historical else pd.Series(dtype=int)
    )
    summary = [
        {"measure": "Home wins", "value": int(results.get("H", 0)), "share": results.get("H", 0) / total},
        {"measure": "Draws", "value": int(results.get("D", 0)), "share": results.get("D", 0) / total},
        {"measure": "Away wins", "value": int(results.get("A", 0)), "share": results.get("A", 0) / total},
        {"measure": "Average home goals", "value": round(float(home_goals.mean()), 2), "share": None},
        {"measure": "Average away goals", "value": round(float(away_goals.mean()), 2), "share": None},
    ]
    home_scoring = historical.groupby("HomeTeam")["FullTimeHomeGoals"].sum()
    away_scoring = historical.groupby("AwayTeam")["FullTimeAwayGoals"].sum()
    top_scorers = (
        home_scoring.add(away_scoring, fill_value=0)
        .sort_values(ascending=False)
        .head(10)
    )
    return {
        "available": True,
        "metrics": {
            "matches": total,
            "averageGoals": round(float((home_goals + away_goals).mean()), 2),
            "homeWinRate": float((historical["FullTimeResult"] == "H").mean()),
        },
        "summary": summary,
        "topScorers": [
            {"team": team, "goals": int(goals)} for team, goals in top_scorers.items()
        ],
        "refereeAnalysis": build_referee_analysis(data_dir),
    }


def build_referee_analysis(data_dir: Path) -> dict | None:
    assignments = read_csv(data_dir, "referees.csv")
    upcoming = read_csv(data_dir, "upcoming_fixtures.csv")
    if assignments.empty or upcoming.empty:
        return None
    date_column = "Date" if "Date" in assignments.columns else assignments.columns[0]
    assignments[date_column] = pd.to_datetime(
        assignments[date_column], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    for column in ("Referee", "RefereeCareerGames", "RefereeCareerYellow", "RefereeCareerRed"):
        if column not in assignments.columns:
            assignments[column] = pd.NA
    upcoming = upcoming.copy()
    upcoming["Date"] = pd.to_datetime(upcoming["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    merged = upcoming.merge(
        assignments[["HomeTeam", "AwayTeam", "Date", "Referee",
                     "RefereeCareerGames", "RefereeCareerYellow", "RefereeCareerRed"]],
        on=["HomeTeam", "AwayTeam", "Date"], how="left",
    )
    assigned = merged[
        (merged["Referee"] != "Not yet assigned") & merged["Referee"].notna()
    ]
    if assigned.empty:
        return None
    grouped = (
        assigned.groupby("Referee")
        .agg(
            matches=("Date", "count"),
            careerGames=("RefereeCareerGames", "max"),
            careerYellow=("RefereeCareerYellow", "max"),
            careerRed=("RefereeCareerRed", "max"),
        )
        .reset_index()
        .sort_values("matches", ascending=False)
    )
    return {
        "byReferee": [
            {
                "referee": row["Referee"],
                "matches": int(row["matches"]),
                "careerGames": clean(row["careerGames"]),
                "careerYellow": clean(row["careerYellow"]),
                "careerRed": clean(row["careerRed"]),
            }
            for _, row in grouped.iterrows()
        ],
        "fixtures": [
            {
                "date": row.get("Date"),
                "home": row.get("HomeTeam"),
                "away": row.get("AwayTeam"),
                "referee": row.get("Referee"),
            }
            for _, row in assigned.iterrows()
        ],
    }


# ── model lab + raw data ────────────────────────────────────────────────────

def build_model_lab(data_dir: Path) -> dict:
    metrics = read_csv(data_dir, "poisson_metrics_history.csv")
    if metrics.empty:
        return {"available": False}
    metrics = metrics.copy()
    metrics["_date"] = pd.to_datetime(metrics["date"], errors="coerce")
    metrics = metrics.sort_values("_date", ascending=False)
    latest = metrics.iloc[0]
    history = []
    for _, row in metrics.head(12).iterrows():
        history.append({
            "date": clean(row.get("date")),
            "homeMae": clean(row.get("home_mae")),
            "awayMae": clean(row.get("away_mae")),
            "homeRmse": clean(row.get("home_rmse")),
            "awayRmse": clean(row.get("away_rmse")),
            "outcomeAccuracy": clean(row.get("outcome_acc")),
        })
    return {
        "available": True,
        "latest": {
            "outcomeAccuracy": clean(latest.get("outcome_acc")),
            "homeMae": clean(latest.get("home_mae")),
            "awayMae": clean(latest.get("away_mae")),
        },
        "history": history,
    }


def build_raw_data(data_dir: Path) -> dict:
    files = []
    for entry in sorted(os.listdir(data_dir)):
        target = data_dir / entry
        if entry.lower().endswith((".csv", ".parquet", ".json")) and target.is_file():
            files.append({
                "name": entry,
                "updated": datetime.fromtimestamp(target.stat().st_mtime).isoformat(),
            })
    return {"files": files}


# ── output ───────────────────────────────────────────────────────────────────

def dump(path: Path, payload: dict) -> dict:
    encoded = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded + b"\n")
    print(f"{path.name}: {len(encoded):,} bytes")
    return {
        "url": f"/data/{path.name}",
        "bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("web/public/data"))
    args = parser.parse_args()

    data_dir = Path(os.environ.get("PITCH_ORACLE_DATA_DIR", "data_files"))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path.cwd()))
    from config import LEAGUE_CONFIG

    historical = historical_frame(data_dir)
    teams = sorted(
        set(historical.get("HomeTeam", pd.Series(dtype=str)).dropna())
        | set(historical.get("AwayTeam", pd.Series(dtype=str)).dropna())
    )

    pages = {}
    pages["overview"] = dump(output / "overview.json", build_overview(data_dir))
    pages["predictions"] = dump(output / "predictions.json", build_predictions(data_dir))
    pages["standings"] = dump(output / "standings.json", build_standings(historical))
    pages["statistics"] = dump(output / "statistics.json", build_statistics(data_dir, historical))
    pages["model-lab"] = dump(output / "model-lab.json", build_model_lab(data_dir))
    pages["raw-data"] = dump(output / "raw-data.json", build_raw_data(data_dir))

    team_catalog = {}
    for team in teams:
        slug = "".join(character if character.isalnum() else "-" for character in team.lower()).strip("-")
        entry = dump(output / "teams" / f"{slug}.json", build_team_payload(historical, team))
        team_catalog[team] = {**entry, "slug": slug, "url": f"/data/teams/{slug}.json"}
    pages["teams"] = {
        "url": "/data/teams.json",
        "count": len(team_catalog),
    }
    (output / "teams.json").write_text(
        json.dumps(
            {
                "teams": [
                    {"team": team, "slug": entry["slug"], "url": entry["url"]}
                    for team, entry in sorted(team_catalog.items())
                ],
                "dictionary": [
                    {"field": field, "definition": definition, "source": source, "view": view}
                    for field, definition, source, view in TEAM_DICTIONARY
                ],
                "views": {view: list(columns) for view, columns in TEAM_VIEWS.items()},
            },
            ensure_ascii=False, allow_nan=False, separators=(",", ":"),
        ) + "\n",
        encoding="utf-8",
    )
    print(f"teams.json: {len(teams)} teams")

    for filename in ("logo.png", "logo_no_words.png"):
        source = data_dir / filename
        if source.exists():
            (output / filename).write_bytes(source.read_bytes())

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_revision": os.environ.get("GITHUB_SHA"),
        "league": {
            "key": LEAGUE_CONFIG.key,
            "display_name": LEAGUE_CONFIG.display_name,
            "theme": {
                "primary": LEAGUE_CONFIG.theme.primary,
                "primary_dark": LEAGUE_CONFIG.theme.primary_dark,
                "sidebar": LEAGUE_CONFIG.theme.sidebar,
                "page": LEAGUE_CONFIG.theme.page,
                "border": LEAGUE_CONFIG.theme.border,
                "muted": LEAGUE_CONFIG.theme.muted,
            },
            "logo": "/data/logo.png" if (data_dir / "logo.png").exists() else None,
            "sidebar_logo": (
                "/data/logo_no_words.png"
                if (data_dir / "logo_no_words.png").exists() else None
            ),
        },
        "pages": pages,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"manifest: {len(pages)} pages, {len(teams)} teams")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
