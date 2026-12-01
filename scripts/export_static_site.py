"""Publish the validated prediction CSV as JSON for the static React app."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data_files" / "upcoming_predictions.csv"
OUTPUT = ROOT / "web" / "public" / "data" / "site.json"

def export() -> Path:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Prediction cache not found: {SOURCE}")
    frame = pd.read_csv(SOURCE)
    required = {"fixture_id", "HomeTeam", "AwayTeam", "HomeWin_Prob", "Draw_Prob", "AwayWin_Prob", "PredictedResult"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Prediction cache is missing required columns: {missing}")
    fixtures = []
    for row in frame.to_dict(orient="records"):
        fixtures.append({
            "id": str(row["fixture_id"]),
            "home_team": str(row["HomeTeam"]),
            "away_team": str(row["AwayTeam"]),
            "kickoff": str(row.get("kickoff_utc") or row.get("Date") or ""),
            "home_probability": f'{float(row["HomeWin_Prob"]):.0%}',
            "draw_probability": f'{float(row["Draw_Prob"]):.0%}',
            "away_probability": f'{float(row["AwayWin_Prob"]):.0%}',
            "prediction": str(row["PredictedResult"]),
        })
    data = {"league": "epl", "updated_at": datetime.now(timezone.utc).isoformat(), "fixtures": fixtures}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return OUTPUT

if __name__ == "__main__":
    print(f"Wrote {export()}")
