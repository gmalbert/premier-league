"""Generate the strict EPL upcoming-prediction cache."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import LEAGUE_CONFIG  # noqa: E402
from pitch_oracle_core import (
    FeatureContract,
    add_weather_features,
    build_prediction_frame,
    build_upcoming_feature_matrix,
)


DATA = ROOT / "data_files"
MODELS = ROOT / "models"
PRECOMPUTED = ROOT / "precomputed"


def clear_unavailable_weather_defaults(frame: pd.DataFrame) -> pd.DataFrame:
    """Do not present the weather fallback's zero rain as a real forecast."""
    required = {"Temperature", "Humidity", "WindSpeed", "Precipitation"}
    if not required.issubset(frame.columns):
        return frame
    result = frame.copy()
    missing_measurements = result[["Temperature", "Humidity", "WindSpeed"]].isna().all(axis=1)
    description = result.get(
        "WeatherDescription", pd.Series("", index=result.index, dtype=str)
    ).fillna("").astype(str).str.strip()
    unavailable = missing_measurements & description.isin(("", "Unknown"))
    result.loc[unavailable, "Precipitation"] = pd.NA
    return result


def _no_live_weather(*args, **kwargs):
    """Allow the core to join its last good cache without provider requests."""
    return None


def generate(*, cached_weather_only: bool = False) -> Path:
    historical_path = DATA / "combined_historical_data_with_calculations_new.csv"
    fixtures_path = DATA / "upcoming_fixtures.csv"
    model_path = MODELS / "ensemble_model.pkl"
    contract_path = PRECOMPUTED / "preprocessed_data.pkl"
    missing = [
        str(path)
        for path in (historical_path, fixtures_path, model_path, contract_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing prediction inputs: " + ", ".join(missing))

    historical = pd.read_csv(historical_path, sep="\t")
    upcoming = pd.read_csv(fixtures_path)
    if LEAGUE_CONFIG.sources.weather and LEAGUE_CONFIG.stadium_coordinates:
        upcoming = add_weather_features(
            upcoming,
            cache_file=f"weather_cache_{LEAGUE_CONFIG.key}.csv",
            stadium_map={team: team for team in LEAGUE_CONFIG.stadium_coordinates},
            stadium_coords={
                team: {"lat": coordinates[0], "lon": coordinates[1]}
                for team, coordinates in LEAGUE_CONFIG.stadium_coordinates.items()
            },
            data_dir=DATA,
            timezone=LEAGUE_CONFIG.sources.weather_timezone,
            fetcher=_no_live_weather if cached_weather_only else None,
        )
        upcoming = clear_unavailable_weather_defaults(upcoming)
    contract = FeatureContract.load(contract_path)
    with model_path.open("rb") as stream:
        model = pickle.load(stream)
    classes = tuple(int(value) for value in getattr(model, "classes_", (0, 1, 2)))
    if classes != (0, 1, 2):
        raise RuntimeError(f"Ensemble class order is {classes}; expected (0, 1, 2)")

    matrix = build_upcoming_feature_matrix(historical, upcoming, contract)
    probabilities = np.asarray(model.predict_proba(matrix), dtype=float)
    result = build_prediction_frame(upcoming, probabilities)
    output = DATA / "upcoming_predictions.csv"
    result.to_csv(output, index=False)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cached-weather-only",
        action="store_true",
        help="Reuse any saved weather without making live weather requests.",
    )
    args = parser.parse_args()
    print(f"Wrote {generate(cached_weather_only=args.cached_weather_only)}")
