"""Weather degradation remains real cached values or explicit unknowns."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from pitch_oracle_core import weather
from scripts.precompute_predictions import _no_live_weather, clear_unavailable_weather_defaults


class CachedWeatherOnlyTest(unittest.TestCase):
    def test_saved_weather_survives_and_uncached_rain_stays_unknown(self):
        fixtures = pd.DataFrame({
            "Date": ["2099-12-21", "2099-12-22"],
            "HomeTeam": ["Arsenal", "Chelsea"],
        })
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "weather_cache_epl.csv"
            cache.write_text(
                "Temperature,Humidity,WindSpeed,Precipitation,WeatherCondition,"
                "WeatherDescription,cache_key,stadium\n"
                "8,88,2,0.2,Dense drizzle,Dense drizzle,Arsenal_2099-12-21,Arsenal\n",
                encoding="utf-8",
            )
            before = cache.read_bytes()
            with patch.object(weather, "fetch_match_weather", side_effect=AssertionError("no network")) as live:
                filled = weather.add_weather_features(
                    fixtures, data_dir=directory, cache_file=cache.name,
                    stadium_map={"Arsenal": "Arsenal", "Chelsea": "Chelsea"},
                    fetcher=_no_live_weather,
                )
            live.assert_not_called()
            result = clear_unavailable_weather_defaults(filled)
            self.assertEqual(result.loc[0, "Precipitation"], 0.2)
            self.assertTrue(pd.isna(result.loc[1, "Precipitation"]))
            self.assertEqual(cache.read_bytes(), before)
