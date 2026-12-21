"""Regression tests for the public EPL export, with no live API calls."""
import csv
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from scripts import export_best_bets as export


NOW = datetime(2026, 12, 21, 13, 0, tzinfo=timezone.utc)
START = "2026-12-21T18:00:00Z"
QUOTE = "2026-12-21T12:55:00Z"
PREDICTION = {
    "fixture_id": "epl:espn:test",
    "kickoff_utc": START,
    "PredictionGeneratedAt": "2026-12-21T07:30:00Z",
    "Status": "STATUS_SCHEDULED",
    "HomeTeam": "Man City",
    "AwayTeam": "Nott'm Forest",
    "HomeWin_Prob": "0.62",
    "Draw_Prob": "0.19",
    "AwayWin_Prob": "0.19",
}


def event(price=2.0, last_update=QUOTE, kickoff=START, complete=True, reverse=False):
    home, away = "Manchester City", "Nottingham Forest"
    rows = [
        {"name": home, "price": price},
        {"name": away, "price": 3.4},
        {"name": "Draw", "price": 3.3},
    ]
    return {
        "id": "odds-test", "sport_key": "soccer_epl", "commence_time": kickoff,
        "home_team": away if reverse else home, "away_team": home if reverse else away,
        "bookmakers": [{
            "key": "test-book", "markets": [{
                "key": "h2h", "last_update": last_update,
                "outcomes": rows if complete else rows[:-1],
            }],
        }],
    }


class BestBetsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.predictions = root / "upcoming_predictions.csv"
        self.output = root / "best_bets_today.json"
        for env_patch in (
            patch.object(export, "PREDS_PATH", self.predictions),
            patch.object(export, "OUT_PATH", self.output),
            patch.dict(os.environ, {"ODDS_API_KEY": "synthetic-test-only"}),
        ):
            env_patch.start()
            self.addCleanup(env_patch.stop)

    def write_predictions(self, *rows):
        with self.predictions.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=PREDICTION)
            writer.writeheader()
            writer.writerows(rows if rows else [PREDICTION])

    def run_export(self, events=(), *, error=None):
        with patch.object(export, "fetch_odds", return_value=events, side_effect=error) as fetch:
            export.main(now=NOW)
        return json.loads(self.output.read_text()), fetch.call_count

    def test_current_prediction_csv_and_fresh_quote_publish(self):
        self.write_predictions()
        payload, requested = self.run_export([event()])
        self.assertEqual(requested, 1)
        self.assertEqual(payload["meta"]["status"], "ok")
        self.assertEqual(payload["meta"]["priced_fixture_count"], 1)
        self.assertEqual(len(payload["bets"]), 1)
        pick = payload["bets"][0]
        self.assertEqual((pick["pick"], pick["odds"], pick["tier"]), ("Home Win", 100, "Elite"))
        self.assertAlmostEqual(pick["edge"], 0.12)
        self.assertEqual(pick["quote_timestamp_utc"], "2026-12-21T12:55:00+00:00")
        self.assertEqual(pick["scheduled_start_utc"], "2026-12-21T18:00:00+00:00")
        self.assertEqual(pick["bookmaker"], "test-book")

    def test_missing_current_forecasts_does_not_call_provider(self):
        payload, requested = self.run_export()
        self.assertEqual(requested, 0)
        self.assertEqual(payload["meta"]["status"], "pipeline_pending")
        self.assertIn("upcoming_predictions.csv", payload["meta"]["notes"])

    def test_missing_key_is_an_explicit_unpriced_result(self):
        self.write_predictions()
        with patch.dict(os.environ, {"ODDS_API_KEY": ""}):
            payload, requested = self.run_export()
        self.assertEqual(requested, 0)
        self.assertEqual(payload["meta"]["odds_status"], "not_configured")
        self.assertEqual(payload["meta"]["unpriced_fixture_count"], 1)
        self.assertEqual(payload["bets"], [])

    def test_expired_non_scheduled_or_stale_forecasts_do_not_call_provider(self):
        for change in (
            {"kickoff_utc": "2026-12-21T11:00:00Z"},
            {"Status": "STATUS_FIRST_HALF"},
            {"Status": None},
            {"PredictionGeneratedAt": "2026-12-19T07:30:00Z"},
            {"PredictionGeneratedAt": "2026-12-21T13:01:00Z"},
            {"HomeWin_Prob": "nan"}, {"HomeWin_Prob": "62"}, {"Draw_Prob": "0.4"},
        ):
            with self.subTest(change=change):
                self.write_predictions(dict(PREDICTION, **change))
                payload, requested = self.run_export()
                self.assertEqual((requested, payload["bets"]), (0, []))
                self.assertEqual(payload["meta"]["status"], "no_picks")

    def test_duplicate_forecasts_fail_closed(self):
        self.write_predictions(PREDICTION, PREDICTION)
        payload, requested = self.run_export([event()])
        self.assertEqual((requested, payload["bets"]), (0, []))

    def test_bad_or_ambiguous_quote_is_withheld(self):
        self.write_predictions()
        cases = [
            [], [event(), event()], [event(reverse=True)],
            [event(kickoff="2026-12-21T18:06:00Z")], [event(complete=False)],
            [event(last_update="2026-12-21T12:00:00Z")], [event(last_update=None)],
            [event(last_update="2026-12-21T13:01:00Z")],
            [event(price="NaN")], [event(price=1.0)],
        ]
        for i, events in enumerate(cases):
            with self.subTest(case=i):
                payload, requested = self.run_export(events)
                self.assertEqual(payload["meta"]["odds_status"], "no_verified_quotes")
                self.assertEqual((requested, payload["bets"]), (1, []))

    def test_no_pick_when_real_price_does_not_clear_threshold(self):
        self.write_predictions()
        payload, _ = self.run_export([event(price=1.65)])
        self.assertEqual(payload["meta"]["status"], "no_picks")
        self.assertEqual(payload["meta"]["odds_status"], "verified")
        self.assertEqual(payload["bets"], [])

    def test_grid_tier_is_strong_at_four_percent(self):
        self.write_predictions()
        payload, _ = self.run_export([event(price=1.0 / 0.58)])
        self.assertEqual(payload["bets"][0]["edge"], 0.04)
        self.assertEqual(payload["bets"][0]["tier"], "Strong")

    def test_api_failure_clears_old_output_without_leaking_error(self):
        self.write_predictions()
        self.output.write_text('{"bets": [{"old": true}]}')
        payload, _ = self.run_export(error=OSError("synthetic-test-only"))
        self.assertEqual(payload["meta"]["status"], "pipeline_failed")
        self.assertEqual(payload["bets"], [])
        self.assertNotIn("synthetic-test-only", self.output.read_text())


if __name__ == "__main__":
    unittest.main()
