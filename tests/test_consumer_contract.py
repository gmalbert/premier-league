from config import LEAGUE_CONFIG
from pitch_oracle_core import __version__


def test_consumer_is_epl_configured():
    assert LEAGUE_CONFIG.key == "epl"
    assert LEAGUE_CONFIG.football_data_div == "E0"
    assert LEAGUE_CONFIG.espn_slug == "eng.1"
    assert LEAGUE_CONFIG.sources.api_football_league_id == 39
    assert __version__ == "1.4.3"


from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_REF = "7b58b673d6a7facf8dcc199ce13c0ce5f40a123a"


def test_core_pin_is_synchronized_with_runtime_and_nightly_pipeline():
    expected_pin = f"pitch-oracle-core[consumer] @ git+https://github.com/gmalbert/pitch-oracle-core.git@{CORE_REF}"
    assert expected_pin in (ROOT / "requirements.txt").read_text()

    workflow = (ROOT / ".github" / "workflows" / "nightly-pipeline.yml").read_text()
    assert f'CORE_REF: "{CORE_REF}"' in workflow
    assert f"@{CORE_REF}" in workflow
