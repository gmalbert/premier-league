"""Premier League consumer configuration."""

from dataclasses import replace

from pitch_oracle_core import ThemeConfig, get_league_config


# Open-Meteo needs one coordinate per home ground. The pinned core registry
# predates the 2026-27 promoted clubs, so extend it consumer-side. Keys cover
# the upcoming-fixture names and the short historical names.
STADIUM_COORDINATES = {
    **get_league_config("epl").stadium_coordinates,
    "Hull City": (53.7465, -0.3747),        # MKM Stadium, Hull
    "Hull": (53.7465, -0.3747),             # historical name
    "Ipswich Town": (52.0553, 1.1457),      # Portman Road, Ipswich
    "Ipswich": (52.0553, 1.1457),           # historical name
    "Coventry City": (52.4486, -1.4977),    # Coventry Building Society Arena
    "Coventry": (52.4486, -1.4977),         # historical name
    "Sunderland": (54.9144, -1.3883),       # Stadium of Light
    # Recently-relegated clubs, kept so weather backfill covers the full
    # historical data set rather than only current fixtures.
    "Burnley": (53.7893, -2.2303),          # Turf Moor
    "Leicester": (52.6203, -1.1421),        # King Power Stadium
    "Luton": (51.8858, -0.4436),            # Kenilworth Road
    "Sheffield United": (53.3703, -1.4709),  # Bramall Lane
    "Southampton": (50.9058, -1.3910),      # St Mary's
}


LEAGUE_CONFIG = replace(
    get_league_config("epl"),
    stadium_coordinates=STADIUM_COORDINATES,
    theme=ThemeConfig(
        primary="#1554a6",
        primary_dark="#0d2f5f",
        sidebar="#f1f4f8",
        page="#ffffff",
        border="#d9e0e8",
        muted="#64748b",
    ),
)
