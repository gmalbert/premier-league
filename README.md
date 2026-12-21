# Premier League Consumer

This is the thin EPL deployment for Pitch Oracle. The **production site is a
static React app on Cloudflare Pages** (`web/`) — no Streamlit, no backend.
Python remains as the data pipeline that runs nightly in GitHub Actions.

Shared prediction, data preparation, training, artifact validation, provider
adapters, and model logic are installed from the single pinned
`pitch-oracle-core` release in `requirements.txt`.

The consumer owns:

- `config.py` and the static export pipeline;
- EPL historical data, generated feature files, precomputed data, and trained models;
- The React site (`web/`) and its committed JSON snapshots (`web/public/data/`);
- EPL deployment workflows, secrets, and consumer-specific verification tests.

## Production architecture

```
GitHub Actions (nightly 07:00 UTC)
  → fetch data → train → precompute → export best bets
  → scripts/export_static_site.py → semantic JSON under web/public/data/
  → scripts/verify_static_site.py gate → commit + push
  → Cloudflare Pages (Git-connected) rebuilds from wrangler.toml
```

The exporter calls the pinned core's non-UI functions (risk scoring,
goal-market enrichment) to produce one JSON file per page — Overview,
Predictions, Standings, per-team deep dives, Statistics, Model Lab, and Raw
Data. The React app (`web/`) is entirely hand-written components consuming
those payloads with client-side filtering.

## Local development

```bash
# Data pipeline (Python)
pip install -r requirements.txt
python scripts/export_static_site.py
python scripts/verify_static_site.py

# React site
cd web
npm install
npm run build
npm run preview
```

The Streamlit reference (`predictions.py`) remains available for comparison
during the migration; production never runs it.

Verify shared-core parity with:

```bash
python scripts/verify_parity.py
```

The sole scheduled writer is `.github/workflows/nightly-pipeline.yml`. It builds
data, models, predictions, diagnostics, and the league-bound manifest as one
coherent artifact set before running the full consumer test and quality gates.

## EPL odds export

`python scripts/export_best_bets.py` reads the nightly
`data_files/upcoming_predictions.csv` and publishes the Grid-compatible
`data_files/best_bets_today.json`. No legacy prediction log is needed.
It reports missing odds separately from games with verified prices that
do not clear the existing 3% minimum edge.

The nightly workflow is unpriced by default. To enable prices, configure
the repository secret `ODDS_API_KEY` and set the Actions repository variable
`EPL_ODDS_API_ENABLED` to `true` only after confirming provider quota and
permission to publish selected quotes. Each run with eligible fixtures
makes one [The Odds API EPL request](https://the-odds-api.com/sports-odds-data/epl-odds)
for UK full-time 1X2 decimal odds; there are no retries or raw responses
stored in Git. Local runs use `ODDS_API_KEY` directly, if present.

Exports require a future scheduled fixture today in league time, a forecast
generated within 24 hours, one unambiguous team/kickoff match, and a
complete bookmaker 1X2 market with a source timestamp within 30 minutes.
Missing or failed prices produce no public picks.

Live weather is optional. If the upcoming prediction build exceeds three
minutes, nightly retries once using the last saved weather (or unknown values
if uncached). The retry also has a three-minute deadline; other prediction
errors still fail the job rather than publishing inconsistent artifacts.
