# MLB Prediction Web App (v1 Prototype)

Lightweight, statically hosted MLB projection and game win-probability web app targeting `mlb.bobparks.info`.

## Repository Layout

- `pipeline/` — Python batch pipeline (`storage.py`, `ingest/`, `model/`, `sim/`, `export/`)
- `docs/schema.json` — Formal JSON Schemas for `standings.json`, `games.json`, and `snapshots/index.json`
- `docs/deployment.md` — Production deployment runbook (Squarespace → Cloudflare DNS, R2, Pages, GitHub Actions)
- `scripts/sync_ts_types.py` — Generates and verifies synced TypeScript types in `web/src/types/schema.ts`
- `scripts/seed_r2.py` — Parallel, atomic (index-last) uploader for seeding local archives/snapshots into Cloudflare R2
- `web/` — Vite + React + TypeScript static SPA
- `tests/` — `pytest` unit and contract test suite
- `.github/workflows/` — Concurrency-serialized daily R2 publish (`daily_update.yml`) and CI (`ci.yml`)

## Local Setup

### Python Pipeline

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest

# Archive completed seasons (2021-2026) locally into gitignored data/archive/
python -m pipeline.run_daily --archive-season 2021 2022 2023 2024 2025 2026

# Run walk-forward Elo-v1 baseline backtest on archived seasons
python -m pipeline.model.backtest --storage-dir data

# Publish a single-date snapshot (defaults to today in US/Eastern)
python -m pipeline.run_daily --as-of 2026-06-15 --storage-dir data

# Backfill a full archived season locally into gitignored data/snapshots/
python -m pipeline.run_daily --backfill --season 2026 --storage-dir data
```

### Frontend (`web/`)

Run the local CORS-enabled data server in one terminal (pointing at the `data/` directory created by `pipeline.run_daily`), and Vite in a second terminal:

```bash
# Terminal 1: serve local data/snapshots/ with CORS headers
python3 scripts/serve_local_data.py --dir data --port 8000

# Terminal 2: launch the Vite dev server pointing at the local data server
cd web
npm install
VITE_DATA_BASE_URL=http://127.0.0.1:8000 npm run dev
```

Then open `http://localhost:5173/` for the live view or `http://localhost:5173/historical?date=2026-07-01` for the unlisted historical snapshot viewer.

Production typecheck and static build:

```bash
cd web
npm run typecheck
npm run build
```

### Syncing TypeScript Types from `docs/schema.json`

```bash
python3 scripts/sync_ts_types.py          # regenerate web/src/types/schema.ts
python3 scripts/sync_ts_types.py --check  # verify types are in sync
```
