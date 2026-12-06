# MLB Prediction Web App (v1 Prototype)

Lightweight, statically hosted MLB projection and game win-probability web app targeting `mlb.bobparks.info`.

## Repository Layout

- `pipeline/` — Python batch pipeline (`storage.py`, `ingest/`, `model/`, `sim/`, `export/`)
- `docs/schema.json` — Formal JSON Schemas for `standings.json`, `games.json`, and `snapshots/index.json`
- `scripts/sync_ts_types.py` — Generates and verifies synced TypeScript types in `web/src/types/schema.ts`
- `web/` — Vite + React + TypeScript static SPA
- `tests/` — `pytest` unit and contract test suite
- `.github/workflows/` — Scheduled publishing workflows (added in Step 8)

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

```bash
cd web
npm install
npm run build
```

### Syncing TypeScript Types from `docs/schema.json`

```bash
python3 scripts/sync_ts_types.py          # regenerate web/src/types/schema.ts
python3 scripts/sync_ts_types.py --check  # verify types are in sync
```
