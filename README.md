# Edge Server Placement (Reset to Data Plan)

This repository has been reset and rebuilt to follow `EdgeServerPlacement_DataPlan.md`.

## Implemented from Plan

- Step 1: Server deduplication (`150m` default)
- Step 2: Heterogeneous server capacities by nearest-neighbor spacing
- Step 10 architecture fix: scale-safe simulation sweeps (no CBD/Metro dataset switching inside one run)
- Step 11 core performance fix: KD-tree/BallTree radius prefilter is wired into assignment
- Step 4-5 pipeline script: CBD KDE from pedestrian sensors with demand weights
- Step 6-7 pipeline script: Metro generation from ABS SA1 + validation
- Step 8 Option B script: MCLP-based synthetic suburban server placement

## Key Files

- `config.py`
- `src/utils/spatial.py`
- `src/data_fixes/fix_servers.py`
- `src/algorithm/simulation_by_scale.py`
- `run_plan_step1_step10.py`
- `src/data_fixes/fix_cbd_users_kde.py`
- `src/data_fixes/fix_metro_users_abs.py`
- `src/data_fixes/step8_option_b_mclp.py`
- `run_plan_step4_step8_option_b.py`
- `src/data_fixes/plan_steps4_8.py`
- `run_plan_steps4_8.py`

## Run

```bash
python run_plan_step1_step10.py
```

Outputs:

- `data/processed/servers_deduplicated_tiered.csv`
- `data/processed/servers_removed_ids.csv`

## Steps 4-8 (Option B)

Place required files in `data/raw/`:

- `pedestrian_sensor_locations.csv`
- `pedestrian_counts.csv`
- `cbd_boundary.shp` (optional; fallback exists if missing)
- `SA1_2021_AUST.gpkg`
- `SA1_population_2021.csv`

Then run:

```bash
python run_plan_steps4_8.py
```

Runner behavior:

- Executes Steps 4, 5, 6, 7, 8 in sequence.
- Prints section headers and `[BLOCKED] Step X — missing: filename` when inputs are absent.
- Writes outputs to `data/processed/`.
