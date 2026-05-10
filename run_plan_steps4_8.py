#!/usr/bin/env python3
"""Single-runner for Steps 4-8 with [BLOCKED] reporting."""

from pathlib import Path

import pandas as pd

from src.data_fixes.plan_steps4_8 import (
    generate_cbd_users_from_kde,
    generate_metro_users_from_abs,
    generate_suburban_servers_mclp,
    validate_cbd_distribution,
    validate_metro_distribution,
)


RAW = Path("data/raw")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)


def _blocked(step: str, missing: str) -> None:
    print(f"[BLOCKED] {step} — missing: {missing}")


def run() -> None:
    print("=" * 70)
    print("STEP 4-5 — CBD KDE USER GENERATION + DEMAND WEIGHTS")
    print("=" * 70)
    sensor_locations = RAW / "pedestrian_sensor_locations.csv"
    sensor_counts = RAW / "pedestrian_counts.csv"
    cbd_boundary = RAW / "municipal-boundary.shp"

    cdb_users_out = PROCESSED / "users_cbd_kde_weighted.csv"
    if not sensor_locations.exists():
        _blocked("Step 4", "pedestrian_sensor_locations.csv")
    elif not sensor_counts.exists():
        _blocked("Step 4", "pedestrian_counts.csv")
    else:
        users_cbd = generate_cbd_users_from_kde(
            pedestrian_sensor_csv=sensor_locations,
            pedestrian_counts_csv=sensor_counts,
            cbd_boundary_shapefile=cbd_boundary,
            n_users=5000,
            seed=42,
        )
        print("Using municipal-boundary.shp for boundary-masked KDE generation.")
        users_cbd.to_csv(cdb_users_out, index=False)
        print(f"Saved: {cdb_users_out}")
        print("Running validate_cbd_distribution()")
        validate_cbd_distribution(users_cbd)

    print("\n" + "=" * 70)
    print("STEP 6-7 — METRO USERS FROM ABS SA1 + VALIDATION")
    print("=" * 70)
    sa1_gpkg = RAW / "G01_VIC_GDA2020.gpkg"
    sa1_pop = RAW / "2021Census_G01_VIC_SA1.csv"
    metro_out = PROCESSED / "users_metro_abs_sa1.csv"
    metro_valid_out = PROCESSED / "users_metro_abs_validation.txt"
    metro_users = None
    if not sa1_gpkg.exists():
        _blocked("Step 6", "data/raw/G01_VIC_GDA2020.gpkg")
    elif not sa1_pop.exists():
        _blocked("Step 6", "data/raw/2021Census_G01_VIC_SA1.csv")
    else:
        metro_users, inhabited_polygon = generate_metro_users_from_abs(
            sa1_gpkg, sa1_pop, n_users=10000, seed=42, return_polygon=True
        )
        metro_users.to_csv(metro_out, index=False)
        print(f"Saved: {metro_out}")
        print("Running validate_metro_distribution()")
        valid = validate_metro_distribution(metro_users, inhabited_polygon=inhabited_polygon)
        metro_valid_out.write_text(f"metro_validation_pass={valid}\n", encoding="utf-8")
        print(f"Saved: {metro_valid_out}")

    print("\n" + "=" * 70)
    print("STEP 8 OPTION B — EXPANDED SERVER INFRASTRUCTURE (MCLP)")
    print("=" * 70)
    syn_servers_out = PROCESSED / "servers_synthetic_mclp.csv"
    if metro_users is None:
        if metro_out.exists():
            metro_users = pd.read_csv(metro_out)
        else:
            _blocked("Step 8", "users_metro_abs_sa1.csv")
    if metro_users is not None:
        synthetic_servers = generate_suburban_servers_mclp(
            metro_users_df=metro_users, n_servers=200, coverage_km=3.0, h3_resolution=7
        )
        synthetic_servers.to_csv(syn_servers_out, index=False)
        print(f"Saved: {syn_servers_out}")
        print(f"MCLP selected {len(synthetic_servers)} synthetic servers.")


if __name__ == "__main__":
    run()
