"""Step 4-5: Build CBD users from weighted KDE and attach demand weights."""

from __future__ import annotations

import pandas as pd
import numpy as np
import geopandas as gpd
from scipy.stats import gaussian_kde
from shapely.geometry import Point

from config import CBD_KDE_N_USERS, CBD_BOUNDARY_FILE, OUT_DATA_DIR, PED_SENSOR_FILE, GLOBAL_SEED


def _require_file(path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def _load_pedestrian_aggregates(sensor_csv: str | None = None) -> pd.DataFrame:
    path = PED_SENSOR_FILE if sensor_csv is None else sensor_csv
    _require_file(path, "pedestrian sensor CSV")
    ped = pd.read_csv(path)
    required_cols = {"Latitude", "Longitude", "Hourly_Counts"}
    missing = required_cols - set(ped.columns)
    if missing:
        raise ValueError(f"Pedestrian CSV missing required columns: {sorted(missing)}")
    ped_agg = ped.groupby(["Latitude", "Longitude"], as_index=False)["Hourly_Counts"].mean()
    ped_agg = ped_agg[ped_agg["Hourly_Counts"] > 0].reset_index(drop=True)
    return ped_agg


def _load_cbd_polygon(boundary_file: str | None = None):
    path = CBD_BOUNDARY_FILE if boundary_file is None else boundary_file
    _require_file(path, "CBD boundary file")
    cbd = gpd.read_file(path)
    if cbd.empty:
        raise ValueError("CBD boundary file contains no geometry")
    return cbd.geometry.unary_union


def generate_cbd_users_from_kde(
    n_users: int = CBD_KDE_N_USERS,
    seed: int = GLOBAL_SEED,
    sensor_csv: str | None = None,
    boundary_file: str | None = None,
) -> tuple[pd.DataFrame, gaussian_kde]:
    ped_agg = _load_pedestrian_aggregates(sensor_csv)
    cbd_polygon = _load_cbd_polygon(boundary_file)

    points = np.vstack([ped_agg["Latitude"].to_numpy(), ped_agg["Longitude"].to_numpy()])
    weights = ped_agg["Hourly_Counts"].to_numpy(dtype=float)
    weights = weights / weights.sum()
    kde = gaussian_kde(points, bw_method="silverman", weights=weights)

    bounds = cbd_polygon.bounds  # minx, miny, maxx, maxy
    rng = np.random.default_rng(seed)
    sampled_users: list[dict] = []
    batch_size = max(2000, n_users * 3)

    while len(sampled_users) < n_users:
        batch = kde.resample(batch_size, seed=int(rng.integers(1_000_000_000)))
        lats, lons = batch[0], batch[1]
        for lat, lon in zip(lats, lons):
            if bounds[1] <= lat <= bounds[3] and bounds[0] <= lon <= bounds[2]:
                pt = Point(float(lon), float(lat))
                if cbd_polygon.contains(pt):
                    sampled_users.append({"Latitude": float(lat), "Longitude": float(lon)})
                    if len(sampled_users) >= n_users:
                        break

    out = pd.DataFrame(sampled_users[:n_users])
    densities = np.asarray(kde(np.vstack([out["Latitude"], out["Longitude"]])), dtype=float)
    out["demand_weight"] = densities / densities.sum() * len(out)
    out["dataset"] = "CBD_KDE_PED_SENSOR"
    return out, kde


def run() -> None:
    users, _kde = generate_cbd_users_from_kde()
    out_file = OUT_DATA_DIR / "users_cbd_kde_weighted.csv"
    users.to_csv(out_file, index=False)
    print(f"Saved {len(users)} rows to {out_file}")


if __name__ == "__main__":
    run()
