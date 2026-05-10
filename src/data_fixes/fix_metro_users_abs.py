"""Step 6-7: Generate metro users from ABS SA1 and validate distribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.stats import skew, kstest

from config import ABS_SA1_POP_CSV, ABS_SA1_SHAPEFILE, GLOBAL_SEED, METRO_ABS_N_USERS, OUT_DATA_DIR


def _require_file(path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def _join_sa1_population(sa1_file=None, pop_file=None) -> gpd.GeoDataFrame:
    shp = ABS_SA1_SHAPEFILE if sa1_file is None else sa1_file
    pop = ABS_SA1_POP_CSV if pop_file is None else pop_file
    _require_file(shp, "ABS SA1 shapefile")
    _require_file(pop, "ABS SA1 population CSV")

    sa1 = gpd.read_file(shp).to_crs(epsg=4326)
    pop_df = pd.read_csv(pop)

    # Accept common variants; normalize names.
    pop_cols = {c.lower(): c for c in pop_df.columns}
    sa1_cols = {c.lower(): c for c in sa1.columns}
    sa1_key = sa1_cols.get("sa1_code") or sa1_cols.get("sa1_code_2021")
    pop_key = pop_cols.get("sa1_code") or pop_cols.get("sa1_code_2021")
    pop_val = pop_cols.get("usual_resident_population") or pop_cols.get("population") or pop_cols.get("tot_p_p")
    if not (sa1_key and pop_key and pop_val):
        raise ValueError("Could not infer SA1 join columns. Expected SA1 code + population columns.")

    pop_renamed = pop_df.rename(columns={pop_key: "SA1_code", pop_val: "population"})
    sa1_renamed = sa1.rename(columns={sa1_key: "SA1_code"})
    joined = sa1_renamed.merge(pop_renamed[["SA1_code", "population"]], on="SA1_code", how="inner")
    joined = joined[joined["population"] > 0].reset_index(drop=True)
    if joined.empty:
        raise ValueError("No SA1 rows after join/filter.")
    return joined


def generate_metro_users_from_abs(n_users: int = METRO_ABS_N_USERS, seed: int = GLOBAL_SEED) -> pd.DataFrame:
    sa1 = _join_sa1_population()
    probs = sa1["population"].to_numpy(dtype=float)
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    selected_idx = rng.choice(len(sa1), size=n_users, replace=True, p=probs)

    records: list[dict] = []
    for idx in selected_idx:
        geom = sa1.iloc[idx].geometry
        bounds = geom.bounds
        while True:
            lon = float(rng.uniform(bounds[0], bounds[2]))
            lat = float(rng.uniform(bounds[1], bounds[3]))
            if geom.contains(Point(lon, lat)):
                records.append(
                    {
                        "Latitude": lat,
                        "Longitude": lon,
                        "SA1_code": sa1.iloc[idx]["SA1_code"],
                        "population_weight": float(probs[idx]),
                    }
                )
                break
    out = pd.DataFrame(records)
    out["dataset"] = "METRO_ABS_SA1"
    return out


def validate_metro_distribution(df: pd.DataFrame, target_skew: float = 0.5, target_cv: float = 0.75) -> dict:
    results = {}
    lat_skew = abs(float(skew(df["Latitude"])))
    results["lat_skew"] = lat_skew
    results["skew_pass"] = lat_skew < target_skew

    lat_norm = (df["Latitude"] - df["Latitude"].mean()) / df["Latitude"].std()
    stat, p = kstest(lat_norm, "norm")
    results["ks_stat"] = float(stat)
    results["ks_p"] = float(p)
    results["ks_pass"] = p > 0.05

    hist, _, _ = np.histogram2d(df["Latitude"], df["Longitude"], bins=[20, 20])
    occupied = hist[hist > 0]
    cv = float(occupied.std() / occupied.mean())
    empty_pct = float((hist == 0).sum() / 400 * 100)
    results["grid_cv"] = cv
    results["empty_pct"] = empty_pct
    results["cv_pass"] = cv < target_cv
    results["empty_pass"] = empty_pct < 20
    results["all_pass"] = all(
        [results["skew_pass"], results["ks_pass"], results["cv_pass"], results["empty_pass"]]
    )
    return results


def run() -> None:
    metro = generate_metro_users_from_abs()
    out_file = OUT_DATA_DIR / "users_metro_abs_sa1.csv"
    metro.to_csv(out_file, index=False)
    val = validate_metro_distribution(metro)
    pd.DataFrame([val]).to_csv(OUT_DATA_DIR / "users_metro_abs_validation.csv", index=False)
    print(f"Saved {len(metro)} rows to {out_file}")
    print(f"Validation: {val}")


if __name__ == "__main__":
    run()
