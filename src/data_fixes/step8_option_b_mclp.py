"""Step 8 Option B: expanded server infrastructure via MCLP on metro users."""

from __future__ import annotations

import pandas as pd
import pulp
import h3

from config import COVERAGE_RADIUS_KM, GLOBAL_SEED, INNER_SUBURBAN_N_SERVERS, OUT_DATA_DIR
from src.utils.spatial import haversine


def _geo_to_h3(lat: float, lon: float, res: int) -> str:
    if hasattr(h3, "geo_to_h3"):
        return h3.geo_to_h3(lat, lon, res)
    return h3.latlng_to_cell(lat, lon, res)


def _h3_to_geo(cell: str) -> tuple[float, float]:
    if hasattr(h3, "h3_to_geo"):
        return h3.h3_to_geo(cell)
    return h3.cell_to_latlng(cell)


def generate_suburban_servers_mclp(
    metro_users_df: pd.DataFrame, n_servers: int = INNER_SUBURBAN_N_SERVERS, coverage_km: float = COVERAGE_RADIUS_KM, h3_resolution: int = 7
) -> pd.DataFrame:
    candidate_cells: set[str] = set()
    for _, user in metro_users_df.iterrows():
        candidate_cells.add(_geo_to_h3(float(user["Latitude"]), float(user["Longitude"]), h3_resolution))

    candidates = [_h3_to_geo(c) for c in candidate_cells]
    metro_sample = metro_users_df.sample(min(5000, len(metro_users_df)), random_state=GLOBAL_SEED).reset_index(drop=True)

    coverage: dict[int, list[int]] = {}
    for j, (clat, clon) in enumerate(candidates):
        covered = []
        for i, user in metro_sample.iterrows():
            if haversine(float(clat), float(clon), float(user["Latitude"]), float(user["Longitude"])) <= coverage_km:
                covered.append(int(i))
        coverage[j] = covered

    prob = pulp.LpProblem("MCLP", pulp.LpMaximize)
    x = {j: pulp.LpVariable(f"x_{j}", cat="Binary") for j in range(len(candidates))}
    y = {i: pulp.LpVariable(f"y_{i}", cat="Binary") for i in range(len(metro_sample))}
    prob += pulp.lpSum(y[i] for i in range(len(metro_sample)))
    prob += pulp.lpSum(x[j] for j in range(len(candidates))) <= n_servers

    for i in range(len(metro_sample)):
        covering = [j for j in range(len(candidates)) if i in coverage[j]]
        if covering:
            prob += y[i] <= pulp.lpSum(x[j] for j in covering)
        else:
            prob += y[i] == 0

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    selected = [candidates[j] for j in range(len(candidates)) if x[j].value() and x[j].value() > 0.5]
    out = pd.DataFrame(selected, columns=["LATITUDE", "LONGITUDE"])
    out["SITE_ID"] = [f"SYN_{i:04d}" for i in range(len(out))]
    out["source"] = "synthetic_mclp"
    out["capacity"] = 75
    return out


def run() -> None:
    metro_file = OUT_DATA_DIR / "users_metro_abs_sa1.csv"
    if not metro_file.exists():
        raise FileNotFoundError(
            f"Missing {metro_file}. Run Step 6 first: python -m src.data_fixes.fix_metro_users_abs"
        )
    metro_users = pd.read_csv(metro_file)
    servers = generate_suburban_servers_mclp(metro_users)
    out_file = OUT_DATA_DIR / "servers_synthetic_mclp.csv"
    servers.to_csv(out_file, index=False)
    print(f"MCLP solution: {len(servers)} servers saved to {out_file}")


if __name__ == "__main__":
    run()
