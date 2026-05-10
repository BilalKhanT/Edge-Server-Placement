"""Part 1 Step 1-2 from plan: server deduplication + heterogeneous capacities."""

from __future__ import annotations

import pandas as pd

from config import OUT_DATA_DIR, SERVER_DEDUP_SEP_KM, SERVER_FILE
from src.utils.spatial import haversine


def deduplicate_servers(servers_df: pd.DataFrame, min_sep_km: float = SERVER_DEDUP_SEP_KM) -> tuple[pd.DataFrame, list[str]]:
    servers = servers_df.sort_values("SITE_ID").reset_index(drop=True)
    to_remove: set[int] = set()
    for i in range(len(servers)):
        if i in to_remove:
            continue
        for j in range(i + 1, len(servers)):
            if j in to_remove:
                continue
            d = haversine(
                float(servers.iloc[i]["LATITUDE"]),
                float(servers.iloc[i]["LONGITUDE"]),
                float(servers.iloc[j]["LATITUDE"]),
                float(servers.iloc[j]["LONGITUDE"]),
            )
            if d < min_sep_km:
                to_remove.add(j)
    kept = servers.drop(index=list(to_remove)).reset_index(drop=True)
    removed_site_ids = servers.iloc[list(to_remove)]["SITE_ID"].astype(str).tolist()
    return kept, removed_site_ids


def assign_capacity_tiers(servers_df: pd.DataFrame) -> pd.DataFrame:
    coords = servers_df[["LATITUDE", "LONGITUDE"]].to_numpy()
    capacities: list[int] = []
    for i in range(len(coords)):
        dists = [
            haversine(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
            for j in range(len(coords))
            if j != i
        ]
        nn_dist = min(dists) if dists else 1.0
        if nn_dist > 0.5:
            capacities.append(150)
        elif nn_dist > 0.1:
            capacities.append(75)
        else:
            capacities.append(30)
    out = servers_df.copy()
    out["capacity"] = capacities
    return out


def run() -> None:
    servers_df = pd.read_csv(SERVER_FILE)
    dedup, removed = deduplicate_servers(servers_df, min_sep_km=SERVER_DEDUP_SEP_KM)
    tiered = assign_capacity_tiers(dedup)
    tiered.to_csv(OUT_DATA_DIR / "servers_deduplicated_tiered.csv", index=False)
    pd.DataFrame({"removed_SITE_ID": removed}).to_csv(OUT_DATA_DIR / "servers_removed_ids.csv", index=False)
    print(f"Dedup threshold: {SERVER_DEDUP_SEP_KM*1000:.0f}m")
    print(f"Original servers: {len(servers_df)} | Remaining: {len(tiered)} | Removed: {len(removed)}")
    print(f"Total capacity: {int(tiered['capacity'].sum()):,}")


if __name__ == "__main__":
    run()
