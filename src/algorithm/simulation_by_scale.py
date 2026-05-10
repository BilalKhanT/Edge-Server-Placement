"""Plan Step 10: no cross-dataset switch, run one scale at a time."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import COVERAGE_RADIUS_KM, GLOBAL_SEED
from src.utils.spatial import build_server_balltree, haversine, query_servers_within_radius


def set_seeds(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class SweepResult:
    load: list[int]
    active_servers: list[int]
    coverage_pct: list[float]
    reachability_ceiling: list[float]
    avg_utilization: list[float]
    avg_distance: list[float]


def _solve_server_placement(servers_df: pd.DataFrame, users_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    # Minimal greedy assignment with capacity and KD-tree radius prefilter.
    servers = servers_df.copy().reset_index(drop=True)
    users = users_df.copy().reset_index(drop=True)
    servers["current_load"] = 0
    servers["active"] = False
    users["assigned_server"] = pd.NA
    users["distance_to_server"] = np.nan
    tree = build_server_balltree(servers)
    missed = 0

    for i, u in users.iterrows():
        nearby = query_servers_within_radius(tree, servers, float(u["Latitude"]), float(u["Longitude"]), COVERAGE_RADIUS_KM)
        if nearby.empty:
            missed += 1
            continue
        best_idx = None
        best_dist = float("inf")
        for idx, s in nearby.iterrows():
            if int(servers.loc[idx, "current_load"]) >= int(servers.loc[idx, "capacity"]):
                continue
            d = haversine(float(u["Latitude"]), float(u["Longitude"]), float(s["LATITUDE"]), float(s["LONGITUDE"]))
            if d < best_dist:
                best_dist = d
                best_idx = idx
        if best_idx is None:
            missed += 1
            continue
        servers.loc[best_idx, "current_load"] += 1
        servers.loc[best_idx, "active"] = True
        users.loc[i, "assigned_server"] = str(servers.loc[best_idx, "SITE_ID"])
        users.loc[i, "distance_to_server"] = best_dist

    return servers, users, missed


def run_simulation_by_scale(dataset_key: str, servers_df: pd.DataFrame, users_df: pd.DataFrame, load_levels: list[int]) -> SweepResult:
    set_seeds(GLOBAL_SEED)
    history = SweepResult([], [], [], [], [], [])
    all_server_coords = servers_df[["LATITUDE", "LONGITUDE"]].to_numpy()

    for load in load_levels:
        if load > len(users_df):
            continue
        users_sample = users_df.sample(n=load, random_state=GLOBAL_SEED).reset_index(drop=True)
        reachable = 0
        for _, u in users_sample.iterrows():
            if any(
                haversine(float(u["Latitude"]), float(u["Longitude"]), float(slat), float(slon)) <= COVERAGE_RADIUS_KM
                for slat, slon in all_server_coords
            ):
                reachable += 1
        ceiling = reachable / load * 100
        servers_res, users_res, missed = _solve_server_placement(servers_df.copy(), users_sample.copy())
        active = servers_res[servers_res["active"]]
        cov = (load - missed) / load * 100
        util = float((active["current_load"] / active["capacity"]).mean() * 100) if not active.empty else 0.0
        avg_dist = float(users_res["distance_to_server"].dropna().mean()) if users_res["distance_to_server"].notna().any() else 0.0

        history.load.append(load)
        history.active_servers.append(int(active.shape[0]))
        history.coverage_pct.append(cov)
        history.reachability_ceiling.append(ceiling)
        history.avg_utilization.append(util)
        history.avg_distance.append(avg_dist)
        print(
            f"[{dataset_key}] load={load:>5} | active={int(active.shape[0]):>3} | "
            f"coverage={cov:>5.1f}% (ceiling={ceiling:>5.1f}%) | avg_dist={avg_dist:.3f}km"
        )

    return history
