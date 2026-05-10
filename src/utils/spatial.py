from __future__ import annotations

from math import atan2, cos, radians, sin, sqrt

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return radius_km * 2 * atan2(sqrt(a), sqrt(1 - a))


def haversine_matrix(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    radius_km = 6371.0
    lat1 = np.radians(coords_a[:, 0])[:, None]
    lon1 = np.radians(coords_a[:, 1])[:, None]
    lat2 = np.radians(coords_b[:, 0])[None, :]
    lon2 = np.radians(coords_b[:, 1])[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return radius_km * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def build_server_balltree(servers_df: pd.DataFrame) -> BallTree:
    coords_rad = np.radians(servers_df[["LATITUDE", "LONGITUDE"]].to_numpy())
    return BallTree(coords_rad, metric="haversine")


def query_servers_within_radius(
    tree: BallTree, servers_df: pd.DataFrame, user_lat: float, user_lon: float, radius_km: float
) -> pd.DataFrame:
    point_rad = np.radians([[user_lat, user_lon]])
    radius_rad = radius_km / 6371.0
    indices = tree.query_radius(point_rad, r=radius_rad)[0]
    return servers_df.iloc[indices]
