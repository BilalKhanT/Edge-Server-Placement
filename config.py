"""Project configuration aligned with EdgeServerPlacement_DataPlan.md."""

from pathlib import Path

RAW_DATA_DIR = Path("data/raw")
OUT_DATA_DIR = Path("data/processed")
OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
EXTERNAL_DATA_DIR = Path("data/external")
EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

SERVER_FILE = RAW_DATA_DIR / "site-optus-melbCBD.csv"
CBD_USER_FILE = RAW_DATA_DIR / "users-melbcbd-generated.csv"
METRO_USER_FILE = RAW_DATA_DIR / "users-melbmetro-generated.csv"

# External source inputs required by Step 4/6/8
PED_SENSOR_FILE = EXTERNAL_DATA_DIR / "melbourne_pedestrian_counts.csv"
CBD_BOUNDARY_FILE = EXTERNAL_DATA_DIR / "melbourne_cbd_boundary.geojson"
ABS_SA1_SHAPEFILE = EXTERNAL_DATA_DIR / "SA1_2021_AUST.shp"
ABS_SA1_POP_CSV = EXTERNAL_DATA_DIR / "SA1_population_2021.csv"

# Core geo/capacity assumptions
COVERAGE_RADIUS_KM = 3.0
DEFAULT_SERVER_CAPACITY = 75

# Step 1 server deduplication (plan recommends starting at 150m)
SERVER_DEDUP_SEP_KM = 0.15

# Reproducibility
GLOBAL_SEED = 42

# Step 4/6 generation sizes
CBD_KDE_N_USERS = 5000
METRO_ABS_N_USERS = 10000
INNER_SUBURBAN_N_SERVERS = 200
