#!/usr/bin/env python3
"""Entry point for immediate plan items:
- Step 1/2 server remediation
- Step 10 scale-safe simulation sweep (no dataset switch)
"""

import pandas as pd

from config import CBD_USER_FILE, METRO_USER_FILE, OUT_DATA_DIR
from src.algorithm.simulation_by_scale import run_simulation_by_scale
from src.data_fixes.fix_servers import run as run_fix_servers


def main() -> None:
    run_fix_servers()
    servers = pd.read_csv(OUT_DATA_DIR / "servers_deduplicated_tiered.csv")
    cbd_users = pd.read_csv(CBD_USER_FILE)
    metro_users = pd.read_csv(METRO_USER_FILE)

    print("\nRunning CBD-only sweep")
    run_simulation_by_scale("CBD", servers, cbd_users, [100, 200, 400, 600, 800])
    print("\nRunning Metro-only sweep")
    run_simulation_by_scale("METRO", servers, metro_users, [1000, 2000, 5000, 10000])


if __name__ == "__main__":
    main()
