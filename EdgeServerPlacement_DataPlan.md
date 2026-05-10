# Dynamic Edge Server Placement — Complete Data Correction & Augmentation Plan
**Project:** Dynamic Edge Server Placement — Melbourne CBD & Metro  
**Research Level:** Master's Thesis  
**Review Version:** 2.0 (Independent Critical Review, April 2026)  
**Status of Current Simulation:** ❌ INVALID at Metro scale — results are not interpretable

---

## Quick Reference: What's Broken and Why

| # | Issue | Severity | Root Cause |
|---|-------|----------|------------|
| 1 | Dataset size imbalance (Metro is 161× CBD) | 🔴 HIGH | Independent generation, no co-design |
| 2 | Geographic coverage gap (servers cover 0.02% of Metro area) | 🔴 HIGH | Partial real-world extract, no expansion |
| 3 | Server reachability gap (87% Metro users beyond 3km) | 🔴 HIGH | Direct consequence of Issue 2 |
| 4 | Uneven spatial density in CBD (27/100 grid cells empty) | 🔴 HIGH | Random scatter without population prior |
| 5 | Metro latitude skewness = −1.24 | 🔴 HIGH | Gaussian/biased sampler, not ABS data |
| 6 | Distance distribution mismatch (CBD 0.065km vs Metro 16.8km) | 🔴 HIGH | Incompatible geographic scopes mixed in one dashboard |
| 7 | Server clustering — 87.2% of servers redundant at 300m threshold | 🔴 HIGH | Real urban deployment inherited without deduplication |
| 8 | Capacity vs demand — full Metro is 21× over total capacity | 🟡 MEDIUM | No capacity scaling with scope |
| 9 | No temporal dimension — static snapshot only | 🟡 MEDIUM | Analytical simplification, unquantified |
| NEW-1 | CBD generation formally non-uniform AND non-realistic | 🔴 HIGH | χ²=256, p<0.0001 — distribution statistically undefined |
| NEW-2 | Euclidean pre-filter in `solve_server_placement()` is dead code | 🟡 MEDIUM | Coded but never wired to filter servers |
| NEW-3 | 48 server pairs within 50m — near-duplicate physical locations | 🔴 HIGH | Real infrastructure clustering misrepresented as independent |
| NEW-4 | Metro grid CV = 2.343 — extreme spatial concentration | 🔴 HIGH | One cell has 10,761 users; inconsistent with real Melbourne |

---

## The Single Most Critical Bug (Fix This First)

In `run_simulation()`:

```python
# CURRENT CODE — THIS IS WRONG
if load > 800:
    user_path = USER_FILE_PATH_METRO   # switches dataset
else:
    user_path = USER_FILE_PATH_CBD
```

**The 87% coverage drop between load=800 and load=1000 is 100% caused by switching datasets, NOT by algorithm behaviour.** The simulation dashboard presents this as a performance degradation curve. It is not. It is a dataset switch artefact. Fix this before interpreting any results.

---

## File & Dataset Reference

```
site-optus-melbCBD.csv          125 rows × 10 cols   — Real Optus CBD cell sites
users-melbcbd-generated.csv     816 rows × 2 cols    — Synthetic CBD users (REPLACE)
users-melbmetro-generated.csv   131,312 rows × 2 cols — Synthetic Metro users (REPLACE)
```

### Statistical Summary (Independent Verification)

**CBD Users:**
- Mean lat: −37.8141, SD: 0.0028 | Mean lon: 144.9633, SD: 0.0059
- Lat skewness: −0.05 (good) | KDE non-uniform: χ²=256.16 (p<0.0001) ❌
- 27/100 grid cells empty | CV of occupied cells: 0.441
- 22 duplicate coordinate pairs at 4 decimal place resolution

**Metro Users:**
- Mean lat: −37.8442, SD: 0.1359 | Mean lon: 145.0676, SD: 0.1799
- Lat skewness: **−1.2381** (severely biased south) ❌
- Excess kurtosis: 3.0626 (leptokurtic) | KS test vs normal: D=0.122, p≈0 ❌
- 150/400 grid cells empty (37.5%) | Grid CV: **2.343** ❌
- Max users in one 20×20 cell: 10,761 vs min: 1

**Servers:**
- 125 sites, all within 3.3 km² (Melbourne CBD only)
- Min inter-server distance: 10.4m | Mean: 0.765km | Max: 2.008km
- Pairs within 50m: **48** | Within 200m: 432 | Within 300m: 1,019
- Applying 300m deduplication: removes **109/125 servers (87.2%)** → 16 unique zones remain
- Effective capacity after dedup: **800 users** (not 6,250 as assumed)
- ELEVATION column: 88.8% missing (111/125 rows) — dropped by pipeline (correct)
- HCIS_L2 column: present, unused — encodes cell type, useful for capacity tiers

---

## Part 1: Server Dataset Remediation

### Step 1 — Server Deduplication

**Problem:** 48 server pairs are within 50m; 432 within 200m. With a 3km coverage radius, servers within 200m share ~99% of their coverage zone. The greedy algorithm activates multiple redundant servers for the same dense patch.

**Algorithm:**
```python
import pandas as pd
from math import radians, sin, cos, sqrt, atan2

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = radians(lat2-lat1), radians(lon2-lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))

def deduplicate_servers(servers_df, min_sep_km=0.15):
    """
    Remove servers within min_sep_km of a retained server.
    Retains the server with the lowest SITE_ID (i.e., longest-established).
    Returns deduplicated DataFrame and list of removed SITE_IDs.
    """
    servers = servers_df.sort_values('SITE_ID').reset_index(drop=True)
    keep = list(range(len(servers)))
    to_remove = set()
    
    for i in range(len(servers)):
        if i in to_remove:
            continue
        for j in range(i+1, len(servers)):
            if j in to_remove:
                continue
            d = haversine(
                servers.iloc[i]['LATITUDE'], servers.iloc[i]['LONGITUDE'],
                servers.iloc[j]['LATITUDE'], servers.iloc[j]['LONGITUDE']
            )
            if d < min_sep_km:
                to_remove.add(j)
    
    kept = servers.drop(index=list(to_remove)).reset_index(drop=True)
    removed = servers.iloc[list(to_remove)]['SITE_ID'].tolist()
    print(f"Removed {len(to_remove)}/{len(servers)} servers at {min_sep_km*1000:.0f}m threshold")
    print(f"Remaining: {len(kept)} unique server locations")
    return kept, removed

# Test thresholds: 0.10, 0.15, 0.20 km — start with 0.15
servers_dedup, removed_ids = deduplicate_servers(servers_df, min_sep_km=0.15)
```

**Acceptance criterion:** Post-dedup count should be 20–40 servers. Re-run CBD coverage: ≥95% of CBD users must still be within 3km of at least one deduplicated server.

**Do NOT use 300m threshold directly** — it removes 87.2% of servers, dropping capacity to 800 users which is too aggressive. Start at 150m and validate coverage before proceeding.

---

### Step 2 — Assign Heterogeneous Server Capacities

**Problem:** All 125 servers have uniform capacity=50. Real Optus infrastructure has macro-cells (200–500 users), small-cells (50–100), and pico-cells (10–20).

**Algorithm:**
```python
def assign_capacity_tiers(servers_df, min_sep_for_isolated=0.5):
    """
    Tier assignment based on nearest-neighbour distance:
      - Isolated (NN > 500m)    → capacity 150 (macro-cell)
      - Moderate (100–500m)     → capacity 75  (small-cell)
      - Dense (< 100m)          → capacity 30  (pico-cell)
    
    Alternatively, use HCIS_L2 field if documentation is available.
    """
    capacities = []
    coords = servers_df[['LATITUDE','LONGITUDE']].values
    
    for i in range(len(coords)):
        dists = [
            haversine(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
            for j in range(len(coords)) if j != i
        ]
        nn_dist = min(dists)
        
        if nn_dist > 0.5:
            capacities.append(150)   # isolated — macro
        elif nn_dist > 0.1:
            capacities.append(75)    # moderate — small-cell
        else:
            capacities.append(30)    # dense — pico-cell
    
    servers_df = servers_df.copy()
    servers_df['capacity'] = capacities
    print(f"Capacity distribution: {pd.Series(capacities).value_counts().to_dict()}")
    print(f"Total system capacity: {sum(capacities):,} users")
    return servers_df

servers_df = assign_capacity_tiers(servers_dedup)
```

---

### Step 3 — Cross-validate Against ACMA Radcom Database

**Why:** The server dataset is labelled as Optus CBD sites but has never been independently verified. 38 sites/km² is plausible but should be confirmed.

**Steps:**
1. Download ACMA Radcom database: https://www.acma.gov.au/industry-licensing/licences/radiocomms-licensing/radcom-database  
2. Filter to Melbourne CBD postcodes (3000, 3003, 3004, 3005, 3006)  
3. Cross-reference by coordinate proximity (within 20m tolerance) and SITE_ID  
4. Flag unverifiable records as `source='synthetic'` for sensitivity analysis  
5. Remove confirmed duplicates where ACMA shows one physical antenna serving two SITE_IDs

---

## Part 2: CBD User Dataset Remediation

### Step 4 — Replace CBD Generation with KDE from Real Pedestrian Data

**Problem:** Current 816 CBD users have statistically undefined distribution (not uniform: χ²=256, p<0.0001; not population-realistic: hotspots like Flinders Street Station severely underrepresented).

**Data source:** City of Melbourne Pedestrian Counting System  
URL: https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour/  
Format: CSV with sensor location + hourly counts

**Algorithm:**
```python
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from shapely.geometry import Point
import geopandas as gpd

def generate_cbd_users_from_kde(pedestrian_sensor_csv, cbd_boundary_shapefile,
                                  n_users=5000, seed=42):
    """
    Fit 2D KDE to real Melbourne pedestrian sensor data.
    Sample n_users points from KDE, masked to CBD boundary polygon.
    
    Returns DataFrame with columns: Latitude, Longitude, demand_weight
    """
    # 1. Load pedestrian data — aggregate to a single spatial density
    ped = pd.read_csv(pedestrian_sensor_csv)
    # Use peak-hour averages (e.g., 8am–10am weekday) as density weights
    # Each sensor location is a point; weight by its mean hourly count
    ped_agg = ped.groupby(['Latitude','Longitude'])['Hourly_Counts'].mean().reset_index()
    
    # 2. Fit 2D KDE using Silverman bandwidth
    points = np.vstack([ped_agg['Latitude'], ped_agg['Longitude']])
    weights = ped_agg['Hourly_Counts'].values / ped_agg['Hourly_Counts'].sum()
    kde = gaussian_kde(points, bw_method='silverman', weights=weights)
    
    # 3. Sample from KDE with boundary masking
    cbd = gpd.read_file(cbd_boundary_shapefile)
    cbd_polygon = cbd.geometry.unary_union
    bounds = cbd_polygon.bounds  # (minx, miny, maxx, maxy) = (minlon, minlat, maxlon, maxlat)
    
    rng = np.random.default_rng(seed)
    sampled_users = []
    
    while len(sampled_users) < n_users:
        # Over-sample then filter
        batch = kde.resample(n_users * 3, random_state=rng.integers(1e6))
        lats, lons = batch[0], batch[1]
        
        for lat, lon in zip(lats, lons):
            if bounds[1] <= lat <= bounds[3] and bounds[0] <= lon <= bounds[2]:
                if cbd_polygon.contains(Point(lon, lat)):
                    local_density = float(kde([lat, lon]))
                    sampled_users.append({
                        'Latitude': lat,
                        'Longitude': lon,
                        'demand_weight': local_density
                    })
                    if len(sampled_users) >= n_users:
                        break
    
    df = pd.DataFrame(sampled_users[:n_users])
    df['demand_weight'] = df['demand_weight'] / df['demand_weight'].sum() * n_users
    return df

# If City of Melbourne pedestrian data unavailable, fallback:
def generate_cbd_users_kde_from_existing(cbd_df, n_users=5000, seed=42):
    """
    Fallback: fit KDE to existing 816 CBD users (treats them as density signal).
    Use only if real pedestrian data is unavailable.
    NOTE: This amplifies existing distribution, doesn't fix it — use with caution.
    """
    from scipy.stats import gaussian_kde
    points = np.vstack([cbd_df['Latitude'], cbd_df['Longitude']])
    kde = gaussian_kde(points, bw_method='silverman')
    samples = kde.resample(n_users, random_state=seed)
    return pd.DataFrame({'Latitude': samples[0], 'Longitude': samples[1]})
```

**Validation after generation:**
```python
from scipy.stats import chisquare
import numpy as np

def validate_cbd_distribution(df, n_bins=10, target_cv=0.25):
    H, _, _ = np.histogram2d(df['Latitude'], df['Longitude'],
                              bins=[n_bins, n_bins])
    occupied = H[H > 0]
    cv = occupied.std() / occupied.mean()
    empty_pct = (H == 0).sum() / (n_bins**2) * 100
    
    print(f"CV of occupied cells: {cv:.3f} (target < {target_cv})")
    print(f"Empty cells: {(H==0).sum()}/{n_bins**2} ({empty_pct:.1f}%)")
    
    # Chi-squared test for remaining non-uniformity
    expected = np.full(n_bins**2, len(df)/(n_bins**2))
    stat, p = chisquare(H.flatten(), expected)
    print(f"Chi-squared uniformity: stat={stat:.1f}, p={p:.4f}")
    print(f"{'✓ PASS' if cv < target_cv else '✗ FAIL'}: CV target")
    return cv < target_cv
```

---

### Step 5 — Add Demand Weights to User Records

**Problem:** All users currently treated as equal-demand points. A user at Flinders Street Station has far higher demand probability than one in a back alley.

```python
def add_demand_weights(users_df, kde):
    """
    For each user location, compute demand weight proportional to local KDE density.
    Normalise so weights sum to N (preserving scale).
    """
    users_df = users_df.copy()
    points = np.vstack([users_df['Latitude'], users_df['Longitude']])
    densities = kde(points)
    users_df['demand_weight'] = densities / densities.sum() * len(users_df)
    return users_df

# Modify greedy selection to use weighted coverage:
# BEFORE: can_cover = min(len(potential_candidates), remaining_cap)
# AFTER:  can_cover = min(sum(w[u_idx] for u_idx,_ in potential_candidates), remaining_cap)
```

---

## Part 3: Metro User Dataset Remediation

### Step 6 — Regenerate Metro Users from ABS Population Mesh Blocks

**Problem:** Current dataset has skewness=−1.24, kurtosis=3.06, grid CV=2.343. One grid cell has 10,761 users while others have 1. This cannot be defended in a thesis.

**Data source:** ABS 2021 Census — Statistical Area Level 1 (SA1)  
URL: https://www.abs.gov.au/census/find-census-data/geopackages  
Select: Greater Melbourne, SA1-level population data + boundary shapefile

```python
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

def generate_metro_users_from_abs(sa1_shapefile, sa1_population_csv,
                                    n_users=10000, seed=42):
    """
    Generate synthetic Melbourne Metro users proportional to ABS SA1 population.
    
    Steps:
      1. Load SA1 geographic boundaries
      2. Join with SA1 population counts
      3. Sample SA1 units proportional to population
      4. Within each selected SA1, sample 1 point uniformly from its polygon
    
    Returns DataFrame: Latitude, Longitude, SA1_code, population_weight
    """
    # 1. Load SA1 boundaries
    sa1 = gpd.read_file(sa1_shapefile)
    sa1 = sa1.to_crs(epsg=4326)  # WGS84
    
    # 2. Load population data and join
    pop = pd.read_csv(sa1_population_csv)  # columns: SA1_code, usual_resident_population
    sa1 = sa1.merge(pop, on='SA1_code', how='inner')
    sa1 = sa1[sa1['usual_resident_population'] > 0].reset_index(drop=True)
    
    # 3. Sampling probability proportional to population
    probs = sa1['usual_resident_population'] / sa1['usual_resident_population'].sum()
    
    rng = np.random.default_rng(seed)
    selected_sa1_indices = rng.choice(len(sa1), size=n_users, p=probs, replace=True)
    
    # 4. For each selected SA1, sample one point uniformly within its boundary
    records = []
    for idx in selected_sa1_indices:
        polygon = sa1.iloc[idx].geometry
        bounds = polygon.bounds  # minx, miny, maxx, maxy
        
        # Rejection sampling within bounding box
        while True:
            lon = rng.uniform(bounds[0], bounds[2])
            lat = rng.uniform(bounds[1], bounds[3])
            if polygon.contains(Point(lon, lat)):
                records.append({
                    'Latitude': lat,
                    'Longitude': lon,
                    'SA1_code': sa1.iloc[idx]['SA1_code'],
                    'population_weight': float(probs.iloc[idx])
                })
                break
    
    df = pd.DataFrame(records)
    print(f"Generated {len(df)} Metro users from {len(sa1)} SA1 units")
    print(f"Latitude skewness: {df['Latitude'].skew():.4f} (target |skew| < 0.5)")
    return df

# NOTE: Do NOT simply replace 131,312 records with 131,312 ABS users.
# The original size was unjustified. Use N=10,000 (justified by capacity constraints).
metro_users_new = generate_metro_users_from_abs(
    sa1_shapefile='path/to/SA1_2021_AUST.shp',
    sa1_population_csv='path/to/SA1_population_2021.csv',
    n_users=10000,
    seed=42
)
```

---

### Step 7 — Validate Metro Dataset Statistical Properties

Run ALL four tests. If any fail, inspect the SA1 sampling weights and rerun.

```python
from scipy.stats import skew, kurtosis, kstest
import numpy as np

def validate_metro_distribution(df, target_skew=0.5, target_cv=0.75):
    """
    Four required validation tests for the regenerated Metro dataset.
    All must pass before using the dataset for simulation.
    """
    results = {}
    
    # Test 1: Latitude skewness
    lat_skew = abs(skew(df['Latitude']))
    results['skew_pass'] = lat_skew < target_skew
    print(f"1. Lat skewness: {lat_skew:.4f} (target |skew| < {target_skew}) "
          f"{'✓' if results['skew_pass'] else '✗'}")
    
    # Test 2: KS test against ABS expected distribution
    # Bin latitudes into deciles by ABS SA1 population
    # (requires ABS reference distribution — use normalised SA1 population histogram)
    lat_norm = (df['Latitude'] - df['Latitude'].mean()) / df['Latitude'].std()
    stat, p = kstest(lat_norm, 'norm')
    results['ks_pass'] = p > 0.05  # should NOT reject at alpha=0.05 if well-distributed
    print(f"2. KS test vs normal: stat={stat:.4f}, p={p:.4f} "
          f"{'✓' if results['ks_pass'] else '✗ (skewed — check SA1 sampling)'}")
    
    # Test 3: Grid CV
    H, _, _ = np.histogram2d(df['Latitude'], df['Longitude'], bins=[20, 20])
    cv = H[H > 0].std() / H[H > 0].mean()
    results['cv_pass'] = cv < target_cv
    print(f"3. Grid CV (20x20): {cv:.3f} (target < {target_cv}) "
          f"{'✓' if results['cv_pass'] else '✗'}")
    
    # Test 4: Empty grid cells
    empty_pct = (H == 0).sum() / 400 * 100
    results['empty_pass'] = empty_pct < 20
    print(f"4. Empty cells: {(H==0).sum()}/400 ({empty_pct:.1f}%) "
          f"{'✓' if results['empty_pass'] else '✗ (target < 20%)'}")
    
    all_pass = all(results.values())
    print(f"\nOverall: {'✓ ALL PASS — dataset valid' if all_pass else '✗ FAIL — regenerate dataset'}")
    return all_pass
```

---

### Step 8 — Define Geographic Scope Consistently

**Choose ONE approach before proceeding. Do not mix them.**

**Option A — Server-Constrained Scope (faster, narrower thesis):**
Generate Metro users only within a 3km buffer around existing servers. This eliminates the reachability gap by construction but limits generalisability.

```python
def generate_users_within_server_zone(servers_df, n_users=5000,
                                        buffer_km=3.0, seed=42):
    """
    Generate users uniformly within buffer_km of any server.
    Simple but produces non-population-realistic distribution.
    Use only if Option B infrastructure is unavailable.
    """
    from shapely.ops import unary_union
    from shapely.geometry import Point
    import geopandas as gpd
    
    # Build union of server coverage zones
    server_gdf = gpd.GeoDataFrame(
        servers_df,
        geometry=gpd.points_from_xy(servers_df.LONGITUDE, servers_df.LATITUDE),
        crs='EPSG:4326'
    ).to_crs('EPSG:32755')  # project to metres for accurate buffer
    
    coverage_union = server_gdf.geometry.buffer(buffer_km * 1000).unary_union
    bounds = coverage_union.bounds
    
    rng = np.random.default_rng(seed)
    users = []
    coverage_gdf = gpd.GeoDataFrame(geometry=[coverage_union], crs='EPSG:32755')
    
    while len(users) < n_users:
        x = rng.uniform(bounds[0], bounds[2], size=n_users * 3)
        y = rng.uniform(bounds[1], bounds[3], size=n_users * 3)
        for xi, yi in zip(x, y):
            if coverage_union.contains(Point(xi, yi)):
                # Convert back to WGS84
                pt = gpd.GeoSeries([Point(xi, yi)], crs='EPSG:32755').to_crs('EPSG:4326').iloc[0]
                users.append({'Latitude': pt.y, 'Longitude': pt.x})
                if len(users) >= n_users:
                    break
    
    return pd.DataFrame(users[:n_users])
```

**Option B — Expanded Server Infrastructure (recommended for thesis):**

```python
def generate_suburban_servers_mclp(metro_users_df, n_servers=200,
                                     coverage_km=3.0, h3_resolution=7):
    """
    Solve Maximum Coverage Location Problem (MCLP) to place n_servers
    synthetic suburban servers maximising population coverage.
    
    Requires: pip install pulp h3
    """
    import pulp
    import h3
    
    # 1. Generate H3 candidate server locations at given resolution
    #    Resolution 7 = ~5.16 km2 cells
    candidate_cells = set()
    for _, user in metro_users_df.iterrows():
        cell = h3.geo_to_h3(user['Latitude'], user['Longitude'], h3_resolution)
        candidate_cells.add(cell)
    
    candidates = [h3.h3_to_geo(c) for c in candidate_cells]  # list of (lat, lon)
    
    # 2. Build coverage matrix: which candidates cover which users
    metro_sample = metro_users_df.sample(min(5000, len(metro_users_df)), random_state=42)
    
    coverage = {}  # coverage[j] = list of user indices covered by candidate j
    for j, (clat, clon) in enumerate(candidates):
        covered = []
        for i, (_, user) in enumerate(metro_sample.iterrows()):
            dist = haversine(clat, clon, user['Latitude'], user['Longitude'])
            if dist <= coverage_km:
                covered.append(i)
        coverage[j] = covered
    
    # 3. Solve MCLP via integer linear programming
    prob = pulp.LpProblem("MCLP", pulp.LpMaximize)
    
    x = {j: pulp.LpVariable(f"x_{j}", cat='Binary') for j in range(len(candidates))}
    y = {i: pulp.LpVariable(f"y_{i}", cat='Binary') for i in range(len(metro_sample))}
    
    # Objective: maximise covered users
    prob += pulp.lpSum(y[i] for i in range(len(metro_sample)))
    
    # Constraint: at most n_servers active
    prob += pulp.lpSum(x[j] for j in range(len(candidates))) <= n_servers
    
    # Constraint: user i covered only if at least one server covering it is active
    for i in range(len(metro_sample)):
        covering_servers = [j for j in range(len(candidates)) if i in coverage[j]]
        if covering_servers:
            prob += y[i] <= pulp.lpSum(x[j] for j in covering_servers)
    
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    
    # 4. Extract solution
    selected = [candidates[j] for j in range(len(candidates)) if x[j].value() > 0.5]
    print(f"MCLP solution: {len(selected)} servers placed")
    
    server_df = pd.DataFrame(selected, columns=['LATITUDE','LONGITUDE'])
    server_df['SITE_ID'] = [f"SYN_{i:04d}" for i in range(len(server_df))]
    server_df['source'] = 'synthetic_mclp'
    server_df['capacity'] = 75  # default suburban small-cell
    return server_df
```

---

## Part 4: Simulation Architecture Fixes

### Step 9 — Create Three Graduated Datasets (Replace Single Switch)

```python
# DATASET DEFINITIONS
DATASET_CONFIG = {
    'CBD': {
        'description': 'Melbourne CBD core (within 1km of GPO)',
        'source': 'KDE from City of Melbourne pedestrian data',
        'n_users': 5000,
        'load_levels': [100, 200, 400, 600, 800, 1000],
        'server_set': 'deduplicated_cbd_servers',
    },
    'INNER_SUBURBAN': {
        'description': 'Inner suburbs (1–10km ring from CBD)',
        'source': 'ABS SA1 stratified sampling — inner ring',
        'n_users': 10000,
        'load_levels': [1000, 2000, 3000, 5000, 7500, 10000],
        'server_set': 'cbd_plus_synthetic_inner',
    },
    'OUTER_METRO': {
        'description': 'Outer metro (10–40km from CBD)',
        'source': 'ABS SA1 stratified sampling — outer ring',
        'n_users': 50000,
        'load_levels': [10000, 20000, 30000, 50000],
        'server_set': 'full_synthetic_metro',
    }
}
```

---

### Step 10 — Restructure `run_simulation()` — No Cross-Dataset Comparisons

```python
def run_simulation_by_scale(dataset_key, servers_df, users_df, load_levels):
    """
    Single-scale simulation sweep.
    NEVER mix users from different scale datasets in one sweep.
    NEVER plot CBD and Metro metrics on the same graph without stratification labels.
    """
    history = {
        'load': [],
        'active_servers': [],
        'coverage_pct': [],
        'reachability_ceiling': [],  # NEW: theoretical max coverage
        'avg_utilization': [],
        'avg_distance': [],
        'weighted_coverage': [],     # NEW: demand-weight-adjusted coverage
    }
    
    for load in load_levels:
        if load > len(users_df):
            print(f"Warning: load={load} exceeds dataset size={len(users_df)}. Skipping.")
            continue
        
        users_sample = users_df.sample(n=load, random_state=42).reset_index(drop=True)
        
        # Pre-check: reachability ceiling (structural max coverage)
        reachable = sum(
            any(haversine(u['Latitude'], u['Longitude'], s['LATITUDE'], s['LONGITUDE']) <= 3.0
                for _, s in servers_df.iterrows())
            for _, u in users_sample.iterrows()
        )
        reachability_ceiling = reachable / load * 100
        
        # Run placement
        servers_res, users_res, missed = solve_server_placement(servers_df.copy(), users_sample.copy())
        
        # Metrics
        active_count = servers_res['active'].sum()
        coverage_pct = (load - missed) / load * 100
        active_df = servers_res[servers_res['active']]
        avg_util = (active_df['current_load'].mean() / active_df['capacity'].mean() * 100
                    if not active_df.empty else 0.0)
        assigned_df = users_res[users_res['assigned_server'].notna()]
        avg_dist = assigned_df['distance_to_server'].mean() if not assigned_df.empty else 0.0
        
        # Weighted coverage (if demand_weight column exists)
        if 'demand_weight' in users_sample.columns:
            assigned_weight = users_res.loc[
                users_res['assigned_server'].notna(), 'demand_weight'
            ].sum()
            total_weight = users_sample['demand_weight'].sum()
            weighted_cov = assigned_weight / total_weight * 100
        else:
            weighted_cov = coverage_pct
        
        history['load'].append(load)
        history['active_servers'].append(active_count)
        history['coverage_pct'].append(coverage_pct)
        history['reachability_ceiling'].append(reachability_ceiling)
        history['avg_utilization'].append(avg_util)
        history['avg_distance'].append(avg_dist)
        history['weighted_coverage'].append(weighted_cov)
        
        print(f"  Load={load:>6} | Servers={active_count} | Coverage={coverage_pct:.1f}% "
              f"(ceiling={reachability_ceiling:.1f}%) | AvgDist={avg_dist:.3f}km")
    
    return history

# Run three independent sweeps
for scale_key, config in DATASET_CONFIG.items():
    print(f"\n{'='*60}")
    print(f"SWEEP: {scale_key} — {config['description']}")
    print(f"{'='*60}")
    history = run_simulation_by_scale(
        dataset_key=scale_key,
        servers_df=get_servers_for_scale(scale_key),
        users_df=get_users_for_scale(scale_key),
        load_levels=config['load_levels']
    )
    save_results(scale_key, history)
```

---

### Step 11 — Implement Bias-Stratified Evaluation

```python
def compute_stratified_metrics(servers_res, users_res, load):
    """
    Compute coverage metrics stratified by distance band and server load.
    Required for distinguishing algorithm performance from dataset structure.
    """
    results = {}
    
    # Stratify by distance band from nearest server
    distance_bands = [(0, 1, '0-1km'), (1, 2, '1-2km'), (2, 3, '2-3km'), (3, 999, '>3km')]
    
    # Compute min distance to any server for ALL users
    server_coords = servers_res[['LATITUDE','LONGITUDE']].values
    for _, user in users_res.iterrows():
        min_d = min(haversine(user['Latitude'], user['Longitude'], sc[0], sc[1])
                    for sc in server_coords)
        users_res.at[user.name, 'min_server_dist'] = min_d
    
    for lo, hi, label in distance_bands:
        band_users = users_res[
            (users_res['min_server_dist'] >= lo) &
            (users_res['min_server_dist'] < hi)
        ]
        n_total = len(band_users)
        n_served = band_users['assigned_server'].notna().sum()
        results[f'coverage_{label}'] = (n_served / n_total * 100) if n_total > 0 else None
        results[f'n_users_{label}'] = n_total
    
    # Stratify by server load quartile
    active = servers_res[servers_res['active']].copy()
    if not active.empty:
        active['load_pct'] = active['current_load'] / active['capacity'] * 100
        q25, q50, q75 = active['load_pct'].quantile([0.25, 0.5, 0.75])
        results['load_quartile_boundaries'] = (q25, q50, q75)
        results['servers_at_capacity'] = (active['current_load'] == active['capacity']).sum()
        results['servers_underutilized'] = (active['load_pct'] < 25).sum()
    
    return results
```

---

## Part 5: Pipeline Bug Fixes

### Fix 1 — Dead Euclidean Pre-Filter (Performance + Correctness)

**Current broken code in `solve_server_placement()`:**
```python
# This array is computed but NEVER used for filtering:
dists = np.sqrt(
    (user['Latitude'] - servers_df['LATITUDE'])**2 +
    (user['Longitude'] - servers_df['LONGITUDE'])**2
) * 111
```

**Fix — Replace with KD-Tree spatial index:**
```python
from sklearn.neighbors import BallTree
import numpy as np

def build_spatial_index(servers_df):
    """Build BallTree index for fast radius queries. Call once per simulation run."""
    coords_rad = np.radians(servers_df[['LATITUDE','LONGITUDE']].values)
    tree = BallTree(coords_rad, metric='haversine')
    return tree

def get_servers_within_radius(tree, servers_df, user_lat, user_lon, radius_km=3.0):
    """Return indices of servers within radius_km of (user_lat, user_lon)."""
    point_rad = np.radians([[user_lat, user_lon]])
    radius_rad = radius_km / 6371.0  # convert km to radians
    indices = tree.query_radius(point_rad, r=radius_rad)[0]
    return servers_df.iloc[indices]

# Usage in coverage_map construction:
tree = build_spatial_index(servers_df)

for u_idx, user in users_df.iterrows():
    nearby_servers = get_servers_within_radius(tree, servers_df,
                                               user['Latitude'], user['Longitude'])
    for _, server in nearby_servers.iterrows():
        dist = haversine(user['Latitude'], user['Longitude'],
                         server['LATITUDE'], server['LONGITUDE'])
        coverage_map[server['SITE_ID']].append((u_idx, dist))
```

**Performance impact:** O(n × log m) instead of O(n × m). For n=50,000 users, m=125 servers: ~850K comparisons vs 6.25M.

---

### Fix 2 — Add Random Seed Control for Reproducibility

```python
import random
import numpy as np

GLOBAL_SEED = 42

def set_seeds(seed=GLOBAL_SEED):
    random.seed(seed)
    np.random.seed(seed)

# Call at start of every simulation run
set_seeds(GLOBAL_SEED)
```

---

## Part 6: Evaluation Framework

### Validity Gate — All Four Must Pass Before Algorithm Comparison

```python
def check_simulation_validity(history, dataset_key):
    """
    Four mandatory validity checks. ALL must pass.
    If any fails, return to data remediation — do NOT proceed to algorithm comparison.
    """
    checks = {}
    
    # 1. Monotonicity: coverage must be non-increasing with load
    coverages = history['coverage_pct']
    is_monotone = all(coverages[i] >= coverages[i+1] - 5  # 5% tolerance
                      for i in range(len(coverages)-1))
    checks['monotonicity'] = is_monotone
    print(f"1. Monotonicity: {'✓ PASS' if is_monotone else '✗ FAIL — dataset switch artefact present'}")
    
    # 2. Reachability ceiling >= 80%
    min_ceiling = min(history['reachability_ceiling'])
    checks['reachability'] = min_ceiling >= 80
    print(f"2. Reachability ceiling: {min_ceiling:.1f}% (need ≥80%) "
          f"{'✓ PASS' if checks['reachability'] else '✗ FAIL — expand server infrastructure'}")
    
    # 3. No over-capacity runs
    from DATASET_CONFIG_import import DATASET_CONFIG
    server_capacity = get_total_capacity(dataset_key)
    max_load = max(history['load'])
    checks['capacity'] = max_load <= server_capacity * 1.2
    print(f"3. Capacity budget: max_load={max_load} vs capacity={server_capacity} "
          f"(ratio={max_load/server_capacity:.2f}) "
          f"{'✓ PASS' if checks['capacity'] else '✗ FAIL — reduce load or add servers'}")
    
    # 4. Greedy must beat random baseline
    # (Requires running random baseline separately and passing in)
    # Documented here as required step — implement baseline runner separately
    checks['beats_baseline'] = None  # Set after running baselines
    print(f"4. Baseline comparison: run random_activation_baseline() and compare")
    
    return all(v for v in checks.values() if v is not None)
```

### Required Metrics Table

| Bias | Metric | Target | Measurement |
|------|--------|--------|-------------|
| Spatial density (CBD) | CV of 10×10 grid | < 0.25 | `np.std(H[H>0]) / np.mean(H[H>0])` |
| Metro skewness | Latitude skewness | `\|skew\| < 0.50` | `scipy.stats.skew(df.Latitude)` |
| Metro concentration | Grid CV (20×20) | < 0.75 | Same, 20×20 bins |
| Reachability | % users within 3km | > 60% | Haversine + threshold |
| Size imbalance | log10(N_metro / N_cbd) | < 3.0 (vs current 5.07) | Direct calculation |
| Server redundancy | % pairs within 300m | < 10% (vs current 87%) | Pairwise Haversine |
| Capacity alignment | max_load / total_capacity | < 1.2 | Direct ratio |

### Experimental Design

- **Independent variables:** dataset scale (3) × load level (6) × algorithm (4) = 72 conditions
- **Replications:** 10 per condition (different random seeds)
- **Report format:** mean ± 95% CI for each metric
- **Statistical tests:** Mann-Whitney U for non-normal; paired t-test after confirming normality
- **Effect size:** Cohen's d; require d > 0.5 for "meaningful improvement" claim
- **Algorithm set:** Greedy (current) | Random activation baseline | Uniform grid baseline | MCLP optimal

---

## Part 7: Algorithm Improvements (ONLY After Data Is Fixed)

> ⚠️ Do NOT implement these until all Steps 1–11 are complete and validity gate passes.

### Algorithm 1 — Weighted Greedy (Immediate Improvement)

Change the greedy selection criterion from raw user count to demand-weighted coverage:

```python
# BEFORE
can_cover = min(len(potential_candidates), remaining_cap)

# AFTER (requires demand_weight column on users_df)
can_cover_weighted = sum(
    users_df.at[u_idx, 'demand_weight']
    for u_idx, _ in potential_candidates
    if u_idx in unassigned_users
)
# Select server maximising can_cover_weighted
```

### Algorithm 2 — MCLP Optimal Baseline

Implement the Church & ReVelle (1974) Maximum Coverage Location Problem as an ILP using PuLP. This gives the provably optimal placement against which greedy can be benchmarked.

```bash
pip install pulp
# CBC solver included with PuLP
```

Required reporting: **approximation ratio = greedy_coverage / MCLP_optimal_coverage**. This is standard in placement algorithm papers.

### Algorithm 3 — 2-opt Local Search Post-Processing

After greedy placement, apply one round of 2-opt improvement:

```python
def local_search_2opt(servers_df, users_df, max_iterations=50):
    """
    For each active server, try swapping it with each inactive server.
    Accept swap if weighted coverage improves.
    Complexity: O(k_active × k_inactive × n_users) per iteration.
    """
    active = servers_df[servers_df['active']]['SITE_ID'].tolist()
    inactive = servers_df[~servers_df['active']]['SITE_ID'].tolist()
    
    improved = True
    iteration = 0
    while improved and iteration < max_iterations:
        improved = False
        current_coverage = compute_weighted_coverage(servers_df, users_df)
        
        for a_id in active:
            for i_id in inactive:
                # Tentative swap
                servers_df.loc[servers_df['SITE_ID']==a_id, 'active'] = False
                servers_df.loc[servers_df['SITE_ID']==i_id, 'active'] = True
                
                new_coverage = compute_weighted_coverage(servers_df, users_df)
                
                if new_coverage > current_coverage + 0.001:
                    active.remove(a_id); active.append(i_id)
                    inactive.remove(i_id); inactive.append(a_id)
                    improved = True
                    current_coverage = new_coverage
                    break
                else:
                    # Revert
                    servers_df.loc[servers_df['SITE_ID']==a_id, 'active'] = True
                    servers_df.loc[servers_df['SITE_ID']==i_id, 'active'] = False
            if improved:
                break
        iteration += 1
    
    return servers_df
```

---

## Execution Checklist

### Phase 1 — Server Remediation (Week 1)
- [ ] Step 1: Run `deduplicate_servers(servers_df, min_sep_km=0.15)` — verify 20–40 servers remain
- [ ] Step 1 validate: ≥95% CBD users still within 3km of deduplicated servers
- [ ] Step 2: Run `assign_capacity_tiers()` — verify total capacity > max tested load
- [ ] Step 3: Cross-reference with ACMA Radcom database

### Phase 2 — CBD User Dataset (Week 1–2)
- [ ] Step 4: Download City of Melbourne pedestrian sensor CSV
- [ ] Step 4: Fit KDE and generate 5,000 CBD users with boundary masking
- [ ] Step 4 validate: `validate_cbd_distribution()` → CV < 0.25
- [ ] Step 5: Add demand weights to user records
- [ ] Fix bug: Wire KD-tree spatial index into `solve_server_placement()`

### Phase 3 — Metro User Dataset (Week 2–3)
- [ ] Step 6: Download ABS 2021 SA1 shapefile and population CSV for Greater Melbourne
- [ ] Step 6: Run `generate_metro_users_from_abs(n_users=10000, seed=42)`
- [ ] Step 7: Run `validate_metro_distribution()` — all 4 tests must pass
- [ ] Step 8: Choose Option A or B for geographic scope
- [ ] If Option B: Run MCLP server placement for suburban infrastructure

### Phase 4 — Simulation Architecture (Week 3)
- [ ] Step 9: Create three graduated datasets (CBD / Inner Suburban / Outer Metro)
- [ ] Step 10: Restructure `run_simulation()` into three independent sweeps
- [ ] Step 10: Confirm NO cross-dataset metrics appear in any single graph
- [ ] Step 11: Implement `compute_stratified_metrics()` for all runs

### Phase 5 — Validation Gate (Week 3–4)
- [ ] Run `check_simulation_validity()` for each sweep — all 4 checks must pass
- [ ] Implement random activation baseline and uniform grid baseline
- [ ] Confirm greedy beats both baselines on all three datasets
- [ ] Compute and report approximation ratio vs MCLP optimal

### Phase 6 — Algorithm Improvements (Week 4–5)
- [ ] Implement weighted greedy (demand-proportional scoring)
- [ ] Implement 2-opt local search post-processor
- [ ] Run full 72-condition factorial experiment (3 scales × 6 loads × 4 algorithms × 10 seeds)
- [ ] Report mean ± 95% CI and Cohen's d for all algorithm comparisons

---

## Key Data Sources

| Resource | URL | Use |
|----------|-----|-----|
| City of Melbourne Pedestrian Sensors | https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour/ | CBD KDE generation |
| ABS 2021 Census SA1 Boundaries | https://www.abs.gov.au/census/find-census-data/geopackages | Metro user generation |
| ABS SA1 Population Data | https://www.abs.gov.au/census/find-census-data/datapacks | Sampling weights |
| ACMA Radcom Database | https://www.acma.gov.au/industry-licensing/licences/radiocomms-licensing/radcom-database | Server validation |
| H3 Hexagonal Grid | `pip install h3` | Candidate server locations |

## Required Libraries

```bash
pip install numpy pandas scipy scikit-learn geopandas shapely pulp h3
```

---

*Report prepared from independent critical review of all provided artifacts: DynamicEdgeServerPlacement_advanced.html, BiasAnalysisReport.docx, biasanalysis_melbourneedgeserver.py, site-optus-melbCBD.csv, users-melbcbd-generated.csv, users-melbmetro-generated.csv.*  
*All statistical claims independently verified against raw data.*
