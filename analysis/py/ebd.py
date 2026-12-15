"""Re-analysis with the full EBD (complete checklists + effort covariates). matched forest rings, the
raw dumps, E1-E4 and the post-hoc checks all live here. set EBD_OUT to dry-run into another folder."""
import argparse
import gzip
import io
import json
import os
import sys
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from api import catalog, sign

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
H3_DIR = PROCESSED / "fire_h3h4"        # GBIF checklists + fire perimeters
SEVERITY_DIR = PROCESSED / "fire_r1"    # pre/post NBR rasters
ZONE_DIR = PROCESSED / "fire_ebd_zones"
OUT = Path(os.environ.get("EBD_OUT") or PROCESSED / "fire_ebd")

GROUPS = {
    "open": {"Sialia currucoides", "Sialia mexicana", "Troglodytes aedon", "Passerina amoena",
             "Contopus cooperi"},
    "canopy": {"Regulus satrapa", "Certhia americana", "Sitta canadensis", "Setophaga townsendi",
               "Empidonax hammondii"},
    "water": {"Anas platyrhynchos", "Branta canadensis", "Mergus merganser", "Actitis macularius",
              "Megaceryle alcyon"},
    "bbwo": {"Picoides arcticus"},
}

# RdNBR cutoffs calibrated against field CBI 1.25 / 2.25
MODERATE, HIGH = 0.166, 0.762
# below this pre-fire NBR is basically water or bare rock, where RdNBR explodes
NBR_WATER = 0.05

EFFORT = ["log_dur", "log_dist", "travelling", "log_obs", "h_8_11", "h_11", "doy_z", "doy_z2"]
SAMPLING_COLUMNS = [
    "SAMPLING EVENT IDENTIFIER", "LATITUDE", "LONGITUDE", "OBSERVATION DATE",
    "TIME OBSERVATIONS STARTED", "OBSERVER ID", "PROTOCOL TYPE", "DURATION MINUTES",
    "EFFORT DISTANCE KM", "NUMBER OBSERVERS", "ALL SPECIES REPORTED", "GROUP IDENTIFIER",
]


# fire geometries + zones

def load_fires():
    features = json.loads((H3_DIR / "fires.geojson").read_text())["features"]
    return {f["properties"]["fire_id"]: f for f in features}


def period_of_year(fire_year):
    # 4 yrs before, up to 5 after (capped at 2025)
    periods = {y: "before" for y in range(fire_year - 4, fire_year)}
    periods.update({y: "after" for y in range(fire_year + 1, min(fire_year + 5, 2025) + 1)})
    return periods


def cell_of(fire):
    p = fire["properties"]
    return f"{int(np.floor(p['latitude']))}_{int(np.floor(p['longitude']))}"


def zone_polygons():
    # burn perimeter + 2-10 km ring in EPSG:5070
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform

    to_albers = Transformer.from_crs(4326, 5070, always_xy=True).transform
    polygons = {}
    for fire_id, fire in load_fires().items():
        burn = transform(to_albers, shape(fire["geometry"])).buffer(0)
        polygons[fire_id] = {
            "inside": burn,
            "ring": burn.buffer(10_000).difference(burn.buffer(2_000)),
        }
    return polygons


def build_zones():
# grab land cover + DEM around each fire and save p10/p90 elevation for the forest ring
    import rasterio
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds
    from shapely.geometry import mapping, shape
    from shapely.ops import transform

    ZONE_DIR.mkdir(parents=True, exist_ok=True)
    cat = catalog()
    to_albers = Transformer.from_crs(4326, 5070, always_xy=True).transform
    to_wgs84 = Transformer.from_crs(5070, 4326, always_xy=True).transform

    for fire_id, fire in load_fires().items():
        dest = ZONE_DIR / f"{fire_id}.npz"
        if dest.exists():
            continue
        burn = shape(fire["geometry"])
        bbox = transform(to_wgs84, transform(to_albers, burn).buffer(10_500)).bounds
        lc_year = min(int(fire["properties"]["year"]) - 1, 2020)  # CCI on the Planetary Computer apparently ends in 2020

        layers = {}
        for name, collection, asset, year, nodata in [
            ("lc", "esa-cci-lc", "lccs_class", lc_year, 0),
            ("dem", "cop-dem-glo-90", "data", None, -32768),
        ]:
            query = {"collections": [collection], "bbox": list(bbox)}
            if year:
                query["datetime"] = f"{year}-01-01/{year}-12-31"
            items = list(cat.search(**query).items())

            with rasterio.open(sign(items[0].assets[asset].href)) as src:
                window = from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
                window_transform = src.window_transform(window)
                mosaic = np.full((int(window.height), int(window.width)), nodata, dtype=np.float32)
            # tiles dont overlap, so each one fills only its own portion of the window.
            for item in items:
                with rasterio.open(sign(item.assets[asset].href)) as src:
                    window = from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
                    tile = src.read(1, window=window, boundless=True, fill_value=nodata).astype(np.float32)
                if tile.shape == mosaic.shape:
                    mosaic = np.where(tile != nodata, tile, mosaic)
            layers[name] = mosaic
            layers[f"{name}_tf"] = np.array(window_transform)[:6]

        in_burn = ~geometry_mask([mapping(burn)], out_shape=layers["dem"].shape,
                                 transform=rasterio.Affine(*layers["dem_tf"]))
        elevation = layers["dem"][in_burn & (layers["dem"] > -1000)]
        p10, p90 = np.percentile(elevation, [10, 90]) if elevation.size else (np.nan, np.nan)
        np.savez_compressed(dest, **layers, p10=p10, p90=p90, lc_year=lc_year)
        print(f"{fire_id}: elevation p10-p90 {p10:.0f}-{p90:.0f} m", flush=True)


def raster_value(array, geotransform, lon, lat):
    # lookup nearest pixel, NaN if out of bounds
    col = np.floor((lon - geotransform[2]) / geotransform[0]).astype(int)
    row = np.floor((lat - geotransform[5]) / geotransform[4]).astype(int)
    inside = (row >= 0) & (row < array.shape[0]) & (col >= 0) & (col < array.shape[1])
    values = np.full(len(lon), np.nan)
    values[inside] = array[row[inside], col[inside]]
    return values


# reading the raw EBD dumps

def text_files(folder):
    # find all .txt files (plain, zipped or gzipped)
    found = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix == ".zip":
            archive = zipfile.ZipFile(path)
            for member in archive.namelist():
                if member.endswith(".txt"):
                    opener = lambda a=archive, m=member: io.TextIOWrapper(a.open(m), encoding="utf-8")
                    found.append((member, opener))
        elif path.name.endswith(".txt.gz"):
            found.append((path.name, lambda p=path: gzip.open(p, "rt", encoding="utf-8")))
        elif path.suffix == ".txt":
            found.append((path.name, lambda p=path: open(p, encoding="utf-8")))
    return found


def read_ebd(open_file, columns, chunksize=500_000):
    # case-insensitive column lookup (newer EBD renamed PROTOCOL TYPE to PROTOCOL NAME)
    header = pd.read_csv(open_file(), sep="\t", nrows=0, quoting=3).columns
    header = [h.strip().upper().replace("_", " ") for h in header]
    alternatives = {"PROTOCOL TYPE": ["PROTOCOL TYPE", "PROTOCOL NAME"]}

    position = {}
    for col in columns:
        for candidate in alternatives.get(col, [col]):
            if candidate in header:
                position[col] = header.index(candidate)
                break
    missing = [c for c in columns if c not in position]
    if missing:
        print("  columns not in file:", missing, flush=True)

    names_in_file_order = [c for c, _ in sorted(position.items(), key=lambda item: item[1])]
    reader = pd.read_csv(open_file(), sep="\t", usecols=list(position.values()), chunksize=chunksize,
                         quoting=3, dtype=str, header=0)
    for chunk in reader:
        chunk.columns = names_in_file_order
        yield chunk


def load_ebd(folder):
# filter raw EBD down to checklists inside our burns/rings and write checklists_ebd.csv
    from pyproj import Transformer
    from shapely import STRtree, points
    from shapely.geometry import shape
    from shapely.ops import unary_union

    OUT.mkdir(parents=True, exist_ok=True)
    fires = load_fires()
    # ignore terms-of-use and citation .txt files in the EBD zips
    files = [f for f in text_files(folder) if Path(f[0]).name.lower().startswith("ebd_")]
    sampling_files = [f for f in files if "sampling" in f[0].lower()]
    observation_files = [f for f in files if "sampling" not in f[0].lower()]
    if not sampling_files or not observation_files:
        found = [f[0] for f in files]
        raise SystemExit(f"Need the EBD and the Sampling Event Data in {folder}; found {found}")

    zone_keys, zone_geoms = [], []
    for fire_id, zones in zone_polygons().items():
        for zone, geom in zones.items():
            zone_keys.append((fire_id, zone))
            zone_geoms.append(geom)
    tree = STRtree(zone_geoms)
    to_albers = Transformer.from_crs(4326, 5070, always_xy=True).transform
    west, south, east, north = unary_union([shape(f["geometry"]) for f in fires.values()]).buffer(0.15).bounds

    # pass 1: stream matching events to disk so we don't blow up RAM
    raw_events = OUT / "events_raw.csv"
    raw_events.unlink(missing_ok=True)  # wipe any leftover temp file
    matches = []
    offset = 0
    for name, open_file in sampling_files:
        print("reading", name, flush=True)
        rows_in_file = 0
        for chunk in read_ebd(open_file, SAMPLING_COLUMNS):
            # offset row numbers across per-state files so IDs don't collide
            rows_in_file += len(chunk)
            chunk.index = chunk.index + offset
            lat = pd.to_numeric(chunk.LATITUDE, errors="coerce")
            lon = pd.to_numeric(chunk.LONGITUDE, errors="coerce")
            date = pd.to_datetime(chunk["OBSERVATION DATE"], errors="coerce")
            keep = (lat.between(south, north) & lon.between(west, east)
                    & date.dt.month.between(5, 7) & date.dt.year.between(2008, 2025))
            chunk = chunk[keep].assign(lat=lat[keep], lon=lon[keep], date=date[keep])
            if chunk.empty:
                continue

            x, y = to_albers(chunk.lon.to_numpy(), chunk.lat.to_numpy())
            point_idx, zone_idx = tree.query(points(x, y), predicate="within")
            for i, z in zip(point_idx, zone_idx):
                fire_id, zone = zone_keys[z]
                fire_year = int(fires[fire_id]["properties"]["year"])
                period = period_of_year(fire_year).get(int(chunk.date.iloc[i].year))
                if period:
                    matches.append((fire_id, zone, period, chunk.index[i]))
            if point_idx.size:
                hit_rows = sorted({chunk.index[i] for i in point_idx})
                chunk.loc[hit_rows].to_csv(raw_events, mode="a", header=not raw_events.exists(), index=True)
        offset += rows_in_file

    events = pd.read_csv(raw_events, index_col=0, dtype=str)
    events.index = events.index.astype(int)
    events = events[~events.index.duplicated()]
    checklists = (pd.DataFrame(matches, columns=["fire_id", "zone", "period", "row"])
                  .merge(events, left_on="row", right_index=True))
    wanted = set(checklists["SAMPLING EVENT IDENTIFIER"])
    print(f"events in a zone and window: {len(wanted)}; fire-event rows: {len(checklists)}", flush=True)

    # pass 2: collect species per checklist (rolling subspecies up to species)
    species = {}
    for name, open_file in observation_files:
        print("reading", name, flush=True)
        for chunk in read_ebd(open_file, ["SAMPLING EVENT IDENTIFIER", "SCIENTIFIC NAME", "CATEGORY"]):
            chunk = chunk[chunk["SAMPLING EVENT IDENTIFIER"].isin(wanted)
                          & chunk.CATEGORY.isin(["species", "issf", "form", "domestic"])]
            for event, sci_name in zip(chunk["SAMPLING EVENT IDENTIFIER"], chunk["SCIENTIFIC NAME"]):
                binomial = " ".join(str(sci_name).split()[:2])
                species.setdefault(event, set()).add(binomial)

    checklists["species"] = [
        "|".join(sorted(species.get(e, ()))) for e in checklists["SAMPLING EVENT IDENTIFIER"]
    ]
    checklists.drop(columns=["row"]).to_csv(OUT / "checklists_ebd.csv", index=False)
    raw_events.unlink()
    print(f"wrote {OUT / 'checklists_ebd.csv'} ({len(checklists)} rows)")


# filtering + covariates. this is where the messy rows die.

def checklist_table(max_distance_km):
    fires = load_fires()
    df = pd.read_csv(OUT / "checklists_ebd.csv", dtype={"species": str}).rename(columns={
        "SAMPLING EVENT IDENTIFIER": "event", "OBSERVER ID": "observer", "PROTOCOL TYPE": "protocol",
        "DURATION MINUTES": "duration", "EFFORT DISTANCE KM": "distance", "NUMBER OBSERVERS": "observers",
        "ALL SPECIES REPORTED": "complete", "GROUP IDENTIFIER": "group", "TIME OBSERVATIONS STARTED": "start",
    })
    df["species"] = df.species.fillna("")
    n_before = len(df)

    # stationary checklists have NaN distance -> 0 km
    df["distance"] = pd.to_numeric(df.distance, errors="coerce").fillna(0.0)
    for col in ["duration", "observers", "complete"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["protocol"] = df.protocol.astype(str).str.strip().str.lower()

    passes = ((df.complete == 1)
              & df.protocol.isin(["stationary", "traveling", "travelling"])
              & df.duration.between(5, 300)
              & (df.distance <= max_distance_km)
              & (df.observers <= 10))
    no_effort = df[["duration", "observers"]].isna().any(axis=1)
    no_effort_complete = ((df.complete == 1) & df.protocol.isin(["stationary", "traveling", "travelling"]) & no_effort)
    df = df[passes & ~no_effort].copy()

    # deduplicate shared group checklists (keep lowest event number)
    df["event_number"] = df.event.str.extract(r"(\d+)", expand=False).astype(float)
    shared = df.group.notna() & (df.group.astype(str).str.strip() != "")
    first_of_group = df[shared].sort_values("event_number").drop_duplicates(["fire_id", "zone", "group"])
    df = pd.concat([df[~shared], first_of_group]).sort_index()

    species_sets = [set(s.split("|")) for s in df.species]
    for group, names in GROUPS.items():
        df[group] = [int(bool(s & names)) for s in species_sets]
    df["richness"] = [len([x for x in s.split("|") if x]) for s in df.species]
    df = df[df.richness >= 1]
    print(f"   filters (complete, stationary/travelling, 5-300 min, <= {max_distance_km} km, "
          f"<= 10 observers, one per group, richness >= 1): {n_before} -> {len(df)} rows "
          f"({int((df.zone == 'inside').sum())} inside); {int(no_effort.sum())} raw rows lacked effort "
          f"({int(no_effort_complete.sum())} complete stationary/travelling)")

    date = pd.to_datetime(df["OBSERVATION DATE"])
    df["year"] = date.dt.year
    df["doy_z"] = (date.dt.dayofyear - 166) / 26.0   # roughly centred and scaled for May-July, might need adjustment
    df["doy_z2"] = df.doy_z ** 2
    hour = pd.to_numeric(df.start.astype(str).str[:2], errors="coerce").fillna(8)
    df["h_8_11"] = ((hour >= 8) & (hour < 11)).astype(float)
    df["h_11"] = (hour >= 11).astype(float)
    df["log_dur"] = np.log(df.duration)
    df["log_dist"] = np.log1p(df.distance)
    df["log_obs"] = np.log(df.observers.clip(lower=1))
    df["travelling"] = (df.protocol != "stationary").astype(float)
    df["log_rich"] = np.log(df.richness.astype(float))
    df["after"] = (df.period == "after").astype(float)
    df["inside"] = (df.zone == "inside").astype(float)
    df["cell"] = df.fire_id.map(lambda f: cell_of(fires[f]))
    return df.reset_index(drop=True)


def in_matched_ring(df):
    # keep ring checklists in tree cover (CCI 50-90) within the burn's p10-p90 elevation
    matched = pd.Series(False, index=df.index)
    for fire_id, ring in df[df.zone == "ring"].groupby("fire_id"):
        path = ZONE_DIR / f"{fire_id}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        lon, lat = ring.LONGITUDE.to_numpy(float), ring.LATITUDE.to_numpy(float)
        land_cover = raster_value(z["lc"], z["lc_tf"], lon, lat)
        elevation = raster_value(z["dem"], z["dem_tf"], lon, lat)
        matched[ring.index] = ((land_cover >= 50) & (land_cover <= 90)
                               & (elevation >= float(z["p10"])) & (elevation <= float(z["p90"])))
    return matched


def add_severity(df, window=3, era_thresholds=False):
# attach 90m/270m RdNBR severity and 270m block ID (for E3)
    from pyproj import Transformer
    from scipy.ndimage import uniform_filter

    df = df.copy()
    fires = load_fires()
    limits_2014 = None
    if era_thresholds:
        r = pd.read_csv(SEVERITY_DIR / "r1_partc.csv")
        row = r[(r.scale == "30 m") & (r.composite == "median") & (r["index"] == "RdNBR")
                & (r.offset == "mtbs")].iloc[0]
        limits_2014 = (row.thr_moderate_new, row.thr_high_new)

    value = np.full(len(df), np.nan)
    severity_class = np.full(len(df), None, dtype=object)
    for fire_id, sub in df.groupby("fire_id"):
        z = np.load(SEVERITY_DIR / "nbr" / f"{fire_id}.npz")
        pre, post = z["pre_none"].astype(float), z["post_none"].astype(float)
        offset = float(fires[fire_id]["properties"]["dnbr_offst"] or 0) / 1000
        with np.errstate(all="ignore"):
            rdnbr = (pre - post - offset) / np.sqrt(np.maximum(np.abs(pre), 0.001))
        rdnbr = np.where(np.abs(pre) >= NBR_WATER, rdnbr, np.nan)
        if window > 1:
            # average valid pixels if >= 50% of the window isn't masked
            valid = np.isfinite(rdnbr)
            total = uniform_filter(np.where(valid, rdnbr, 0.0), window, mode="constant")
            share = uniform_filter(valid.astype(float), window, mode="constant")
            with np.errstate(all="ignore"):
                rdnbr = np.where(share >= 0.5, total / share, np.nan)

        gt = z["tf"]
        to_utm = Transformer.from_crs(4326, int(z["epsg"]), always_xy=True)
        x, y = to_utm.transform(sub.LONGITUDE.to_numpy(float), sub.LATITUDE.to_numpy(float))
        col = np.floor((x - gt[2]) / gt[0]).astype(int)
        row = np.floor((y - gt[5]) / gt[4]).astype(int)
        on_grid = (row >= 0) & (row < rdnbr.shape[0]) & (col >= 0) & (col < rdnbr.shape[1])
        v = np.full(len(sub), np.nan)
        v[on_grid] = rdnbr[row[on_grid], col[on_grid]]

        moderate, high = MODERATE, HIGH
        if limits_2014 and int(fires[fire_id]["properties"]["year"]) >= 2014:
            moderate, high = limits_2014
        labels = np.where(v >= high, "high", np.where(v >= moderate, "moderate", "low"))
        value[sub.index] = v
        severity_class[sub.index] = np.where(np.isnan(v), None, labels)
        df.loc[sub.index, "block"] = fire_id + "_" + (row // 3).astype(str) + "_" + (col // 3).astype(str)
    return df.assign(s1=value, sev=severity_class)


# the models (E1-E4). E1 burn vs ring, E2 severity, E3 paired fires, E4 dose-response.

@dataclass
class Estimate:
    coef: float
    lo: float
    hi: float
    p: float

    @property
    def estimable(self):
        # flag separated/diverged fits
        return bool(np.isfinite([self.coef, self.lo, self.hi]).all() and abs(self.coef) < 10)

    def above_zero(self):
        return self.estimable and self.lo > 0

    def below_zero(self):
        return self.estimable and self.hi < 0


def fit_logit(df, outcome, fixed_effects, terms):
    # logit with FE dummies + 1-deg clustered SEs
    import statsmodels.api as sm
    from scipy.linalg import qr

    fe = pd.concat(fixed_effects, axis=1)
    fe = fe.loc[:, fe.std() > 0]
    if fe.shape[1] > 1 and len(fixed_effects) > 1:
        # quick Gram rank check. exact collinear FE cols get dropped via QR if needed (fixes E3-B)
        arr = fe.to_numpy(float)
        if np.linalg.matrix_rank(arr.T @ arr) < fe.shape[1]:
            _, r_mat, piv = qr(arr, mode="economic", pivoting=True)
            diag = np.abs(np.diag(r_mat))
            tol = 1e-10 * max(fe.shape) * (diag[0] if len(diag) else 1.0)
            rank = int(np.sum(diag > tol))
            if rank < fe.shape[1]:
                fe = fe.iloc[:, sorted(piv[:rank])]
    X = pd.concat([fe, df[terms].astype(float)], axis=1)
    X = X.loc[:, X.std() > 0]
    model = sm.GLM(df[outcome].astype(float), X, family=sm.families.Binomial())
    return model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.cell)[0]})


def estimate(result, term):
    from scipy.stats import norm

    coef, se = result.params[term], result.bse[term]
    return Estimate(coef, coef - 1.96 * se, coef + 1.96 * se, 2 * norm.sf(abs(coef / se)))


def drop_constant_fire_periods(df, outcome):
    # drop fire-periods with all-0 or all-1 outcomes
    df = df.copy()
    df["fire_period"] = df.fire_id + "_" + df.period
    return df[df.groupby("fire_period")[outcome].transform("nunique") > 1].copy()


def fit_e1(df, outcome):
    df = drop_constant_fire_periods(df, outcome)
    cells = df.groupby(["fire_id", "zone", "period"]).size().unstack(["zone", "period"]).fillna(0)
    usable = cells.index[(cells >= 20).all(axis=1)] if cells.shape[1] == 4 else []
    df = df[df.fire_id.isin(usable)].copy()
    df["inside_after"] = df.inside * df.after

    fixed_effects = [
        pd.get_dummies(df.fire_period, dtype=float),
        pd.get_dummies(df.fire_id, dtype=float).mul(df.inside, axis=0).add_prefix("in_"),
    ]
    result = fit_logit(df, outcome, fixed_effects, ["inside_after"] + EFFORT)
    return result, len(df), df.fire_id.nunique()


def fit_e2(df, outcome, observer_effects=False):
    df = drop_constant_fire_periods(df.dropna(subset=["sev"]), outcome)
    for level in ["moderate", "high"]:
        df[level] = (df.sev == level).astype(float)
        df[f"{level}_after"] = df[level] * df.after

    fixed_effects = [pd.get_dummies(df.fire_period, dtype=float)]
    if observer_effects:
# only give observers their own dummy if they have 2+ checklists and some variation
        n_checklists = df.observer.map(df.observer.value_counts())
        varies = df.groupby("observer")[outcome].transform("nunique") > 1
        observer = df.observer.where((n_checklists >= 2) & varies, "other")
        dummies = pd.get_dummies(observer, dtype=float)
        # drop one reference observer so dummies don't sum to the fire-period FEs
        dummies = dummies.drop(columns="other") if "other" in dummies else dummies.iloc[:, 1:]
        fixed_effects.append(dummies.add_prefix("obs_"))

    terms = ["moderate", "high", "moderate_after", "high_after", "log_rich"] + EFFORT
    return fit_logit(df, outcome, fixed_effects, terms), len(df), df.fire_id.nunique()


def report(label, fit, term):
    result, n_checklists, n_fires = fit
    est = estimate(result, term)
    note = "" if est.estimable else "  <- not estimable (separation or no finite interval)"
    print(f"   {label}: {term} {est.coef:+.3f} [{est.lo:+.3f}, {est.hi:+.3f}], OR {np.exp(est.coef):.2f}, "
          f"p = {est.p:.2g} ({n_checklists} checklists, {n_fires} fires){note}", flush=True)
    return est


def fire_contrasts(df, group):
# per-fire logit detection BACI (needs >= 20 checklists per zone/period cell)
    rows = []
    for fire_id, sub in df.groupby("fire_id"):
        counts = sub.groupby(["zone", "period"])[group].agg(["sum", "count"])
        if len(counts) < 4 or (counts["count"] < 20).any() or counts["sum"].sum() == 0:
            continue
        hits, n = counts["sum"], counts["count"]
        logit = np.log((hits + 0.5) / (n - hits + 0.5))
        inside_change = logit[("inside", "after")] - logit[("inside", "before")]
        ring_change = logit[("ring", "after")] - logit[("ring", "before")]
        rows.append((fire_id, inside_change - ring_change, sub.cell.iloc[0]))
    return pd.DataFrame(rows, columns=["fire_id", "delta", "cell"])


def control_contrast(df, group, n_boot=2000):
# simpler median + cluster bootstrap for controls (rare species break the full logit)
    contrasts = fire_contrasts(df, group)
    if len(contrasts) < 3:
        return np.nan, np.nan, np.nan, len(contrasts)

    deltas, cells = contrasts.delta.to_numpy(float), contrasts.cell.to_numpy()
    unique_cells = np.unique(cells)
    members = {c: np.flatnonzero(cells == c) for c in unique_cells}
    rng = np.random.default_rng(2026)
    medians = []
    for _ in range(n_boot):
        drawn = rng.choice(unique_cells, len(unique_cells))
        medians.append(np.median(deltas[np.concatenate([members[c] for c in drawn])]))
    lo, hi = np.percentile(medians, [2.5, 97.5])
    return float(np.median(deltas)), lo, hi, len(deltas)


def high_severity_share(fire_ids):
# fraction of valid burn pixels with RdNBR >= HIGH (no smoothing)
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from rasterio.transform import Affine
    from shapely.geometry import mapping, shape
    from shapely.ops import transform

    fires = load_fires()
    share = {}
    for fire_id in fire_ids:
        z = np.load(SEVERITY_DIR / "nbr" / f"{fire_id}.npz")
        pre, post = z["pre_none"].astype(float), z["post_none"].astype(float)
        offset = float(fires[fire_id]["properties"]["dnbr_offst"] or 0) / 1000
        with np.errstate(all="ignore"):
            rdnbr = (pre - post - offset) / np.sqrt(np.maximum(np.abs(pre), 0.001))
        rdnbr = np.where(np.abs(pre) >= NBR_WATER, rdnbr, np.nan)
        to_utm = Transformer.from_crs(4326, int(z["epsg"]), always_xy=True).transform
        perimeter = transform(to_utm, shape(fires[fire_id]["geometry"]))
        inside = ~geometry_mask([mapping(perimeter)], out_shape=rdnbr.shape, transform=Affine(*z["tf"]))
        valid = inside & np.isfinite(rdnbr)
        share[fire_id] = float((rdnbr[valid] >= HIGH).mean()) if valid.any() else np.nan
    return pd.Series(share)


def fit_e4(df, group, n_boot=2000):
# fire-level Spearman correlation for E4 (unclustered fire bootstrap like H2)
    from scipy.stats import spearmanr

    contrasts = fire_contrasts(df, group).set_index("fire_id")
    contrasts["share"] = high_severity_share(contrasts.index)
    contrasts = contrasts.dropna()
    if len(contrasts) < 3:
        return Estimate(np.nan, np.nan, np.nan, np.nan), len(contrasts)

    rho, p = spearmanr(contrasts.delta, contrasts.share)
    rng = np.random.default_rng(20201)
    pairs = contrasts[["delta", "share"]].to_numpy()
    draws = []
    for _ in range(n_boot):
        sample = pairs[rng.integers(0, len(pairs), len(pairs))]
        draws.append(spearmanr(sample[:, 0], sample[:, 1])[0])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return Estimate(rho, lo, hi, p), len(contrasts)


def effort_shift(df):
    # birdwatchers behave differently in burned area after fire? Same BACI layout, linear model
    import statsmodels.api as sm

    df = df.copy()
    df["fire_period"] = df.fire_id + "_" + df.period
    df["inside_after"] = df.inside * df.after
    X = pd.concat([
        pd.get_dummies(df.fire_period, dtype=float),
        pd.get_dummies(df.fire_id, dtype=float).mul(df.inside, axis=0).add_prefix("in_"),
        df[["inside_after"]],
    ], axis=1)
    for outcome in ["log_dur", "log_dist"]:
        fit = sm.OLS(df[outcome], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.cell)[0]})
        coef, se = fit.params["inside_after"], fit.bse["inside_after"]
        lo, hi = coef - 1.96 * se, coef + 1.96 * se
        print(f"   effort shift in {outcome}: inside x after {coef:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def holm(pvalues):
# Holm correction. NaN p-values count as 1 so the sort doesn't break
    pvalues = {name: (1.0 if p != p else p) for name, p in pvalues.items()}
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    adjusted, running_max = {}, 0.0
    for i, (name, p) in enumerate(ordered):
        running_max = max(running_max, min(1.0, (len(ordered) - i) * p))
        adjusted[name] = running_max
    return {name: adjusted[name] for name in pvalues}


# main run. does everything in order and prints holds/fails at the end.

def run():
    print(f"EBD analysis in {OUT}")
    within_5km = checklist_table(5.0)

    # sanity gate: make sure most GBIF checklists show up in the EBD extract
    loaded = pd.read_csv(OUT / "checklists_ebd.csv", usecols=["SAMPLING EVENT IDENTIFIER"])
    known = set(within_5km.event) | set(loaded["SAMPLING EVENT IDENTIFIER"])
    earlier = pd.read_csv(H3_DIR / "checklists.csv", usecols=["event"])
    print(f"\nLinkage: {earlier.event.isin(known).mean():.1%} of the {len(earlier)} earlier H3 checklists "
          f"are in this extract (need >= 80%)")

    within_5km["matched_ring"] = in_matched_ring(within_5km)
    e1_sample = within_5km[(within_5km.zone == "inside") | within_5km.matched_ring]
    n_ring = int((within_5km.zone == "ring").sum())
    print(f"   E1 sample: {int((e1_sample.zone == 'inside').sum())} inside, "
          f"{int(within_5km.matched_ring.sum())} of {n_ring} ring checklists in the matched ring")

    print("\nControls (fire-level detection-rate BACI, matched ring)")
    positive = control_contrast(e1_sample, "bbwo")
    negative = control_contrast(e1_sample, "water")
    print(f"   Black-backed Woodpecker (should rise): median {positive[0]:+.3f} "
          f"[{positive[1]:+.3f}, {positive[2]:+.3f}], {positive[3]} fires")
    print(f"   waterbirds (should not move): median {negative[0]:+.3f} "
          f"[{negative[1]:+.3f}, {negative[2]:+.3f}], {negative[3]} fires")
    positive_ok = bool(positive[1] > 0)
    negative_ok = bool(negative[1] <= 0 <= negative[2])
    print(f"   positive control {'passes' if positive_ok else 'FAILS'}, "
          f"negative control {'passes' if negative_ok else 'FAILS'}")

    confirmatory = {}
    print("\nE1: burn vs ring, with effort")
    for group in ["open", "canopy"]:
        confirmatory[f"E1 {group}"] = report(f"{group}, matched ring", fit_e1(e1_sample, group),
                                             "inside_after")
        report(f"{group}, whole ring (secondary)", fit_e1(within_5km, group), "inside_after")

    print("\nE4: dose at fire level (H2), with effort: Spearman of fire contrast vs high-severity share")
    e4_big_enough = True
    for group in ["open", "canopy"]:
        est, n_fires = fit_e4(e1_sample, group)
        confirmatory[f"E4 {group}"] = est
        print(f"   {group}: rho {est.coef:+.2f} [{est.lo:+.2f}, {est.hi:+.2f}], p = {est.p:.2g} ({n_fires} fires)")
        e4_big_enough &= n_fires >= 30
    if not e4_big_enough:
        print("   fewer than 30 fires for at least one group: E4 inconclusive")

    inside_1km = checklist_table(1.0)
    inside_1km = inside_1km[inside_1km.zone == "inside"].reset_index(drop=True)
    e2_sample = add_severity(inside_1km, window=3)
    print("\nE2: local severity with effort (270 m, travelling <= 1 km)")
    for group in ["open", "canopy"]:
        confirmatory[f"E2 {group}"] = report(group, fit_e2(e2_sample, group), "high_after")

    birded_in_both = e2_sample.groupby("block").period.nunique() == 2
    e3_sample = e2_sample[e2_sample.block.map(birded_in_both).fillna(False).astype(bool)]
    n_fires = e3_sample.fire_id.nunique()
    n_high_after = int(((e3_sample.period == "after") & (e3_sample.sev == "high")).sum())
    print(f"\nE3: places birded before and after ({len(e3_sample)} checklists, {n_fires} fires, "
          f"{n_high_after} after-fire checklists at high severity)")
    e3_big_enough = n_fires >= 30 and n_high_after >= 100
    if e3_big_enough:
        confirmatory["E3-A open"] = report("model A, open", fit_e2(e3_sample, "open"), "high_after")
        confirmatory["E3-B open"] = report("model B (observer effects), open",
                                           fit_e2(e3_sample, "open", observer_effects=True), "high_after")
        report("model A, canopy (reported only)", fit_e2(e3_sample, "canopy"), "high_after")
    else:
        print("   too few fires or high-severity checklists: E3 inconclusive")

    print("\nVerdicts")
    for name, est in confirmatory.items():
        if not est.estimable:
            print(f"   {name} not estimable: inconclusive, not a failure")
    if not positive_ok:
        print("   positive control failed: E1-E4 inconclusive (pipeline suspect)")

    def holds(name, direction):
        est = confirmatory[name]
        return est.above_zero() if direction > 0 else est.below_zero()

    def verdict(name, direction):  # non-estimable counts as inconclusive
        if not confirmatory[name].estimable:
            return "inconclusive (not estimable)"
        return "holds" if holds(name, direction) else "fails"

    for test in ["E1", "E2"]:
        print(f"   {test}: open {verdict(f'{test} open', +1)}, canopy {verdict(f'{test} canopy', -1)}")
    if e4_big_enough:
        print(f"   E4: open {verdict('E4 open', +1)}, canopy {verdict('E4 canopy', -1)}")
    if e3_big_enough:
        a, b = verdict("E3-A open", +1), verdict("E3-B open", +1)
        if a.startswith("inconclusive"):
            print("   E3: inconclusive (model A not estimable)")
        elif a == "fails":
            print("   E3: H3 is an association across places, not within them")
        elif b == "holds":
            print("   E3: H3 holds within places and within observers")
        elif b == "fails":
            print("   E3: holds within places but not within observers (observer composition)")
        else:
            print("   E3: holds within places; within observers inconclusive (model B not estimable)")
    adjusted = holm({name: est.p for name, est in confirmatory.items()})
    print("   Holm-adjusted p:", {name: round(float(p), 4) for name, p in adjusted.items()})

    print("\nExploratory (no rules)")
    for window, label in [(1, "90 m"), (5, "450 m")]:
        report(f"E2 open at {label}", fit_e2(add_severity(inside_1km, window=window), "open"), "high_after")
    report("E2 open, era-specific thresholds",
           fit_e2(add_severity(inside_1km, window=3, era_thresholds=True), "open"), "high_after")
    inside_5km = within_5km[within_5km.zone == "inside"].reset_index(drop=True)
    report("E2 open, travelling <= 5 km", fit_e2(add_severity(inside_5km, window=3), "open"), "high_after")
    effort_shift(within_5km)


# selftest + the fake EBD generator, so the loader can be tested without the real dumps.

def simulated_checklists(with_severity_effects):
# synthetic checklists with planted effects (+0.8 inside x after, +1.0 high x after)
    rng = np.random.default_rng(11)
    rows = []
    for fire in range(60):
        for zone in ["inside", "ring"]:
            for period in ["before", "after"]:
                for _ in range(120):
                    sev = rng.choice(["low", "moderate", "high"]) if zone == "inside" else None
                    duration = rng.uniform(5, 300)
                    observer = int(rng.integers(0, 400))
                    logit = -1.2 + 0.4 * np.log(duration / 60) + 0.002 * observer
                    if zone == "inside" and period == "after":
                        logit += 0.8
                    if with_severity_effects and sev == "high":
                        logit += 0.3 + (1.0 if period == "after" else 0)
                    rows.append({
                        "fire_id": f"F{fire}", "zone": zone, "period": period, "cell": f"c{fire // 2}",
                        "sev": sev, "observer": f"o{observer}",
                        "open": int(rng.random() < 1 / (1 + np.exp(-logit))),
                        "log_dur": np.log(duration), "log_dist": rng.uniform(0, 1.5),
                        "travelling": float(rng.random() < 0.6), "log_obs": 0.0,
                        "h_8_11": float(rng.random() < 0.3), "h_11": float(rng.random() < 0.2),
                        "doy_z": rng.normal(), "richness": int(rng.integers(3, 40)),
                    })
    df = pd.DataFrame(rows)
    df["doy_z2"] = df.doy_z ** 2
    df["log_rich"] = np.log(df.richness)
    df["after"] = (df.period == "after").astype(float)
    df["inside"] = (df.zone == "inside").astype(float)
    return df


def selftest():
    e1 = fit_e1(simulated_checklists(with_severity_effects=False), "open")[0].params["inside_after"]
    print(f"E1: planted inside x after +0.8, estimated {e1:+.2f}")

    inside = simulated_checklists(with_severity_effects=True).query("zone == 'inside'")
    e2 = fit_e2(inside, "open")[0].params["high_after"]
    e2_obs = fit_e2(inside, "open", observer_effects=True)[0].params["high_after"]
    print(f"E2: planted high x after +1.0, estimated {e2:+.2f} ({e2_obs:+.2f} with observer effects)")

    ok = abs(e1 - 0.8) < 0.25 and abs(e2 - 1.0) < 0.3 and abs(e2_obs - 1.0) < 0.3
    print("self-test", "passes" if ok else "FAILS")
    return ok


def build_mock():
# builds a fake EBD dump for dry-testing the loader (made-up effort & ring checklists)
    from pyproj import Transformer
    from shapely import contains_xy

    rng = np.random.default_rng(5)
    names = pd.read_csv(PROCESSED / "fire_confirm" / "species_names.csv", index_col=0)["name"]
    records = [json.loads(line) for line in (H3_DIR / "records.jsonl").read_text().splitlines()]
    records = pd.DataFrame([r for r in records if not r.get("_done")])
    events = records.groupby("event").agg(lat=("lat", "first"), lon=("lon", "first"),
                                          year=("year", "first")).reset_index()
    observers = [f"obsr{i}" for i in range(3000)]

    def random_dates(years):
        offsets = rng.integers(0, 92, len(years))
        return [(pd.Timestamp(int(y), 5, 1) + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d")
                for y, d in zip(years, offsets)]

    def random_effort(n):
        travelling = rng.random(n) < 0.6
        return {
            "PROTOCOL TYPE": np.where(travelling, "Traveling", "Stationary"),
            "DURATION MINUTES": rng.integers(5, 240, n),
            "EFFORT DISTANCE KM": np.where(travelling, np.round(rng.uniform(0.1, 4, n), 2), ""),
            "NUMBER OBSERVERS": rng.integers(1, 4, n),
            "ALL SPECIES REPORTED": np.where(rng.random(n) < 0.9, 1, 0),
            "GROUP IDENTIFIER": "",
            "OBSERVER ID": rng.choice(observers, n),
            "TIME OBSERVATIONS STARTED": [f"{h:02d}:15:00" for h in rng.integers(5, 14, n)],
        }

    sampling_inside = pd.DataFrame({
        "SAMPLING EVENT IDENTIFIER": events.event, "LATITUDE": events.lat, "LONGITUDE": events.lon,
        "OBSERVATION DATE": random_dates(events.year), **random_effort(len(events)),
    })
    species_inside = pd.DataFrame({
        "SAMPLING EVENT IDENTIFIER": records.event,
        "SCIENTIFIC NAME": [names.get(k, f"Sp k{k}") for k in records.sp],
        "CATEGORY": "species",
    })

    # sorted, because a set of strings is output in a different order in different Python processes and this would
    # assign the random selections to different species in each run (very annoying)
    ring_rates = {}
    for name in sorted(GROUPS["open"]):
        ring_rates[name] = 0.25
    for name in sorted(GROUPS["canopy"]):
        ring_rates[name] = 0.25
    for name in sorted(GROUPS["water"]):
        ring_rates[name] = 0.08
    ring_rates["Picoides arcticus"] = 0.03
    species_pool = sorted(set(species_inside["SCIENTIFIC NAME"]))
    to_wgs84 = Transformer.from_crs(5070, 4326, always_xy=True).transform
    rings = {fire_id: zones["ring"] for fire_id, zones in zone_polygons().items()}

    sampling_ring, species_ring, counter = [], [], 0
    for (fire_id, year), n in records.groupby(["fire_id", "year"]).event.nunique().items():
        ring = rings[fire_id]
        xmin, ymin, xmax, ymax = ring.bounds
        points = []
        while len(points) < n:
            x, y = rng.uniform(xmin, xmax, 4 * n), rng.uniform(ymin, ymax, 4 * n)
            hit = contains_xy(ring, x, y)
            points += list(zip(x[hit], y[hit]))
        x, y = np.array(points[:n]).T
        lon, lat = to_wgs84(x, y)
        for la, lo in zip(lat, lon):
            counter += 1
            event = f"SMOCK{counter}"
            sampling_ring.append({"SAMPLING EVENT IDENTIFIER": event, "LATITUDE": la, "LONGITUDE": lo,
                                  "OBSERVATION DATE": random_dates([year])[0]})
            seen = set(rng.choice(species_pool, int(rng.integers(3, 30)), replace=False))
            seen |= {name for name, rate in ring_rates.items() if rng.random() < rate}
            species_ring += [{"SAMPLING EVENT IDENTIFIER": event, "SCIENTIFIC NAME": s, "CATEGORY": "species"}
                             for s in sorted(seen)]
    sampling_ring = pd.DataFrame(sampling_ring)
    sampling_ring = sampling_ring.assign(**random_effort(len(sampling_ring)))

    sampling = pd.concat([sampling_inside, sampling_ring])
    species = pd.concat([species_inside, pd.DataFrame(species_ring)])
    raw = PROCESSED / "fire_ebd_mock" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / "ebd_mock.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("ebd_US_relMock-2026.txt", species.to_csv(sep="\t", index=False))
        archive.writestr("ebd_US_sampling_relMock-2026.txt", sampling.to_csv(sep="\t", index=False))
    print(f"mock EBD: {len(sampling)} checklists, {len(species)} species records -> {raw / 'ebd_mock.zip'}")


# post-hoc audits, run after the numbers are in

def samples():
    within_5km = checklist_table(5.0)
    within_5km["matched_ring"] = in_matched_ring(within_5km)
    e1 = within_5km[(within_5km.zone == "inside") | within_5km.matched_ring].copy()
    inside_1km = checklist_table(1.0)
    inside_1km = inside_1km[inside_1km.zone == "inside"].reset_index(drop=True)
    fire_year = {k: int(f["properties"]["year"]) for k, f in load_fires().items()}
    for d in (within_5km, e1, inside_1km):
        d["rel"] = d.year - d.fire_id.map(fire_year)
    return within_5km, e1, inside_1km


def e3_sample(e2):
    both = e2.groupby("block").period.nunique() == 2
    return e2[e2.block.map(both).fillna(False).astype(bool)]


def fit_e2_variant(df, outcome, terms=None, extra_fe=None):
    df = drop_constant_fire_periods(df.dropna(subset=["sev"]), outcome)
    for level in ["moderate", "high"]:
        df[level] = (df.sev == level).astype(float)
        df[f"{level}_after"] = df[level] * df.after
    terms = terms or ["moderate", "high", "moderate_after", "high_after", "log_rich"] + EFFORT
    fe = [pd.get_dummies(df.fire_period, dtype=float)] + (extra_fe(df) if extra_fe else [])
    return fit_logit(df, outcome, fe, terms), len(df), df.fire_id.nunique()


def species_table(e1):
# H4-style per-species detection BACI on complete checklists
    h4 = pd.read_csv(PROCESSED / "fire_h3h4" / "h4_species.csv")
    sets = e1.species.str.split("|").map(set)
    rows = []
    for sp in h4.name:
        hit = sets.map(lambda s, sp=sp: sp in s).astype(int)
        g = (e1.assign(hit=hit).groupby(["fire_id", "zone", "period"]).hit.agg(["sum", "count"])
             .unstack(["zone", "period"]))
        for fire_id, r in g.iterrows():
            try:
                n = {c: r[("count",) + c] for c in [("inside", "before"), ("inside", "after"),
                                                     ("ring", "before"), ("ring", "after")]}
                k = {c: r[("sum",) + c] for c in n}
            except KeyError:
                continue
            if any(pd.isna(v) or v < 20 for v in n.values()):
                continue
            if k[("inside", "before")] < 5 or k[("ring", "before")] < 5:
                continue
            lg = {c: np.log((k[c] + 0.5) / (n[c] - k[c] + 0.5)) for c in n}
            delta = (lg[("inside", "after")] - lg[("inside", "before")]) - (lg[("ring", "after")] - lg[("ring", "before")])
            rows.append((sp, fire_id, delta))
    d = pd.DataFrame(rows, columns=["name", "fire_id", "delta"])
    cell = {k: cell_of(f) for k, f in load_fires().items()}
    d["cell"] = d.fire_id.map(cell)
    return d, h4


def explore():
    from scipy.stats import spearmanr
    print("EXPLORATORY analyses listed in EBD_PREREGISTRATION.md (no rules). Code: ebd.py explore.\n")
    within_5km, e1, inside_1km = samples()

    print("\nE3 at other spatial scales (blocks stay 270 m; severity averaged over 1 x 1 or 5 x 5 cells)")
    for window, label in [(1, "90 m"), (5, "450 m")]:
        e3 = e3_sample(add_severity(inside_1km, window=window))
        n_hi = int(((e3.period == "after") & (e3.sev == "high")).sum())
        print(f"  {label}: {len(e3)} checklists, {e3.fire_id.nunique()} fires, {n_hi} after-fire high")
        report(f"model A, open, {label}", fit_e2(e3, "open"), "high_after")
        report(f"model B, open, {label}", fit_e2(e3, "open", observer_effects=True), "high_after")
        report(f"model A, canopy, {label}", fit_e2(e3, "canopy"), "high_after")

    print("\nH4 on complete checklists: species BACI (matched ring, <= 5 km) against AVONET habitat density")
    d, h4 = species_table(e1)
    resp = d.groupby("name").delta.agg(["median", "count"])
    resp = resp[resp["count"] >= 8].join(h4.set_index("name")[["density", "response"]])
    rho, p = spearmanr(resp["median"], resp.density)
    print(f"  species with >= 8 eligible fires: {len(resp)} of {len(h4)}; fires used: {d.fire_id.nunique()}")
    print(f"  Spearman response vs density (1 dense, 3 open): {rho:+.3f}, p = {p:.2g}")
    for k, lab in [(1, "dense"), (2, "semi-open"), (3, "open")]:
        sub = resp[resp.density == k]["median"]
        print(f"  {lab}: median {sub.median():+.3f} ({len(sub)} species)")
    # 1-deg cluster bootstrap for complete-checklist H4
    rng = np.random.default_rng(4040)
    cells = d.cell.unique()
    by_cell = {c: d[d.cell == c] for c in cells}
    dens = h4.set_index("name").density
    draws = []
    for _ in range(2000):
        s = pd.concat([by_cell[c] for c in rng.choice(cells, len(cells))])
        r = s.groupby("name").delta.agg(["median", "count"])
        r = r[r["count"] >= 8]
        if len(r) >= 10:
            draws.append(spearmanr(r["median"], dens.loc[r.index])[0])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"  bootstrap 95% interval (percentile): {lo:+.3f} to {hi:+.3f}; basic: {2 * rho - hi:+.3f} to "
          f"{2 * rho - lo:+.3f}; bootstrap mean {np.mean(draws):+.3f} ({len(draws)} draws)")
    both = resp.dropna(subset=["response"])
    r2, p2 = spearmanr(both["median"], both.response)
    print(f"  agreement with the GBIF species responses (H4): Spearman {r2:+.3f}, p = {p2:.2g}, {len(both)} species")
    resp.sort_values("median").to_csv(OUT / "h4_ebd_species.csv")
    top = resp.sort_values("median")
    print("  strongest declines:", ", ".join(f"{n} {v:+.2f}" for n, v in top["median"].head(5).items()))
    print("  strongest increases:", ", ".join(f"{n} {v:+.2f}" for n, v in top["median"].tail(5)[::-1].items()))


def event_e2(e2, outcome):
    # E2 event study by year relative to fire
    import statsmodels.api as sm
    d = e2.dropna(subset=["sev"]).copy()
    d["fy"] = d.fire_id + "_" + d.rel.astype(str)
    d = d[d.groupby("fy")[outcome].transform("nunique") > 1]
    years = sorted(d.rel.unique())
    X = pd.get_dummies(d.fy, dtype=float)
    for y in years:
        X[f"high_{y}"] = ((d.sev == "high") & (d.rel == y)).astype(float)
        X[f"mod_{y}"] = ((d.sev == "moderate") & (d.rel == y)).astype(float)
    X = pd.concat([X, d[["log_rich"] + EFFORT].astype(float)], axis=1)
    m = sm.GLM(d[outcome].astype(float), X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.cell.factorize()[0]})
    n_hi = d[d.sev == "high"].groupby("rel").size()
    return [(y, m.params[f"high_{y}"], m.bse[f"high_{y}"], int(n_hi.get(y, 0))) for y in years]


def event_e1(e1, outcome):
    # E1 event study by year (baseline = year -1)
    import statsmodels.api as sm
    d = drop_constant_fire_periods(e1, outcome)
    cells = d.groupby(["fire_id", "zone", "period"]).size().unstack(["zone", "period"]).fillna(0)
    d = d[d.fire_id.isin(cells.index[(cells >= 20).all(axis=1)])].copy()
    d["fy"] = d.fire_id + "_" + d.rel.astype(str)
    d = d[d.groupby("fy")[outcome].transform("nunique") > 1].copy()
    years = [y for y in sorted(d.rel.unique()) if y != -1]
    X = pd.concat([pd.get_dummies(d.fy, dtype=float),
                   pd.get_dummies(d.fire_id, dtype=float).mul(d.inside, axis=0).add_prefix("in_")], axis=1)
    for y in years:
        X[f"in_{y:+d}"] = (d.inside * (d.rel == y)).astype(float)
    X = pd.concat([X, d[EFFORT].astype(float)], axis=1)
    X = X.loc[:, X.std() > 0]
    m = sm.GLM(d[outcome].astype(float), X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.cell.factorize()[0]})
    return [(y, m.params[f"in_{y:+d}"], m.bse[f"in_{y:+d}"]) for y in years if f"in_{y:+d}" in m.params]


def attack():
    import statsmodels.api as sm
    from scipy.stats import norm
    print("POST HOC audit of the EBD re-analysis (written after the registered run; no verdict changes).\n")
    within_5km, e1, inside_1km = samples()
    e2 = add_severity(inside_1km, window=3)
    fires = load_fires()

    e1_cells = e1.groupby(["fire_id", "zone", "period"]).size().unstack(["zone", "period"]).fillna(0)
    e1_active = e1[e1.fire_id.isin(e1_cells.index[(e1_cells >= 20).all(axis=1)])].copy()
    e2_open_active = drop_constant_fire_periods(e2.dropna(subset=["sev"]), "open")
    e2_can_active = drop_constant_fire_periods(e2.dropna(subset=["sev"]), "canopy")
    print(f"\nActive clusters (1° cells): E1 {e1_active.cell.nunique()} ({e1_active.fire_id.nunique()} fires), "
          f"E2 open {e2_open_active.cell.nunique()} ({e2_open_active.fire_id.nunique()} fires), "
          f"E2 canopy {e2_can_active.cell.nunique()} ({e2_can_active.fire_id.nunique()} fires)")

    print("\n1. Event study, E2 (high minus low by year, fire-by-year effects, effort, log richness; field-calibrated map)")
    for outcome in ("open", "canopy"):
        print(f"  {outcome}:")
        for y, b, se, n in event_e2(e2, outcome):
            print(f"    {y:+d}: {b:+.3f} ({b - 1.96 * se:+.3f} to {b + 1.96 * se:+.3f}), high-severity checklists {n}")

    print("\n2. Event study, E1 (inside minus ring by year against year -1; matched ring, effort)")
    for outcome in ("open", "canopy"):
        print(f"  {outcome}:")
        for y, b, se in event_e1(e1, outcome):
            print(f"    {y:+d}: {b:+.3f} ({b - 1.96 * se:+.3f} to {b + 1.96 * se:+.3f})")

    print("\n3. E2 placebo inside the pre-fire years (pseudo-after = years -2 and -1)")
    pre = e2[e2.period == "before"].copy()
    pre["period"] = np.where(pre.rel >= -2, "after", "before")
    pre["after"] = (pre.period == "after").astype(float)
    for outcome in ("open", "canopy"):
        report(f"{outcome}, placebo", fit_e2(pre, outcome), "high_after")

    print("\n4. E2 without log richness (richness is affected by fire and habitat; effort covariates stay)")
    no_rich = ["moderate", "high", "moderate_after", "high_after"] + EFFORT
    for outcome in ("open", "canopy"):
        report(f"{outcome}, no richness", fit_e2_variant(e2, outcome, terms=no_rich), "high_after")
    print("   E1 without effort covariates (as close as possible to the GBIF contrast):")
    for outcome in ("open", "canopy"):
        d = drop_constant_fire_periods(e1, outcome)
        cells = d.groupby(["fire_id", "zone", "period"]).size().unstack(["zone", "period"]).fillna(0)
        d = d[d.fire_id.isin(cells.index[(cells >= 20).all(axis=1)])].copy()
        d["inside_after"] = d.inside * d.after
        fe = [pd.get_dummies(d.fire_period, dtype=float),
              pd.get_dummies(d.fire_id, dtype=float).mul(d.inside, axis=0).add_prefix("in_")]
        report(f"{outcome}, E1 no effort", (fit_logit(d, outcome, fe, ["inside_after"]), len(d), d.fire_id.nunique()),
               "inside_after")

    print("\n5. Detectability: does a checklist record more species at high severity after the fire?")
    d = e2.dropna(subset=["sev"]).copy()
    d["fire_period"] = d.fire_id + "_" + d.period
    for level in ["moderate", "high"]:
        d[level] = (d.sev == level).astype(float)
        d[f"{level}_after"] = d[level] * d.after
    X = pd.concat([pd.get_dummies(d.fire_period, dtype=float),
                   d[["moderate", "high", "moderate_after", "high_after"] + EFFORT].astype(float)], axis=1)
    m = sm.OLS(d.log_rich, X).fit(cov_type="cluster", cov_kwds={"groups": d.cell.factorize()[0]})
    b, se = m.params["high_after"], m.bse["high_after"]
    print(f"   log richness, high x after: {b:+.3f} ({b - 1.96 * se:+.3f} to {b + 1.96 * se:+.3f}), i.e. x{np.exp(b):.2f} species")
    for g in ("water", "bbwo"):
        if d[g].sum() > 0:
            report(f"{g}, E2 model", fit_e2(e2, g), "high_after")

    print("\n6. Leave one 1° cell out (active cells per model)")
    for name, fit, data, term in [("E2 open", lambda x: fit_e2(x, "open"), e2_open_active, "high_after"),
                                  ("E2 canopy", lambda x: fit_e2(x, "canopy"), e2_can_active, "high_after"),
                                  ("E1 open", lambda x: fit_e1(x, "open"), e1_active, "inside_after"),
                                  ("E1 canopy", lambda x: fit_e1(x, "canopy"), e1_active, "inside_after")]:
        vals = []
        for c in sorted(data.cell.unique()):
            est = estimate(fit(data[data.cell != c])[0], term)
            vals.append((est.coef, est.lo, est.hi, c))
        coefs = np.array([v[0] for v in vals])
        weakest = min(vals, key=lambda v: abs(v[0]))
        side = "above" if np.median(coefs) > 0 else "below"
        keeps = sum((v[1] > 0) if side == "above" else (v[2] < 0) for v in vals)
        print(f"   {name}: {coefs.min():+.3f} to {coefs.max():+.3f} over {len(vals)} cells; interval {side} 0 in "
              f"{keeps} of {len(vals)}; weakest without {weakest[3]}: {weakest[0]:+.3f} ({weakest[1]:+.3f} to {weakest[2]:+.3f})")

    print("\n7. E3 with observer random intercepts (variational Bayes; fire-period fixed effects, effort, log richness)")
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    e3 = e3_sample(e2)
    d = drop_constant_fire_periods(e3.dropna(subset=["sev"]), "open")
    for level in ["moderate", "high"]:
        d[level] = (d.sev == level).astype(float)
        d[f"{level}_after"] = d[level] * d.after
    X = pd.concat([pd.get_dummies(d.fire_period, dtype=float),
                   d[["moderate", "high", "moderate_after", "high_after", "log_rich"] + EFFORT].astype(float)], axis=1)
    X = X.loc[:, X.std() > 0]
    Z = pd.get_dummies(d.observer, dtype=float)
    vb = BinomialBayesMixedGLM(d.open.astype(float).to_numpy(), X.to_numpy(), Z.to_numpy(),
                               np.zeros(Z.shape[1], dtype=int), vcp_p=1.0, fe_p=2.0).fit_vb()
    j = list(X.columns).index("high_after")
    mu, sd = vb.fe_mean[j], vb.fe_sd[j]
    print(f"   open, high x after: {mu:+.3f} (95% {mu - 1.96 * sd:+.3f} to {mu + 1.96 * sd:+.3f}); observer SD "
          f"{np.exp(vb.vcp_mean[0]):.2f}; {len(d)} checklists, {Z.shape[1]} observers, {d.fire_id.nunique()} fires")
    ha = d[(d.high_after == 1)]
    print(f"   high-severity after-fire checklists {len(ha)} from {ha.observer.nunique()} observers")

    print("\n8. Which fires enter E1 (>= 20 complete checklists in each cell, matched ring)?")
    cells = e1.groupby(["fire_id", "zone", "period"]).size().unstack(["zone", "period"]).fillna(0)
    used = set(cells.index[(cells >= 20).all(axis=1)]) if cells.shape[1] == 4 else set()
    props = pd.DataFrame({k: f["properties"] for k, f in fires.items()}).T
    props["used"] = props.index.isin(used)
    props["acres"] = props.acres.astype(float)
    props["year"] = props.year.astype(int)
    share = high_severity_share(props.index)
    props["high_share"] = share
    for k, g in props.groupby("used"):
        print(f"   {'in E1' if k else 'not in E1'}: {len(g)} fires; median {g.acres.median():,.0f} acres; "
              f"2020-2022: {(g.year >= 2020).mean():.0%}; high-severity share median {g.high_share.median():.2f}; "
              f"California {g.index.str.startswith('CA').mean():.0%}")

    print("\n9. Power of E4 (36 fires) for the GBIF H2 size, rho = 0.40 (Fisher z, two-sided 5%)")
    for n in (36,):
        z = np.arctanh(0.40) * np.sqrt(n - 3)
        print(f"   n = {n}: power {norm.sf(1.96 - z) + norm.cdf(-1.96 - z):.2f}; detectable rho at 80% power "
              f"{np.tanh((1.96 + 0.84) / np.sqrt(n - 3)):.2f}")

    print("\n10. E2 as probabilities: high-severity checklists after the fire, model prediction with and without high x after")
    for outcome in ("open", "canopy"):
        df = drop_constant_fire_periods(e2.dropna(subset=["sev"]), outcome)
        for level in ["moderate", "high"]:
            df[level] = (df.sev == level).astype(float)
            df[f"{level}_after"] = df[level] * df.after
        fe = [pd.get_dummies(df.fire_period, dtype=float)]
        terms = ["moderate", "high", "moderate_after", "high_after", "log_rich"] + EFFORT
        res = fit_logit(df, outcome, fe, terms)
        X = pd.concat([*fe, df[terms].astype(float)], axis=1)[res.params.index]
        sel = (df.high_after == 1).to_numpy()
        eta = X.to_numpy()[sel] @ res.params.to_numpy()
        p1 = 1 / (1 + np.exp(-eta))
        p0 = 1 / (1 + np.exp(-(eta - res.params["high_after"])))
        print(f"   {outcome}: {sel.sum()} checklists; observed share {df.loc[sel, outcome].mean():.2f}; predicted "
              f"{p1.mean():.2f}, without the post-fire high-severity effect {p0.mean():.2f}")

    print("\n11. GBIF local-severity model on checklists inside the stored perimeter (QC trap of 2026-11-22)")
    sys.path.insert(0, str(Path(__file__).parent))
    import birds
    from pyproj import Transformer
    from shapely.geometry import Point, shape
    from shapely.ops import transform
    to = Transformer.from_crs(4326, 5070, always_xy=True).transform
    polys = {k: transform(to, shape(f["geometry"])).buffer(0) for k, f in fires.items()}
    c = pd.read_csv(PROCESSED / "fire_h3h4" / "checklists.csv")
    c = c[c.richness >= 1].reset_index(drop=True)
    x, y = to(c.lon.to_numpy(float), c.lat.to_numpy(float))
    c["exact"] = [polys[f].contains(Point(a, b)) for f, a, b in zip(c.fire_id, x, y)]
    print(f"   GBIF checklists {len(c)}; inside the stored perimeter (MTBS outline simplified to 200 m) {int(c.exact.sum())}")
    for outcome in ("open", "canopy"):
        for label, data in (("all (as reported)", c), ("stored perimeter", c[c.exact])):
            r, n, f = birds.fit3(data, outcome)
            print(f"   {outcome}, {label}: high x after {r['high_after'][0]:+.3f} ({r['high_after'][1]:+.3f} to "
                  f"{r['high_after'][2]:+.3f}), OR {np.exp(r['high_after'][0]):.2f}; {n} checklists, {f} fires")


_DATA = {}


def _init():
    import contextlib
    warnings.filterwarnings("ignore")  # quiet warnings in worker processes
    with contextlib.redirect_stdout(io.StringIO()):
        within_5km, e1, inside_1km = samples()
        e1_cells = e1.groupby(["fire_id", "zone", "period"]).size().unstack(["zone", "period"]).fillna(0)
        _DATA["e1"] = e1[e1.fire_id.isin(e1_cells.index[(e1_cells >= 20).all(axis=1)])].copy()
        _DATA["e2"] = add_severity(inside_1km, window=3)


def _draw(seed):
    rng = np.random.default_rng(seed)
    out = {"seed": seed}
    for name, data_key, fit, term in [("E1 open", "e1", lambda x: fit_e1(x, "open"), "inside_after"),
                                      ("E1 canopy", "e1", lambda x: fit_e1(x, "canopy"), "inside_after"),
                                      ("E2 open", "e2", lambda x: fit_e2(x, "open"), "high_after"),
                                      ("E2 canopy", "e2", lambda x: fit_e2(x, "canopy"), "high_after")]:
        data = _DATA[data_key]
        cells = data.cell.unique()
        drawn = rng.choice(cells, len(cells))
        parts = []
        for i, c in enumerate(drawn):  # keep duplicate drawn cells separate
            p = data[data.cell == c].copy()
            p["fire_id"] = p.fire_id + f"#{i}"
            p["cell"] = f"{c}#{i}"
            parts.append(p)
        try:
            est = estimate(fit(pd.concat(parts, ignore_index=True))[0], term)
            out[name] = est.coef if est.estimable else np.nan
        except Exception:
            out[name] = np.nan
    return out


def boot(n=499, workers=6):
    path = OUT / "boot_draws.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["seed"])
    seeds = [s for s in range(1000, 1000 + n) if s not in set(done.seed)]
    print(f"POST HOC pairs cluster bootstrap over 1° cells: {n} draws, {len(seeds)} to go, {workers} workers", flush=True)
    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        for i, row in enumerate(pool.map(_draw, seeds, chunksize=4)):
            pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
            if (i + 1) % 50 == 0:
                print(f"   {i + 1} draws", flush=True)
    d = pd.read_csv(path)
    for name in ["E1 open", "E1 canopy", "E2 open", "E2 canopy"]:
        v = d[name].dropna()
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"   {name}: percentile 95% {lo:+.3f} to {hi:+.3f}; share of draws on the expected side "
              f"{(v > 0).mean() if 'open' in name else (v < 0).mean():.3f}; {len(v)} valid of {len(d)}")


def event_csv():
    # dump year-by-year event study estimates for Fig. 10
    within_5km, e1, inside_1km = samples()
    e2 = add_severity(inside_1km, window=3)
    rows = []
    for outcome in ("open", "canopy"):
        rows += [("E2", outcome, y, b, b - 1.96 * se, b + 1.96 * se, n) for y, b, se, n in event_e2(e2, outcome)]
        rows += [("E1", outcome, y, b, b - 1.96 * se, b + 1.96 * se, np.nan) for y, b, se in event_e1(e1, outcome)]
    pd.DataFrame(rows, columns=["analysis", "outcome", "year", "est", "lo", "hi", "n_high"]).to_csv(
        OUT / "event_ebd.csv", index=False)
    print("wrote", OUT / "event_ebd.csv")



def west_sensitivity():
    """Post hoc sensitivity check of E2/E3 using western-only CBI moderate thresholds (222 and 241 vs 166)."""
    global MODERATE, HIGH
    inside_1km = checklist_table(1.0)
    inside_1km = inside_1km[inside_1km.zone == "inside"].reset_index(drop=True)
    saved = (MODERATE, HIGH)
    try:
        for mod_thr, label in [(0.222, "222/762 (western US all)"), (0.241, "241/762 (western US Y=1)")]:
            MODERATE, HIGH = mod_thr, 0.762
            e2 = add_severity(inside_1km, window=3)
            e3 = e3_sample(e2)
            print(f"\nWestern-only threshold sensitivity: {label}")
            for outcome in ("open", "canopy"):
                report(f"E2 {outcome}", fit_e2(e2, outcome), "high_after")
            report("E3-A open", fit_e2(e3, "open"), "high_after")
            report("E3-A canopy", fit_e2(e3, "canopy"), "high_after")
    finally:
        MODERATE, HIGH = saved


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("selftest", help="validate the models using simulated data with known effects")
    commands.add_parser("zones", help="download land cover and DEM around each fire (resumable)")
    commands.add_parser("mock", help="build a fake EBD for a dry run")
    load = commands.add_parser("load", help="read the EBD and Sampling Event Data from a folder")
    load.add_argument("folder", help="folder with .txt, .txt.gz or .zip files")
    commands.add_parser("run", help="gates, E1-E3, Holm correction, exploratory checks")
    commands.add_parser("explore", help="E3 at other scales and H4 on complete checklists")
    commands.add_parser("attack", help="post hoc checks behind the reported numbers")
    commands.add_parser("event", help="year-by-year estimates as a table for the report figure")
    commands.add_parser("west_sensitivity", help="E2/E3 sensitivity check with western-only moderate thresholds")
    boot_cmd = commands.add_parser("boot", help="pairs cluster bootstrap over 1° cells")
    boot_cmd.add_argument("draws", nargs="?", type=int, default=499, help="number of draws (default 499)")
    args = parser.parse_args()
    if args.command in ("explore", "attack", "event", "boot", "west_sensitivity"):
        warnings.filterwarnings("ignore")  # convergence warnings can just be ignored, these are not results

    if args.command == "selftest":
        sys.exit(0 if selftest() else 1)
    elif args.command == "zones":
        build_zones()
    elif args.command == "mock":
        build_mock()
    elif args.command == "load":
        load_ebd(args.folder)
    elif args.command == "run":
        run()
    elif args.command == "explore":
        explore()
    elif args.command == "attack":
        attack()
    elif args.command == "event":
        event_csv()
    elif args.command == "west_sensitivity":
        west_sensitivity()
    elif args.command == "boot":
        boot(args.draws)


if __name__ == "__main__":
    main()
