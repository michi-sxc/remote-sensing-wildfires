"""Spatial robustness checks (R3: rings, salvage logging, 270/450m smoothing), post-fire recovery
(R4), and the sampling/era-threshold checks (R5). commands are in the dispatch dict at the bottom."""
import json
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from api import FACTS, ROADS, catalog, fetch, gbif_search, landsat_items, sign

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
H34, CONF, R1 = DATA / "fire_h3h4", DATA / "fire_confirm", DATA / "fire_r1"
R3_OUT, R4_OUT, R5_OUT = DATA / "fire_r3", DATA / "fire_r4", DATA / "fire_r5"
THR = (0.166, 0.762)  # R1 field-calibrated cutoffs (unit scale)
WATER = 0.05  # mask out water/bare rock
BAD = sum(1 << b for b in (1, 2, 3, 4, 5))  # Landsat QA bits for cloud/shadow/snow
GROUPS = {
    "canopy": [2484591, 9581157, 2484879, 6092651, 2482800],
    "open": [2490935, 2490936, 5231459, 5230861, 5229743],
    "woodpecker": [2477774, 9543753, 9192501],
    "water": [9761484, 5232437, 9537647, 2481798, 2475472],
}
NAMES = {2484591: "GCKI", 9581157: "BRCR", 2484879: "RBNU", 6092651: "TOWA", 2482800: "HAFL", 2490935: "MOBL", 2490936: "WEBL",
         5231459: "HOWR", 5230861: "LAZB", 5229743: "OSFL", 2477774: "BBWO", 9543753: "ATTW", 9192501: "HAWO"}
EPS = 0.5
rng = np.random.default_rng(20201)

def utm(lon, lat):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def wkt(g):
    from shapely.geometry import polygon
    from shapely import simplify
    tol = 0.0
    while True:
        s = simplify(g, tol) if tol else g
        if s.geom_type == "MultiPolygon":
            s = s.convex_hull if len(s.geoms) > 20 else s
        if s.geom_type == "Polygon":
            s = polygon.orient(s, 1.0)
        else:
            s = type(s)([polygon.orient(p, 1.0) for p in s.geoms])
        from shapely import wkt as swkt
        txt = swkt.dumps(s, rounding_precision=4)
        if len(txt) < 1800:  # GBIF URL length cap
            return txt
        tol = tol * 2 if tol else 0.002


def read_scene(it, crs, tf, w, h, tries=5, bands=("qa_pixel", "nir08", "swir22")):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    for k in range(tries):
        try:
            a = {}
            for b in bands:
                with rasterio.open(sign(it.assets[b].href)) as src, WarpedVRT(src, crs=crs, transform=tf, width=w, height=h,
                                                                                 resampling=Resampling.nearest, nodata=0) as v:
                    a[b] = v.read(1)
            return a
        except Exception as exc:
            if k == tries - 1:
                print("skip", it.id, str(exc)[:80], flush=True)
                return None
            time.sleep(10 * (k + 1))


def windows(y):
    return [*range(y - 4, y), *range(y + 1, min(y + 5, 2025) + 1)]


def fires():
    return {f["properties"]["fire_id"]: f for f in json.loads((H34 / "fires.geojson").read_text())["features"]}


def fires95():
    return fires()


def sev_index(pre, post, name, offset):
    d = pre - post - offset / 1000
    with np.errstate(all="ignore"):
        return {"dNBR": d, "RdNBR": d / np.sqrt(np.maximum(np.abs(pre), 0.001)), "RBR": d / (pre + 1.001)}[name]


def load_birds():  # renamed to avoid clashing with R4's load()
    fires = {f["properties"]["fire_id"]: f["properties"] for f in json.loads((CONF / "fires.geojson").read_text())["features"]}
    rows = []
    for r in map(json.loads, (CONF / "birds_full.jsonl").read_text().splitlines()):
        rec = {"fire_id": r["fire_id"], "geom": r["geom"], "year": r["year"], "all": r["all"]}
        for g, keys in GROUPS.items():
            rec[g] = sum(r["species"].get(str(k), 0) for k in keys)
        for k, n in NAMES.items():
            rec[n] = r["species"].get(str(k), 0)
        rows.append(rec)
    b = pd.DataFrame(rows).drop_duplicates(["fire_id", "geom", "year"])
    b["ref"] = b["all"] - b.canopy - b.open - b.woodpecker
    return fires, b


def cells(b, fires, split):
    b = b.copy()
    b["when"] = [split(y, int(fires[f]["year"])) for f, y in zip(b.fire_id, b.year)]
    b = b[b.when.notna()]
    num = [c for c in b.columns if c not in ("fire_id", "geom", "year", "when")]
    s = b.groupby(["fire_id", "geom", "when"])[num].sum()
    out = {}
    for (fid, geom, when), r in s.iterrows():
        for c in num:
            out.setdefault(fid, {})[(c, geom, when)] = r[c]
    rows = {}
    for fid, d in out.items():
        rec = {}
        for c in num:
            for when in ("before", "after"):
                rec[(c, "in", when)] = d.get((c, "inside", when), 0)
                rec[(c, "ring", when)] = d.get((c, "buf10", when), 0) - d.get((c, "buf2", when), 0)
        rows[fid] = rec
    return pd.DataFrame(rows).T


def delta(c, g, ref="ref"):
    ls = {}
    for wh in ("in", "ring"):
        for t in ("before", "after"):
            ls[(wh, t)] = np.log((c[(g, wh, t)].astype(float) + EPS) / (c[(ref, wh, t)].astype(float) + EPS))
    return (ls[("in", "after")] - ls[("in", "before")]) - (ls[("ring", "after")] - ls[("ring", "before")])


def enough(c, var, n):
    return (c[(var, "in", "before")] >= n) & (c[(var, "in", "after")] >= n) & (c[(var, "ring", "before")] >= n) & (c[(var, "ring", "after")] >= n)


def cluster_ci(v, fires, n=2000):
    v = pd.Series(v).dropna()
    cl = pd.Series({f: f"{int(np.floor(fires[f]['latitude']))}_{int(np.floor(fires[f]['longitude']))}" for f in v.index})
    ug = cl.unique()
    idx = {u: np.where(cl.to_numpy() == u)[0] for u in ug}
    arr = v.to_numpy()
    bs = [np.median(arr[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])]) for _ in range(n)]
    return float(np.median(arr)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v), len(ug)


def fmt(t):
    m, lo, hi, n, k = t
    return f"{m:+.3f} (95% {lo:+.3f} to {hi:+.3f}), fires {n}, clusters {k}"


def fit3(c, outcome):
    import statsmodels.api as sm
    d = c.dropna(subset=["sev"]).copy()
    d["fp"] = d.fire_id + "_" + d.period
    var = d.groupby("fp")[outcome].transform(lambda s: s.nunique())
    d = d[var > 1]  # drop constant fire-periods
    d["after"] = (d.period == "after").astype(float)
    X = pd.get_dummies(d.fp, drop_first=False, dtype=float)
    X["moderate"] = (d.sev == "moderate").astype(float)
    X["high"] = (d.sev == "high").astype(float)
    X["moderate_after"] = X.moderate * d.after
    X["high_after"] = X.high * d.after
    X["log_rich"] = np.log(d.richness.astype(float))
    m = sm.GLM(d[outcome].astype(float), X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.cell.factorize()[0]})
    out = {}
    for k in ("moderate_after", "high_after", "moderate", "high", "log_rich"):
        out[k] = (m.params[k], m.params[k] - 1.96 * m.bse[k], m.params[k] + 1.96 * m.bse[k])
    return out, len(d), d.fire_id.nunique()


def cell_of(p):
    return f"{int(np.floor(p['latitude']))}_{int(np.floor(p['longitude']))}"


# R3: spatial checks. rings, logging, smoothing.
def h3_report(c, label):
    for outcome in ("open", "canopy"):
        r, n, f = fit3(c, outcome)
        e, lo, hi = r["high_after"]
        print(f"   {label} {outcome:6s}: high x after {e:+.3f} (95% {lo:+.3f} to {hi:+.3f}), odds x{np.exp(e):.2f}; checklists {n}, fires {f}")
        if outcome == "open":
            ok = e > 0 and lo > 0
    return ok


def t4():
    from pyproj import Transformer
    from scipy.ndimage import uniform_filter
    c = pd.read_csv(H34 / "checklists.csv")
    c = c[c.richness >= 1].reset_index(drop=True)
    res = {}
    for size, label in ((3, "270 m"), (5, "450 m")):
        v = np.full(len(c), np.nan)
        for fid, k in c.groupby("fire_id"):
            z = np.load(H34 / "rdnbr" / f"{fid}.npz")
            a = z["rdnbr"].astype(float)
            nb_path = R1 / "nbr" / f"{fid}.npz"
            if nb_path.exists():
                pre = np.load(nb_path)["pre_none"]
                ok = np.isfinite(a) & (pre.shape == a.shape) & (np.abs(pre) >= WATER)
            else:
                ok = np.isfinite(a)
            s = uniform_filter(np.where(ok, a, 0.0), size, mode="constant")
            n = uniform_filter(ok.astype(float), size, mode="constant")
            with np.errstate(all="ignore"):
                m = np.where(n >= 0.5, s / n, np.nan)  # require >= 50% valid pixels
            t0, _, t2, _, t4_, t5 = z["tf"]
            x, y = Transformer.from_crs(4326, int(z["epsg"]), always_xy=True).transform(k.lon.to_numpy(), k.lat.to_numpy())
            col, row = np.floor((x - t2) / t0).astype(int), np.floor((y - t5) / t4_).astype(int)
            inb = (row >= 0) & (row < a.shape[0]) & (col >= 0) & (col < a.shape[1])
            v[k.index[inb]] = m[row[inb], col[inb]]
        cc = c.assign(sev=pd.cut(v, [-np.inf, 316, 640, np.inf], labels=["low", "moderate", "high"], right=False))
        print(f"\nT4 {label}: checklists with severity {int(np.isfinite(v).sum())}; reclassified vs 90 m:"
              f" {float((cc.sev.astype(str) != c.sev.astype(str)).mean()):.1%}")
        res[label] = h3_report(cc, label)
    print(f"\nT4 -> {'HOLDS' if all(res.values()) else 'DOES NOT HOLD'} (open-country high x after above 0 at 270 m and 450 m)")


def facts():
    from shapely.geometry import shape
    R3_OUT.mkdir(parents=True, exist_ok=True)
    out = R3_OUT / "facts.jsonl"
    done = {json.loads(l)["fire_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    for fid, f in fires95().items():
        if fid in done:
            continue
        p = f["properties"]
        x0, y0, x1, y1 = shape(f["geometry"]).bounds
        ig = str(p["ig_date"])  # FACTS stores dates as int or string
        feats, off = [], 0
        while True:
            q = {"where": f"date_completed >= DATE '{ig[:4]}-{ig[4:6]}-{ig[6:8]}'", "geometry": f"{x0},{y0},{x1},{y1}", "geometryType": "esriGeometryEnvelope",
                 "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": "activity_code,activity_name,date_completed",
                 "outSR": 4326, "returnGeometry": "true", "f": "geojson", "resultOffset": off, "resultRecordCount": 1000}
            d = json.loads(fetch(FACTS + "?" + urllib.parse.urlencode(q)))
            if "error" in d:
                raise RuntimeError(d["error"])
            feats += d.get("features", [])
            if len(d.get("features", [])) < 1000:
                break
            off += 1000
        with open(out, "a") as fh:
            fh.write(json.dumps({"fire_id": fid, "features": feats}) + "\n")
        print(fid, p["ig_date"], "harvest polygons after ignition in bbox:", len(feats), flush=True)


def harvest():
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform as stf, unary_union
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    fx = fires95()
    rows, polys = [], {}
    for l in (R3_OUT / "facts.jsonl").read_text().splitlines():
        r = json.loads(l)
        p = fx[r["fire_id"]]["properties"]
        end = pd.Timestamp(f"{min(int(p['year']) + 5, 2025)}-12-31")
        per = stf(to5070, shape(fx[r["fire_id"]]["geometry"])).buffer(0)
        keep = []
        for f in r["features"]:
            a = f["properties"]
            when = pd.to_datetime(a["date_completed"], unit="ms", errors="coerce")
            if f["geometry"] is None or pd.isna(when) or when > end:
                continue
            g = stf(to5070, shape(f["geometry"])).buffer(0)
            if g.intersects(per):
                keep.append((g, str(a["activity_code"]), when.year))
        allh = unary_union([g for g, _, _ in keep]).intersection(per) if keep else None
        salv = [g for g, code, _ in keep if code in ("4231", "4232")]
        sv = unary_union(salv).intersection(per) if salv else None
        rows.append({"fire_id": r["fire_id"], "set": fx[r["fire_id"]]["properties"]["src"],
                     "harvest_share": (allh.area / per.area) if allh is not None else 0.0,
                     "salvage_share": (sv.area / per.area) if sv is not None else 0.0, "polygons": len(keep)})
        polys[r["fire_id"]] = keep
    return pd.DataFrame(rows).set_index("fire_id"), polys


def h1_table(b, fires, keep_ids=None):
    global rng
    excl = pd.read_csv(CONF / "exclusions.csv")
    full = cells(b, fires, lambda y, fy: "before" if y < fy else "after")
    full = full.loc[full.index.intersection(excl.fire_id[excl.kept])]
    ev = full[enough(full, "all", 100)]
    if keep_ids is not None:
        ev = ev.loc[ev.index.intersection(list(keep_ids))]
    can_ok = (ev[("canopy", "in", "before")] >= 5) & (ev[("canopy", "ring", "before")] >= 5)
    rng = np.random.default_rng(20201)
    r_open = cluster_ci(delta(ev, "open"), fires)
    rng = np.random.default_rng(20201)
    r_can = cluster_ci(delta(ev[can_ok], "canopy"), fires)
    return r_open, r_can


def h1_verdict(label, r_open, r_can, min_fires=None):
    print(f"   {label} open:   {fmt(r_open)}")
    print(f"   {label} canopy: {fmt(r_can)}")
    if min_fires and r_open[3] < min_fires:
        print(f"   -> INCONCLUSIVE (sample: {r_open[3]} fires, fewer than {min_fires})")
        return None
    ok = r_open[1] > 0 and r_can[2] < 0
    print(f"   -> {'HOLDS' if ok else 'DOES NOT HOLD'}")
    return ok


def t3():
    from pyproj import Transformer
    from scipy.stats import spearmanr
    from shapely.geometry import Point
    hv, polys = harvest()
    hv.to_csv(R3_OUT / "harvest_share.csv")
    print("T3 harvested share of the burned area within the after-window (FACTS, National Forest lands only):")
    for s, g in hv.groupby("set"):
        print(f"   {s}: fires {len(g)}, with any harvest {int((g.harvest_share > 0).sum())}, median {g.harvest_share.median():.3f},"
              f" 90th pct {g.harvest_share.quantile(0.9):.3f}, max {g.harvest_share.max():.3f}; salvage/sanitation max {g.salvage_share.max():.3f};"
              f" fires at >= 0.05: {int((g.harvest_share >= 0.05).sum())}")
    # H1: same thing, but logged fires dropped
    fires, b = load_birds()
    clean = hv.index[hv.harvest_share < 0.05]
    print("\nT3a H1 without fires with harvested share >= 0.05:")
    h1_verdict("T3a", *h1_table(b, fires, clean))
    dl = pd.read_csv(CONF / "confirm_deltas.csv", index_col=0)
    m = dl.join(hv, how="inner")
    for g in ("open", "canopy"):
        mm = m[[g, "harvest_share"]].dropna()
        print(f"   exploratory: Spearman {g} response vs harvested share {spearmanr(mm[g], mm.harvest_share)[0]:+.2f} (fires {len(mm)})")
    # drop checklists inside logged units
    c = pd.read_csv(H34 / "checklists.csv")
    c = c[c.richness >= 1].reset_index(drop=True)
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    drop = np.zeros(len(c), bool)
    for fid, k in c.groupby("fire_id"):
        if not polys.get(fid):
            continue
        xs, ys = to5070(k.lon.to_numpy(), k.lat.to_numpy())
        for i, x, y, yr in zip(k.index, xs, ys, k.year):
            pt = Point(x, y)
            drop[i] = any(yc <= yr and g.contains(pt) for g, _, yc in polys[fid])
    print(f"\nT3b H3 without checklists in harvest units logged before the checklist year: dropped {int(drop.sum())} of {len(c)}"
          f" ({int((drop & (c.period == 'after').to_numpy()).sum())} after-fire)")
    ok = h3_report(c[~drop], "T3b")
    print(f"   -> {'HOLDS' if ok else 'DOES NOT HOLD'}")


def balance():
    import rasterio
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stf
    R3_OUT.mkdir(parents=True, exist_ok=True)
    cat = catalog()
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    to4326 = Transformer.from_crs(5070, 4326, always_xy=True).transform
    keep = set((CONF / "fires_evaluable.txt").read_text().split())
    fc = {f["properties"]["fire_id"]: f for f in json.loads((CONF / "fires.geojson").read_text())["features"] if f["properties"]["fire_id"] in keep}
    lc_years = sorted({int(i.datetime.year if i.datetime else i.properties["start_datetime"][:4])
                       for i in cat.search(collections=["esa-cci-lc"], bbox=[-120, 40, -119, 41]).items()})
    print("ESA CCI years available:", lc_years[0], "-", lc_years[-1], flush=True)
    rows = []
    for fid, f in fc.items():
        p = f["properties"]
        g = shape(f["geometry"])
        gm = stf(to5070, g)
        ring = stf(to4326, gm.buffer(10000).difference(gm.buffer(2000)))
        box = stf(to4326, gm.buffer(10500)).bounds
        rec = {"fire_id": fid}
        lcy = min(int(p["year"]) - 1, lc_years[-1])
        for name, coll, asset, yr in (("forest", "esa-cci-lc", "lccs_class", lcy), ("elev", "cop-dem-glo-90", "data", None)):
            q = {"collections": [coll], "bbox": list(box)}
            if yr:
                q["datetime"] = f"{yr}-01-01/{yr}-12-31"
            vals = {"inside": [], "ring": []}
            for it in cat.search(**q).items():
                with rasterio.open(sign(it.assets[asset].href)) as src:
                    win = from_bounds(*box, transform=src.transform).round_offsets().round_lengths()
                    # use -32768 nodata for elevation since 0m is valid
                    a = src.read(1, window=win, boundless=True, fill_value=0 if name == "forest" else -32768)
                    tf = src.window_transform(win)
                for where, geom in (("inside", g), ("ring", ring)):
                    msk = ~geometry_mask([mapping(geom)], out_shape=a.shape, transform=tf)
                    vals[where].append(a[msk])
            for where in ("inside", "ring"):
                v = np.concatenate(vals[where]) if vals[where] else np.array([])
                if name == "forest":
                    v = v[(v > 0) & (v != 210)]  # ignore nodata and water
                    rec[f"forest_{where}"] = float(((v >= 50) & (v <= 90)).mean()) if v.size else np.nan
                else:
                    v = v[v > -100]
                    rec[f"elev_{where}"] = float(v.mean()) if v.size else np.nan
        rec["lc_year"] = lcy
        rows.append(rec)
        print(fid, {k: round(v, 2) if isinstance(v, float) else v for k, v in rec.items() if k != "fire_id"}, flush=True)
    pd.DataFrame(rows).to_csv(R3_OUT / "balance.csv", index=False)


def t2():
    bal = pd.read_csv(R3_OUT / "balance.csv").set_index("fire_id")
    bal["d_forest"] = bal.forest_ring - bal.forest_inside
    bal["d_elev"] = bal.elev_ring - bal.elev_inside
    print("T2 ring minus inside, median [IQR] across fires: forest share",
          f"{bal.d_forest.median():+.3f} [{bal.d_forest.quantile(.25):+.3f} to {bal.d_forest.quantile(.75):+.3f}],",
          f"elevation {bal.d_elev.median():+.0f} m [{bal.d_elev.quantile(.25):+.0f} to {bal.d_elev.quantile(.75):+.0f}]")
    ok = (bal.d_forest.abs() <= 0.15) & (bal.d_elev.abs() <= 200)
    print(f"   balanced fires: {int(ok.sum())} of {len(bal)}")
    fires, b = load_birds()
    h1_verdict("T2 balanced", *h1_table(b, fires, bal.index[ok]), min_fires=20)


def buf5():
    from pyproj import Transformer
    from shapely import wkt as swkt
    from shapely.geometry import polygon, shape
    from shapely.ops import transform as stf
    R3_OUT.mkdir(parents=True, exist_ok=True)
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    to4326 = Transformer.from_crs(5070, 4326, always_xy=True).transform
    keep = set((CONF / "fires_evaluable.txt").read_text().split())
    out = R3_OUT / "birds_buf5.jsonl"
    done = {(r["fire_id"], r["year"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = []
    for f in json.loads((CONF / "fires.geojson").read_text())["features"]:
        p = f["properties"]
        if p["fire_id"] not in keep:
            continue
        w = wkt(stf(to4326, stf(to5070, shape(f["geometry"])).buffer(5000).simplify(300)))
        jobs += [(p["fire_id"], yy, w) for yy in windows(int(p["year"])) if (p["fire_id"], yy) not in done]
    print("queries:", len(jobs), flush=True)

    def q(job):
        fid, yy, w = job
        params = {"datasetKey": "4fa7b334-ce0d-4e88-aaae-2e0c138d049e", "taxonKey": 212, "geometry": w, "year": yy, "month": "5,7",
                  "limit": 0, "facet": "speciesKey", "facetLimit": 3000}
        for k in range(10):
            try:
                time.sleep(0.4)
                d = gbif_search(params, tries=1)
                break
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code == 400:
                    params["geometry"] = swkt.dumps(polygon.orient(swkt.loads(w).convex_hull, 1.0), rounding_precision=4)
                    print("convex hull used:", fid, yy, flush=True)
                time.sleep(1 if code == 400 else 15 * (k + 1))
        else:
            raise RuntimeError(f"failed {fid} {yy}")
        sp = {c["name"]: c["count"] for c in (d["facets"][0]["counts"] if d.get("facets") else [])}
        return {"fire_id": fid, "geom": "buf5", "year": yy, "all": d["count"], "species": sp}

    with ThreadPoolExecutor(max_workers=2) as pool, open(out, "a") as fh:
        for n, r in enumerate(pool.map(q, jobs), 1):
            fh.write(json.dumps(r) + "\n")
            if n % 100 == 0:
                fh.flush()
                print(n, "of", len(jobs), flush=True)


def t1():
    fires, b = load_birds()
    rows = []
    for r in map(json.loads, (R3_OUT / "birds_buf5.jsonl").read_text().splitlines()):
        rec = {"fire_id": r["fire_id"], "geom": "buf5", "year": r["year"], "all": r["all"]}
        for g, keys in GROUPS.items():
            rec[g] = sum(r["species"].get(str(k), 0) for k in keys)
        for k, n in NAMES.items():
            rec[n] = r["species"].get(str(k), 0)
        rows.append(rec)
    b5 = pd.DataFrame(rows).drop_duplicates(["fire_id", "geom", "year"])
    b5["ref"] = b5["all"] - b5.canopy - b5.open - b5.woodpecker
    keep = set((CONF / "fires_evaluable.txt").read_text().split())
    base = b[b.fire_id.isin(keep)]
    # split ring into 2-5 km (near) and 5-10 km (far)
    near = pd.concat([base[base.geom.isin(["inside", "buf2"])], b5.assign(geom="buf10")])
    far = pd.concat([base[base.geom.isin(["inside", "buf10"])], b5.assign(geom="buf2")])
    print("T1 H1 against ring bands (48 confirmation fires; evaluability re-applied per band):")
    r_near = h1_table(near, fires)
    h1_verdict("near ring 2-5 km", *r_near)
    r_far = h1_table(far, fires)
    ok = h1_verdict("far ring 5-10 km", *r_far)
    half = (r_far[1][2] - r_far[1][1]) / 2
    disp = (r_near[1][0] - r_far[1][0]) < -half
    print(f"\nT1 -> far-ring rule {'HOLDS' if ok else 'DOES NOT HOLD'}; canopy near minus far {r_near[1][0] - r_far[1][0]:+.3f}"
          f" (far-ring interval half-width {half:.3f}) -> displacement {'INDICATED' if disp else 'not indicated'}")


# R4: post-fire vegetation recovery
def years_of(y):
    return [y - 1, *range(y + 1, min(y + 5, 2025) + 1)]


def composite(items, crs, tf, w, h):
    nbr, ndvi = [], []
    for it in items:
        a = read_scene(it, crs, tf, w, h, bands=("qa_pixel", "red", "nir08", "swir22"))
        if a is None:
            continue
        ok = (a["qa_pixel"] != 0) & (a["qa_pixel"] & 1 == 0) & (a["qa_pixel"] & BAD == 0)
        r, n, s = (a[b] * 2.75e-5 - 0.2 for b in ("red", "nir08", "swir22"))
        with np.errstate(all="ignore"):
            nbr.append(np.where(ok & (n + s > 0), (n - s) / (n + s), np.nan).astype(np.float32))
            ndvi.append(np.where(ok & (n + r > 0), (n - r) / (n + r), np.nan).astype(np.float32))
    if not nbr:
        return np.full((h, w), np.nan, np.float32), np.full((h, w), np.nan, np.float32)
    with np.errstate(all="ignore"):
        return np.nanmedian(nbr, axis=0).astype(np.float32), np.nanmedian(ndvi, axis=0).astype(np.float32)


def build():
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import transform as stf
    cat = catalog()
    (R4_OUT / "yearly").mkdir(parents=True, exist_ok=True)

    def one(item):
        fid, f = item
        dest = R4_OUT / "yearly" / f"{fid}.npz"
        if dest.exists():
            return
        p = f["properties"]
        g = shape(f["geometry"])
        c = g.centroid
        epsg = utm(c.x, c.y)
        b = stf(Transformer.from_crs(4326, epsg, always_xy=True).transform, g).buffer(500).bounds  # match H3 90m grid
        tf = from_origin(np.floor(b[0] / 90) * 90, np.ceil(b[3] / 90) * 90, 90, 90)
        w, h = int((b[2] - tf.c) / 90) + 1, int((tf.f - b[1]) / 90) + 1
        bbox = list(g.buffer(0.01).bounds)
        yrs = years_of(int(p["year"]))
        nb, nd = zip(*(composite(landsat_items(cat, bbox, yy), f"EPSG:{epsg}", tf, w, h) for yy in yrs))
        np.savez_compressed(dest, years=np.array(yrs), nbr=np.stack(nb), ndvi=np.stack(nd), tf=np.array(tf)[:6], epsg=np.array(epsg))
        print(fid, "years", yrs, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, fires().items()))


def check():
    rows = []
    for f in sorted((R4_OUT / "yearly").glob("*.npz")):
        z, b = np.load(f), np.load(R1 / "nbr" / f.name)
        for k, name in ((0, "pre_none"), (1, "post_none")):
            a, ref = z["nbr"][k].astype(float), b[name].astype(float)
            both = np.isfinite(a) & np.isfinite(ref)
            rows.append({"fire": f.stem, "which": name, "share_equal": float((np.abs(a[both] - ref[both]) <= 0.001).mean()) if both.any() else 0.0,
                         "valid_new": float(np.isfinite(a).mean()), "valid_ref": float(np.isfinite(ref).mean())})
    r = pd.DataFrame(rows)
    bad = sorted(set(r.fire[(r.share_equal < 0.95) | (r.valid_new < r.valid_ref - 0.05)]))
    print(r.groupby("which")[["share_equal", "valid_new", "valid_ref"]].describe().round(3).T.to_string())
    print("fires", r.fire.nunique(), "| failing the check:", bad)
    (R4_OUT / "check_failed.txt").write_text("\n".join(bad))


def load(fid, smooth=False):
    z = np.load(R4_OUT / "yearly" / f"{fid}.npz")
    nbr, ndvi = z["nbr"].astype(float), z["ndvi"].astype(float)
    if smooth:
        from scipy.ndimage import uniform_filter

        def sm(a):
            ok = np.isfinite(a)
            s, n = uniform_filter(np.where(ok, a, 0.0), 3, mode="constant"), uniform_filter(ok.astype(float), 3, mode="constant")
            with np.errstate(all="ignore"):
                return np.where(n >= 0.5, s / n, np.nan)
        nbr, ndvi = np.stack([sm(a) for a in nbr]), np.stack([sm(a) for a in ndvi])
    return z["years"], nbr, ndvi, z["tf"], int(z["epsg"])


def severity(pre, post1, offset):
    with np.errstate(all="ignore"):
        return (pre - post1 - offset / 1000) / np.sqrt(np.maximum(np.abs(pre), 0.001))


def traj():
    from affine import Affine
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stf
    skip = set((R4_OUT / "check_failed.txt").read_text().split()) if (R4_OUT / "check_failed.txt").exists() else set()
    rows = []
    for fid, f in fires().items():
        if fid in skip or not (R4_OUT / "yearly" / f"{fid}.npz").exists():
            continue
        yrs, nbr, ndvi, tf, epsg = load(fid)
        gu = stf(Transformer.from_crs(4326, epsg, always_xy=True).transform, shape(f["geometry"]))
        inside = ~geometry_mask([mapping(gu)], out_shape=nbr.shape[1:], transform=Affine(*tf))
        s1 = severity(nbr[0], nbr[1], float(f["properties"]["dnbr_offst"] or 0))
        cls = np.digitize(s1, THR)
        fy = int(f["properties"]["year"])
        for k in range(1, len(yrs)):
            for c, cname in enumerate(("low", "moderate", "high")):
                m = inside & (cls == c) & np.isfinite(s1) & (np.abs(nbr[0]) >= WATER)
                if m.sum() < 20:
                    continue
                rec = {"fire": fid, "set": f["properties"]["src"], "class": cname, "since": int(yrs[k] - fy), "cells": int(m.sum())}
                for name, a in (("NBR", nbr), ("NDVI", ndvi)):
                    d1, dt = np.nanmedian(a[0][m] - a[1][m]), np.nanmedian(a[0][m] - a[k][m])
                    rec[f"{name}_deficit"] = dt
                    rec[f"{name}_missing"] = dt / d1 if abs(d1) > 0.02 else np.nan  # fraction of year-1 NBR/NDVI drop still unrecovered
                rows.append(rec)
    r = pd.DataFrame(rows)
    r.to_csv(R4_OUT / "r4a_trajectories.csv", index=False)
    print(f"R4a: fires {r.fire.nunique()}; share of the first-year deficit still missing, median [IQR] across fires")
    for name in ("NBR", "NDVI"):
        print(f"\n{name}")
        t = r.groupby(["class", "since"])[f"{name}_missing"].describe()[["count", "25%", "50%", "75%"]]
        print(t.round(2).to_string())


def table(smooth=False):
    from pyproj import Transformer
    fx = fires()
    skip = set((R4_OUT / "check_failed.txt").read_text().split()) if (R4_OUT / "check_failed.txt").exists() else set()
    c = pd.read_csv(H34 / "checklists.csv")
    c = c[(c.richness >= 1) & (c.period == "after") & ~c.fire_id.isin(skip)].reset_index(drop=True)
    for col in ("s1", "r_t", "g_t", "pre"):
        c[col] = np.nan
    for fid, k in c.groupby("fire_id"):
        if not (R4_OUT / "yearly" / f"{fid}.npz").exists():
            continue
        yrs, nbr, ndvi, tf, epsg = load(fid, smooth)
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(k.lon.to_numpy(), k.lat.to_numpy())
        col, row = np.floor((x - tf[2]) / tf[0]).astype(int), np.floor((y - tf[5]) / tf[4]).astype(int)
        yi = np.array([list(yrs).index(v) if v in list(yrs) else -1 for v in k.year])
        ok = (row >= 0) & (row < nbr.shape[1]) & (col >= 0) & (col < nbr.shape[2]) & (yi > 0)
        r_, c_, y_ = row[ok], col[ok], yi[ok]
        off = float(fx[fid]["properties"]["dnbr_offst"] or 0)
        idx = k.index[ok]
        c.loc[idx, "pre"] = nbr[0][r_, c_]
        c.loc[idx, "s1"] = severity(nbr[0][r_, c_], nbr[1][r_, c_], off)
        c.loc[idx, "r_t"] = nbr[y_, r_, c_] - nbr[1][r_, c_]
        c.loc[idx, "g_t"] = ndvi[y_, r_, c_] - ndvi[1][r_, c_]
    c["since"] = c.year - c.fire_year
    return c.dropna(subset=["s1", "r_t", "pre"]).reset_index(drop=True)


def fit(d, outcome, terms):
    import statsmodels.api as sm
    d = d.copy()
    d["fy"] = d.fire_id + "_" + d.year.astype(str)
    d = d[d.groupby("fy")[outcome].transform("nunique") > 1]
    X = pd.get_dummies(d.fy, dtype=float)
    X["S1"] = d.s1 * 10  # scaled per 100 RdNBR
    X["R_t"] = d.r_t * 10  # per 0.1 NBR
    X["G_t"] = d.g_t * 10  # per 0.1 NDVI
    X["S1xR_t"] = X.S1 * X.R_t
    X["pre_NBR"] = d.pre * 10
    X["log_rich"] = np.log(d.richness.astype(float))
    X = X[list(X.columns[:d.fy.nunique()]) + terms]
    m = sm.GLM(d[outcome].astype(float), X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.cell.factorize()[0]})
    return {t: (m.params[t], m.params[t] - 1.96 * m.bse[t], m.params[t] + 1.96 * m.bse[t]) for t in terms}, len(d), d.fire_id.nunique()


def show(label, res, n, f):
    print(f"   {label}: checklists {n}, fires {f}")
    for t, (e, lo, hi) in res.items():
        print(f"      {t:9s} {e:+.3f} (95% {lo:+.3f} to {hi:+.3f})  odds x{np.exp(e):.2f}")


def test():
    c = table()
    print(f"R4b sample: after-fire checklists with values {len(c)}, fires {c.fire_id.nunique()}; by years since fire {c.since.value_counts().sort_index().to_dict()}")
    print(f"   R_t (per 0.1 NBR) median [IQR] at cells with S1 >= {THR[1]}: "
          f"{c.r_t[c.s1 >= THR[1]].median() * 10:+.2f} [{c.r_t[c.s1 >= THR[1]].quantile(.25) * 10:+.2f} to {c.r_t[c.s1 >= THR[1]].quantile(.75) * 10:+.2f}]")
    sample_ok = c.fire_id.nunique() >= 30 and len(c) >= 5000
    base = ["S1", "R_t", "pre_NBR", "log_rich"]
    res = {}
    for outcome in ("open", "canopy"):
        res[outcome] = fit(c, outcome, base)
        show(f"primary, {outcome}", *res[outcome])
    pc = res["open"][0]["S1"]
    m1 = res["canopy"][0]["R_t"]
    m2 = res["open"][0]["R_t"]
    pc_ok = pc[1] > 0
    print(f"\nsample gate: {'ok' if sample_ok else 'FAILS'}; positive control (open S1 > 0): {'ok' if pc_ok else 'FAILS'}")
    if not (sample_ok and pc_ok):
        print("R4b -> INCONCLUSIVE")
    else:
        print(f"M1 canopy return (R_t > 0): {m1[0]:+.3f} ({m1[1]:+.3f} to {m1[2]:+.3f}) -> {'SUPPORTED' if m1[1] > 0 else 'NOT SUPPORTED'}")
        d2 = "above 0" if m2[1] > 0 else ("below 0" if m2[2] < 0 else "includes 0")
        print(f"M2 open-country R_t (two-sided): {m2[0]:+.3f} ({m2[1]:+.3f} to {m2[2]:+.3f}) -> interval {d2}")
    print("\nreported without a rule:")
    for outcome in ("open", "canopy"):
        show(f"greening G_t in place of R_t, {outcome}", *fit(c.dropna(subset=["g_t"]), outcome, ["S1", "G_t", "pre_NBR", "log_rich"]))
        show(f"with S1 x R_t, {outcome}", *fit(c, outcome, ["S1", "R_t", "S1xR_t", "pre_NBR", "log_rich"]))
    show("canopy, checklists at high initial severity only", *fit(c[c.s1 >= THR[1]], "canopy", ["S1", "R_t", "pre_NBR", "log_rich"]))
    c3 = table(smooth=True)
    for outcome in ("open", "canopy"):
        show(f"270 m (3 x 3 mean), {outcome}", *fit(c3, outcome, base))
    print("\npost hoc (water cells masked, |pre_NBR| >= 0.05):")
    cm = c[c.pre.abs() >= WATER].copy()
    for outcome in ("open", "canopy"):
        show(f"masked, {outcome}", *fit(cm, outcome, base))
    c.to_csv(R4_OUT / "r4b_checklists.csv", index=False)


# R5: era thresholds, road bias and paired places
def rasters():
    return {fid: np.load(R1 / "nbr" / f"{fid}.npz") for fid in fires()}


def cells_of(c, z):
    from pyproj import Transformer
    c = c.copy()
    c["row"], c["col"] = -1, -1
    for fid, k in c.groupby("fire_id"):
        t = z[fid]["tf"]
        x, y = Transformer.from_crs(4326, int(z[fid]["epsg"]), always_xy=True).transform(k.lon.to_numpy(), k.lat.to_numpy())
        c.loc[k.index, "col"], c.loc[k.index, "row"] = np.floor((x - t[2]) / t[0]).astype(int), np.floor((y - t[5]) / t[4]).astype(int)
    return c


def at(a, k):
    ok = (k.row >= 0) & (k.row < a.shape[0]) & (k.col >= 0) & (k.col < a.shape[1])
    v = np.full(len(k), np.nan)
    v[ok.to_numpy()] = a[k.row[ok].to_numpy(), k.col[ok].to_numpy()]
    return v


def inside_masks(z, ids):
    from affine import Affine
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stf
    fx = fires()
    out = {}
    for fid in ids:
        gu = stf(Transformer.from_crs(4326, int(z[fid]["epsg"]), always_xy=True).transform, shape(fx[fid]["geometry"]))
        out[fid] = ~geometry_mask([mapping(gu)], out_shape=z[fid]["pre_none"].shape, transform=Affine(*z[fid]["tf"]))
    return out


def checklists():
    c = pd.read_csv(H34 / "checklists.csv")
    return c[c.richness >= 1].reset_index(drop=True)


def c1():
    from scipy.stats import spearmanr
    fx, z = fires(), rasters()
    pa = pd.read_csv(R1 / "r1_validation.csv")
    pa = pa[(pa.scale == "30 m") & (pa.composite == "median") & (pa.harmonise == "none")].set_index(["index", "offset"])
    pc = pd.read_csv(R1 / "r1_partc.csv")
    pc = pc[(pc.scale == "30 m") & (pc.composite == "median")].set_index(["index", "offset"])
    c = cells_of(checklists(), z)
    deltas = pd.read_csv(CONF / "confirm_deltas.csv", index_col=0)
    masks = inside_masks(z, [f for f in deltas.index if f in z])
    rows = []
    for name, off in product(("dNBR", "RdNBR", "RBR"), ("none", "mtbs")):
        thr = {fid: (pc.loc[(name, off), ["thr_moderate_new", "thr_high_new"]] if int(f["properties"]["year"]) >= 2014
                     else pa.loc[(name, off), ["thr_moderate", "thr_high"]]).to_numpy(float) for fid, f in fx.items()}
        idx = {}
        for fid, a in z.items():
            pre, post = a["pre_none"].astype(float), a["post_none"].astype(float)
            o = float(fx[fid]["properties"]["dnbr_offst"] or 0) if off == "mtbs" else 0.0
            v = sev_index(pre, post, name, o)
            idx[fid] = np.where(np.abs(pre) >= WATER, v, np.nan)
        sev = pd.Series(index=c.index, dtype=object)
        for fid, k in c.groupby("fire_id"):
            v = at(idx[fid], k)
            sev[k.index] = pd.cut(v, [-np.inf, *thr[fid], np.inf], labels=["low", "moderate", "high"], right=False).astype(object)
        cc = c.assign(sev=sev.where(sev.notna(), None))
        rec = {"index": name, "offset": off, "thr_old": tuple(np.round(pa.loc[(name, off), ["thr_moderate", "thr_high"]].to_numpy(float), 3)),
               "thr_new": tuple(np.round(pc.loc[(name, off), ["thr_moderate_new", "thr_high_new"]].to_numpy(float), 3)),
               "after_high": int(((cc.period == "after") & (cc.sev == "high")).sum())}
        for g in ("open", "canopy"):
            r, n, f = fit3(cc, g)
            rec[f"H3_{g}"], rec[f"H3_{g}_lo"], rec[f"H3_{g}_hi"] = r["high_after"]
        share = pd.Series({fid: float((idx[fid][m & np.isfinite(idx[fid])] >= thr[fid][1]).mean()) for fid, m in masks.items()})
        rng = np.random.default_rng(20201)
        for g in ("open", "canopy"):
            m = pd.concat([deltas[g].rename("d"), share.rename("s")], axis=1, join="inner").dropna()
            bs = [spearmanr(*m.iloc[rng.integers(0, len(m), len(m))][["d", "s"]].to_numpy().T)[0] for _ in range(2000)]
            rec[f"H2_{g}"] = spearmanr(m.d, m.s)[0]
            rec[f"H2_{g}_lo"], rec[f"H2_{g}_hi"] = np.nanpercentile(bs, [2.5, 97.5])
        rows.append(rec)
        print(f"{name:5s} offset {off:4s} | cutoffs old {rec['thr_old']} new {rec['thr_new']} | after-fire high checklists {rec['after_high']}"
              f" | H3 open {rec['H3_open']:+.2f} ({rec['H3_open_lo']:+.2f} to {rec['H3_open_hi']:+.2f}) canopy {rec['H3_canopy']:+.2f}"
              f" ({rec['H3_canopy_lo']:+.2f} to {rec['H3_canopy_hi']:+.2f}) | H2 open {rec['H2_open']:+.2f} ({rec['H2_open_lo']:+.2f} to {rec['H2_open_hi']:+.2f})", flush=True)
    r = pd.DataFrame(rows)
    R5_OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(R5_OUT / "c1_era_cutoffs.csv", index=False)
    h3 = ((r.H3_open > 0) & (r.H3_open_lo > 0)).all()
    h2 = ((r.H2_open > 0) & (r.H2_open_lo > 0)).all()
    print(f"\nC1 -> H3 {'HOLDS' if h3 else 'DOES NOT HOLD'} in all six variants; H2 {'ROBUST' if h2 else 'NOT ROBUST'}")


def roads():
    from shapely.geometry import shape
    R5_OUT.mkdir(parents=True, exist_ok=True)
    out = R5_OUT / "roads.jsonl"
    done = {json.loads(l)["fire_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    for fid, f in fires().items():
        if fid in done:
            continue
        x0, y0, x1, y1 = shape(f["geometry"]).buffer(0.02).bounds
        feats, offset = [], 0
        while True:
            q = {"where": "1=1", "geometry": f"{x0},{y0},{x1},{y1}", "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                 "spatialRel": "esriSpatialRelIntersects", "outFields": "objectid", "outSR": 4326, "returnGeometry": "true",
                 "maxAllowableOffset": 0.0002, "f": "geojson", "resultOffset": offset, "resultRecordCount": 2000}
            d = json.loads(fetch(ROADS + "?" + urllib.parse.urlencode(q)))
            if "error" in d:
                raise RuntimeError(d["error"])
            got = d.get("features", [])
            feats += [g["geometry"] for g in got if g.get("geometry")]
            if len(got) < 2000:
                break
            offset += 2000
        with open(out, "a") as fh:
            fh.write(json.dumps({"fire_id": fid, "lines": feats}) + "\n")
        print(fid, "road segments", len(feats), flush=True)


def boot_median(v, cl, n=2000, seed=2026):
    v, cl = np.asarray(v, float), np.asarray(cl)
    u = np.unique(cl)
    idx = {k: np.flatnonzero(cl == k) for k in u}
    rng = np.random.default_rng(seed)
    bs = [np.median(v[np.concatenate([idx[k] for k in rng.choice(u, len(u))])]) for _ in range(n)]
    return float(np.median(v)), *np.percentile(bs, [2.5, 97.5])


def c2():
    fx, z = fires(), rasters()
    c = cells_of(checklists(), z)
    masks = inside_masks(z, list(z))
    rows = []
    for fid, k in c.groupby("fire_id"):
        a = z[fid]
        pre, post = a["pre_none"].astype(float), a["post_none"].astype(float)
        s1 = sev_index(pre, post, "RdNBR", float(fx[fid]["properties"]["dnbr_offst"] or 0))
        s1 = np.where(np.abs(pre) >= WATER, s1, np.nan)
        m = masks[fid] & np.isfinite(s1)
        v = at(s1, k)
        rec = {"fire": fid, "cell": cell_of(fx[fid]["properties"]), "area_high": float((s1[m] >= THR[1]).mean()),
               "area_mod": float(((s1[m] >= THR[0]) & (s1[m] < THR[1])).mean())}
        for per in ("before", "after"):
            vv = v[(k.period == per).to_numpy() & np.isfinite(v)]
            rec[f"n_{per}"] = len(vv)
            rec[f"{per}_high"] = float((vv >= THR[1]).mean()) if len(vv) else np.nan
        rows.append(rec)
    r = pd.DataFrame(rows)
    ok_a = (r.n_after >= 10) & (r.area_high > 0.02)
    ratio = r.after_high[ok_a] / r.area_high[ok_a]
    ok_b = (r.n_after >= 10) & (r.n_before >= 10)
    diff = r.after_high[ok_b] - r.before_high[ok_b]
    m_r = boot_median(ratio, r.cell[ok_a])
    m_d = boot_median(diff, r.cell[ok_b])
    print(f"C2: high-severity share, median across fires: burned area {r.area_high.median():.2f}; after-fire checklists {r.after_high.median():.2f};"
          f" before-fire checklists {r.before_high.median():.2f}")
    print(f"   ratio after-fire checklists / area: median {m_r[0]:.2f} (95% {m_r[1]:.2f} to {m_r[2]:.2f}), fires {int(ok_a.sum())}"
          f" -> {'UNDER-SAMPLED (< 0.5): say so in the report' if m_r[0] < 0.5 else 'not below 0.5'}")
    print(f"   after minus before: median {m_d[0]:+.3f} (95% {m_d[1]:+.3f} to {m_d[2]:+.3f}), fires {int(ok_b.sum())}"
          f" -> {'birders MOVED relative to severity: C3 decisive' if (m_d[1] > 0 or m_d[2] < 0) else 'no shift detected'}")
    r.to_csv(R5_OUT / "c2_representativeness.csv", index=False)
    if (R5_OUT / "roads.jsonl").exists() and len((R5_OUT / "roads.jsonl").read_text().splitlines()) >= len(fx):
        c2_roads(c, z, masks)


def c2_roads(c, z, masks):
    from shapely.geometry import shape
    from shapely.ops import transform as stf, unary_union
    from pyproj import Transformer
    from shapely import distance, points
    roads = {json.loads(l)["fire_id"]: json.loads(l)["lines"] for l in (R5_OUT / "roads.jsonl").read_text().splitlines()}
    rng = np.random.default_rng(7)
    rows = []
    for fid, k in c.groupby("fire_id"):
        if not roads.get(fid):
            continue
        to = Transformer.from_crs(4326, int(z[fid]["epsg"]), always_xy=True).transform
        net = unary_union([stf(to, shape(g)) for g in roads[fid]])
        x, y = to(k.lon.to_numpy(), k.lat.to_numpy())
        d = distance(points(x, y), net)
        t = z[fid]["tf"]
        rr, cc_ = np.nonzero(masks[fid])
        pick = rng.choice(len(rr), min(500, len(rr)), replace=False)
        px, py = t[2] + (cc_[pick] + 0.5) * t[0], t[5] + (rr[pick] + 0.5) * t[4]
        dr = distance(points(px, py), net)
        rows.append({"fire": fid, "segments": len(roads[fid]), "before_m": float(np.median(d[(k.period == "before").to_numpy()])) if (k.period == "before").any() else np.nan,
                     "after_m": float(np.median(d[(k.period == "after").to_numpy()])) if (k.period == "after").any() else np.nan,
                     "random_m": float(np.median(dr))})
    r = pd.DataFrame(rows)
    r.to_csv(R5_OUT / "c2_roads.csv", index=False)
    print(f"\n   roads (reported only; National Forest System roads; fires with roads {len(r)}): median distance to the nearest road,"
          f" median across fires: before-fire checklists {r.before_m.median():.0f} m, after-fire {r.after_m.median():.0f} m,"
          f" random points in the burn {r.random_m.median():.0f} m")


def c3():
    z = rasters()
    c = cells_of(checklists(), z)
    c["pre"] = np.nan
    for fid, k in c.groupby("fire_id"):
        c.loc[k.index, "pre"] = at(z[fid]["pre_none"], k)
    c["block"] = c.fire_id + "_" + (c.row // 3).astype(str) + "_" + (c.col // 3).astype(str)
    for tag, sub in [("prespecified (unmasked)", c), ("water-masked (|pre| >= 0.05, matching c1/c2)", c[c.pre.abs() >= WATER])]:
        both = sub.groupby("block").period.nunique() == 2
        cc = sub[sub.block.map(both)]
        nf = cc.fire_id.nunique()
        nh = int(((cc.period == "after") & (cc.sev == "high")).sum())
        print(f"C3 [{tag}]: checklists in 270 m blocks birded before and after: {len(cc)} of {len(sub)}; blocks {int(both.sum())}; fires {nf};"
              f" after-fire checklists at high severity {nh}")
        if nf < 30 or nh < 100:
            print(f"C3 [{tag}] -> INCONCLUSIVE (sample)")
            continue
        for g in ("open", "canopy"):
            r, n, f = fit3(cc, g)
            e, lo, hi = r["high_after"]
            print(f"   {g:6s}: high x after {e:+.3f} (95% {lo:+.3f} to {hi:+.3f}), odds x{np.exp(e):.2f}; checklists {n}, fires {f}")
            if g == "open":
                verdict = e > 0 and lo > 0
        print(f"C3 [{tag}] -> {'HOLDS' if verdict else 'DOES NOT HOLD'}")


if __name__ == "__main__":
    {"t4": t4, "facts": facts, "t3": t3, "balance": balance, "t2": t2, "buf5": buf5, "t1": t1,
     "build": build, "check": check, "traj": traj, "test": test,
     "c1": c1, "c2": c2, "roads": roads, "c3": c3}[sys.argv[1]]()
