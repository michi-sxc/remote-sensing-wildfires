"""Landsat burn severity validation (R1) and the map-error correction (misclassification SIMEX).
72 index/composite/offset variants against the CBI plots, the bird results across variants, and how
much the misclassification attenuates H3."""
import json
import os
import sys
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from api import MTBS, catalog, fetch, landsat_items, sign
from birds import fit3  # reuse H3 model from birds.py
from build import BAD, utm

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
R1_PILOT = ROOT / "data" / "processed" / "fire_pilot"
R1_OUT = ROOT / "data" / "processed" / "fire_r1"
R1_H34 = ROOT / "data" / "processed" / "fire_h3h4"
R1_CONF = ROOT / "data" / "processed" / "fire_confirm"
R1_OLS = {"nir": (0.0412, 0.8462), "swir": (0.0172, 0.9071)}  # ETM+ to OLI harmonization (Roy et al. 2016)
R1_RMA = {"nir": (-0.0021, 1.0073), "swir": (0.0029, 0.9949)}
R1_OLD = ("landsat-5", "landsat-7")
R1_GRID = list(product(("c", "m"), ("none", "ols", "rma"), ("median", "pair"), ("dNBR", "RdNBR", "RBR"), ("none", "mtbs")))
R1_CUTS = [1.25, 2.25]  # CBI thresholds (Miller & Thode 2007)
R1_HARM = {"none": None, "ols": R1_OLS, "rma": R1_RMA}


# R1 Part A: CBI field plots, the closest thing to ground truth we have
def shards(out):
    return [f for f in [out, *sorted(out.parent.glob(f"{out.stem}.shard*.csv"))] if f.exists()]


def read_scenes(out):
    return pd.concat([pd.read_csv(f) for f in shards(out)], ignore_index=True)


def read_scene(it, crs, tf, w, h, tries=5, bands=("qa_pixel", "nir08", "swir22")):
    # retry transient DNS/network hiccups during parallel reads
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


def extract(p, out):
    # optional sharding via R1_SHARD='k/n' to split downloads across terminals
    from pyproj import Transformer
    from rasterio.transform import from_origin
    R1_OUT.mkdir(parents=True, exist_ok=True)
    cat = catalog()
    p = p.assign(tx=(p.lon // 0.25).astype(int), ty=(p.lat // 0.25).astype(int))
    extra = [c for c in ("offset", "their_dnbr") if c in p.columns]
    done = set(read_scenes(out).group.astype(str).unique()) if shards(out) else set()
    shard = os.environ.get("R1_SHARD")
    if shard:
        k, n = map(int, shard.split("/"))
        out = out.parent / f"{out.stem}.shard{k}.csv"
    todo = [kg for kg in p.groupby(["Fireyear", "tx", "ty"]) if f"{kg[0][0]}_{kg[0][1]}_{kg[0][2]}" not in done]
    if shard:
        todo = todo[k::n]
    print("groups to do:", len(todo), flush=True)
    for (fy, tx, ty), g in todo:
        key = f"{fy}_{tx}_{ty}"
        epsg = utm(g.lon.mean(), g.lat.mean())
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(g.lon.to_numpy(), g.lat.to_numpy())
        left, top = np.floor(x.min() / 30) * 30 - 60, np.ceil(y.max() / 30) * 30 + 60
        w, h = int((x.max() - left) / 30) + 3, int((top - y.min()) / 30) + 3
        tf = from_origin(left, top, 30, 30)
        bbox = [g.lon.min() - 0.01, g.lat.min() - 0.01, g.lon.max() + 0.01, g.lat.max() + 0.01]
        rows = []
        for period, yr in (("pre", int(fy) - 1), ("post", int(fy) + 1)):
            for it in landsat_items(cat, bbox, yr):
                a = read_scene(it, f"EPSG:{epsg}", tf, w, h)
                if a is None:
                    continue
                ok = (a["qa_pixel"] != 0) & (a["qa_pixel"] & 1 == 0) & (a["qa_pixel"] & BAD == 0)
                nir = np.where(ok, a["nir08"] * 2.75e-5 - 0.2, np.nan)
                sw = np.where(ok, a["swir22"] * 2.75e-5 - 0.2, np.nan)
                doy = it.datetime.timetuple().tm_yday
                for (_, r), xi, yi in zip(g.iterrows(), x, y):
                    c, rr = int((xi - left) // 30), int((top - yi) // 30)
                    win = (slice(max(rr - 1, 0), rr + 2), slice(max(c - 1, 0), c + 2))
                    nw, sww = nir[win], sw[win]
                    nclear = int(np.isfinite(nw).sum())
                    with np.errstate(all="ignore"):
                        rec = {"group": key, "plot": r["plot"], "New_ID": r.New_ID, "fire": r["fire_key"], "mtbs_id": r.MTBS_ID, "CBI": r.CBI,
                               "period": period, "platform": it.properties["platform"], "doy": doy, "n_clear": nclear,
                               "nir_c": nir[rr, c], "swir_c": sw[rr, c],
                               "nir_m": np.nanmedian(nw) if nclear >= 5 else np.nan, "swir_m": np.nanmedian(sww) if nclear >= 5 else np.nan}
                    rec.update({k: r[k] for k in extra})
                    rows.append(rec)
        pd.DataFrame(rows or [{"group": key}]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(key, len(g), "plots", len(rows), "plot-scenes", flush=True)


def firesev():
    # New_ID is mostly 0s, so key by layer+FID instead. unnamed plots group by year+tile
    p = pd.DataFrame(json.loads((R1_PILOT / "cbi_plots.json").read_text()))
    p = p[p.CBI.notna() & p.Fireyear.between(1999, 2013)].copy()
    p["plot"] = p.layer.astype(str) + "_" + p.FID.astype(str)
    named = p.FireName.fillna("").str.strip() != ""
    p["fire_key"] = np.where(named, p.FireName.astype(str) + "_" + p.Fireyear.astype(str),
                             "unnamed_" + p.Fireyear.astype(str) + "_" + (p.lon // 0.25).astype(int).astype(str) + "_" + (p.lat // 0.25).astype(int).astype(str))
    return p


def plots():
    extract(firesev(), R1_OUT / "plot_scenes.csv")


def rekey():
# backfill plot keys for early rows using write order (sanity-checked against CBI)
    p = firesev().assign(tx=lambda d: (d.lon // 0.25).astype(int), ty=lambda d: (d.lat // 0.25).astype(int))
    groups = {f"{fy}_{tx}_{ty}": g for (fy, tx, ty), g in p.groupby(["Fireyear", "tx", "ty"])}
    for f in shards(R1_OUT / "plot_scenes.csv"):
        s = pd.read_csv(f)
        s["plot"], s["fire"] = None, s["fire"].astype(object)
        for key, idx in s.groupby(s.group.astype(str)).groups.items():
            rows = s.loc[idx]
            if rows.period.isna().all():
                continue  # placeholder row when no scenes found
            g = groups[key]
            assert len(rows) % len(g) == 0, (f.name, key, len(rows), len(g))
            pos = np.arange(len(rows)) % len(g)
            assert np.allclose(rows.CBI.to_numpy(float), g.CBI.to_numpy(float)[pos]), (f.name, key, "CBI mismatch")
            s.loc[idx, "plot"] = g["plot"].to_numpy()[pos]
            s.loc[idx, "fire"] = g.fire_key.to_numpy()[pos]
        s.to_csv(f, index=False)
        print(f.name, "rekeyed", int(s["plot"].notna().sum()), "rows", flush=True)
    for f in shards(R1_OUT / "plot_scenes_2014.csv"):
        s = pd.read_csv(f)
        s["plot"] = s.New_ID
        s.to_csv(f, index=False)


def picotte():
    import shapefile
    r = shapefile.Reader(str(ROOT / "data" / "raw" / "cbi_picotte" / "cbi_FODpoints_DD.shp"))
    df = pd.DataFrame([list(x) for x in r.records()], columns=[f[0] for f in r.fields[1:]])
    pts = [s.points[0] for s in r.shapes()]
    df["lon"], df["lat"] = [q[0] for q in pts], [q[1] for q in pts]
    df["Fireyear"] = pd.to_datetime(df.Ig_Date.astype(str), errors="coerce").dt.year
    df = df[(df.lon < -102) & df.lat.between(31, 49.5) & df.Fireyear.between(2014, 2018) & df.Cbi.notna()]
    return pd.DataFrame({"plot": df.Event_ID, "fire_key": df.Incid_Name + "_" + df.Fireyear.astype(int).astype(str), "New_ID": df.Event_ID, "CBI": df.Cbi, "Fireyear": df.Fireyear.astype(int), "FireName": df.Incid_Name, "MTBS_ID": "",
                         "lon": df.lon, "lat": df.lat, "offset": df.dNBR_offst.where(df.dNBR_offst != 9999).astype(float),
                         "their_dnbr": df.dNBR_val.where(df.dNBR_val != 9999).astype(float)})


def plots2():
    p = picotte()
    print("Part C plots:", len(p), "fires:", p.FireName.nunique(), p.Fireyear.value_counts().sort_index().to_dict(), flush=True)
    extract(p, R1_OUT / "plot_scenes_2014.csv")


def mtbs():
# spatial join to MTBS perimeters because FIRESEV's MTBS_ID column uses agency IDs
    from shapely.geometry import Point, shape
    p = firesev()
    p = p.assign(tx=(p.lon // 0.25).astype(int), ty=(p.lat // 0.25).astype(int))
    rows = []
    for (fy, tx, ty), g in p.groupby(["Fireyear", "tx", "ty"]):
        q = {"where": f"year = {int(fy)}", "geometry": f"{g.lon.min() - 0.001},{g.lat.min() - 0.001},{g.lon.max() + 0.001},{g.lat.max() + 0.001}",
             "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": "fire_id,dnbr_offst",
             "outSR": 4326, "returnGeometry": "true", "maxAllowableOffset": 0.0002, "f": "geojson"}
        feats = json.loads(fetch(MTBS + "?" + urllib.parse.urlencode(q))).get("features", [])
        polys = [(shape(f["geometry"]).buffer(0), f["properties"]) for f in feats if f.get("geometry")]
        for _, r in g.iterrows():
            hit = [a for poly, a in polys if poly.contains(Point(r.lon, r.lat))]
            rows.append({"plot": r["plot"], "mtbs_fire": hit[0]["fire_id"] if hit else None, "dnbr_offst": hit[0]["dnbr_offst"] if hit else np.nan,
                         "n_hits": len(hit)})
    o = pd.DataFrame(rows)
    o.to_csv(R1_OUT / "mtbs_offsets.csv", index=False)
    print(f"plots {len(o)}, inside an MTBS perimeter of their year {int(o.mtbs_fire.notna().sum())}, in two or more {int((o.n_hits > 1).sum())},"
          f" with an offset {int(o.dnbr_offst.notna().sum())}")


def nbr(nir, sw):
    with np.errstate(all="ignore"):
        return np.where((nir + sw) > 0, (nir - sw) / (nir + sw), np.nan)


def harmonise(v, band, how):
    a, b = (R1_OLS if how == "ols" else R1_RMA)[band]
    return a + b * v


def variant_table(path):
    s = read_scenes(path).dropna(subset=["period"])
    if "offset" in s.columns:  # Picotte already includes per-plot offsets
        off_of = lambda g: g.offset.iloc[0]
    else:
        off = pd.read_csv(R1_OUT / "mtbs_offsets.csv").set_index("plot")["dnbr_offst"]
        off_of = lambda g: off.get(g["plot"].iloc[0], np.nan)
    s["family"] = np.where(s.platform.isin(R1_OLD), "old", "new")
    # dedup overlapping same-day WRS rows by keeping the clearer scene
    s = s.sort_values("n_clear", ascending=False, kind="stable").drop_duplicates(["plot", "period", "platform", "doy"]).sort_index()
    out = {}
    for plot, g in s.groupby("plot"):
        pre, post = g[g.period == "pre"], g[g.period == "post"]
        if pre.empty or post.empty:
            continue
        rec = {"CBI": g.CBI.iloc[0], "fire": g.fire.iloc[0], "offset": off_of(g),
               "their_dnbr": g.their_dnbr.iloc[0] if "their_dnbr" in g else np.nan}
        for scale in ("c", "m"):
            pv, qv = pre.dropna(subset=[f"nir_{scale}"]), post.dropna(subset=[f"nir_{scale}"])
            if pv.empty or qv.empty:
                continue
            # match pre/post pair by closest day of year
            dd = np.abs(pv.doy.to_numpy()[:, None] - qv.doy.to_numpy()[None, :]) - 1e-3 * (pv.n_clear.to_numpy()[:, None] + qv.n_clear.to_numpy()[None, :])
            i, j = np.unravel_index(np.argmin(dd), dd.shape)
            mixed_comp = len(set(pv.family) | set(qv.family)) > 1
            for harm in ("none", "ols", "rma"):
                def bands(df):
                    n, w_ = df[f"nir_{scale}"].to_numpy(float), df[f"swir_{scale}"].to_numpy(float)
                    if harm != "none":
                        old = df.family.to_numpy() == "old"
                        n = np.where(old, harmonise(n, "nir", harm), n)
                        w_ = np.where(old, harmonise(w_, "swir", harm), w_)
                    return n, w_
                if harm != "none" and not mixed_comp:
                    continue  # only harmonize mixed-sensor pairs here
                n0, w0 = bands(pv)
                n1, w1 = bands(qv)
                for comp in ("median", "pair"):
                    if comp == "median":
                        a, b = np.nanmedian(nbr(n0, w0)), np.nanmedian(nbr(n1, w1))
                    else:
                        a, b = nbr(n0[i], w0[i]), nbr(n1[j], w1[j])
                    rec[(scale, harm, comp)] = (a, b)
        out[plot] = rec
    return out


def frame(t, scale, harm, comp, index, offset):
    # fall back to raw values if no harmonization needed
    recs = []
    for plot, r in t.items():
        key = (scale, harm, comp) if (scale, harm, comp) in r else ((scale, "none", comp) if harm != "none" else None)
        if key is None or key not in r:
            continue
        pre, post = r[key]
        d = pre - post
        if offset == "mtbs":
            if not np.isfinite(r["offset"]):
                continue
            d = d - r["offset"] / 1000
        x = {"dNBR": d, "RdNBR": d / np.sqrt(max(abs(pre), 0.001)), "RBR": d / (pre + 1.001)}[index]
        if np.isfinite(x):
            recs.append((plot, r["fire"], r["CBI"], x))
    return pd.DataFrame(recs, columns=["plot", "fire", "cbi", "x"])


def iso(x, y):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)


def metrics(cbi, pred, x):
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score
    cbi, pred = np.asarray(cbi, float), np.asarray(pred, float)
    sse, sst = ((cbi - pred) ** 2).sum(), ((cbi - cbi.mean()) ** 2).sum()
    a, b = np.digitize(cbi, R1_CUTS), np.digitize(pred, R1_CUTS)
    return {"R2": 1 - sse / sst, "RMSE": np.sqrt(sse / len(cbi)), "accuracy": (a == b).mean(), "kappa": cohen_kappa_score(a, b),
            "spearman": spearmanr(x, cbi)[0]}


def cv(df, fires, seed=2026):
    # fix CV folds across all variants so scores are comparable
    fires = sorted(fires)
    fold = dict(zip(fires, np.random.default_rng(seed).permutation(np.arange(len(fires)) % 2)))
    f_ = df.fire.map(fold).to_numpy()
    pred = np.full(len(df), np.nan)
    for f in (0, 1):
        pred[f_ == f] = iso(df.x[f_ != f], df.cbi[f_ != f]).predict(df.x[f_ == f])
    return pred


def thresholds(df):
    xs = np.sort(df.x.to_numpy())
    fit = iso(df.x, df.cbi).predict(xs)
    return [xs[fit >= c].min() if (fit >= c).any() else np.nan for c in R1_CUTS]


def label(v):
    scale, harm, comp, index, offset = v
    return {"scale": "30 m" if scale == "c" else "90 m", "harmonise": harm, "composite": comp, "index": index, "offset": offset}


def validate():
    t = variant_table(R1_OUT / "plot_scenes.csv")
    frames = {v: frame(t, *v) for v in R1_GRID}
    common = set.intersection(*(set(f["plot"]) for f in frames.values()))  # common plot subset across all variants
    allf = {x["fire"] for x in t.values()}
    rows = []
    for v, df in frames.items():
        m = metrics(df.cbi, cv(df, allf), df.x)
        dc = df[df["plot"].isin(common)].reset_index(drop=True)
        mc = metrics(dc.cbi, cv(dc, allf), dc.x)
        thr = thresholds(df)
        rows.append({**label(v), "plots": len(df), "fires": df.fire.nunique(), "cv_R2": m["R2"], "cv_RMSE": m["RMSE"], "accuracy": m["accuracy"],
                     "kappa": m["kappa"], "spearman": m["spearman"], "cv_R2_common": mc["R2"], "kappa_common": mc["kappa"],
                     "thr_moderate": thr[0], "thr_high": thr[1]})
    r = pd.DataFrame(rows)
    r.to_csv(R1_OUT / "r1_validation.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"plots with both summers {len(t)}, fires {len({x['fire'] for x in t.values()})}; plots common to all {len(R1_GRID)} variants {len(common)}")
    print("\nall variants, sorted by cross-validated R2 on the common plots (top 15):")
    print(r.sort_values("cv_R2_common", ascending=False).head(15).round(3).to_string(index=False))
    cur = r[(r.scale == "90 m") & (r.harmonise == "none") & (r.composite == "median") & (r["index"] == "RdNBR") & (r.offset == "none")]
    print("\nproduct of the pilot CBI check (RdNBR, median, no offset, 3 x 3, no harmonisation):")
    print(cur.round(3).to_string(index=False))
    used = r[(r.scale == "30 m") & (r.harmonise == "none") & (r.composite == "median") & (r["index"].isin(["RdNBR", "dNBR"]))]
    print("\nproducts used for the bird tests (30 m pixel, median; H3: RdNBR no offset; H2: dNBR with offset):")
    print(used.round(3).to_string(index=False))
    print("\nmean cv_R2_common by choice:")
    for col in ("index", "composite", "offset", "scale", "harmonise"):
        print("  ", col, r.groupby(col).cv_R2_common.mean().round(4).to_dict())
    best = r.sort_values("cv_R2_common", ascending=False).iloc[0]
    print("\nPRIMARY VARIANT for later work:", best[["index", "composite", "offset", "scale", "harmonise"]].to_dict(),
          f"cv_R2 on common plots {best.cv_R2_common:.3f} (all its plots {best.cv_R2:.3f})")


def validate2():
    old = variant_table(R1_OUT / "plot_scenes.csv")
    new = variant_table(R1_OUT / "plot_scenes_2014.csv")
    a = pd.read_csv(R1_OUT / "r1_validation.csv")
    best = a.sort_values("cv_R2_common", ascending=False).iloc[0]
    rows = []
    for v in R1_GRID:
        if v[1] != "none":
            continue  # Part C is all Landsat 8
        do, dn = frame(old, *v), frame(new, *v)
        if len(dn) < 30:
            continue
        mt = metrics(dn.cbi, iso(do.x, do.cbi).predict(dn.x), dn.x)
        mc = metrics(dn.cbi, cv(dn, {x["fire"] for x in new.values()}), dn.x)
        thr = thresholds(dn)
        rows.append({**label(v), "plots": len(dn), "fires": dn.fire.nunique(), "transfer_R2": mt["R2"], "transfer_RMSE": mt["RMSE"],
                     "transfer_kappa": mt["kappa"], "transfer_accuracy": mt["accuracy"], "cv_R2_new": mc["R2"], "kappa_new": mc["kappa"],
                     "spearman": mt["spearman"], "thr_moderate_new": thr[0], "thr_high_new": thr[1]})
    r = pd.DataFrame(rows).merge(a[["scale", "harmonise", "composite", "index", "offset", "cv_R2_common", "thr_moderate", "thr_high"]],
                                 on=["scale", "harmonise", "composite", "index", "offset"])
    r.to_csv(R1_OUT / "r1_partc.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Part C: plots with both summers {len(new)}, fires {len({x['fire'] for x in new.values()})}")
    print(r.sort_values("transfer_R2", ascending=False).round(3).to_string(index=False))
    pb = r[(r.scale == best.scale) & (r.composite == best.composite) & (r["index"] == best["index"]) & (r.offset == best.offset)]
    if pb.empty:
        print("\nprimary variant not defined on the new plots")
    else:
        pb = pb.iloc[0]
        ok = pb.transfer_R2 >= 0.8 * pb.cv_R2_common
        print(f"\nPrimary variant {best[['index', 'composite', 'offset', 'scale']].to_dict()}: transfer R2 {pb.transfer_R2:.3f} vs Part A CV R2"
              f" {pb.cv_R2_common:.3f} (rule: at least {0.8 * pb.cv_R2_common:.3f}) -> {'TRANSFERS' if ok else 'DOES NOT TRANSFER'};"
              f" rank on new plots by transfer R2: {int((r.transfer_R2 > pb.transfer_R2).sum()) + 1} of {len(r)}")
    from scipy.stats import spearmanr
    bm = pd.DataFrame([(p, x["CBI"], x["their_dnbr"]) for p, x in new.items()], columns=["plot", "cbi", "their"]).dropna()
    print(f"benchmark: Spearman CBI vs the dataset's analyst dNBR {spearmanr(bm.cbi, bm.their)[0]:+.3f} (plots {len(bm)})")
    for v in (("c", "none", "median", "dNBR", "mtbs"), ("c" if best.scale == "30 m" else "m", "none", best.composite, best["index"], best.offset)):
        d = frame(new, *v)
        d = d[d["plot"].isin(bm["plot"])]
        print(f"   ours {label(v)} on the same plots: Spearman {spearmanr(d.cbi, d.x)[0]:+.3f} (plots {len(d)})")

    # check West-only vs East plots (the USFS service had 1,208 eastern US plots mixed in)
    cbi_path = ROOT / "data" / "processed" / "fire_pilot" / "cbi_plots.json"
    if cbi_path.exists():
        meta = pd.DataFrame(json.loads(cbi_path.read_text()))
        meta["plot"] = meta["layer"].astype(str) + "_" + meta["FID"].astype(str)
        meta = meta.set_index("plot")
        pv = ("c" if best.scale == "30 m" else "m", "none", best.composite, best["index"], best.offset)
        do, dn = frame(old, *pv).merge(meta[["lon", "Postburn_Y"]], left_on="plot", right_index=True, how="left"), frame(new, *pv)
        print("\nregional check on primary variant (FIRESEV eastern US plots vs western US):")
        for tag, sub in [("all FIRESEV", do),
                         ("west only (lon < -102)", do[do.lon < -102]),
                         ("west + extended (Postburn_Y == 1)", do[(do.lon < -102) & (do.Postburn_Y == 1)]),
                         ("east only (lon >= -102)", do[do.lon >= -102])]:
            mt = metrics(dn.cbi, iso(sub.x, sub.cbi).predict(dn.x), dn.x)
            thr = thresholds(sub)
            print(f"   {tag:34s}: n={len(sub):4d}, transfer R2={mt['R2']:.3f}, thr={thr[0] * 1000:.0f}/{thr[1] * 1000:.0f}")


# R1 Part B: rebuild 90m NBR rasters and rerun H2/H3 across variants
def stack(items, crs, tf, w, h):
    # compute median NBR per harmonization (only L5/L7 need converting)
    out = {k: [] for k in R1_HARM}
    plats = []
    for it in items:
        a = read_scene(it, crs, tf, w, h)  # retry network hiccups
        if a is None:
            continue
        plats.append(it.properties["platform"])
        ok = (a["qa_pixel"] != 0) & (a["qa_pixel"] & 1 == 0) & (a["qa_pixel"] & BAD == 0)
        n0, s0 = a["nir08"] * 2.75e-5 - 0.2, a["swir22"] * 2.75e-5 - 0.2
        for k, co in R1_HARM.items():
            n, s = n0, s0
            if co is not None and it.properties["platform"] in R1_OLD:
                n, s = co["nir"][0] + co["nir"][1] * n0, co["swir"][0] + co["swir"][1] * s0
            with np.errstate(all="ignore"):
                out[k].append(np.where(ok & (n0 + s0 > 0), (n - s) / (n + s), np.nan).astype(np.float32))
    with np.errstate(all="ignore"):
        return {k: (np.nanmedian(v, axis=0) if v else np.full((h, w), np.nan, np.float32)) for k, v in out.items()}, plats


def build():
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import transform as stf
    cat = catalog()
    sdir = R1_OUT / "nbr"
    sdir.mkdir(parents=True, exist_ok=True)
    fc = json.loads((R1_H34 / "fires.geojson").read_text())

    def one(f):
        p = f["properties"]
        dest = sdir / f"{p['fire_id']}.npz"
        if dest.exists():
            return
        g = shape(f["geometry"])
        c = g.centroid
        epsg = utm(c.x, c.y)
        b = stf(Transformer.from_crs(4326, epsg, always_xy=True).transform, g).buffer(500).bounds  # match birds.py 90m grid
        tf = from_origin(np.floor(b[0] / 90) * 90, np.ceil(b[3] / 90) * 90, 90, 90)
        w, h = int((b[2] - tf.c) / 90) + 1, int((tf.f - b[1]) / 90) + 1
        y = int(p["year"])
        bbox = list(g.buffer(0.01).bounds)
        pre, pp = stack(landsat_items(cat, bbox, y - 1), f"EPSG:{epsg}", tf, w, h)
        post, qp = stack(landsat_items(cat, bbox, y + 1), f"EPSG:{epsg}", tf, w, h)
        mixed = len({q in R1_OLD for q in pp + qp}) > 1
        np.savez_compressed(dest, pre_none=pre["none"], pre_ols=pre["ols"], pre_rma=pre["rma"], post_none=post["none"],
                            post_ols=post["ols"], post_rma=post["rma"], tf=np.array(tf)[:6], epsg=np.array(epsg), mixed=np.array(mixed),
                            platforms=np.array(sorted(set(pp)) + ["|"] + sorted(set(qp))))
        print(p["fire_id"], "mixed" if mixed else "", sorted(set(pp)), sorted(set(qp)), flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one, fc["features"]))


def check():
    # make sure unharmonized rebuild matches stored H3 RdNBR
    rows = []
    for f in sorted((R1_OUT / "nbr").glob("*.npz")):
        z, old = np.load(f), np.load(R1_H34 / "rdnbr" / f.name)
        pre, post = z["pre_none"].astype(float), z["post_none"].astype(float)
        with np.errstate(all="ignore"):
            rd = 1000 * (pre - post) / np.sqrt(np.maximum(np.abs(pre), 0.001))
        a, b = rd.ravel(), old["rdnbr"].astype(float).ravel()
        both = np.isfinite(a) & np.isfinite(b)
        rows.append({"fire": f.stem, "pixels": int(both.sum()), "median_abs_diff": float(np.median(np.abs(a[both] - b[both]))) if both.any() else np.nan,
                     "share_within_1": float((np.abs(a[both] - b[both]) <= 1).mean()) if both.any() else np.nan,
                     "valid_new": float(np.isfinite(a).mean()), "valid_old": float(np.isfinite(b).mean())})
    r = pd.DataFrame(rows)
    print(r.describe().round(3).to_string())
    print("fires where under 95% of pixels agree within 1 RdNBR unit:", r[r.share_within_1 < 0.95].fire.tolist())


def index(pre, post, name, offset):
    d = pre - post - offset / 1000
    with np.errstate(all="ignore"):
        return {"dNBR": d, "RdNBR": d / np.sqrt(np.maximum(np.abs(pre), 0.001)), "RBR": d / (pre + 1.001)}[name]


def test():
# rerun everything with every index/offset/harmonization combo. gave weird results, still TESTING
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from scipy.stats import spearmanr
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stf
    val = pd.read_csv(R1_OUT / "r1_validation.csv")
    val = val[(val.scale == "30 m") & (val.composite == "median")].set_index(["index", "offset", "harmonise"])
    fc = {f["properties"]["fire_id"]: f for f in json.loads((R1_H34 / "fires.geojson").read_text())["features"]}
    z = {fid: np.load(R1_OUT / "nbr" / f"{fid}.npz") for fid in fc if (R1_OUT / "nbr" / f"{fid}.npz").exists()}
    print(f"fires with rebuilt rasters {len(z)} of {len(fc)}; mixed-sensor fires {sum(bool(v['mixed']) for v in z.values())}")

    c = pd.read_csv(R1_H34 / "checklists.csv")
    c = c[(c.richness >= 1) & c.fire_id.isin(list(z))].reset_index(drop=True)
    c["row"], c["col"] = -1, -1
    for fid, k in c.groupby("fire_id"):
        t0, _, t2, _, t4, t5 = z[fid]["tf"]
        x, y = Transformer.from_crs(4326, int(z[fid]["epsg"]), always_xy=True).transform(k.lon.to_numpy(), k.lat.to_numpy())
        c.loc[k.index, "col"], c.loc[k.index, "row"] = ((x - t2) / t0).astype(int), ((y - t5) / t4).astype(int)
    deltas = pd.read_csv(R1_CONF / "confirm_deltas.csv", index_col=0)
    masks = {}
    for fid in deltas.index.intersection(list(z)):
        t = z[fid]["tf"]
        gu = stf(Transformer.from_crs(4326, int(z[fid]["epsg"]), always_xy=True).transform, shape(fc[fid]["geometry"]))
        from affine import Affine
        masks[fid] = ~geometry_mask([mapping(gu)], out_shape=z[fid]["pre_none"].shape, transform=Affine(*t))

    rows = []
    for name, off, harm in product(("dNBR", "RdNBR", "RBR"), ("none", "mtbs"), ("none", "ols", "rma")):
        t_mod, t_high = val.loc[(name, off, harm), ["thr_moderate", "thr_high"]]
        idx = {}
        for fid, a in z.items():
            h = harm if bool(a["mixed"]) else "none"
            o = float(fc[fid]["properties"]["dnbr_offst"] or 0) if off == "mtbs" else 0.0
            idx[fid] = index(a[f"pre_{h}"].astype(float), a[f"post_{h}"].astype(float), name, o)
        v = np.full(len(c), np.nan)
        for fid, k in c.groupby("fire_id"):
            a = idx[fid]
            ok = (k.row >= 0) & (k.row < a.shape[0]) & (k.col >= 0) & (k.col < a.shape[1])
            v[k.index[ok]] = a[k.row[ok].to_numpy(), k.col[ok].to_numpy()]
        cc = c.assign(sev=pd.cut(v, [-np.inf, t_mod, t_high, np.inf], labels=["low", "moderate", "high"], right=False))
        rec = {"index": name, "offset": off, "harmonise": harm, "thr_moderate": t_mod, "thr_high": t_high,
               "H3_high_after_checklists": int(((cc.period == "after") & (cc.sev == "high")).sum())}
        for outcome in ("open", "canopy"):
            r, n, f = fit3(cc, outcome)
            rec[f"H3_{outcome}"], rec[f"H3_{outcome}_lo"], rec[f"H3_{outcome}_hi"] = r["high_after"]
        # H2 fires are all L8/L9 so harmonization doesn't matter?
        share = pd.Series({fid: float((idx[fid][m & np.isfinite(idx[fid])] >= t_high).mean()) for fid, m in masks.items()})
        rng = np.random.default_rng(20201)
        for outcome in ("open", "canopy"):
            m = pd.concat([deltas[outcome].rename("d"), share.rename("s")], axis=1, join="inner").dropna()
            rho = spearmanr(m.d, m.s)[0]
            bs = [spearmanr(*m.iloc[rng.integers(0, len(m), len(m))][["d", "s"]].to_numpy().T)[0] for _ in range(2000)]
            rec[f"H2_{outcome}"], (rec[f"H2_{outcome}_lo"], rec[f"H2_{outcome}_hi"]) = rho, np.nanpercentile(bs, [2.5, 97.5])
            rec[f"H2_{outcome}_fires"] = len(m)
        rows.append(rec)
        print(f"{name:5s} offset {off:4s} harm {harm:4s} | thr {t_mod:.3f}/{t_high:.3f} | H3 open {rec['H3_open']:+.2f} ({rec['H3_open_lo']:+.2f} to {rec['H3_open_hi']:+.2f})"
              f" canopy {rec['H3_canopy']:+.2f} ({rec['H3_canopy_lo']:+.2f} to {rec['H3_canopy_hi']:+.2f}) | H2 open {rec['H2_open']:+.2f}"
              f" ({rec['H2_open_lo']:+.2f} to {rec['H2_open_hi']:+.2f}) canopy {rec['H2_canopy']:+.2f} ({rec['H2_canopy_lo']:+.2f} to {rec['H2_canopy_hi']:+.2f})", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(R1_OUT / "r1_partb.csv", index=False)
    h3_ok = ((r.H3_open > 0) & (r.H3_open_lo > 0)).all()
    h2_ok = ((r.H2_open > 0) & (r.H2_open_lo > 0)).all()
    print(f"\nROBUSTNESS RULE (open estimate keeps its sign, 95% interval excludes 0, every variant): H3 {'ROBUST' if h3_ok else 'NOT ROBUST'};"
          f" H2 {'ROBUST' if h2_ok else 'NOT ROBUST'}")


# map accuracy and the misclassification SIMEX, i.e. how much of H3 is just map error
MAP_H3 = ROOT / "data" / "processed" / "fire_h3h4"
MAP_NBR = R1_OUT / "nbr"
MAP_OUT = ROOT / "data" / "processed" / "fire_maperr"
MAP_H3_THR = [0.316, 0.640]  # H3 cutoffs (unit scale)
MAP_PRIMARY_THR = [0.166, 0.762]  # field-calibrated cutoffs
MAP_PLOTS = {"picotte": R1_OUT / "plot_scenes_2014.csv", "firesev": R1_OUT / "plot_scenes.csv"}
MAP_LABELS = np.array(["low", "moderate", "high"], dtype=object)
MAP_FRACTIONAL, MAP_INTEGER = [0.5, 1.0, 1.5, 2.0], [1.0, 2.0, 3.0]
MAP_OUTCOMES = ["open", "canopy"]
MAP_SCORE_NAMES = ["overall", "UA low", "UA moderate", "UA high", "PA low", "PA moderate", "PA high", "quantity dis.", "allocation dis."]


def plot_frames():
    # cache map vs field classes for both plot datasets
    path = MAP_OUT / "plot_classes.csv"
    if path.exists():
        return pd.read_csv(path)
    MAP_OUT.mkdir(exist_ok=True)
    parts = []
    for which, src in MAP_PLOTS.items():
        t = variant_table(src)
        f = frame(t, "c", "none", "median", "RdNBR", "none")
        f["map"] = np.digitize(f.x, MAP_H3_THR)
        parts.append(f.assign(product="h3", plots=which))
        g = frame(t, "c", "none", "median", "RdNBR", "mtbs")
        if which == "firesev":
            g["map"] = np.digitize(cv(g, set(g.fire)), R1_CUTS)  # CV-calibrated on FIRESEV
        else:
            g["map"] = np.digitize(g.x, MAP_PRIMARY_THR)  # apply FIRESEV thresholds directly to Picotte
        parts.append(g.assign(product="primary", plots=which))
    d = pd.concat(parts, ignore_index=True)
    d["field"] = np.digitize(d.cbi, R1_CUTS)
    d.to_csv(path, index=False)
    return d


def confusion(f):
    # rows = map, cols = field
    return np.array([[int(((f["map"] == i) & (f["field"] == j)).sum()) for j in range(3)] for i in range(3)])


def scores(cm):
    p = cm / cm.sum()
    with np.errstate(all="ignore"):
        ua, pa = np.diag(cm) / cm.sum(1), np.diag(cm) / cm.sum(0)
    oa = np.trace(p)
    quantity = 0.5 * np.abs(p.sum(1) - p.sum(0)).sum()
    return np.r_[oa, ua, pa, quantity, (1 - oa) - quantity]


def error_matrix(f):
    cm = confusion(f)
    return cm / cm.sum(0, keepdims=True)


def accuracy():
    d = plot_frames()
    rng = np.random.default_rng(7001)
    rows = []
    for (product, which), f in d.groupby(["product", "plots"]):
        cm = confusion(f)
        point = scores(cm)
        fires = f.fire.unique()
        by_fire = {k: g for k, g in f.groupby("fire")}
        bs = np.array([scores(confusion(pd.concat([by_fire[k] for k in rng.choice(fires, len(fires))]))) for _ in range(2000)])
        lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
        print(f"\n{product} product on {which} plots: {len(f)} plots, {len(fires)} fires")
        print("   confusion matrix (rows map low/moderate/high, columns field low/moderate/high):")
        for i in range(3):
            print("     ", MAP_LABELS[i].ljust(9), " ".join(f"{v:6d}" for v in cm[i]))
        for name, v, a, b in zip(MAP_SCORE_NAMES, point, lo, hi):
            print(f"   {name:16s} {v:.3f} (95% {a:.3f} to {b:.3f})")
            rows.append({"product": product, "plots": which, "score": name, "value": v, "lo": a, "hi": b})
        print("   error matrix P(map | field), columns sum to 1:")
        for i, r in enumerate(error_matrix(f)):
            print("     ", MAP_LABELS[i].ljust(9), " ".join(f"{v:6.3f}" for v in r))
    pd.DataFrame(rows).to_csv(MAP_OUT / "accuracy.csv", index=False)


def mpow(P, lam):
    # matrix power P^lam (returns None if fractional power isn't a valid stochastic matrix)
    if float(lam).is_integer():
        return np.linalg.matrix_power(P, int(lam))
    w, V = np.linalg.eig(P)
    if np.abs(np.imag(w)).max() > 1e-12 or (np.real(w) <= 0).any():
        return None
    M = np.real(V @ np.diag(np.real(w) ** lam) @ np.linalg.inv(V))
    if (M < -1e-9).any():
        return None
    M = np.clip(M, 0, None)
    return M / M.sum(0, keepdims=True)


def grid(P):
    return MAP_FRACTIONAL if all(mpow(P, l) is not None for l in MAP_FRACTIONAL) else MAP_INTEGER


def h3_data(mask_water=True):
    # map each checklist to its 90m raster cell for cell-level SIMEX relabeling
    from pyproj import Transformer
    c = pd.read_csv(MAP_H3 / "checklists.csv")
    c = c[c.richness >= 1]
    if mask_water:
        c = c.merge(pd.read_csv(MAP_H3 / "checklist_prenbr.csv"), on=["fire_id", "event"], how="left")
        c = c[c.pre.abs() >= 0.05]
    c = c.reset_index(drop=True)
    rows, cols = np.zeros(len(c), int), np.zeros(len(c), int)
    for fid, k in c.groupby("fire_id"):
        z = np.load(MAP_H3 / "rdnbr" / f"{fid}.npz")
        t0, _, t2, _, t4, t5 = z["tf"]
        x, y = Transformer.from_crs(4326, int(z["epsg"]), always_xy=True).transform(k.lon.to_numpy(), k.lat.to_numpy())
        cols[k.index], rows[k.index] = np.floor((x - t2) / t0).astype(int), np.floor((y - t5) / t4).astype(int)
    units = pd.factorize(c.fire_id + "_" + pd.Series(rows).astype(str) + "_" + pd.Series(cols).astype(str))[0]
    cls = c.sev.map({"low": 0, "moderate": 1, "high": 2}).to_numpy(float)
    per_unit = pd.DataFrame({"u": units, "k": cls}).groupby("u").k.agg(["min", "max", "first"])
    mixed = int(((per_unit["min"] != per_unit["max"]) & per_unit["min"].notna()).sum())  # ignore NaN cells
    if mixed:
        raise ValueError(f"{mixed} cells hold checklists of different classes")
    return c, units, per_unit["first"].to_numpy(float)


def draw(ucls, P, rng):
    # draw new cell classes from error matrix P
    new = ucls.copy()
    ok = ~np.isnan(ucls)
    cur = ucls[ok].astype(int)
    cum = np.cumsum(P, axis=0)
    new[ok] = (rng.random(ok.sum())[:, None] > cum[:2, cur].T).sum(axis=1)
    return new


def relabel(c, ucls, units):
    cls = ucls[units]
    sev = np.full(len(cls), None, dtype=object)
    ok = ~np.isnan(cls)
    sev[ok] = MAP_LABELS[cls[ok].astype(int)]
    d = c.copy()
    d["sev"] = sev
    return d


def estimates(d, outcome):
    r = fit3(d, outcome)[0]
    return np.array([r["high_after"][0], r["moderate_after"][0]])


def simex(c, units, ucls, P, outcomes, rng, B, fixed_lams=None):
    lams = fixed_lams if fixed_lams is not None else grid(P)
    base = relabel(c, ucls, units)
    th = {o: {0.0: estimates(base, o)} for o in outcomes}
    for lam in lams:
        Pl = mpow(P, lam)
        acc = {o: [] for o in outcomes}
        for _ in range(B):
            d = relabel(c, draw(ucls, Pl, rng), units)
            for o in outcomes:
                acc[o].append(estimates(d, o))
        for o in outcomes:
            th[o][lam] = np.mean(acc[o], axis=0)
    return th, lams


def extrapolate(th, kind="quadratic"):
    lams = np.array(sorted(th))
    Y = np.array([th[l] for l in lams])
    out = []
    for y in Y.T:
        if kind == "quadratic":
            out.append(np.polyval(np.polyfit(lams, y, 2), -1))
        elif kind == "linear":
            out.append(np.polyval(np.polyfit(lams, y, 1), -1))
        elif (y > 0).all() or (y < 0).all():
            out.append(np.sign(y[0]) * np.exp(np.polyval(np.polyfit(lams, np.log(np.abs(y)), 1), -1)))
        else:
            out.append(np.nan)
    return np.array(out)


def picotte_matrix():
    d = plot_frames()
    return d[(d["product"] == "h3") & (d.plots == "picotte")]


def selftest():
    c, units, ucls = h3_data(mask_water=True)
    P = error_matrix(picotte_matrix())
    print("Picotte error matrix P(map | field):\n", np.round(P, 3), "\nlambda grid:", grid(P))
    rng = np.random.default_rng(7004)
    expit = lambda v: 1 / (1 + np.exp(-v))
    naive, corrected = [], []
    for k in range(3):
        fp = c.fire_id + "_" + c.period
        level = dict(zip(fp.unique(), rng.normal(-1.5, 0.7, fp.nunique())))
        t = ucls[units]
        hi, mo = (t == 2).astype(float), (t == 1).astype(float)
        after = (c.period == "after").to_numpy(float)
        eta = fp.map(level).to_numpy() + 0.3 * hi + 0.1 * mo + 1.0 * hi * after + 0.4 * mo * after + 0.5 * np.log(c.richness.to_numpy(float))
        d = c.copy()
        d["synth"] = (rng.random(len(c)) < expit(eta)).astype(int)
        th, _ = simex(d, units, draw(ucls, P, rng), P, ["synth"], rng, B=20)
        naive.append(th["synth"][0.0][0])
        corrected.append(extrapolate(th["synth"])[0])
        print(f"   data set {k + 1}: planted +1.000, uncorrected {naive[-1]:+.3f}, SIMEX {corrected[-1]:+.3f}", flush=True)
    n, s = np.mean(naive), np.mean(corrected)
    ok = abs(s - 1.0) < abs(n - 1.0) / 2
    print(f"self-test: mean uncorrected {n:+.3f}, mean SIMEX {s:+.3f}; bias {n - 1:+.3f} -> {s - 1:+.3f} -> {'PASS' if ok else 'FAIL'}")
    (MAP_OUT / "selftest.json").write_text(json.dumps({"naive": naive, "simex": corrected, "pass": bool(ok)}))


def simex_point(variant):
    c, units, ucls = h3_data(mask_water=(variant != "unmasked"))
    d = plot_frames()
    f = d[(d["product"] == "h3") & (d.plots == ("firesev" if variant == "firesev" else "picotte"))]
    P = error_matrix(f)
    th, lams = simex(c, units, ucls, P, MAP_OUTCOMES, np.random.default_rng(7002), B=50)
    res = {"variant": variant, "lams": lams, "checklists": len(c), "cells": len(ucls)}
    for o in MAP_OUTCOMES:
        res[o] = {"means": {str(k): v.tolist() for k, v in th[o].items()},
                  **{kind: extrapolate(th[o], kind).tolist() for kind in ("quadratic", "linear", "loglinear")}}
        print(f"{variant} {o}: uncorrected high x after {th[o][0.0][0]:+.3f}; SIMEX quadratic {res[o]['quadratic'][0]:+.3f}, "
              f"linear {res[o]['linear'][0]:+.3f}, log-linear {res[o]['loglinear'][0]:+.3f}", flush=True)
    (MAP_OUT / f"simex_{variant}.json").write_text(json.dumps(res, indent=1))


_G = {}


def _init():
    c, units, ucls = h3_data(mask_water=True)
    f = picotte_matrix()
    _G.update(c=c, units=units, ucls=ucls, f=f, by_cell={k: v.to_numpy() for k, v in c.groupby("cell").groups.items()},
              by_fire={k: g for k, g in f.groupby("fire")})


def _rep(s):
    rng = np.random.default_rng([7003, s])
    c, units, ucls = _G["c"], _G["units"], _G["ucls"]
    cells = np.array(sorted(_G["by_cell"]))
    idx = [_G["by_cell"][u] for u in rng.choice(cells, len(cells))]
    rows = np.concatenate(idx)
    copy = np.concatenate([np.full(len(i), k) for k, i in enumerate(idx)])
    d = c.iloc[rows].reset_index(drop=True)
    d["cell"] = d.cell + "_" + copy.astype(str)
    d["fire_id"] = d.fire_id + "_" + copy.astype(str)
    u2, _ = pd.factorize(pd.Series(units[rows]).astype(str) + "_" + copy.astype(str))
    uc2 = np.empty(u2.max() + 1)
    uc2[u2] = ucls[units[rows]]
    fires = np.array(sorted(_G["by_fire"]))
    while True:
        cm = confusion(pd.concat([_G["by_fire"][k] for k in rng.choice(fires, len(fires))]))
        if (cm.sum(0) > 0).all():
            break
    P = cm / cm.sum(0, keepdims=True)
    # keep the same lambda grid across bootstrap draws so draws don't jump between integer and fractional grids
    fixed_lams = grid(error_matrix(_G["f"]))
    th, lams = simex(d, u2, uc2, P, MAP_OUTCOMES, rng, B=5, fixed_lams=fixed_lams)
    return {"rep": s, "lams": lams, **{f"{o}_naive": th[o][0.0].tolist() for o in MAP_OUTCOMES},
            **{f"{o}_simex": extrapolate(th[o]).tolist() for o in MAP_OUTCOMES}}


def boot(reps=100, workers=24):
    path = MAP_OUT / "boot.jsonl"
    done = {json.loads(l)["rep"] for l in path.read_text().splitlines()} if path.exists() else set()
    todo = [s for s in range(reps) if s not in done]
    print(f"bootstrap draws done {len(done)}, to do {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool, path.open("a") as fh:
        for r in pool.map(_rep, todo):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print("draw", r["rep"], "done", flush=True)


def area():
    from affine import Affine
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stf
    P = error_matrix(picotte_matrix())
    rows, skipped = [], []
    for f in json.loads((MAP_H3 / "fires.geojson").read_text())["features"]:
        p = f["properties"]
        z, nb = np.load(MAP_H3 / "rdnbr" / f"{p['fire_id']}.npz"), np.load(MAP_NBR / f"{p['fire_id']}.npz")
        a, pre = z["rdnbr"], nb["pre_none"]
        if a.shape != pre.shape or not np.allclose(z["tf"], nb["tf"]):
            skipped.append(p["fire_id"])
            continue
        gu = stf(Transformer.from_crs(4326, int(z["epsg"]), always_xy=True).transform, shape(f["geometry"]))
        inside = ~geometry_mask([mapping(gu)], out_shape=a.shape, transform=Affine(*z["tf"]))
        ok = inside & np.isfinite(a) & (np.abs(pre) >= 0.05)
        counts = np.bincount(np.digitize(a[ok], [316, 640]), minlength=3)
        pm = counts / max(counts.sum(), 1)
        adj = np.linalg.solve(P, pm)
        clipped = bool((adj < 0).any())
        adj = np.clip(adj, 0, None)
        adj = adj / adj.sum()
        rows.append({"fire_id": p["fire_id"], "set": p["src"], "cells": int(counts.sum()), **{f"map_{l}": v for l, v in zip(MAP_LABELS, pm)},
                     **{f"adj_{l}": v for l, v in zip(MAP_LABELS, adj)}, "clipped": clipped})
    r = pd.DataFrame(rows)
    r.to_csv(MAP_OUT / "area.csv", index=False)
    w = r.cells / r.cells.sum()
    pm_pooled = np.array([(w * r[f"map_{l}"]).sum() for l in MAP_LABELS])
    adj_pooled = np.linalg.solve(P, pm_pooled)
    pooled_clipped = bool((adj_pooled < 0).any())
    print(f"fires {len(r)} (skipped, grids differ: {len(skipped)}); per-fire clipped at 0: {int(r.clipped.sum())}; pooled clipped: {pooled_clipped}")
    for i, l in enumerate(MAP_LABELS):
        print(f"   area-weighted {l} share: map {pm_pooled[i]:.3f}, pooled adjusted {adj_pooled[i]:.3f} (per-fire clipped avg {(w * r[f'adj_{l}']).sum():.3f})")
    for s, g in r.groupby("set"):
        print(f"   {s} fires ({len(g)}): median high share, map {g.map_high.median():.3f}, adjusted {g.adj_high.median():.3f}")
    from scipy.stats import mannwhitneyu
    for col in ("map_high", "adj_high"):
        a_, b_ = (r[r.set == s][col] for s in ("pilot", "confirm"))
        print(f"   {col}: Mann-Whitney exploration vs confirmation p = {mannwhitneyu(a_, b_).pvalue:.4f}")


def report():
    b = pd.DataFrame([json.loads(l) for l in (MAP_OUT / "boot.jsonl").read_text().splitlines()])
    sp = json.loads((MAP_OUT / "simex_primary.json").read_text())
    print(f"bootstrap draws: {len(b)}; lambda grids used: {b.lams.astype(str).value_counts().to_dict()}")
    for o, sign in (("open", 1), ("canopy", -1)):
        naive = sp[o]["means"]["0.0"][0]
        corr = sp[o]["quadratic"][0]
        nlo, nhi = np.percentile([v[0] for v in b[f"{o}_naive"]], [2.5, 97.5])
        clo, chi = np.percentile([v[0] for v in b[f"{o}_simex"]], [2.5, 97.5])
        holds = (clo > 0) if sign > 0 else (chi < 0)
        print(f"{o}: high x after uncorrected {naive:+.3f} (bootstrap 95% {nlo:+.3f} to {nhi:+.3f}); "
              f"corrected {corr:+.3f} (95% {clo:+.3f} to {chi:+.3f}), odds x{np.exp(corr):.2f}; attenuation factor "
              f"{naive / corr:.2f} -> H3 {'holds' if holds else 'does NOT hold'} after correction")
        m = sp[o]["means"]["0.0"][1], sp[o]["quadratic"][1]
        print(f"   moderate x after: uncorrected {m[0]:+.3f}, corrected {m[1]:+.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "simex":
        simex_point(sys.argv[2])
    elif cmd == "boot":
        boot(int(sys.argv[2]) if len(sys.argv) > 2 else 100, int(sys.argv[3]) if len(sys.argv) > 3 else 24)
    else:
        {"plots": plots, "mtbs": mtbs, "rekey": rekey, "validate": validate, "plots2": plots2, "validate2": validate2,
         "build": build, "check": check, "test": test, "accuracy": accuracy, "selftest": selftest, "area": area,
         "report": report}[cmd]()
