"""Pulls fire perimeters, Landsat severity and GBIF bird counts. serves both the 2012-2019 pilot and
the 2020-2022 confirmation, switch with FIRE_OUT / FIRE_YEARS / FIRE_LC_YEAR."""

import json
import os
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from api import catalog, gbif_search, landsat_items, mtbs_features, sign

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3",
                  CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF,.tif")
# defaults are the pilot run. confirmation overrides these to 2020-2022 / 2019
OUT = Path(os.environ.get("FIRE_OUT") or Path(__file__).resolve().parents[2] / "data" / "processed" / "fire_pilot")
Y0, Y1 = map(int, os.environ.get("FIRE_YEARS", "2012,2019").split(","))
LC_YEAR = int(os.environ.get("FIRE_LC_YEAR", "2010"))
BAD = sum(1 << b for b in (1, 2, 3, 4, 5))
SPECIES = {
    "canopy": {"GCKI": 2484591, "BRCR": 9581157, "RBNU": 2484879, "TOWA": 6092651, "HAFL": 2482800},
    "open": {"MOBL": 2490935, "WEBL": 2490936, "HOWR": 5231459, "LAZB": 5230861, "OSFL": 5229743},
    "woodpecker": {"BBWO": 2477774, "ATTW": 9543753, "HAWO": 9192501},
}
def utm(lon, lat):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def fires():
    from pyproj import Transformer
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stf
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds
    OUT.mkdir(parents=True, exist_ok=True)
    where = (f"fire_type = 'Wildfire' AND year >= {Y0} AND year <= {Y1} AND acres >= 10000 AND longitude < -102 "
             "AND latitude >= 31 AND latitude <= 49.5")
    feats = mtbs_features(where)
    print("MTBS fires matching:", len(feats), flush=True)
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    to4326 = Transformer.from_crs(5070, 4326, always_xy=True).transform
    cat = catalog()
    items = list(cat.search(collections=["esa-cci-lc"], bbox=[-125, 31, -102, 49.5], datetime=f"{LC_YEAR}-01-01/{LC_YEAR}-12-31").items())
    srcs = [rasterio.open(sign(i.assets["lccs_class"].href)) for i in items]
    keep = []
    for f in feats:
        g = shape(f["geometry"]).buffer(0)
        tot = fo = 0
        for s in srcs:
            b = g.bounds
            sb = s.bounds
            if b[2] < sb.left or b[0] > sb.right or b[3] < sb.bottom or b[1] > sb.top:
                continue
            w = from_bounds(max(b[0], sb.left), max(b[1], sb.bottom), min(b[2], sb.right), min(b[3], sb.top), s.transform).round_offsets().round_lengths()
            a = s.read(1, window=w)
            if a.size == 0:
                continue
            m = ~geometry_mask([mapping(g)], out_shape=a.shape, transform=s.window_transform(w))
            tot += m.sum()
            fo += (m & np.isin(a, [70, 71, 72, 90])).sum()
        share = fo / tot if tot else 0
        if share >= 0.5:
            simp = stf(to4326, stf(to5070, g).simplify(200))
            p = dict(f["properties"], forest_share=round(float(share), 3))
            keep.append({"type": "Feature", "properties": p, "geometry": mapping(simp)})
    (OUT / "fires.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": keep}))
    print("forested fires kept:", len(keep), "by year", pd.Series([k["properties"]["year"] for k in keep]).value_counts().sort_index().to_dict())


def nbr_stack(items, crs, tf, w, h):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    out = []
    for it in items:
        a = None
        for attempt in range(5):
            try:
                tmp = {}
                for b in ("qa_pixel", "nir08", "swir22"):
                    with rasterio.open(sign(it.assets[b].href)) as src, WarpedVRT(src, crs=crs, transform=tf, width=w, height=h,
                                                                                     resampling=Resampling.nearest, nodata=0) as v:
                        tmp[b] = v.read(1)
                a = tmp
                break
            except Exception as exc:
                if attempt == 4:
                    print(f"WARN skip {it.id} after 5 attempts: {str(exc)[:100]}", flush=True)
                else:
                    time.sleep(5 * (attempt + 1))
        if a is None:
            continue
        ok = (a["qa_pixel"] != 0) & (a["qa_pixel"] & 1 == 0) & (a["qa_pixel"] & BAD == 0)
        n, s = a["nir08"] * 2.75e-5 - 0.2, a["swir22"] * 2.75e-5 - 0.2
        with np.errstate(all="ignore"):
            out.append(np.where(ok & (n + s > 0), (n - s) / (n + s), np.nan))
    if not out:
        return np.full((h, w), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmedian(out, axis=0)


def cbi():
    # this is deprecated and not used anymore use severity.py instead plots for validated CBI extraction.
    from pyproj import Transformer
    from rasterio.transform import from_origin
    cat = catalog()
    plots = pd.DataFrame(json.loads((OUT / "cbi_plots.json").read_text()))
    plots = plots[plots.CBI.notna() & plots.Fireyear.between(1999, 2013)]
    out = OUT / "cbi_dnbr.csv"
    done = set(pd.read_csv(out).New_ID) if out.exists() else set()
    # tile by year + 0.25 deg because some fire names span huge areas
    plots = plots.assign(tx=(plots.lon // 0.25).astype(int), ty=(plots.lat // 0.25).astype(int))
    for (fy, _, _), g in plots.groupby(["Fireyear", "tx", "ty"]):
        fname = g.FireName.iloc[0]
        g = g[~g.New_ID.isin(done)]
        if g.empty:
            continue
        lon0, lat0 = g.lon.mean(), g.lat.mean()
        epsg = utm(lon0, lat0)
        t = Transformer.from_crs(4326, epsg, always_xy=True)
        x, y = t.transform(g.lon.to_numpy(), g.lat.to_numpy())
        left, top = np.floor(x.min() / 30) * 30 - 60, np.ceil(y.max() / 30) * 30 + 60
        w, h = int((x.max() - left) / 30) + 3, int((top - y.min()) / 30) + 3
        tf = from_origin(left, top, 30, 30)
        bbox = [g.lon.min() - 0.01, g.lat.min() - 0.01, g.lon.max() + 0.01, g.lat.max() + 0.01]
        pre = nbr_stack(landsat_items(cat, bbox, int(fy) - 1), f"EPSG:{epsg}", tf, w, h)
        post = nbr_stack(landsat_items(cat, bbox, int(fy) + 1), f"EPSG:{epsg}", tf, w, h)
        rows = []
        for (_, r), xi, yi in zip(g.iterrows(), x, y):
            c, rr = int((xi - left) // 30), int((top - yi) // 30)
            p, q = pre[max(rr - 1, 0):rr + 2, max(c - 1, 0):c + 2], post[max(rr - 1, 0):rr + 2, max(c - 1, 0):c + 2]
            with np.errstate(all="ignore"):
                pm, qm = np.nanmedian(p), np.nanmedian(q)
            d = pm - qm
            rows.append({"New_ID": r.New_ID, "fire": fname, "year": fy, "CBI": r.CBI, "pre": pm, "post": qm, "dnbr": d,
                         "rdnbr": d / np.sqrt(max(abs(pm), 0.001)) if np.isfinite(d) else np.nan})
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(fname, fy, len(rows), flush=True)


def severity():
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stf
    cat = catalog()
    fc = json.loads((OUT / "fires.geojson").read_text())
    want = OUT / "fires_evaluable.txt"
    if want.exists():  # skip fires with no bird data anyway
        keep = set(want.read_text().split())
        fc["features"] = [f for f in fc["features"] if f["properties"]["fire_id"] in keep]
    out = OUT / "fire_severity.csv"
    done = set(pd.read_csv(out).fire_id) if out.exists() else set()

    def one(f):
        p = f["properties"]
        if p["fire_id"] in done:
            return None
        g = shape(f["geometry"])
        c = g.centroid
        epsg = utm(c.x, c.y)
        gu = stf(Transformer.from_crs(4326, epsg, always_xy=True).transform, g)
        b = gu.bounds
        tf = from_origin(np.floor(b[0] / 90) * 90, np.ceil(b[3] / 90) * 90, 90, 90)
        w, h = int((b[2] - tf.c) / 90) + 1, int((tf.f - b[1]) / 90) + 1
        bbox = list(g.bounds)
        y = int(p["year"])
        pre = nbr_stack(landsat_items(cat, bbox, y - 1), f"EPSG:{epsg}", tf, w, h)
        post = nbr_stack(landsat_items(cat, bbox, y + 1), f"EPSG:{epsg}", tf, w, h)
        inside = ~geometry_mask([mapping(gu)], out_shape=(h, w), transform=tf)
        d = (pre - post) * 1000 - (p.get("dnbr_offst") or 0)
        ok = inside & np.isfinite(d)
        raw_hi = p.get("high_threshold")
        hi = raw_hi if (raw_hi is not None and 0 < raw_hi < 5000) else 660  # MTBS uses -10 or 9999 when there's no threshold
        return {"fire_id": p["fire_id"], "valid_share": ok.sum() / max(inside.sum(), 1), "high_share": float((d[ok] >= hi).mean()) if ok.any() else np.nan,
                "mean_dnbr": float(np.nanmean(d[ok])) if ok.any() else np.nan}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(one, fc["features"]):
            if r:
                pd.DataFrame([r]).to_csv(out, mode="a", header=not out.exists(), index=False)
                print(r["fire_id"], round(r["high_share"], 3) if r["high_share"] == r["high_share"] else r["high_share"], flush=True)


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
        if len(txt) < 1800:  # GBIF rejects URLs much longer than this
            return txt
        tol = tol * 2 if tol else 0.002


def birds():
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform as stf
    fc = json.loads((OUT / "fires.geojson").read_text())
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    to4326 = Transformer.from_crs(5070, 4326, always_xy=True).transform
    keys = {k: v for grp in SPECIES.values() for k, v in grp.items()}
    out = OUT / "birds.csv"
    done = set(map(tuple, pd.read_csv(out)[["fire_id", "geom", "year"]].astype(str).values)) if out.exists() else set()
    jobs = []
    for f in fc["features"]:
        p = f["properties"]
        g = shape(f["geometry"])
        gm = stf(to5070, g)
        geoms = {"inside": g, "buf2": stf(to4326, gm.buffer(2000).simplify(200)), "buf10": stf(to4326, gm.buffer(10000).simplify(500))}
        y = int(p["year"])
        for name, geom in geoms.items():
            w = wkt(geom)
            for yy in [*range(y - 4, y), *range(y + 1, y + 6)]:
                if yy <= 2025 and (str(p["fire_id"]), name, str(yy)) not in done:
                    jobs.append((p["fire_id"], name, yy, w))
    print("GBIF queries to do:", len(jobs), flush=True)

    def q(job):
        from shapely import wkt as swkt
        from shapely.geometry import polygon
        fid, name, yy, w = job
        params = {"datasetKey": "4fa7b334-ce0d-4e88-aaae-2e0c138d049e", "taxonKey": 212, "geometry": w, "year": yy, "month": "5,7",
                  "limit": 0, "facet": "speciesKey", "facetLimit": 2000}
        time.sleep(0.3)
        try:
            for k in range(8):
                try:
                    d = gbif_search(params, tries=1)
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429:
                        raise
                    time.sleep(30 * (k + 1))  # hit GBIF rate limit, back off
                except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                    time.sleep(15 * (k + 1))  # dropped connection, retry
            else:
                raise RuntimeError("GBIF rate limit did not clear")
        except urllib.error.HTTPError as exc:
            if exc.code != 400:
                raise
            # GBIF choked on the polygon (probably self-intersecting), fall back to convex hull
            params["geometry"] = swkt.dumps(polygon.orient(swkt.loads(w).convex_hull, 1.0), rounding_precision=4)
            print("convex hull used:", fid, name, yy, flush=True)
            d = gbif_search(params, tries=6)
        sp = {int(c["name"]): c["count"] for c in (d["facets"][0]["counts"] if d.get("facets") else [])}
        return {"fire_id": fid, "geom": name, "year": yy, "all": d["count"], **{k: sp.get(v, 0) for k, v in keys.items()}}

    with ThreadPoolExecutor(max_workers=2) as pool:
        buf = []
        for n, r in enumerate(pool.map(q, jobs), 1):
            buf.append(r)
            if len(buf) >= 50 or n == len(jobs):
                pd.DataFrame(buf).to_csv(out, mode="a", header=not out.exists(), index=False)
                buf = []
                print(n, "of", len(jobs), flush=True)


# confirmation stage helpers

PILOT = Path(__file__).resolve().parents[2] / "data" / "processed" / "fire_pilot"


def windows(y):
    return [*range(y - 4, y), *range(y + 1, min(y + 5, 2025) + 1)]


def confirm_exclude():
    from pyproj import Transformer
    from shapely import STRtree
    from shapely.geometry import shape
    from shapely.ops import transform as stf, unary_union
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    others = [(f["properties"]["fire_id"], int(f["properties"]["year"]), stf(to5070, shape(f["geometry"])).buffer(0))
              for f in json.loads((PILOT / "mtbs_west_2008_2024.geojson").read_text())["features"] if f.get("geometry")]
    tree = STRtree([g for *_, g in others])
    empty = others[0][2].buffer(-1e9)
    rows = []
    for f in json.loads((OUT / "fires.geojson").read_text())["features"]:
        p = f["properties"]
        y = int(p["year"])
        g = stf(to5070, shape(f["geometry"])).buffer(0)
        ring = g.buffer(10000).difference(g.buffer(2000))
        near = [others[k] for k in tree.query(g.buffer(10000)) if others[k][0] != p["fire_id"]]
        u = lambda keep: unary_union([o for fid, yy, o in near if keep(yy)] or [empty])
        rows.append({"fire_id": p["fire_id"], "year": y,
                     "reburn_after": g.intersection(u(lambda yy: y < yy <= 2024)).area / g.area,
                     "burned_before": g.intersection(u(lambda yy: y - 4 <= yy < y)).area / g.area,
                     "ring_burned": ring.intersection(u(lambda yy: y - 4 <= yy <= 2024)).area / ring.area})
    r = pd.DataFrame(rows)
    r["kept"] = (r.reburn_after <= 0.2) & (r.burned_before <= 0.2) & (r.ring_burned <= 0.2)
    r.to_csv(OUT / "exclusions.csv", index=False)
    (OUT / "fires_kept.txt").write_text("\n".join(r.fire_id[r.kept]))
    print(f"fires {len(r)}; excluded: reburn {int((r.reburn_after > 0.2).sum())}, burned before {int((r.burned_before > 0.2).sum())}, "
          f"ring burned {int((r.ring_burned > 0.2).sum())}; kept {int(r.kept.sum())}")


def confirm_birds():
    from pyproj import Transformer
    from shapely import wkt as swkt
    from shapely.geometry import polygon, shape
    from shapely.ops import transform as stf
    keep = set((OUT / "fires_kept.txt").read_text().split())
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    to4326 = Transformer.from_crs(5070, 4326, always_xy=True).transform
    out = OUT / "birds_full.jsonl"
    done = {(r["fire_id"], r["geom"], r["year"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = []
    for f in json.loads((OUT / "fires.geojson").read_text())["features"]:
        p = f["properties"]
        if p["fire_id"] not in keep:
            continue
        g = shape(f["geometry"])
        gm = stf(to5070, g)
        geoms = {"inside": g, "buf2": stf(to4326, gm.buffer(2000).simplify(200)), "buf10": stf(to4326, gm.buffer(10000).simplify(500))}
        for name, geom in geoms.items():
            w = wkt(geom)
            for yy in windows(int(p["year"])):
                if (p["fire_id"], name, yy) not in done:
                    jobs.append((p["fire_id"], name, yy, w))
    print("queries:", len(jobs), flush=True)

    def q(job):
        fid, name, yy, w = job
        params = {"datasetKey": "4fa7b334-ce0d-4e88-aaae-2e0c138d049e", "taxonKey": 212, "geometry": w, "year": yy, "month": os.environ.get("BIRD_MONTHS", "5,7"),
                  "limit": 0, "facet": "speciesKey", "facetLimit": 3000}
        for k in range(10):
            try:
                time.sleep(0.4)
                d = gbif_search(params, tries=1)
                break
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code == 400:  # GBIF didn't accept the polygon, so I just send the convex hull
                    params["geometry"] = swkt.dumps(polygon.orient(swkt.loads(w).convex_hull, 1.0), rounding_precision=4)
                    print("convex hull used:", fid, name, yy, flush=True)
                time.sleep(1 if code == 400 else 15 * (k + 1))
        else:
            raise RuntimeError(f"failed {fid} {name} {yy}")
        sp = {c["name"]: c["count"] for c in (d["facets"][0]["counts"] if d.get("facets") else [])}
        return {"fire_id": fid, "geom": name, "year": yy, "all": d["count"], "species": sp}

    with ThreadPoolExecutor(max_workers=2) as pool, open(out, "a") as fh:
        for n, r in enumerate(pool.map(q, jobs), 1):
            fh.write(json.dumps(r) + "\n")
            if n % 200 == 0:
                fh.flush()
                print(n, "of", len(jobs), flush=True)


def confirm_evaluable():
    fy = {f["properties"]["fire_id"]: int(f["properties"]["year"]) for f in json.loads((OUT / "fires.geojson").read_text())["features"]}
    rows = [json.loads(l) for l in (OUT / "birds_full.jsonl").read_text().splitlines()]
    b = pd.DataFrame([{k: r[k] for k in ("fire_id", "geom", "year", "all")} for r in rows]).drop_duplicates(["fire_id", "geom", "year"])
    b["when"] = ["before" if y < fy[f] else "after" for f, y in zip(b.fire_id, b.year)]
    w = b.pivot_table(index=["fire_id", "when"], columns="geom", values="all", aggfunc="sum").reset_index()
    w["ring"] = w.buf10 - w.buf2
    c = w.pivot_table(index="fire_id", columns="when", values=["inside", "ring"])
    ok = c.min(axis=1) >= 100
    (OUT / "fires_evaluable.txt").write_text("\n".join(c.index[ok]))
    print(f"kept fires with counts {len(c)}, evaluable {int(ok.sum())}")

if __name__ == "__main__":
    {"fires": fires, "cbi": cbi, "severity": severity, "birds": birds,
     "exclude": confirm_exclude, "confirm_birds": confirm_birds, "evaluable": confirm_evaluable}[sys.argv[1]]()
