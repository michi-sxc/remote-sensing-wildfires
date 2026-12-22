"""The bird analysis: H3/H4, the 2020-2022 confirmation, R2 checks, leave-one-fire-out prediction,
Fontaine & Kennedy, and the phylogeny regression. subcommands are in the dict at the bottom."""
import html
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from api import catalog, gbif_match, gbif_search, landsat_items, opentree
from build import nbr_stack, utm, wkt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "data" / "processed" / "fire_pilot"
CONF = ROOT / "data" / "processed" / "fire_confirm"
H3_OUT = ROOT / "data" / "processed" / "fire_h3h4"
CONF_OUT = Path(os.environ.get("CONFIRM_OUT") or CONF)  # lets us point confirm at a separate folder (e.g. June-July only)
PRED_OUT = ROOT / "data" / "processed" / "fire_predict"
LIT_OUT = ROOT / "data" / "processed" / "fire_lit"
R1_OUT = ROOT / "data" / "processed" / "fire_r1"


# H3 + H4, the two main bird results. the rest of the file mostly pokes at them.
OPEN = [2490935, 2490936, 5231459, 5230861, 5229743]
CANOPY = [2484591, 9581157, 2484879, 6092651, 2482800]
WOOD = [2477774, 9543753, 9192501]
WATER = [9761484, 5232437, 9537647, 2481798, 2475472]
H3_RNG = np.random.default_rng(3434)


def windows(y):
    return [*range(y - 4, y), *range(y + 1, min(y + 5, 2025) + 1)]


def cell_of(p):
    return f"{int(np.floor(p['latitude']))}_{int(np.floor(p['longitude']))}"


def fires():
    H3_OUT.mkdir(exist_ok=True)
    po = pd.read_csv(PILOT / "pilot_overlaps.csv")
    clean = set(po.fire_id[(po.reburn_after <= 0.2) & (po.burned_before <= 0.2) & (po.ring_burned <= 0.2)])
    pe = set((PILOT / "fires_evaluable.txt").read_text().split()) & clean
    ce = set((CONF / "fires_evaluable.txt").read_text().split())
    feats = [dict(f, src="pilot") for f in json.loads((PILOT / "fires.geojson").read_text())["features"] if f["properties"]["fire_id"] in pe]
    feats += [dict(f, src="confirm") for f in json.loads((CONF / "fires.geojson").read_text())["features"] if f["properties"]["fire_id"] in ce]
    for f in feats:
        f["properties"]["src"] = f.pop("src")
    (H3_OUT / "fires.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print("fires:", len(feats), pd.Series([f["properties"]["src"] for f in feats]).value_counts().to_dict())


def records():
    from shapely.geometry import shape
    fc = json.loads((H3_OUT / "fires.geojson").read_text())
    out = H3_OUT / "records.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            if r.get("_done"):
                done.add((r["fire_id"], r["year"]))
    jobs = [(f["properties"]["fire_id"], yy, wkt(shape(f["geometry"]))) for f in fc["features"]
            for yy in windows(int(f["properties"]["year"])) if (f["properties"]["fire_id"], yy) not in done]
    print("fire-years to fetch:", len(jobs), flush=True)

    def one(job):
        fid, yy, w = job
        rows, off = [], 0
        while True:
            params = {"datasetKey": "4fa7b334-ce0d-4e88-aaae-2e0c138d049e", "taxonKey": 212, "geometry": w, "year": yy, "month": "5,7",
                      "limit": 300, "offset": off}
            for k in range(10):
                try:
                    time.sleep(0.3)
                    d = gbif_search(params, tries=1)
                    break
                except Exception:
                    time.sleep(15 * (k + 1))
            else:
                raise RuntimeError(f"failed {fid} {yy}")
            for r in d["results"]:
                if r.get("speciesKey") and r.get("eventID"):
                    rows.append({"fire_id": fid, "year": yy, "event": r["eventID"], "sp": r["speciesKey"],
                                 "lat": r.get("decimalLatitude"), "lon": r.get("decimalLongitude")})
            off += len(d["results"])
            if d.get("endOfRecords", True) or not d["results"]:
                return rows + [{"fire_id": fid, "year": yy, "_done": True}]

    with ThreadPoolExecutor(max_workers=2) as pool, open(out, "a") as fh:
        for n, rows in enumerate(pool.map(one, jobs), 1):
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
            if n % 50 == 0:
                fh.flush()
                print(n, "of", len(jobs), flush=True)


def severity():
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import transform as stf
    cat = catalog()
    sdir = H3_OUT / "rdnbr"
    sdir.mkdir(exist_ok=True)
    fc = json.loads((H3_OUT / "fires.geojson").read_text())

    def one(f):
        p = f["properties"]
        dest = sdir / f"{p['fire_id']}.npz"
        if dest.exists():
            return
        g = shape(f["geometry"])
        c = g.centroid
        epsg = utm(c.x, c.y)
        b = stf(Transformer.from_crs(4326, epsg, always_xy=True).transform, g).buffer(500).bounds
        tf = from_origin(np.floor(b[0] / 90) * 90, np.ceil(b[3] / 90) * 90, 90, 90)
        w, h = int((b[2] - tf.c) / 90) + 1, int((tf.f - b[1]) / 90) + 1
        y = int(p["year"])
        bbox = list(g.buffer(0.01).bounds)
        pre = nbr_stack(landsat_items(cat, bbox, y - 1), f"EPSG:{epsg}", tf, w, h)
        post = nbr_stack(landsat_items(cat, bbox, y + 1), f"EPSG:{epsg}", tf, w, h)
        with np.errstate(all="ignore"):
            rd = 1000 * (pre - post) / np.sqrt(np.maximum(np.abs(pre), 0.001))
        np.savez_compressed(dest, rdnbr=rd.astype(np.float32), tf=np.array(tf)[:6], epsg=np.array(epsg))
        print(p["fire_id"], "valid share", round(float(np.isfinite(rd).mean()), 2), flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one, fc["features"]))


def checklists():
    from pyproj import Transformer
    props = {f["properties"]["fire_id"]: f["properties"] for f in json.loads((H3_OUT / "fires.geojson").read_text())["features"]}
    r = pd.DataFrame([x for x in map(json.loads, (H3_OUT / "records.jsonl").read_text().splitlines()) if not x.get("_done")])
    r = r.dropna(subset=["lat", "lon"])
    g = r.groupby(["fire_id", "event"])
    c = g.agg(year=("year", "first"), lat=("lat", "first"), lon=("lon", "first"), richness=("sp", "nunique")).reset_index()
    sp = g.sp.apply(set)
    c["open"] = [int(bool(s & set(OPEN))) for s in sp]
    c["canopy"] = [int(bool(s & set(CANOPY))) for s in sp]
    c["rdnbr"] = np.nan
    for fid, k in c.groupby("fire_id"):
        z = np.load(H3_OUT / "rdnbr" / f"{fid}.npz")
        a, (t0, t1, t2, t3, t4, t5) = z["rdnbr"], z["tf"]
        x, y = Transformer.from_crs(4326, int(z["epsg"]), always_xy=True).transform(k.lon.to_numpy(), k.lat.to_numpy())
        col, row = np.floor((x - t2) / t0).astype(int), np.floor((y - t5) / t4).astype(int)
        ok = (row >= 0) & (row < a.shape[0]) & (col >= 0) & (col < a.shape[1])
        v = np.full(len(k), np.nan)
        v[ok] = a[row[ok], col[ok]]
        c.loc[k.index, "rdnbr"] = v
    c["fire_year"] = c.fire_id.map(lambda f: int(props[f]["year"]))
    c["period"] = np.where(c.year < c.fire_year, "before", "after")
    c["sev"] = pd.cut(c.rdnbr, [-np.inf, 316, 640, np.inf], labels=["low", "moderate", "high"], right=False)
    c["cell"] = c.fire_id.map(lambda f: cell_of(props[f]))
    c.to_csv(H3_OUT / "checklists.csv", index=False)
    print("checklists", len(c), "with severity", int(c.rdnbr.notna().sum()), "| by period", c.period.value_counts().to_dict())


def fit3(c, outcome):
    import statsmodels.api as sm
    d = c.dropna(subset=["sev"]).copy()
    d["fp"] = d.fire_id + "_" + d.period
    var = d.groupby("fp")[outcome].transform(lambda s: s.nunique())
    d = d[var > 1]  # drop fire-periods with no variation in y (otherwise logit blows up)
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


def test3():
    c = pd.read_csv(H3_OUT / "checklists.csv")
    c = c[c.richness >= 1]
    both = c.dropna(subset=["sev"]).groupby("fire_id").period.nunique()
    nf = int((both == 2).sum())
    nh = int(((c.period == "after") & (c.sev == "high")).sum())
    print(f"H3 sample: fires with checklists in both periods {nf}; after-fire checklists in high-severity pixels {nh}")
    print("   checklists by period and class:", c.groupby(["period", "sev"]).size().to_dict())
    sample_ok = nf >= 30 and nh >= 200
    if not sample_ok:
        print("   SAMPLE RULE: inconclusive")
    pl = c[c.period == "before"].copy()
    pl["period"] = np.where(pl.year >= pl.fire_year - 2, "after", "before")
    for outcome, sign in (("open", +1), ("canopy", -1)):
        r, n, f = fit3(c, outcome)
        p, pn, pf = fit3(pl, outcome)
        hi, ph = r["high_after"], p["high_after"]
        gate = not ((ph[1] > 0) if sign > 0 else (ph[2] < 0))
        passed = (hi[1] > 0) if sign > 0 else (hi[2] < 0)
        verdict = "inconclusive (sample)" if not sample_ok else ("inconclusive (V3 placebo)" if not gate else ("supported" if passed else "not supported"))
        print(f"\nH3 {outcome}: checklists {n}, fires {f}")
        for k in ("high_after", "moderate_after", "high", "moderate", "log_rich"):
            print(f"   {k:15s} {r[k][0]:+.3f} (95% {r[k][1]:+.3f} to {r[k][2]:+.3f})")
        print(f"   V3 placebo high_after {ph[0]:+.3f} (95% {ph[1]:+.3f} to {ph[2]:+.3f}), checklists {pn} -> {'ok' if gate else 'FAILS'}")
        print(f"   -> {verdict}")


def h4_counts():
    rows = []
    for src, d in (("pilot", PILOT), ("confirm", CONF)):
        for l in (d / "birds_full.jsonl").read_text().splitlines():
            r = json.loads(l)
            rows.append((r["fire_id"], r["geom"], r["year"], r["all"], r["species"]))
    return rows


def species_deltas(rows, props, keys):
    acc = {}
    for fid, geom, yr, alln, sp in rows:
        if fid not in props:
            continue
        when = "b" if yr < int(props[fid]["year"]) else "a"
        a = acc.setdefault(fid, {})
        sign = {"inside": ("in", 1), "buf10": ("ring", 1), "buf2": ("ring", -1)}[geom]
        a[(sign[0], when, "all")] = a.get((sign[0], when, "all"), 0) + sign[1] * alln
        for k in keys:
            v = sp.get(str(k), 0)
            if v:
                a[(sign[0], when, k)] = a.get((sign[0], when, k), 0) + sign[1] * v
    out = {}
    for fid, a in acc.items():
        rec = {}
        for k in keys:
            s = {(wh, t): a.get((wh, t, k), 0) for wh in ("in", "ring") for t in ("b", "a")}
            if s[("in", "b")] < 5 or s[("ring", "b")] < 5:
                continue
            ls = {(wh, t): np.log((s[(wh, t)] + 0.5) / (a.get((wh, t, "all"), 0) - s[(wh, t)] + 0.5)) for wh in ("in", "ring") for t in ("b", "a")}
            rec[k] = (ls[("in", "a")] - ls[("in", "b")]) - (ls[("ring", "a")] - ls[("ring", "b")])
        out[fid] = rec
    return pd.DataFrame(out).T


def traits(keys):
    names = pd.read_csv(CONF / "species_names.csv", index_col=0)["name"]
    cw = pd.read_csv(CONF / "avonet_crosswalk.csv").set_index("gbif")["avonet"]
    av = pd.read_excel(ROOT / "data" / "raw" / "avonet" / "AVONET_Supplementary_dataset_1.xlsx", sheet_name="AVONET2_eBird").set_index("Species2")
    t = pd.DataFrame({"name": [names.get(k) for k in keys]}, index=keys)
    t["avonet"] = [cw.get(n, n) for n in t.name]
    return t.join(av[["Habitat", "Habitat.Density", "Trophic.Niche", "Primary.Lifestyle", "Migration"]], on="avonet")


def h4_core(D, t, species):
    species = [k for k in species if k in D.columns]  # species that never qualify at any fire have no column (this crashed once)
    resp = D[species].median(axis=0, skipna=True)
    n = D[species].notna().sum(axis=0)
    keep = n.index[n >= 8]
    return resp[keep], n[keep]


def test4():
    from scipy.stats import kruskal, spearmanr
    props = {f["properties"]["fire_id"]: f["properties"] for f in json.loads((H3_OUT / "fires.geojson").read_text())["features"]}
    rows = h4_counts()
    names = pd.read_csv(CONF / "species_names.csv", index_col=0)["name"]
    excl = set(OPEN + CANOPY + WOOD + WATER)
    keys = [int(k) for k in names.index if int(k) not in excl]
    D = species_deltas(rows, props, keys)
    t = traits(keys)
    resp, n = h4_core(D, t, keys)
    tt = t.loc[resp.index]
    ok = tt["Habitat.Density"].notna()
    rho = spearmanr(resp[ok], tt.loc[ok, "Habitat.Density"])[0]
    cells = pd.Series({f: cell_of(props[f]) for f in D.index})
    uc = cells.unique()
    idx = {u: cells.index[cells == u].tolist() for u in uc}
    bs = []
    for _ in range(2000):
        pick = [f for u in H3_RNG.choice(uc, len(uc)) for f in idx[u]]
        Db = D.loc[pick, resp.index]
        rb = Db.median(axis=0, skipna=True)
        good = rb.notna() & ok
        bs.append(spearmanr(rb[good], tt.loc[good[good].index, "Habitat.Density"])[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    print(f"H4: species {int(ok.sum())} (of {len(keys)} candidates; at least 8 fires each), fires {len(D)}")
    print(f"   Spearman species response vs Habitat.Density {rho:+.3f} (95% {lo:+.3f} to {hi:+.3f}) -> {'PASS' if lo > 0 else 'FAIL'}")
    print("   median response by Habitat.Density:", resp.groupby(tt["Habitat.Density"]).median().round(3).to_dict(),
          "| species per class", tt["Habitat.Density"].value_counts().sort_index().to_dict())
    for col in ("Trophic.Niche", "Primary.Lifestyle", "Migration"):
        grp = {k: v.to_numpy() for k, v in resp.groupby(tt[col]) if len(v) >= 5}
        if len(grp) >= 2:
            stat, p = kruskal(*grp.values())
            print(f"   {col}: Kruskal-Wallis p = {p:.3f}; medians", {k: round(float(np.median(v)), 3) for k, v in grp.items()})
    nw = ok & ~tt.Habitat.isin(["Wetland", "Marine"])
    print(f"   without wetland and marine species ({int(nw.sum())}): Spearman {spearmanr(resp[nw], tt.loc[nw, 'Habitat.Density'])[0]:+.3f}")
    s = pd.DataFrame({"name": tt.name, "response": resp, "fires": n, "density": tt["Habitat.Density"], "habitat": tt.Habitat}).sort_values("response")
    s.to_csv(H3_OUT / "h4_species.csv")
    print("   strongest declines:", "; ".join(f"{r['name']} {r.response:+.2f}" for _, r in s.head(8).iterrows()))
    print("   strongest increases:", "; ".join(f"{r['name']} {r.response:+.2f}" for _, r in s.tail(8).iloc[::-1].iterrows()))


def h3_selftest():
    from scipy.stats import spearmanr
    rows = []
    for f in range(60):
        cell = f"c{f // 2}"
        for period in ("before", "after"):
            for _ in range(150):
                sev = H3_RNG.choice(["low", "moderate", "high"])
                rich = int(H3_RNG.integers(5, 40))
                lin = -1.5 + 0.03 * rich + (0.5 if sev == "high" else 0) + (1.0 if (sev == "high" and period == "after") else 0) + (0.3 if period == "after" else 0)
                rows.append({"fire_id": f"F{f}", "period": period, "sev": sev, "richness": rich, "cell": cell,
                             "open": int(H3_RNG.random() < 1 / (1 + np.exp(-lin))), "canopy": int(H3_RNG.random() < 0.3)})
    r, n, nf = fit3(pd.DataFrame(rows), "open")
    print(f"H3 self-test: planted high_after +1.0 -> estimated {r['high_after'][0]:+.2f} (95% {r['high_after'][1]:+.2f} to {r['high_after'][2]:+.2f}); "
          f"moderate_after (planted 0) {r['moderate_after'][0]:+.2f}; checklists {n}, fires {nf}")
    dens = H3_RNG.integers(1, 4, 120)
    D = pd.DataFrame({k: 0.3 * (dens[k] - 2) + H3_RNG.normal(0, 0.5, 40) for k in range(120)})
    resp, _ = h4_core(D, None, list(range(120)))
    print(f"H4 self-test: planted positive -> Spearman {spearmanr(resp, dens)[0]:+.2f} over {len(resp)} species")


# the 2020-2022 confirmation, out of sample on purpose
CONFIRM_GROUPS = {
    "canopy": [2484591, 9581157, 2484879, 6092651, 2482800],
    "open": [2490935, 2490936, 5231459, 5230861, 5229743],
    "woodpecker": [2477774, 9543753, 9192501],
    "water": [9761484, 5232437, 9537647, 2481798, 2475472],
}
CONFIRM_NAMES = {2484591: "GCKI", 9581157: "BRCR", 2484879: "RBNU", 6092651: "TOWA", 2482800: "HAFL", 2490935: "MOBL", 2490936: "WEBL",
                 5231459: "HOWR", 5230861: "LAZB", 5229743: "OSFL", 2477774: "BBWO", 9543753: "ATTW", 9192501: "HAWO"}
CONFIRM_RNG = np.random.default_rng(20201)
CONFIRM_EPS = 0.5


def confirm_load():
    fires = {f["properties"]["fire_id"]: f["properties"] for f in json.loads((CONF_OUT / "fires.geojson").read_text())["features"]}
    rows = []
    for r in map(json.loads, (CONF_OUT / "birds_full.jsonl").read_text().splitlines()):
        rec = {"fire_id": r["fire_id"], "geom": r["geom"], "year": r["year"], "all": r["all"]}
        for g, keys in CONFIRM_GROUPS.items():
            rec[g] = sum(r["species"].get(str(k), 0) for k in keys)
        for k, n in CONFIRM_NAMES.items():
            rec[n] = r["species"].get(str(k), 0)
        rows.append(rec)
    b = pd.DataFrame(rows).drop_duplicates(["fire_id", "geom", "year"])
    b["ref"] = b["all"] - b.canopy - b.open - b.woodpecker
    return fires, b


def confirm_cells(b, fires, split):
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


def confirm_delta(c, g, ref="ref"):
    ls = {}
    for wh in ("in", "ring"):
        for t in ("before", "after"):
            ls[(wh, t)] = np.log((c[(g, wh, t)].astype(float) + CONFIRM_EPS) / (c[(ref, wh, t)].astype(float) + CONFIRM_EPS))
    return (ls[("in", "after")] - ls[("in", "before")]) - (ls[("ring", "after")] - ls[("ring", "before")])


def confirm_enough(c, var, n):
    return (c[(var, "in", "before")] >= n) & (c[(var, "in", "after")] >= n) & (c[(var, "ring", "before")] >= n) & (c[(var, "ring", "after")] >= n)


def confirm_cluster_ci(v, fires, n=2000):
    v = pd.Series(v).dropna()
    cl = pd.Series({f: f"{int(np.floor(fires[f]['latitude']))}_{int(np.floor(fires[f]['longitude']))}" for f in v.index})
    ug = cl.unique()
    idx = {u: np.where(cl.to_numpy() == u)[0] for u in ug}
    arr = v.to_numpy()
    bs = [np.median(arr[np.concatenate([idx[u] for u in CONFIRM_RNG.choice(ug, len(ug))])]) for _ in range(n)]
    return float(np.median(arr)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v), len(ug)


def confirm_fmt(t):
    m, lo, hi, n, k = t
    return f"{m:+.3f} (95% {lo:+.3f} to {hi:+.3f}), fires {n}, clusters {k}"


def confirm():
    fires, b = confirm_load()
    excl = pd.read_csv(CONF_OUT / "exclusions.csv")
    print(f"fires listed {len(excl)}; excluded by overlap rules {int((~excl.kept).sum())}; kept {int(excl.kept.sum())}")
    full = confirm_cells(b, fires, lambda y, fy: "before" if y < fy else "after")
    full = full.loc[full.index.intersection(excl.fire_id[excl.kept])]  # make sure we only keep non-overlapping fires
    ev = full[confirm_enough(full, "all", 100)]
    print(f"evaluable fires (>= 100 records per cell): {len(ev)} of {len(full)} kept fires with counts")
    if len(ev) < 30:
        print("SAMPLE RULE: fewer than 30 evaluable fires -> confirmation INCONCLUSIVE")

    can_ok = (ev[("canopy", "in", "before")] >= 5) & (ev[("canopy", "ring", "before")] >= 5)
    d_open = confirm_delta(ev, "open")
    d_can = confirm_delta(ev[can_ok], "canopy")
    r_open, r_can = confirm_cluster_ci(d_open, fires), confirm_cluster_ci(d_can, fires)
    open_pass, can_pass = r_open[1] > 0, r_can[2] < 0
    print(f"\nH1 open:   {confirm_fmt(r_open)} -> {'pass' if open_pass else 'fail'}")
    print(f"H1 canopy: {confirm_fmt(r_can)} -> {'pass' if can_pass else 'fail'}")

    # V1 pre-fire placebo on the evaluable fires
    pl = confirm_cells(b, fires, lambda y, fy: "before" if y in (fy - 4, fy - 3) else ("after" if y in (fy - 2, fy - 1) else None))
    pl = pl[confirm_enough(pl, "all", 50)]
    plo = pl.loc[pl.index.intersection(ev.index)]
    v1_open = confirm_cluster_ci(confirm_delta(plo, "open"), fires)
    plc = pl.loc[pl.index.intersection(d_can.index)]
    v1_can = confirm_cluster_ci(confirm_delta(plc, "canopy"), fires) if len(plc) >= 3 else (np.nan, np.nan, np.nan, len(plc), 0)
    v1_open_ok = not (v1_open[1] > 0)
    v1_can_ok = not (v1_can[2] < 0)
    print(f"\nV1 placebo open:   {confirm_fmt(v1_open)} -> {'ok' if v1_open_ok else 'FAILS (pre-trend in the effect direction)'}")
    print(f"V1 placebo canopy: {confirm_fmt(v1_can)} -> {'ok' if v1_can_ok else 'FAILS (pre-trend in the effect direction)'}")

    # V2 waterbird control
    w_ok = (ev[("water", "in", "before")] >= 5) & (ev[("water", "ring", "before")] >= 5)
    if w_ok.sum() >= 15:
        v2 = confirm_cluster_ci(confirm_delta(ev[w_ok], "water"), fires)
        v2_ok = v2[1] <= 0 <= v2[2]
        print(f"V2 waterbirds:     {confirm_fmt(v2)} -> {'ok' if v2_ok else 'FAILS (control moved)'}")
    else:
        v2_ok = None
        print(f"V2 waterbirds: only {int(w_ok.sum())} fires with enough waterbird records -> not evaluable, reported only")
        if w_ok.sum() >= 3:
            print(f"   {confirm_fmt(confirm_cluster_ci(confirm_delta(ev[w_ok], 'water'), fires))}")

    gates = v1_open_ok and v1_can_ok and (v2_ok is not False)
    if len(ev) < 30:
        verdict = "INCONCLUSIVE (sample rule)"
    elif open_pass and can_pass and gates:
        verdict = "H1 CONFIRMED"
    elif open_pass and (v1_open_ok and v2_ok is not False):
        verdict = "OPEN-COUNTRY INCREASE CONFIRMED, CANOPY NOT" + ("" if can_pass else "") + ("" if v1_can_ok else " (canopy pre-trend gate failed)")
    elif not gates:
        verdict = "INCONCLUSIVE (validity gate failed)"
    else:
        verdict = "H1 NOT CONFIRMED"
    print(f"\nH1 VERDICT: {verdict}")

    # H2 fire-level dose-response
    sev = pd.read_csv(CONF_OUT / "fire_severity.csv").drop_duplicates("fire_id").set_index("fire_id")
    for name, d in (("open", d_open), ("canopy", d_can)):
        m = pd.concat([d.rename("d"), sev.high_share], axis=1, join="inner").dropna()
        rho = spearmanr(m.d, m.high_share)[0]
        bs = [spearmanr(*m.iloc[CONFIRM_RNG.integers(0, len(m), len(m))][["d", "high_share"]].to_numpy().T)[0] for _ in range(2000)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        ok = lo > 0 if name == "open" else hi < 0
        print(f"H2 {name}: Spearman with high-severity share {rho:+.2f} (95% {lo:+.2f} to {hi:+.2f}), fires {len(m)} -> {'supported' if ok else 'not supported'}")

    # check if canopy drop gets worse in years 3-5 vs 1-2
    early = confirm_cells(b, fires, lambda y, fy: "before" if y < fy else ("after" if fy + 1 <= y <= fy + 2 else None))
    late = confirm_cells(b, fires, lambda y, fy: "before" if y < fy else ("after" if y >= fy + 3 else None))
    ids = [f for f in d_can.index if int(fires[f]["year"]) <= 2021 and f in late.index and f in early.index]
    diff = confirm_delta(late.loc[ids], "canopy") - confirm_delta(early.loc[ids], "canopy")
    r3 = confirm_cluster_ci(diff, fires)
    print(f"\nH3 canopy, years 3-5 minus years 1-2: {confirm_fmt(r3)} -> {'supported' if r3[2] < 0 else 'not supported'}")

    # extra descriptive numbers
    print("\nreported:")
    print("   pilot-style shares (all records as reference): open", confirm_fmt(confirm_cluster_ci(confirm_delta(ev, "open", "all"), fires)),
          "| canopy", confirm_fmt(confirm_cluster_ci(confirm_delta(ev[can_ok], "canopy", "all"), fires)))
    print("   woodpeckers:", confirm_fmt(confirm_cluster_ci(confirm_delta(ev, "woodpecker"), fires)))
    att = (np.log(ev[("all", "in", "after")] / ev[("all", "in", "before")]) - np.log(ev[("all", "ring", "after")] / ev[("all", "ring", "before")]))
    print("   attention (inside/ring records, after vs before):", confirm_fmt(confirm_cluster_ci(att, fires)))
    print("   species: " + "  ".join(f"{n} {confirm_delta(ev, n).median():+.2f}" for n in CONFIRM_NAMES.values()))
    print("   evaluable fires by year:", pd.Series([int(fires[f]["year"]) for f in ev.index]).value_counts().sort_index().to_dict())
    pd.DataFrame({"open": d_open, "canopy": d_can}).to_csv(CONF_OUT / "confirm_deltas.csv")


# R2 stats checks (S1-S6)
TERMS = ["moderate", "high", "moderate_after", "high_after", "log_rich"]


def r2_design(c, outcome):
    d = c.dropna(subset=["sev"]).copy()
    d["fp"] = d.fire_id + "_" + d.period
    d = d[d.groupby("fp")[outcome].transform("nunique") > 1]
    after = (d.period == "after").astype(float)
    X = pd.DataFrame({"moderate": (d.sev == "moderate").astype(float), "high": (d.sev == "high").astype(float)}, index=d.index)
    X["moderate_after"], X["high_after"] = X.moderate * after, X.high * after
    X["log_rich"] = np.log(d.richness.astype(float))
    return d, X


def r2_checklists():
    c = pd.read_csv(H3_OUT / "checklists.csv")
    return c[c.richness >= 1].reset_index(drop=True)


def _group_ll(X, y, b):
    # exact conditional logit log-likelihood in log space, with a DP. statsmodels' ConditionalLogit hits
    # python's recursion limit on big fire-periods, and linear space underflowed.
    if y.sum() > len(y) / 2:  # flip y if more than half are 1s so the DP loop is shorter
        X, y = -X, 1 - y
    k = int(y.sum())
    xb = X @ b
    le = np.full(k + 1, -np.inf)
    le[0] = 0.0
    R = np.zeros((k + 1, X.shape[1]))
    for i in range(len(y)):
        new = np.logaddexp(le[1:], xb[i] + le[:-1])
        with np.errstate(invalid="ignore"):
            a = np.exp(le[1:] - new)  # weight of paths not using item i
        a = np.where(np.isfinite(new), np.nan_to_num(a, nan=1.0), 1.0)[:, None]
        R[1:] = a * R[1:] + (1 - a) * (X[i] + R[:-1])
        le[1:] = new
    on = y == 1
    return xb[on].sum() - le[k], X[on].sum(0) - R[k]


def clogit(X, y, groups):
    from scipy.optimize import minimize
    parts = [(X[groups == g], y[groups == g]) for g in np.unique(groups)]

    n = len(y)

    def f(b):  # scale by N so BFGS doesn't stop early on ~33k rows
        ll, gr = 0.0, np.zeros(len(b))
        for Xg, yg in parts:
            a, g = _group_ll(Xg, yg, b)
            ll, gr = ll + a, gr + g
        return -ll / n, -gr / n

    res = minimize(f, np.zeros(X.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 500})
    if np.abs(res.jac).max() > 1e-5:  # check grad norm directly since BFGS throws precision warnings even when converged
        raise RuntimeError(f"conditional logit did not converge: {res.message}, max gradient {np.abs(res.jac).max():.2e}")
    return res.x


_W = {}


def _init(Xa, ya, fpc, rows):
    _W.update(Xa=Xa, ya=ya, fpc=fpc, rows=rows)


def _draw(pick):
    Xa, ya, fpc, rows = _W["Xa"], _W["ya"], _W["fpc"], _W["rows"]
    ii = np.concatenate([rows[u] for u in pick])
    grp = np.concatenate([fpc[rows[u]] * 1000 + k for k, u in enumerate(pick)])  # keep duplicate sampled cells as separate groups
    y = ya[ii]
    keep = pd.Series(y).groupby(grp).transform("nunique").to_numpy() > 1
    try:
        return clogit(Xa[ii][keep], y[keep], pd.factorize(grp[keep])[0])
    except Exception:
        return np.full(Xa.shape[1], np.nan)


def clogit_selftest():
    # sanity check against statsmodels on small groups
    from statsmodels.discrete.conditional_models import ConditionalLogit
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 3))
    g = np.repeat(np.arange(30), 20)
    y = (rng.random(600) < 1 / (1 + np.exp(-(X @ [0.8, -0.5, 0.0] + rng.normal(size=30)[g])))).astype(float)
    ours = clogit(X, y, g)
    ref = ConditionalLogit(y, X, groups=g).fit(disp=0).params
    print("clogit self-test, ours vs statsmodels:", np.round(ours, 4), np.round(ref, 4), "max diff", float(np.abs(ours - ref).max()))
# also test large groups against plain FE logit (this caught the old underflow bug)
    import statsmodels.api as sm
    G, n = 6, 2000
    X2 = np.column_stack([rng.integers(0, 2, G * n), rng.normal(0, 1.5, G * n) + 3])
    g2 = np.repeat(np.arange(G), n)
    y2 = (rng.random(G * n) < 1 / (1 + np.exp(-(X2 @ [1.0, 1.5] - 4.5 + rng.normal(size=G)[g2])))).astype(float)
    big = clogit(X2, y2, g2)
    fe = sm.GLM(y2, np.column_stack([np.eye(G)[g2], X2]), family=sm.families.Binomial()).fit().params[-2:]
    print("clogit large-group test, ours vs fixed-effects logit:", np.round(big, 3), np.round(fe, 3))
    return float(np.abs(ours - ref).max()) < 1e-3 and float(np.abs(big - fe).max()) < 0.02


def s1(draws=500):
    assert clogit_selftest(), "conditional logit self-test failed"
    c = r2_checklists()
    rng = np.random.default_rng(2026)
    for outcome, sign in (("open", 1), ("canopy", -1)):
        d, X = r2_design(c, outcome)
        Xa, ya, fp = X[TERMS].to_numpy(), d[outcome].to_numpy(float), d.fp.to_numpy().astype(str)
        fpc = pd.factorize(fp)[0]
        t0 = time.time()
        est = clogit(Xa, ya, fpc)
        print(f"{outcome}: point fit {time.time() - t0:.1f} s", flush=True)
        cells = np.arange(d.cell.nunique())
        cc = pd.factorize(d.cell)[0]
        rows = {u: np.flatnonzero(cc == u) for u in cells}
        picks = [rng.choice(cells, len(cells)) for _ in range(draws)]
        with ProcessPoolExecutor(max_workers=12, initializer=_init, initargs=(Xa, ya, fpc, rows)) as pool:
            bs = np.array(list(pool.map(_draw, picks, chunksize=5)))
        failed = int(np.isnan(bs).any(axis=1).sum())
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        print(f"\nS1 {outcome}: checklists {len(d)}, fire-periods {d.fp.nunique()}, cells {len(cells)}, draws {len(bs)} (failed {failed})")
        for k, t in enumerate(TERMS):
            print(f"   {t:15s} {est[k]:+.3f} (95% {lo[k]:+.3f} to {hi[k]:+.3f})")
        k = TERMS.index("high_after")
        holds = (sign * est[k] > 0) and (lo[k] > 0 if sign > 0 else hi[k] < 0)
        print(f"   -> high x after {'HOLDS' if holds else 'DOES NOT HOLD'} (odds x{np.exp(est[k]):.2f}, 95% x{np.exp(lo[k]):.2f} to x{np.exp(hi[k]):.2f})")


def deltas_with_var(rows, props, keys):
    acc = {}
    for fid, geom, yr, alln, sp in rows:
        if fid not in props:
            continue
        when = "b" if yr < int(props[fid]["year"]) else "a"
        a = acc.setdefault(fid, {})
        where, sgn = {"inside": ("in", 1), "buf10": ("ring", 1), "buf2": ("ring", -1)}[geom]
        a[(where, when, "all")] = a.get((where, when, "all"), 0) + sgn * alln
        for k in keys:
            v = sp.get(str(k), 0)
            if v:
                a[(where, when, k)] = a.get((where, when, k), 0) + sgn * v
    D, V = {}, {}
    for fid, a in acc.items():
        d, v = {}, {}
        for k in keys:
            s = {(wh, t): a.get((wh, t, k), 0) for wh in ("in", "ring") for t in ("b", "a")}
            if s[("in", "b")] < 5 or s[("ring", "b")] < 5:
                continue
            rest = {q: a.get((q[0], q[1], "all"), 0) - s[q] for q in s}
            ls = {q: np.log((s[q] + 0.5) / (rest[q] + 0.5)) for q in s}
            d[k] = (ls[("in", "a")] - ls[("in", "b")]) - (ls[("ring", "a")] - ls[("ring", "b")])
            v[k] = sum(1 / (s[q] + 0.5) + 1 / (rest[q] + 0.5) for q in s)
        D[fid], V[fid] = d, v
    return pd.DataFrame(D).T, pd.DataFrame(V).T


def re_mean(y, v):
    # DerSimonian-Laird random effects mean
    w = 1 / v
    ybar = (w * y).sum() / w.sum()
    q = (w * (y - ybar) ** 2).sum()
    tau2 = max(0.0, (q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if len(y) > 1 else 0.0
    ws = 1 / (v + tau2)
    return (ws * y).sum() / ws.sum(), np.sqrt(1 / ws.sum())


def meta_slope(mu, se, x):
    # meta-regression of species mean on habitat density
    X = np.column_stack([np.ones_like(x), x])
    W = np.diag(1 / se ** 2)
    P = np.linalg.inv(X.T @ W @ X)
    b = P @ X.T @ W @ mu
    qe = ((mu - X @ b) ** 2 / se ** 2).sum()
    trw = np.trace(W) - np.trace(W @ X @ P @ X.T @ W)
    tau2 = max(0.0, (qe - (len(mu) - 2)) / trw)
    W2 = np.diag(1 / (se ** 2 + tau2))
    return float((np.linalg.inv(X.T @ W2 @ X) @ X.T @ W2 @ mu)[1]), tau2


def species_means(D, V, species):
    mu, se = {}, {}
    for k in species:
        ok = D[k].notna() & V[k].notna() if k in D else pd.Series(False)
        if ok.sum() >= 2:
            mu[k], se[k] = re_mean(D.loc[ok, k].to_numpy(float), V.loc[ok, k].to_numpy(float))
    return pd.Series(mu), pd.Series(se)


def s2():
    props = {f["properties"]["fire_id"]: f["properties"] for f in json.loads((H3_OUT / "fires.geojson").read_text())["features"]}
    names = pd.read_csv(CONF / "species_names.csv", index_col=0)["name"]
    excl = set(OPEN + CANOPY + WOOD + WATER)
    keys = [int(k) for k in names.index if int(k) not in excl]
    D, V = deltas_with_var(h4_counts(), props, keys)
    t = traits(keys)
    resp, n = h4_core(D, t, keys)  # stick to the H4 species set (>= 8 fires)
    sp = [k for k in resp.index if pd.notna(t.loc[k, "Habitat.Density"])]
    x = t.loc[sp, "Habitat.Density"].astype(float)
    mu, se = species_means(D, V, sp)
    slope, tau2 = meta_slope(mu.to_numpy(), se.to_numpy(), x.loc[mu.index].to_numpy())
    rng = np.random.default_rng(2026)
    cells = pd.Series({f: cell_of(props[f]) for f in D.index})
    uc = cells.unique()
    idx = {u: cells.index[cells == u].tolist() for u in uc}
    bs = []
    for _ in range(2000):
        pick = [f for u in rng.choice(uc, len(uc)) for f in idx[u]]
        Db, Vb = D.loc[pick].reset_index(drop=True), V.loc[pick].reset_index(drop=True)
        m, s = species_means(Db, Vb, sp)
        bs.append(meta_slope(m.to_numpy(), s.to_numpy(), x.loc[m.index].to_numpy())[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    from scipy.stats import spearmanr
    print(f"S2: species {len(mu)}, fires {len(D)}; between-species tau^2 {tau2:.4f}")
    print(f"   weighted slope of species response on Habitat.Density (1 dense - 3 open): {slope:+.3f} (95% {lo:+.3f} to {hi:+.3f})")
    print(f"   Spearman of random-effects means vs density {spearmanr(mu, x.loc[mu.index])[0]:+.3f} (H4 used medians: +0.398)")
    print(f"   species means by density class:", mu.groupby(x.loc[mu.index]).median().round(3).to_dict())
    print(f"   -> {'HOLDS' if slope > 0 and lo > 0 else 'DOES NOT HOLD'}")
    pd.DataFrame({"name": t.loc[mu.index, "name"], "re_mean": mu, "se": se, "density": x.loc[mu.index], "median_H4": resp.loc[mu.index]}).to_csv(R1_OUT.parent / "fire_h3h4" / "s2_species.csv")


def s3():
    from scipy.stats import norm
    tests = [  # H2 uses the fixed 660 threshold values here
        ("H1 open", 0.342, 0.186, 0.573, "confirm"),
        ("H1 canopy", -0.239, -0.518, -0.092, "confirm"),
        ("H2 open", 0.422, 0.155, 0.646, "checks.h2fixed"),
        ("H2 canopy", -0.244, -0.547, 0.123, "checks.h2fixed"),
        ("H3 open", 1.032, 0.616, 1.448, "test3"),
        ("H3 canopy", -0.459, -0.676, -0.243, "test3"),
        ("H4", 0.398, 0.122, 0.466, "test4"),
    ]
    extra = ("time-deepening (canopy, yrs 3-5 minus 1-2)", 0.134, -0.025, 0.264, "confirm")
    for fam in (tests, tests + [extra]):
        r = pd.DataFrame(fam, columns=["test", "est", "lo", "hi", "source"])
        r["p"] = 2 * norm.sf(np.abs(r.est) / ((r.hi - r.lo) / 3.92))
        order = r.p.sort_values().index
        m = len(r)
        adj = np.maximum.accumulate([min(1.0, (m - i) * r.p[j]) for i, j in enumerate(order)])
        r.loc[order, "p_holm"] = adj
        r["significant_holm"] = r.p_holm < 0.05
        print(f"\nS3, family of {m} tests (p from estimate and 95% interval, normal approximation):")
        print(r[["test", "est", "lo", "hi", "p", "p_holm", "significant_holm"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def s4():
    import statsmodels.api as sm
    from scipy.special import expit
    print("S4 odds ratios (exp of log-odds effects):")
    for name, e, lo, hi in (("H1 open-country share, inside vs ring, after vs before", 0.342, 0.186, 0.573),
                            ("H1 canopy share", -0.239, -0.518, -0.092),
                            ("H3 open-country at high severity after fire", 1.032, 0.616, 1.448),
                            ("H3 canopy at high severity after fire", -0.459, -0.676, -0.243)):
        print(f"   {name}: x{np.exp(e):.2f} (95% x{np.exp(lo):.2f} to x{np.exp(hi):.2f}), {100 * (np.exp(e) - 1):+.0f}% odds")
    c = r2_checklists()
    for outcome in ("open", "canopy"):
        d, X = r2_design(c, outcome)
        fe = pd.get_dummies(d.fp, dtype=float)
        m = sm.GLM(d[outcome].astype(float), pd.concat([fe, X], axis=1), family=sm.families.Binomial()).fit()
        lr = np.log(d.richness.median())
        groups = [g for g in fe.columns if g.endswith("_after")]
        ph = expit(np.array([m.params[g] for g in groups]) + m.params["high"] + m.params["high_after"] + m.params["log_rich"] * lr)
        pl = expit(np.array([m.params[g] for g in groups]) + m.params["log_rich"] * lr)
        print(f"   H3 {outcome}: after the fire, at median richness ({d.richness.median():.0f} species), a checklist holds at least one"
              f" {outcome} species with probability {ph.mean():.2f} at high-severity and {pl.mean():.2f} at low-severity locations"
              f" (mean over {len(groups)} fire-periods)")


def s6():
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from affine import Affine
    from scipy.ndimage import label
    from scipy.stats import mannwhitneyu
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stf
    rows = []
    for f in json.loads((H3_OUT / "fires.geojson").read_text())["features"]:
        p = f["properties"]
        z = np.load(H3_OUT / "rdnbr" / f"{p['fire_id']}.npz")
        a, epsg = z["rdnbr"], int(z["epsg"])
        gu = stf(Transformer.from_crs(4326, epsg, always_xy=True).transform, shape(f["geometry"]))
        inside = ~geometry_mask([mapping(gu)], out_shape=a.shape, transform=Affine(*z["tf"]))
        ok = inside & np.isfinite(a)
        high = ok & (a >= 640)
        lab, nlab = label(high, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel())[1:] * 0.81  # 90m pixel = 0.81 ha
        rows.append({"fire_id": p["fire_id"], "set": p["src"], "year": int(p["year"]), "area_ha": ok.sum() * 0.81,
                     "high_share": high.sum() / max(ok.sum(), 1), "median_rdnbr": float(np.median(a[ok])) if ok.any() else np.nan,
                     "aw_patch_ha": float((sizes ** 2).sum() / sizes.sum()) if nlab else 0.0})
    r = pd.DataFrame(rows)
    r.to_csv(H3_OUT / "s6_fire_severity.csv", index=False)
    print("S6 severity by fire set (median [IQR] across fires):")
    for col in ("area_ha", "high_share", "median_rdnbr", "aw_patch_ha"):
        g = {s: r.loc[r.set == s, col] for s in ("pilot", "confirm")}
        q = {s: v.quantile([0.25, 0.5, 0.75]).to_numpy() for s, v in g.items()}
        p = mannwhitneyu(g["pilot"], g["confirm"]).pvalue
        print(f"   {col:13s} pilot (2012-2019, {len(g['pilot'])}) {q['pilot'][1]:.3g} [{q['pilot'][0]:.3g}-{q['pilot'][2]:.3g}]"
              f" | confirmation (2020-2022, {len(g['confirm'])}) {q['confirm'][1]:.3g} [{q['confirm'][0]:.3g}-{q['confirm'][2]:.3g}] | Mann-Whitney p {p:.3g}")


# leave-one-fire-out prediction
PRED_DRAWS = 2000


def predict_data():
    c = pd.read_csv(H3_OUT / "checklists.csv")
    c = c[c.richness >= 1].merge(pd.read_csv(H3_OUT / "checklist_prenbr.csv"), on=["fire_id", "event"], how="left")
    c = c[(c.pre.abs() >= 0.05) & c.sev.notna()].reset_index(drop=True)
    c["since"] = c.year - c.fire_year
    c["log_rich"] = np.log(c.richness.astype(float))
    return c


def logit_share(k, n):
    return np.log((k + 0.5) / (n - k + 0.5))


def predict_design(d, severity, share, since_levels=None):
    X = pd.DataFrame({"const": 1.0, "log_rich": d.log_rich.to_numpy()}, index=d.index)
    levels = sorted(d.since.unique())[1:] if since_levels is None else since_levels
    for s in levels:
        X[f"since_{s}"] = (d.since == s).astype(float)
    if share is not None:
        X["share"] = share
    if severity:
        X["moderate"] = (d.sev == "moderate").astype(float)
        X["high"] = (d.sev == "high").astype(float)
    return X


def fit_predict(train, test, outcome, severity, share_train, share_test):
    import statsmodels.api as sm
    since_levels = sorted(train.since.unique())[1:]
    Xtr = predict_design(train, severity, share_train, since_levels=since_levels)
    Xte = predict_design(test, severity, share_test, since_levels=since_levels).reindex(columns=Xtr.columns, fill_value=0.0)
    m = sm.GLM(train[outcome].astype(float), Xtr, family=sm.families.Binomial()).fit()
    return m.predict(Xte).to_numpy()


def leave_one_fire_out(c, outcome, period, use_share):
    d = c[c.period == period].copy()
    before = c[c.period == "before"]
    pre = before.groupby("fire_id")[outcome].agg(["sum", "count"])
    share_of = logit_share(pre["sum"], pre["count"]) if use_share else None
    d["p_base"], d["p_full"] = np.nan, np.nan
    for fid in d.fire_id.unique():
        tr, te = d[d.fire_id != fid], d[d.fire_id == fid]
        s_tr = s_te = None
        if use_share:
            s_tr = tr.fire_id.map(share_of).fillna(share_of.mean()).to_numpy()
            s_te = np.full(len(te), share_of.get(fid, share_of[share_of.index != fid].mean()))
        d.loc[te.index, "p_base"] = fit_predict(tr, te, outcome, False, s_tr, s_te)
        d.loc[te.index, "p_full"] = fit_predict(tr, te, outcome, True, s_tr, s_te)
    return d


def per_fire(d, outcome):
    rows = []
    for fid, g in d.groupby("fire_id"):
        k = int(g[outcome].sum())
        if len(g) >= 10 and k >= 3 and len(g) - k >= 3:
            a0, a1 = roc_auc_score(g[outcome], g.p_base), roc_auc_score(g[outcome], g.p_full)
            rows.append({"fire_id": fid, "cell": g.cell.iloc[0], "n": len(g), "auc_base": a0, "auc_full": a1, "gain": a1 - a0})
    return pd.DataFrame(rows)


def boot_mean(f, col, rng):
    cells = f.cell.unique()
    by = {u: f.loc[f.cell == u, col].to_numpy() for u in cells}
    bs = [np.mean(np.concatenate([by[u] for u in rng.choice(cells, len(cells))])) for _ in range(PRED_DRAWS)]
    return f[col].mean(), *np.percentile(bs, [2.5, 97.5])


def size_word(g):
    return "negligible" if g < 0.02 else ("small" if g <= 0.05 else "substantial")


def analyse(c, outcome, rng, label=None, placebo=True):
    label = label or outcome
    after = leave_one_fire_out(c, outcome, "after", use_share=True)
    fa = per_fire(after, outcome)
    m, lo, hi = boot_mean(fa, "gain", rng)
    res = {"outcome": label, "fires": len(fa), "checklists": int(fa.n.sum()), "gain": m, "lo": lo, "hi": hi,
           "auc_base": fa.auc_base.mean(), "auc_full": fa.auc_full.mean()}
    ok = after.dropna(subset=["p_base", "p_full"])
    res["pooled_auc_base"] = roc_auc_score(ok[outcome], ok.p_base)
    res["pooled_auc_full"] = roc_auc_score(ok[outcome], ok.p_full)
    res["logloss_skill"] = 1 - log_loss(ok[outcome], ok.p_full) / log_loss(ok[outcome], ok.p_base)
    print(f"{label}: eligible fires {len(fa)} ({int(fa.n.sum())} after-fire checklists); mean within-fire AUC baseline "
          f"{res['auc_base']:.3f}, full {res['auc_full']:.3f}; gain {m:+.4f} (95% {lo:+.4f} to {hi:+.4f}) -> "
          f"{'PREDICTIVE VALUE' if (lo > 0 and m >= 0.02) else 'no predictive value shown'} ({size_word(m)})")
    print(f"   pooled out-of-fold AUC {res['pooled_auc_base']:.3f} -> {res['pooled_auc_full']:.3f}; log-loss skill "
          f"{res['logloss_skill']:+.4f}")
    if placebo:
        before = leave_one_fire_out(c, outcome, "before", use_share=False)
        fb = per_fire(before, outcome)
        both = fa.merge(fb[["fire_id", "gain"]].rename(columns={"gain": "gain_before"}), on="fire_id")
        both["diff"] = both.gain - both.gain_before
        mb, lob, hib = boot_mean(fb, "gain", rng)
        md, lod, hid = boot_mean(both, "diff", rng)
        res.update(placebo_fires=len(fb), placebo_gain=mb, placebo_lo=lob, placebo_hi=hib, both_fires=len(both),
                   diff=md, diff_lo=lod, diff_hi=hid)
        print(f"   placebo (before-fire checklists, future severity): fires {len(fb)}, gain {mb:+.4f} (95% {lob:+.4f} to "
              f"{hib:+.4f})")
        print(f"   after minus before, fires eligible in both ({len(both)}): {md:+.4f} (95% {lod:+.4f} to {hid:+.4f}) -> "
              f"{'from the fire' if lod > 0 else 'not shown to come from the fire'}")
    return res, fa


def predict_selftest():
    c = predict_data()
    rng = np.random.default_rng(8802)
    expit = lambda v: 1 / (1 + np.exp(-v))
    level = dict(zip(c.fire_id.unique(), rng.normal(-1, 0.7, c.fire_id.nunique())))
    verdicts = {}
    for beta in (1.0, 0.0):
        eta = c.fire_id.map(level) + 0.5 * c.log_rich + beta * (c.sev == "high") + beta / 3 * (c.sev == "moderate")
        d = c.copy()
        d["synth"] = (rng.random(len(d)) < expit(eta)).astype(int)
        res, _ = analyse(d, "synth", rng, label=f"self-test beta {beta}", placebo=False)
        verdicts[beta] = res["lo"] > 0 if beta else (res["lo"] <= 0 <= res["hi"] and abs(res["gain"]) < 0.01)
    ok = all(verdicts.values())
    print(f"self-test: beta 1.0 interval above 0 {verdicts[1.0]}; beta 0 interval covers 0 and |mean| < 0.01 {verdicts[0.0]} "
          f"-> {'PASS' if ok else 'FAIL'}")


def predict_run():
    PRED_OUT.mkdir(exist_ok=True)
    c = predict_data()
    rng = np.random.default_rng(8801)
    print(f"checklists {len(c)} (after {int((c.period == 'after').sum())}, before {int((c.period == 'before').sum())}), "
          f"fires {c.fire_id.nunique()}")
    out = []
    for outcome in ("open", "canopy"):
        res, fa = analyse(c, outcome, rng)
        fa.to_csv(PRED_OUT / f"per_fire_{outcome}.csv", index=False)
        out.append(res)
    (PRED_OUT / "results.json").write_text(json.dumps(out, indent=1))


# Fontaine & Kennedy (2012), the literature check: real effects should look similar in their data.
LIT = ROOT / "data" / "raw" / "literature" / "fontaine_kennedy_2012"
LIT_TREATMENTS = ["high", "lowmod", "thin", "thin_burn"]  # Appendix C columns
LIT_FOCAL = {**{k: "open" for k in OPEN}, **{k: "canopy" for k in CANOPY}, **{k: "woodpecker" for k in WOOD}}
LIT_BY_HAND = {"Cordilleran Flycatcher": "Empidonax difficilis", "Common Yellowthroat": "Geothlypis trichas"}
LIT_LEFT_OUT = {"Winter Wren": "Troglodytes pacificus"}  # sensitivity check only
LIT_SEED, LIT_DRAWS, LIT_GATE = 20160, 2000, 20


def table_rows(path):
    raw = path.read_bytes().decode("utf-8", "replace")
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", raw, flags=re.S | re.I):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S | re.I)
        rows.append([(re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", td))).strip(),
                      re.search(r"<(b|strong)[\s>]", td, flags=re.I) is not None) for td in tds])
    return rows


def bird_rows(path, width):
    section = None
    for r in table_rows(path):
        texts = [t for t, _ in r if t]
        if len(texts) == 1 and texts[0].isupper():
            section = texts[0]
        elif section == "BIRDS" and len(r) == width and r[0][0]:
            yield r


def taxa():
    out, section = {}, None
    for r in table_rows(LIT / "appendix-A-taxa.htm"):
        texts = [t for t, _ in r if t]
        if len(texts) == 1 and texts[0].isupper():
            section = texts[0]
        elif len(texts) == 2 and section == "BIRDS":
            out[texts[0].lower()] = texts[1]
    return out


LIT_NUM = r"(-?\d+(?:\.\d+)?)"
LIT_CELL = re.compile(LIT_NUM + r"\s*\(\s*" + LIT_NUM + r"\s*,\s*" + LIT_NUM + r"\s*\)\s*(\d+)")


def effect_rows():
    rows = []
    for r in bird_rows(LIT / "appendix-C.htm", 5):
        for t, (text, bold) in zip(LIT_TREATMENTS, r[1:]):
            if not text:
                continue
            m = LIT_CELL.search(text.replace("−", "-").replace("–", "-"))
            if not m:
                raise ValueError(f"unreadable cell for {r[0][0]} / {t}: {text!r}")
            rows.append(dict(common=r[0][0], treatment=t, effect=float(m[1]), lo=float(m[2]), hi=float(m[3]),
                             studies=int(m[4]), bold=bold))
    return pd.DataFrame(rows)


def our_names():
    return pd.read_csv(CONF / "species_names.csv", index_col=0)["name"]


def spearman_ci(x, y, rng, draws=LIT_DRAWS):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearmanr(x, y)[0]
    n, bs = len(x), []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return rho, lo, hi


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def crosswalk():
    LIT_OUT.mkdir(exist_ok=True)
    sci = taxa()
    present = {r[0][0]: {t: bool(c) for t, (c, _) in zip(LIT_TREATMENTS, r[1:])} for r in bird_rows(LIT / "appendix-C.htm", 5)}
    ours = our_names()
    h4 = set(pd.read_csv(H3_OUT / "h4_species.csv", index_col=0).index)
    rows = []
    for common, has in present.items():
        name = sci.get(common.lower())
        key, mtype, status, accepted = gbif_match(name) if name else (None, None, None, None)
        rows.append(dict(common=common, sci_2012=name, gbif_key=key, gbif_species=accepted, match=mtype, status=status,
                         ours=key in ours.index, our_name=ours.get(key), in_h4=key in h4, focal=LIT_FOCAL.get(key, ""),
                         water=key in WATER, **{f"has_{t}": v for t, v in has.items()}))
    cw = pd.DataFrame(rows)
    cw.to_csv(LIT_OUT / "crosswalk.csv", index=False)
    print(f"meta-analysis birds: {len(cw)}; without scientific name in Appendix A: {cw.sci_2012.isna().sum()}")
    print(f"GBIF match types: {cw['match'].value_counts().to_dict()}; statuses: {cw.status.value_counts().to_dict()}")
    for col in ("has_high", "has_lowmod"):
        s = cw[cw[col]]
        print(f"{col}: {len(s)} species; among our species {s.ours.sum()}; in the 114 H4 species {s.in_h4.sum()}; "
              f"focal {(s.focal != '').sum()}")
    print("\nnot exact or not accepted (check by hand):")
    for _, r in cw[(cw["match"] != "EXACT") | (cw.status != "ACCEPTED")].iterrows():
        print(f"  {r.common} | {r.sci_2012} -> {r.gbif_species} ({r['match']}, {r.status}) ours={r.ours}")
    print("\nmeta-analysis birds not among our species:")
    print("  " + "; ".join(f"{r.common} ({r.sci_2012})" for _, r in cw[~cw.ours].iterrows()))


def our_key_of(common, cw, key_of_name, sensitivity=False):
    if common in LIT_BY_HAND:
        return key_of_name.get(LIT_BY_HAND[common])
    if common in LIT_LEFT_OUT:
        return key_of_name.get(LIT_LEFT_OUT[common]) if sensitivity else None
    row = cw[cw.common == common].iloc[0]
    return int(row.gbif_key) if row.ours else None


def extract():
    fk = effect_rows()
    print(f"cells read: {len(fk)} ({fk.treatment.value_counts().to_dict()}); species {fk.common.nunique()}")
    section, misaligned = None, []
    for r in table_rows(LIT / "appendix-C.htm"):
        texts = [t for t, _ in r if t]
        if len(texts) == 1 and texts[0].isupper():
            section = texts[0]
        elif section == "BIRDS" and r and r[0][0] and len(r) != 5:
            misaligned.append(r[0][0])
    excl0 = (fk.lo > 0) | (fk.hi < 0)
    rounding = fk.bold & ~excl0 & ((fk.lo == 0) | (fk.hi == 0))  # printed bold in paper even though bound rounded to 0.00
    unbolded = ~fk.bold & excl0  # missed bold formatting in source table
    other = (excl0 != fk.bold) & ~rounding & ~unbolded
    print(f"reading check (amended, see plan): bird rows with other than 5 cells {len(misaligned)}; bold with a bound "
          f"printed as 0.00 {int(rounding.sum())}; not bold in the source although the interval excludes 0 "
          f"{int(unbolded.sum())}; unexplained {int(other.sum())}")
    if misaligned or other.any():
        print("READING CHECK FAILS:", misaligned, fk[other][["common", "treatment"]].values.tolist())
        sys.exit(1)
    cw = pd.read_csv(LIT_OUT / "crosswalk.csv")
    key_of_name = {n: k for k, n in our_names().items()}
    fk["our_key"] = [our_key_of(c, cw, key_of_name) for c in fk.common]
    fk["our_key_sensitivity"] = [our_key_of(c, cw, key_of_name, sensitivity=True) for c in fk.common]
    fk.to_csv(LIT_OUT / "fk2012_birds.csv", index=False)
    print(f"rows with one of our species: {fk.our_key.notna().sum()} (sensitivity mapping {fk.our_key_sensitivity.notna().sum()})")


def severity_deltas():
    c = pd.read_csv(H3_OUT / "checklists.csv").merge(pd.read_csv(H3_OUT / "checklist_prenbr.csv"), on=["fire_id", "event"], how="left")
    c = c[(c.pre.abs() >= 0.05) & c.sev.isin(["high", "low"])]
    r = pd.read_json(H3_OUT / "records.jsonl", lines=True)
    r = r[r.event.notna()].merge(c[["fire_id", "event", "sev", "period"]], on=["fire_id", "event"], how="inner")
    total = r.groupby(["fire_id", "sev", "period"]).size()
    sp = r.groupby(["sp", "fire_id", "sev", "period"]).size()
    out = {}
    for (k, fid), g in sp.groupby(level=["sp", "fire_id"]):
        s = {(w, t): g.get((k, fid, w, t), 0) for w in ("high", "low") for t in ("before", "after")}
        if s[("high", "before")] < 5 or s[("low", "before")] < 5:
            continue
        ls = {wt: np.log((s[wt] + 0.5) / (total.get((fid, *wt), 0) - s[wt] + 0.5)) for wt in s}
        out.setdefault(fid, {})[int(k)] = (ls[("high", "after")] - ls[("high", "before")]) - (ls[("low", "after")] - ls[("low", "before")])
    return pd.DataFrame(out).T


def responses():
    props = {f["properties"]["fire_id"]: f["properties"] for f in json.loads((H3_OUT / "fires.geojson").read_text())["features"]}
    names = our_names()
    keys = [int(k) for k in names.index if int(k) not in set(WATER)]
    D = species_deltas(h4_counts(), props, keys)
    per, per_n = h4_core(D, None, keys)
    h4 = pd.read_csv(H3_OUT / "h4_species.csv", index_col=0)["response"]
    nonfocal = per.drop([k for k in LIT_FOCAL if k in per.index])
    same = set(nonfocal.index) == set(h4.index) and np.allclose(nonfocal.loc[h4.index], h4)
    print(f"perimeter responses: {len(per)} species ({len(nonfocal)} non-focal); acceptance check against h4_species.csv: "
          f"{'identical' if same else 'DIFFERS'}")
    if not same:
        sys.exit(1)
    S = severity_deltas()
    sev, sev_n = h4_core(S, None, list(S.columns))
    print(f"severity responses: {len(sev)} species with at least 8 fires; fires contributing {S.notna().any(axis=1).sum()}")
    out = pd.DataFrame({"name": names.reindex(per.index.union(sev.index)).values}, index=per.index.union(sev.index))
    out["perimeter"], out["perimeter_fires"] = per, per_n
    out["severity"], out["severity_fires"] = sev, sev_n
    out["focal"] = [LIT_FOCAL.get(k, "") for k in out.index]
    out.to_csv(LIT_OUT / "responses.csv")


def joined(fk, resp, treatment, column, key="our_key", focal=False):
    f = fk[(fk.treatment == treatment) & fk[key].notna()].copy()
    f[key] = f[key].astype(int)
    d = f.merge(resp[[column, "focal", "name"]], left_on=key, right_index=True).dropna(subset=[column])
    return d if focal else d[d.focal == ""]


def lit_test():
    rng = np.random.default_rng(LIT_SEED)
    fk = pd.read_csv(LIT_OUT / "fk2012_birds.csv")
    resp = pd.read_csv(LIT_OUT / "responses.csv", index_col=0)
    resp["focal"] = resp.focal.fillna("")

    def corr(label, d, column, rule=True):
        if len(d) < LIT_GATE and rule:
            print(f"{label}: {len(d)} species, below the gate of {LIT_GATE} -> INCONCLUSIVE")
            return None
        rho, lo, hi = spearman_ci(d.effect, d[column], rng)
        verdict = ("PASS" if lo > 0 else "FAIL") if rule else "no rule"
        print(f"{label}: species {len(d)}; Spearman {rho:+.3f} (95% {lo:+.3f} to {hi:+.3f}) -> {verdict}")
        return lo > 0

    print("Control (direction): median of open-country minus canopy focal species")
    hi_all = joined(fk, resp, "high", "perimeter", focal=True)
    fk_open = hi_all[hi_all.focal == "open"].effect.median()
    fk_can = hi_all[hi_all.focal == "canopy"].effect.median()
    our_open = resp[resp.focal == "open"].perimeter.median()
    our_can = resp[resp.focal == "canopy"].perimeter.median()
    print(f"   meta-analysis high severity: open {fk_open:+.2f} ({(hi_all.focal == 'open').sum()} species), "
          f"canopy {fk_can:+.2f} ({(hi_all.focal == 'canopy').sum()})")
    print(f"   ours, perimeter: open {our_open:+.3f} ({resp[resp.focal == 'open'].perimeter.notna().sum()}), "
          f"canopy {our_can:+.3f} ({resp[resp.focal == 'canopy'].perimeter.notna().sum()})")
    control = fk_open > fk_can and our_open > our_can
    print(f"   -> {'PASS' if control else 'FAILS: C1 and C2 inconclusive'}")

    print()
    d1 = joined(fk, resp, "high", "perimeter")
    c1 = corr("C1 perimeter response vs high-severity effect (non-focal)", d1, "perimeter")
    d2 = joined(fk, resp, "high", "severity")
    c2 = corr("C2 severity response vs high-severity effect (non-focal)", d2, "severity")
    strong = d1[(d1.lo > 0) | (d1.hi < 0)]
    agree = int((np.sign(strong.effect) == np.sign(strong.perimeter)).sum())
    if len(strong):
        p, lo, hi = wilson(agree, len(strong))
        print(f"S1 sign agreement where the meta-analysis interval excludes 0: {agree}/{len(strong)} = {p:.2f} "
              f"(95% {lo:.2f} to {hi:.2f}) -> {'PASS' if lo > 0.5 else 'FAIL'}")
    if not control:
        print("   (control failed: C1 and C2 are inconclusive whatever the numbers above)")

    print("\nWithout a rule:")
    corr("   low/moderate-severity effect vs perimeter response (non-focal)", joined(fk, resp, "lowmod", "perimeter"), "perimeter", rule=False)
    corr("   C1 with focal species", hi_all, "perimeter", rule=False)
    corr("   C2 with focal species", joined(fk, resp, "high", "severity", focal=True), "severity", rule=False)
    corr("   C1, effects from at least 3 studies", d1[d1.studies >= 3], "perimeter", rule=False)
    corr("   C1, Winter Wren as Pacific Wren", joined(fk, resp, "high", "perimeter", key="our_key_sensitivity"), "perimeter", rule=False)
    hl = joined(fk, resp, "high", "severity").merge(
        fk[fk.treatment == "lowmod"][["common", "effect"]].rename(columns={"effect": "effect_lowmod"}), on="common")
    hl["effect"] = hl.effect - hl.effect_lowmod
    corr("   C2 vs meta-analysis high minus low/moderate", hl, "severity", rule=False)
    hi_all.to_csv(LIT_OUT / "c1_species.csv", index=False)
    as_bool = lambda v: None if v is None else bool(v)  # numpy bools can't go into JSON (this crashed once)
    (LIT_OUT / "verdicts.json").write_text(json.dumps({"control": bool(control), "c1": as_bool(c1), "c2": as_bool(c2)}))


def lit_posthoc():
    rng = np.random.default_rng(LIT_SEED + 1)
    fk = pd.read_csv(LIT_OUT / "fk2012_birds.csv")
    resp = pd.read_csv(LIT_OUT / "responses.csv", index_col=0)
    resp["focal"] = resp.focal.fillna("")
    d1, d2 = joined(fk, resp, "high", "perimeter"), joined(fk, resp, "high", "severity")
    same = d1[d1.our_key.isin(d2.our_key)].set_index("our_key").join(d2.set_index("our_key")[["severity"]])
    x, a, b = same.effect.to_numpy(), same.perimeter.to_numpy(), same.severity.to_numpy()
    diffs = []
    for _ in range(LIT_DRAWS):
        i = rng.integers(0, len(x), len(x))
        diffs.append(spearmanr(x[i], b[i])[0] - spearmanr(x[i], a[i])[0])
    print(f"Same {len(same)} species: C1 Spearman {spearmanr(x, a)[0]:+.3f}, C2 {spearmanr(x, b)[0]:+.3f}; "
          f"C2 minus C1 {spearmanr(x, b)[0] - spearmanr(x, a)[0]:+.3f} (95% {np.nanpercentile(diffs, 2.5):+.3f} to "
          f"{np.nanpercentile(diffs, 97.5):+.3f}); perimeter vs severity response {spearmanr(a, b)[0]:+.3f}")

    def partial(d, column):
        from scipy.stats import rankdata
        t = traits(list(d.our_key))["Habitat.Density"].reindex(d.our_key).to_numpy()
        ok = ~np.isnan(t)
        X = pd.get_dummies(t[ok].astype(int), drop_first=True).to_numpy(float)
        X = np.column_stack([np.ones(ok.sum()), X])
        res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
        vx, vy = d.effect.to_numpy()[ok], d[column].to_numpy()[ok]
        ex, ey = rankdata(vx), rankdata(vy)
        r = np.corrcoef(res(ex), res(ey))[0, 1]
        bs = []
        for _ in range(LIT_DRAWS):
            i = rng.integers(0, ok.sum(), ok.sum())
            Xi = X[i]
            if np.linalg.matrix_rank(Xi) < X.shape[1]:
                continue
            ri = lambda v: v - Xi @ np.linalg.lstsq(Xi, v, rcond=None)[0]
            bs.append(np.corrcoef(ri(rankdata(vx[i])), ri(rankdata(vy[i])))[0, 1])
        print(f"   {column}: species {ok.sum()}; rank correlation within habitat-density classes {r:+.3f} "
              f"(95% {np.nanpercentile(bs, 2.5):+.3f} to {np.nanpercentile(bs, 97.5):+.3f}); "
              f"habitat density vs meta-analysis effect {spearmanr(t[ok], ex)[0]:+.3f}")
    print("Agreement beyond habitat openness (AVONET Habitat.Density as classes, ranks residualised):")
    partial(d1, "perimeter")
    partial(d2, "severity")

    print("\nTranscription spot-check, 10 random rows (parsed | raw table text):")
    raw = {r[0][0]: " | ".join(t or "-" for t, _ in r[1:]) for r in bird_rows(LIT / "appendix-C.htm", 5)}
    for common in pd.Series(sorted(fk.common.unique())).sample(10, random_state=7):
        g = fk[fk.common == common].set_index("treatment")
        parsed = " | ".join(f"{g.loc[t, 'effect']:g} ({g.loc[t, 'lo']:g},{g.loc[t, 'hi']:g}) {g.loc[t, 'studies']}"
                            if t in g.index else "-" for t in LIT_TREATMENTS)
        print(f"   {common}\n      parsed: {parsed}\n      table:  {raw[common]}")


def lit_selftest():
    rng = np.random.default_rng(1)
    hits = {0.5: 0, 0.0: 0}
    for rho in hits:
        for _ in range(200):
            x = rng.normal(size=45)
            y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=45)
            hits[rho] += spearman_ci(x, y, rng, draws=300)[1] > 0
    print(f"self-test: interval above 0 in {hits[0.5] / 2:.0f}% of runs with rho 0.5 (expect most), "
          f"{hits[0.0] / 2:.1f}% with rho 0 (expect about 2.5%)")
    p, lo, hi = wilson(15, 20)
    print(f"Wilson 15/20: {p:.2f} ({lo:.3f} to {hi:.3f}); reference 0.531 to 0.888")


# PGLS phylogeny check, because related species aren't independent observations.
def species_table():
    s = pd.read_csv(H3_OUT / "h4_species.csv", index_col=0)
    t = traits(list(s.index))
    av = pd.read_excel(ROOT / "data" / "raw" / "avonet" / "AVONET_Supplementary_dataset_1.xlsx", sheet_name="AVONET2_eBird").set_index("Species2")
    s["avonet"] = t.avonet
    s["family"] = s.avonet.map(av["Family2"])
    s["order"] = s.avonet.map(av["Order2"])
    return s.dropna(subset=["density"])


def phylo_tree():
    s = species_table()
    names = list(s.avonet)
    m = opentree("/tnrs/match_names", {"names": names, "context_name": "Birds", "do_approximate_matching": False})
    ott = {}
    for r in m["results"]:
        if r["matches"]:
            ott[r["name"]] = r["matches"][0]["taxon"]["ott_id"]
    print(f"matched {len(ott)} of {len(names)}; unmatched: {[n for n in names if n not in ott]}")
    ids = list(ott.values())
    for _ in range(5):
        d = opentree("/tree_of_life/induced_subtree", {"ott_ids": ids, "label_format": "id"})
        if "_error" not in d:
            break
        bad = set(json.loads(d["_body"]).get("unknown", {}).keys()) if d["_body"].startswith("{") else set()
        bad = {int(b.replace("ott", "")) for b in bad}
        print("not in the synthetic tree:", bad or d["_body"][:300])
        if not bad:
            raise RuntimeError(d)
        ids = [i for i in ids if i not in bad]
    back = {f"ott{v}": k for k, v in ott.items() if v in ids}
    (H3_OUT / "h4_tree.json").write_text(json.dumps({"newick": d["newick"], "labels": back, "n_matched": len(ott), "n_species": len(names)}))
    print("tree tips:", len(back))


def grafen_vcv(newick, labels):
    # build Grafen branch lengths (rho=1) and shared-branch covariance matrix
    from Bio import Phylo
    t = Phylo.read(io.StringIO(newick), "newick")
    tips = [c for c in t.get_terminals() if c.name in labels]
    n = len(tips)
    height = {}
    for clade in t.find_clades(order="postorder"):
        k = len([x for x in clade.get_terminals() if x.name in labels])
        height[id(clade)] = (k - 1) / (n - 1) if k > 0 else 0.0
    root_h = height[id(t.root)]
    C = np.zeros((n, n))
    for i in range(n):
        C[i, i] = root_h
        for j in range(i + 1, n):
            a = t.common_ancestor(tips[i], tips[j])
            C[i, j] = C[j, i] = root_h - height[id(a)]
    C /= root_h
    return [labels[c.name] for c in tips], C


def pgls(y, X, C, lam=None):
    # GLS with Pagel's lambda (grid search ML if lam isn't fixed)
    n, p = X.shape
    I = np.eye(n)

    def fit(l):
        V = l * C + (1 - l) * I
        Vi = np.linalg.inv(V)
        XtVi = X.T @ Vi
        b = np.linalg.solve(XtVi @ X, XtVi @ y)
        r = y - X @ b
        s2 = float(r @ Vi @ r) / n
        ll = -0.5 * (n * np.log(2 * np.pi * s2) + np.linalg.slogdet(V)[1] + n)
        cov = (float(r @ Vi @ r) / (n - p)) * np.linalg.inv(XtVi @ X)
        return ll, b, np.sqrt(np.diag(cov))

    grid = [lam] if lam is not None else np.round(np.arange(0, 1.0001, 0.01), 2)
    best = max(((fit(l), l) for l in grid), key=lambda z: z[0][0])
    (ll, b, se), l = best
    return l, b, se, n - p, ll


def phylo_test():
    s = species_table()
    tr = json.loads((H3_OUT / "h4_tree.json").read_text())
    names, Cm = grafen_vcv(tr["newick"], tr["labels"])  # not called C, the formula below uses C() (crashed once for me)
    d = s.set_index("avonet").loc[names]
    share = len(names) / tr["n_species"]
    print(f"species in tree {len(names)} of {tr['n_species']} ({share:.0%}); families {d.family.nunique()}, orders {d.order.nunique()}")
    y = d.response.to_numpy(float)
    X = np.column_stack([np.ones(len(d)), d.density.to_numpy(float)])
    lam, b, se, df, ll = pgls(y, X, Cm)
    tq = stats.t.ppf(0.975, df)
    lo, hi = b[1] - tq * se[1], b[1] + tq * se[1]
    primary = "PGLS (Pagel's lambda)" if share >= 0.9 else "PGLS reported; family model primary (under 90% matched)"
    print(f"\n{primary}: lambda {lam:.2f}; slope per density class {b[1]:+.3f} (95% {lo:+.3f} to {hi:+.3f}), "
          f"p {2 * stats.t.sf(abs(b[1] / se[1]), df):.4f} -> {'SURVIVES' if lo > 0 else 'DOES NOT SURVIVE'} phylogenetic control")
    l1, b1, se1, df1, _ = pgls(y, X, Cm, lam=1.0)
    print(f"Brownian (lambda = 1): slope {b1[1]:+.3f} (95% {b1[1] - stats.t.ppf(0.975, df1) * se1[1]:+.3f} to {b1[1] + stats.t.ppf(0.975, df1) * se1[1]:+.3f})")
    l0, b0, se0, df0, _ = pgls(y, X, Cm, lam=0.0)
    print(f"no phylogeny (lambda = 0, ordinary least squares): slope {b0[1]:+.3f} (95% {b0[1] - stats.t.ppf(0.975, df0) * se0[1]:+.3f} to {b0[1] + stats.t.ppf(0.975, df0) * se0[1]:+.3f})")
    ls, *_ = pgls(y, np.ones((len(d), 1)), Cm)
    print(f"phylogenetic signal of the response alone: lambda {ls:.2f}")

    import statsmodels.formula.api as smf
    f = d[d.groupby("family").family.transform("size") >= 2].reset_index()
    m = smf.ols("response ~ density + C(family)", data=f).fit()
    ci = m.conf_int().loc["density"]
    print(f"within-family slope (family fixed effects; {f.family.nunique()} families, {len(f)} species): {m.params['density']:+.3f} "
          f"(95% {ci[0]:+.3f} to {ci[1]:+.3f})")
    print("species per density class in the tree:", d.density.value_counts().sort_index().to_dict())


def phylo_selftest():
    rng = np.random.default_rng(1)

    def make(depth):
        return f"({make(depth - 1)},{make(depth - 1)})" if depth else "t"
    nw = make(7)
    k = iter(range(10 ** 6))
    nw = re.sub(r"t", lambda _: f"s{next(k)}", nw) + ";"
    labels = {f"s{i}": f"s{i}" for i in range(128)}
    names, C = grafen_vcv(nw, labels)
    L = np.linalg.cholesky(C + 1e-9 * np.eye(len(C)))
    dens = np.clip(np.round(2 + L @ rng.normal(0, 1.0, len(C))), 1, 3)
    y = 0.2 * dens + L @ rng.normal(0, 0.3, len(C))
    X = np.column_stack([np.ones(len(C)), dens])
    lam, b, se, df, _ = pgls(y, X, C)
    print(f"self-test: planted slope +0.20 with strong phylogenetic noise -> lambda {lam:.2f}, slope {b[1]:+.3f} +- {1.96 * se[1]:.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    sub = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "predict":
        {"run": predict_run, "selftest": predict_selftest}[sub]()
    elif cmd == "lit":
        {"test": lit_test, "selftest": lit_selftest, "crosswalk": crosswalk, "extract": extract,
         "responses": responses, "posthoc": lit_posthoc}[sub]()
    elif cmd == "phylo":
        {"test": phylo_test, "selftest": phylo_selftest, "tree": phylo_tree}[sub]()
    else:
        {"selftest": h3_selftest, "fires": fires, "records": records, "severity": severity, "checklists": checklists,
         "test4": test4, "test3": test3, "confirm": confirm, "s1": s1, "s2": s2, "s3": s3, "s4": s4, "s6": s6}[cmd]()
