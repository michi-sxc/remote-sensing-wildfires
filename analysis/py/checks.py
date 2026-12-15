"""Sanity checks, unit tests, post-hoc audits and review checks, all in one file. this is what I ran
after the main scripts to double-check the numbers. command names are in the CLI dict at the bottom."""
import contextlib
import hashlib
import io
import json
import sys
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent))
from build import SPECIES
from birds import CANOPY, OPEN, WATER, WOOD, cell_of, fit3, h4_counts, h4_core, H3_RNG as rng_h3h4, species_deltas, test4, traits
from birds import analyse, predict_data, predict_design as design, logit_share, per_fire, size_word

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
PILOT_OUT = PROC / "fire_pilot"
CONF_OUT = PROC / "fire_confirm"
H3_OUT = PROC / "fire_h3h4"
AUDIT_OUT = PROC / "fire_audit"
REVIEW_OUT = PROC / "fire_review"  # review functions just print to stdout
EBIRD = "4fa7b334-ce0d-4e88-aaae-2e0c138d049e"


# pilot positive controls + power
rng = np.random.default_rng(2012)  # keep its own RNG so it doesn't interfere with other steps


def ci_median(v, n=1000):
    v = np.asarray(v)
    bs = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return np.median(v), *np.percentile(bs, [2.5, 97.5])


def controls():
    c = pd.read_csv(PILOT_OUT / "cbi_dnbr.csv").dropna(subset=["rdnbr", "CBI"])
    r1, r2 = spearmanr(c.rdnbr, c.CBI)[0], spearmanr(c.dnbr, c.CBI)[0]
    print(f"PC1: plots {len(c)} from {c.groupby(['fire', 'year']).ngroups} fires; Spearman RdNBR-CBI {r1:.2f}, dNBR-CBI {r2:.2f} -> {'PASS' if r1 >= 0.6 else 'FAIL'}")

    fc = json.loads((PILOT_OUT / "fires.geojson").read_text())
    fy = {f["properties"]["fire_id"]: int(f["properties"]["year"]) for f in fc["features"]}
    b = pd.read_csv(PILOT_OUT / "birds.csv").drop_duplicates(["fire_id", "geom", "year"])
    cols = ["all"] + [k for g in SPECIES.values() for k in g]
    w = b.pivot_table(index=["fire_id", "year"], columns="geom", values=cols, aggfunc="sum")
    rows = []
    for (fid, yr), r in w.iterrows():
        when = "before" if yr < fy[fid] else "after"
        rec = {"fire_id": fid, "when": when}
        for col in cols:
            rec[f"in_{col}"] = r[(col, "inside")]
            rec[f"ring_{col}"] = r[(col, "buf10")] - r[(col, "buf2")]
        rows.append(rec)
    d = pd.DataFrame(rows).groupby(["fire_id", "when"]).sum().unstack("when")
    groups = {g: list(s) for g, s in SPECIES.items()}
    res = []
    for fid, r in d.iterrows():
        cells = {(where, when): r[(f"{where}_all", when)] for where in ("in", "ring") for when in ("before", "after")}
        if min(cells.values()) < 100:
            continue
        rec = {"fire_id": fid, "n_in_before": cells[("in", "before")], "n_in_after": cells[("in", "after")]}
        for name, sp in [*groups.items(), *[(s, [s]) for g in groups.values() for s in g]]:
            ls = {}
            for where in ("in", "ring"):
                for when in ("before", "after"):
                    num = sum(r[(f"{where}_{s}", when)] for s in sp)
                    ls[(where, when)] = np.log((num + 0.5) / (r[(f"{where}_all", when)] + 0.5))
            rec[name] = (ls[("in", "after")] - ls[("in", "before")]) - (ls[("ring", "after")] - ls[("ring", "before")])
        res.append(rec)
    res = pd.DataFrame(res)
    print(f"\nPC2: evaluable fires {len(res)} of {d.shape[0]} with any records; median bird records inside before {res.n_in_before.median():.0f}, after {res.n_in_after.median():.0f}")
    out = {}
    for name in ("canopy", "open", "woodpecker"):
        m, lo, hi = ci_median(res[name])
        out[name] = (m, lo, hi)
        print(f"   {name}: median Δ {m:+.3f} (95% {lo:+.3f} to {hi:+.3f}); share of fires with Δ < 0: {(res[name] < 0).mean():.2f}")
    for g in groups.values():
        print("   " + "  ".join(f"{s} {np.median(res[s]):+.2f}" for s in g))
    ok = out["canopy"][2] < 0 and out["open"][1] > 0
    print(f"PC2 -> {'PASS' if ok else 'FAIL'}")

    s = pd.read_csv(PILOT_OUT / "fire_severity.csv").drop_duplicates("fire_id")
    m = res.merge(s, on="fire_id").dropna(subset=["high_share"])
    m = m[m.valid_share >= 0.5]
    rho = spearmanr(m.canopy, m.high_share)[0]
    idx = np.arange(len(m))
    bs = [spearmanr(m.canopy.to_numpy()[k], m.high_share.to_numpy()[k])[0] for k in (rng.choice(idx, len(idx)) for _ in range(1000))]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    half = (hi - lo) / 2
    print(f"\nDOSE: fires {len(m)}, high-severity share median {m.high_share.median():.2f}; Spearman canopy Δ vs high share {rho:+.2f} "
          f"(95% {lo:+.2f} to {hi:+.2f}), half-width {half:.2f} -> {'FEASIBLE' if half <= 0.3 else 'NOT FEASIBLE'}")
    rho_o = spearmanr(m.open, m.high_share)[0]
    print(f"   open Δ vs high share: Spearman {rho_o:+.2f}")
    res.to_csv(PILOT_OUT / "fire_deltas.csv", index=False)


# post-hoc audit checks
def h3_checklists():
    c = pd.read_csv(H3_OUT / "checklists.csv")
    return c[c.richness >= 1].reset_index(drop=True)


def e2_severity(c):
    """Attaches the E2 270m field-calibrated severity classes (keeping the old H3 classes in sev_h3)."""
    try:
        import ebd
    except ImportError:
        sys.path.insert(0, str(ROOT / "osf"))
        import ebd
    e = c.rename(columns={"lon": "LONGITUDE", "lat": "LATITUDE"})
    s = ebd.add_severity(e)
    return c.assign(sev_h3=c.sev, sev=s.sev.to_numpy(), s1=s.s1.to_numpy())


def event_study(c, outcome):
    """Year-by-year high vs low severity difference (event study version of fit3)."""
    d = c.dropna(subset=["sev"]).copy()
    d["rel"] = d.year - d.fire_year
    years = sorted(d.rel.unique())
    d["fy"] = d.fire_id + "_" + d.rel.astype(str)
    d = d[d.groupby("fy")[outcome].transform("nunique") > 1]
    X = pd.get_dummies(d.fy, dtype=float)
    for y in years:
        X[f"high_{y}"] = ((d.sev == "high") & (d.rel == y)).astype(float)
        X[f"mod_{y}"] = ((d.sev == "moderate") & (d.rel == y)).astype(float)
    X["log_rich"] = np.log(d.richness.astype(float))
    m = sm.GLM(d[outcome].astype(float), X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.cell.factorize()[0]})
    rows = [{"year": y, "est": m.params[f"high_{y}"], "lo": m.params[f"high_{y}"] - 1.96 * m.bse[f"high_{y}"],
             "hi": m.params[f"high_{y}"] + 1.96 * m.bse[f"high_{y}"]} for y in years]
    return pd.DataFrame(rows), len(d)


def half_windows(c, outcome):
    rel = c.year - c.fire_year
    out = {}
    for label, keep in (("y-4..y-3", [-4, -3]), ("y-2..y-1", [-2, -1])):
        out[label] = fit3(c[(rel > 0) | rel.isin(keep)], outcome)[0]["high_after"]
    return out


def event():
    c = h3_checklists()
    print("POST HOC audit. Model as h3h4.fit3, but fire-by-year effects and severity x year terms for every year;")
    print("each value is the high-minus-low log-odds difference in that year (log richness included; 95% CI clustered")
    print("by 1° cell). Products: H3 map (316/640, 90 m) and the registered E2 product (ebd.add_severity).")
    frames = []
    for product, data in (("H3 map", c), ("E2 product", e2_severity(c))):
        for outcome in ("open", "canopy"):
            t, n = event_study(data, outcome)
            frames.append(t.assign(product=product, outcome=outcome))
            print(f"\n{product}, {outcome}: high minus low by year relative to the fire, checklists {n}")
            for r in t.itertuples():
                print(f"   {r.year:+d}: {r.est:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})")
            for label, r in half_windows(data, outcome).items():
                print(f"   H3 model with before = {label}: high x after {r[0]:+.3f} ({r[1]:+.3f} to {r[2]:+.3f})")
    pd.concat(frames).to_csv(AUDIT_OUT / "event.csv", index=False)


def predict_power():
    c = predict_data()
    after, before = c[c.period == "after"].copy(), c[c.period == "before"]
    print("POST HOC audit of the prediction test (PREDICT_PLAN.md procedure unchanged).")
    rng = np.random.default_rng(99)
    for outcome in ("open", "canopy"):
        pre = before.groupby("fire_id")[outcome].agg(["sum", "count"])
        share_of = logit_share(pre["sum"], pre["count"])
        X = design(after, True, after.fire_id.map(share_of).fillna(share_of.mean()).to_numpy())
        m = sm.GLM(after[outcome].astype(float), X, family=sm.families.Binomial()).fit()
        Xf = pd.concat([X.drop(columns=["const", "share"]), pd.get_dummies(after.fire_id, dtype=float)], axis=1)
        mf = sm.GLM(after[outcome].astype(float), Xf, family=sm.families.Binomial()).fit()
        print(f"\n{outcome}: after-fire coefficients given the baseline: high {m.params['high']:+.3f}, moderate "
              f"{m.params['moderate']:+.3f}, log richness {m.params['log_rich']:+.3f}; with fire effects: high "
              f"{mf.params['high']:+.3f}. Raw share low / moderate / high: "
              + " / ".join(f"{after.loc[after.sev == k, outcome].mean():.2f}" for k in ("low", "moderate", "high")))
        print("   Power at the real structure: outcomes simulated from the fitted fire-effects model (real richness,")
        print("   years-since and moderate effects), high coefficient set to b; procedure as preregistered; 2 data sets each.")
        eta0 = Xf.to_numpy() @ mf.params.to_numpy() - mf.params["high"] * Xf["high"].to_numpy()
        for b in (0.0, 0.5, 1.03):
            gains = []
            for _ in range(2):
                d = c.copy()
                d["synth"] = 0
                eta = eta0 + b * Xf["high"].to_numpy()
                d.loc[after.index, "synth"] = (rng.random(len(after)) < 1 / (1 + np.exp(-eta))).astype(int)
                d.loc[before.index, "synth"] = before[outcome].to_numpy()
                res, _ = analyse(d, "synth", rng, label=f"   b={b}", placebo=False)
                gains.append(res["gain"])
            print(f"   => b={b}: mean within-fire gain {np.mean(gains):+.4f}")
        f = pd.read_csv(PROC / "fire_predict" / f"per_fire_{outcome}.csv")
        props = {x["properties"]["fire_id"]: x["properties"] for x in json.loads((H3_OUT / "fires.geojson").read_text())["features"]}
        f["confirmation"] = f.fire_id.map(lambda k: int(props[k]["year"]) >= 2020)
        print(f"   Observed (preregistered run): mean gain {f.gain.mean():+.4f}, weighted by checklists "
              f"{np.average(f.gain, weights=f.n):+.4f}, median {f.gain.median():+.4f}")
        for k, g in f.groupby("confirmation"):
            print(f"   {'confirmation (2020-2022)' if k else 'pilot (2012-2019)'} fires {len(g)}: mean {g.gain.mean():+.4f}, "
                  f"weighted {np.average(g.gain, weights=g.n):+.4f}")
        q = f.groupby(pd.qcut(f.n, 4), observed=True).gain.agg(["count", "mean"])
        for iv, r in q.iterrows():
            print(f"   fires with {iv.left:.0f}-{iv.right:.0f} checklists: {int(r['count'])} fires, mean gain {r['mean']:+.4f}")


def bridge():
    c = h3_checklists()
    e = e2_severity(c)
    both = e.dropna(subset=["sev", "sev_h3"])
    print("POST HOC bridge for E2 (AUDIT_FIXES_PLAN.md step 1). GBIF checklists of H3; severity from the registered E2")
    print("product (osf/ebd.py add_severity: RdNBR with MTBS offset, 3 x 3 mean, water masked, 166/762); model h3h4.fit3.")
    print(f"checklists {len(c)}; with an E2 class {int(e.sev.notna().sum())}; with both classes {len(both)}")
    tab = pd.crosstab(both.sev_h3, both.sev).reindex(index=["low", "moderate", "high"], columns=["low", "moderate", "high"])
    print("   class agreement, rows H3 map, columns E2 product (checklists):")
    print("   " + tab.to_string().replace("\n", "\n   "))
    print(f"   same class {np.trace(tab.to_numpy()) / tab.to_numpy().sum():.2f}; after-fire checklists at high: H3 map "
          f"{int(((c.period == 'after') & (c.sev == 'high')).sum())}, E2 product {int(((e.period == 'after') & (e.sev == 'high')).sum())}")
    pl = e[e.period == "before"].copy()
    pl["period"] = np.where(pl.year >= pl.fire_year - 2, "after", "before")
    for outcome in ("open", "canopy"):
        r, n, f = fit3(e, outcome)
        p = fit3(pl, outcome)[0]["high_after"]
        print(f"\n{outcome}: checklists {n}, fires {f}")
        for k in ("high_after", "moderate_after", "high", "moderate", "log_rich"):
            print(f"   {k:15s} {r[k][0]:+.3f} (95% {r[k][1]:+.3f} to {r[k][2]:+.3f})")
        print(f"   placebo high x pseudo-after (y-2..y-1 vs y-4..y-3): {p[0]:+.3f} ({p[1]:+.3f} to {p[2]:+.3f})")


def _simex_one(seed):
    import severity as M
    c, units, ucls = M.h3_data(mask_water=True)
    P_ = M.error_matrix(M.picotte_matrix())
    rng = np.random.default_rng(seed)
    expit = lambda v: 1 / (1 + np.exp(-v))
    fp = c.fire_id + "_" + c.period
    level = dict(zip(fp.unique(), rng.normal(-1.5, 0.7, fp.nunique())))
    t = ucls[units]
    hi, mo = (t == 2).astype(float), (t == 1).astype(float)
    after = (c.period == "after").to_numpy(float)
    eta = fp.map(level).to_numpy() + 0.3 * hi + 0.1 * mo + 1.0 * hi * after + 0.4 * mo * after + 0.5 * np.log(c.richness.to_numpy(float))
    d = c.copy()
    d["synth"] = (rng.random(len(c)) < expit(eta)).astype(int)
    th, _ = M.simex(d, units, M.draw(ucls, P_, rng), P_, ["synth"], rng, B=20)
    return {"seed": seed, "naive": float(th["synth"][0.0][0]), "simex": float(M.extrapolate(th["synth"])[0])}


def simex(workers=10):
    path = AUDIT_OUT / "simex_selftest.jsonl"
    done = {json.loads(l)["seed"] for l in path.read_text().splitlines()} if path.exists() else set()
    todo = [s for s in range(7101, 7111) if s not in done]
    print(f"POST HOC extended SIMEX self-test (AUDIT_FIXES_PLAN.md step 2): to do {todo}", flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(todo) or 1)) as pool:
        for r in pool.map(_simex_one, todo):
            with path.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"   seed {r['seed']}: uncorrected {r['naive']:+.3f}, SIMEX {r['simex']:+.3f}", flush=True)
    new = [json.loads(l) for l in path.read_text().splitlines()]
    old = json.loads((PROC / "fire_maperr" / "selftest.json").read_text())
    naive = np.array(old["naive"] + [r["naive"] for r in new])
    sim = np.array(old["simex"] + [r["simex"] for r in new])
    n, s = naive.mean(), sim.mean()
    ok = abs(s - 1) < abs(n - 1) / 2
    print(f"all {len(sim)} data sets (3 original + {len(new)} new): mean uncorrected {n:+.3f}, mean SIMEX {s:+.3f} "
          f"(SE {sim.std(ddof=1) / np.sqrt(len(sim)):.3f}); bias {n - 1:+.3f} -> {s - 1:+.3f}; criterion |bias| < "
          f"{abs(n - 1) / 2:.3f} -> {'MET: original pass confirmed' if ok else 'NOT MET: gate pass not reproducible'}")
    print(f"   SIMEX below +1.0 in {int((sim < 1).sum())} of {len(sim)} data sets -> "
          f"{'under-corrects in every data set: floor (given Pi) stands' if (sim < 1).all() else 'floor sentence removed'}")
    print(f"   new data sets only: mean uncorrected {np.mean([r['naive'] for r in new]):+.3f}, "
          f"mean SIMEX {np.mean([r['simex'] for r in new]):+.3f}")


def h4():
    props = {f["properties"]["fire_id"]: f["properties"] for f in json.loads((H3_OUT / "fires.geojson").read_text())["features"]}
    rows = h4_counts()
    names = pd.read_csv(CONF_OUT / "species_names.csv", index_col=0)["name"]
    excl = set(OPEN + CANOPY + WOOD + WATER)
    keys = [int(k) for k in names.index if int(k) not in excl]
    D = species_deltas(rows, props, keys)
    t = traits(keys)
    resp, n = h4_core(D, t, keys)
    tt = t.loc[resp.index]
    ok = tt["Habitat.Density"].notna()
    rho = spearmanr(resp[ok], tt.loc[ok, "Habitat.Density"])[0]
    rng = np.random.default_rng(3434)  # match test4's RNG seed
    cells = pd.Series({f: cell_of(props[f]) for f in D.index})
    uc = cells.unique()
    idx = {u: cells.index[cells == u].tolist() for u in uc}
    bs = []
    for _ in range(2000):
        pick = [f for u in rng.choice(uc, len(uc)) for f in idx[u]]
        rb = D.loc[pick, resp.index].median(axis=0, skipna=True)
        good = rb.notna() & ok
        bs.append(spearmanr(rb[good], tt.loc[good[good].index, "Habitat.Density"])[0])
    bs = np.array(bs)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    same = round(lo, 3) == 0.122 and round(hi, 3) == 0.466
    print("POST HOC H4 interval (AUDIT_FIXES_PLAN.md step 3).")
    print(f"Spearman {rho:+.3f}; percentile interval {lo:+.3f} to {hi:+.3f} -> acceptance check against test4 "
          f"(+0.122 to +0.466): {'PASS' if same else 'FAIL'}")
    print(f"   bootstrap distribution: median {np.nanmedian(bs):+.3f}, mean {np.nanmean(bs):+.3f} (estimate {rho:+.3f}); "
          f"share of draws below the estimate {np.nanmean(bs < rho):.2f}")
    print(f"   basic (pivotal) interval {2 * rho - hi:+.3f} to {2 * rho - lo:+.3f}")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot():
    dirs = ["fire_pilot", "fire_confirm", "fire_s5", "fire_h3h4", "fire_r1", "fire_r3", "fire_r4", "fire_r5", "fire_lit",
            "fire_maperr", "fire_predict", "fire_audit", "fire_ebd_zones"]
    files = sorted(p for d in dirs for p in (PROC / d).rglob("*")
                   if p.is_file() and p.suffix != ".err" and p.name != "snapshot.txt")  # skip the log we're currently writing to
    zpath = ROOT / "archive" / "frozen_tables_2026-11-16.zip"
    zpath.parent.mkdir(exist_ok=True)
    tables = [p for p in files if p.suffix in (".jsonl", ".csv", ".geojson", ".json", ".txt")]
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in tables:
            z.write(p, p.relative_to(ROOT).as_posix())
    lines = [f"# SHA-256 of every processed file of the bird project, frozen 2026-11-16 (audit.py snapshot).",
             f"# Tables (jsonl/csv/geojson/json/txt, {len(tables)} files) are zipped in archive/{zpath.name} "
             f"(not versioned), sha256 {sha256(zpath)}.",
             "# path\tbytes\tsha256"]
    lines += [f"{p.relative_to(ROOT).as_posix()}\t{p.stat().st_size}\t{sha256(p)}" for p in files]
    (ROOT / "DATA_MANIFEST.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"manifest: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB; zip of {len(tables)} tables "
          f"{zpath.stat().st_size / 1e6:.1f} MB")
# sum up GBIF record counts across stages without double-counting repeated queries
    best = {}
    stages = {}
    for f in ("fire_pilot/birds_full.jsonl", "fire_confirm/birds_full.jsonl", "fire_s5/birds_full.jsonl", "fire_r3/birds_buf5.jsonl"):
        n = 0
        for l in (PROC / f).read_text().splitlines():
            r = json.loads(l)
            k = (r["fire_id"], r["geom"], int(r["year"]))
            best[k] = max(best.get(k, 0), int(r["all"]))
            n += int(r["all"])
        stages[f] = n
    rec = pd.DataFrame([x for x in map(json.loads, (H3_OUT / "records.jsonl").read_text().splitlines()) if not x.get("_done")])
    stages["fire_h3h4/records.jsonl (record level)"] = len(rec)
    for (fid, yy), n in rec.groupby(["fire_id", "year"]).size().items():
        k = (fid, "inside", int(yy))
        best[k] = max(best.get(k, 0), int(n))
    total = sum(best.values())
    print("GBIF records used, per stage (overlapping):")
    for k, v in stages.items():
        print(f"   {k}: {v:,}")
    print(f"distinct queries (fire x geometry x year): {len(best):,}; records, largest count per query: {total:,}")
    if (ROOT / "osf").exists():
        pd.DataFrame([{"datasetKey": EBIRD, "title": "eBird Observation Dataset", "count": total}]).to_csv(
            ROOT / "osf" / "gbif_derived_dataset.csv", index=False)


# extra checks, added while the reviews were coming in
def holm(p):
    """Holm step-down adjustment for a {name: p} dict."""
    names = sorted(p, key=p.get)
    m, out, running = len(names), {}, 0.0
    for i, n in enumerate(names):
        running = max(running, min(1.0, (m - i) * p[n]))
        out[n] = running
    return out


def p_boot(draws):
    """Two-sided bootstrap p-value using Phipson & Smyth: 2*(k+1)/(B+1)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return min(1.0, 2 * (k + 1) / (len(d) + 1)), len(d)


def r1keys():
    import severity as r1
    t = r1.variant_table(r1.R1_OUT / "plot_scenes.csv")
    mtbs = pd.read_csv(r1.R1_OUT / "mtbs_offsets.csv").set_index("plot").mtbs_fire
    # group by MTBS fire perimeter where available, otherwise fall back to name/tile
    by_mtbs = {p: ("mtbs_" + str(mtbs[p]) if p in mtbs.index and pd.notna(mtbs[p]) else r["fire"]) for p, r in t.items()}
    named = sum(1 for r in t.values() if not str(r["fire"]).startswith("unnamed_"))
    print(f"plots with both summers {len(t)}; with a fire name {named}; CV groups by name {len({r['fire'] for r in t.values()})},"
          f" by MTBS perimeter {len(set(by_mtbs.values()))}")
    frames = {v: r1.frame(t, *v) for v in r1.R1_GRID}
    common = set.intersection(*(set(f["plot"]) for f in frames.values()))
    sel, cls = ("c", "none", "median", "RdNBR", "mtbs"), ("c", "none", "median", "RdNBR", "none")
    rows = []
    for keying in ("name", "mtbs"):
        groups = {r["fire"] for r in t.values()} if keying == "name" else set(by_mtbs.values())
        for seed in range(2026, 2046):   # same CV seed as severity.validate
            for v, df in frames.items():
                if seed != 2026 and v not in (sel, cls):
                    continue
                df = df.assign(fire=df["plot"].map(by_mtbs)) if keying == "mtbs" else df
                dc = df[df["plot"].isin(common)].reset_index(drop=True)
                rows.append({"keying": keying, "seed": seed, "variant": "/".join(v),
                             "cv_R2": r1.metrics(df.cbi, r1.cv(df, groups, seed), df.x)["R2"],
                             "cv_R2_common": r1.metrics(dc.cbi, r1.cv(dc, groups, seed), dc.x)["R2"]})
    r = pd.DataFrame(rows)
    for k, g in r[r.seed == 2026].groupby("keying"):
        g = g.sort_values("cv_R2_common", ascending=False).reset_index(drop=True)
        print(f"\nsplit 2026, groups by {k}: best three on the common plots")
        print(g.head(3)[["variant", "cv_R2", "cv_R2_common"]].round(3).to_string(index=False))
        for v, lab in ((sel, "selected"), (cls, "class map")):
            row = g[g.variant == "/".join(v)].iloc[0]
            print(f"   {lab} ({'/'.join(v)}): rank {int(row.name) + 1}, R2 all its plots {row.cv_R2:.3f}, common plots {row.cv_R2_common:.3f}")
    print("\n20 splits (seeds 2026-2045), selected variant and class map:")
    s = r[r.variant.isin(["/".join(sel), "/".join(cls)])].groupby(["keying", "variant"])[["cv_R2", "cv_R2_common"]]
    print(s.agg(["mean", "min", "max"]).round(3).to_string())
    print("\nWhat you should see: the same R2 whichever way the plots are grouped, and a spread between splits that is larger"
          " than the gap between the leading variants.")


def capture_draws(call, n=2000):
    """Monkey-patches nanpercentile briefly so we can grab the raw bootstrap draws without changing the RNG stream."""
    kept, original = [], np.nanpercentile

    def keep(a, q, *k, **kw):
        if isinstance(a, list) and len(a) == n:
            kept.append(np.array(a, float))
        return original(a, q, *k, **kw)

    screen = io.StringIO()
    np.nanpercentile = keep
    saved = pd.DataFrame.to_csv
    pd.DataFrame.to_csv = lambda *a, **k: None   # don't overwrite the frozen CSVs while capturing draws
    try:
        with contextlib.redirect_stdout(screen):
            call()
    finally:
        np.nanpercentile, pd.DataFrame.to_csv = original, saved
    return kept, screen.getvalue()


def pvalues():
    # run H4 first so the RNG lines up with the original test4 run
    h4_draws, screen = capture_draws(test4)
    print([l.strip() for l in screen.splitlines() if "Spearman species" in l][0])

    # swap in a wrapper for cluster_ci so it records the draws too
    import birds as ct
    h1_draws, water_tables = [], []
    original_load, original_delta = ct.confirm_load, ct.confirm_delta

    def load():
        fires, b = original_load()
        b["ref_nowater"] = b["ref"] - b["water"]
        return fires, b

    def cluster_ci(v, fires, n=2000):
        v = pd.Series(v).dropna()
        cl = pd.Series({f: f"{int(np.floor(fires[f]['latitude']))}_{int(np.floor(fires[f]['longitude']))}" for f in v.index})
        ug = cl.unique()
        idx = {u: np.where(cl.to_numpy() == u)[0] for u in ug}
        arr = v.to_numpy()
        bs = [np.median(arr[np.concatenate([idx[u] for u in ct.CONFIRM_RNG.choice(ug, len(ug))])]) for _ in range(n)]
        h1_draws.append(np.array(bs))
        return float(np.median(arr)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v), len(ug)

    def delta(c, g, ref="ref"):
        if g == "water" and ref == "ref":
            water_tables.append(c)
        return original_delta(c, g, ref)

    ct.confirm_load, ct.confirm_cluster_ci, ct.confirm_delta = load, cluster_ci, delta
    h2_draws, screen = capture_draws(ct.confirm)
    for line in screen.splitlines():
        if line.startswith(("H1 open", "H1 canopy", "H2 open", "H2 canopy", "V2 water")):
            print(line)
    c = water_tables[0]
    share = np.nansum(np.asarray(c["water"], float)) / np.nansum(np.asarray(c["ref"], float))
    print(f"\nwaterbird control: {original_delta(c, 'water', 'ref').median():+.3f} with waterbirds in the reference, "
          f"{original_delta(c, 'water', 'ref_nowater').median():+.3f} without (waterbirds are {share:.1%} of the reference)")

    # normal-approx Holm p vs bootstrap/Wald p, all 7 main tests
    approx = {"H1 open": 0.0005318, "H1 canopy": 0.02786, "H2 open": 0.001374, "H2 canopy": 0.57,
              "H3 open": 1.16e-06, "H3 canopy": 3.247e-05, "H4": 5.751e-06}   # from s3
    boot = dict(approx)
    for name, d in zip(["H1 open", "H1 canopy"], h1_draws[:2]):
        boot[name], n = p_boot(d)
    for name, d in zip(["H2 open", "H2 canopy"], h2_draws[:2]):
        boot[name], n = p_boot(d)
    boot["H4"], n = p_boot(h4_draws[0])
    ha, hb = holm(approx), holm(boot)
    print("\nseven confirmatory tests: p and Holm-adjusted p, normal approximation (r2_stats s3) | bootstrap or Wald")
    for name in approx:
        print(f"   {name:10s} {approx[name]:.2g} -> {ha[name]:.3g}   |   {boot[name]:.2g} -> {hb[name]:.3g}")

    # E-family check, reusing E2 canopy's pairs cluster bootstrap
    draws = pd.read_csv(PROC / "fire_ebd" / "boot_draws.csv")
    e = {"E1 open": 4.6e-08, "E1 canopy": 3.1e-11, "E4 open": 0.093, "E4 canopy": 0.91, "E2 open": 1.6e-16,
         "E2 canopy": 0.012789, "E3-A open": 5.6e-06, "E3-B open": 1.0}   # from EBD run log
    e_boot = dict(e)
    e_boot["E2 canopy"], n = p_boot(draws["E2 canopy"])
    print(f"\nE2 canopy: Wald p {e['E2 canopy']}, Holm {holm(e)['E2 canopy']:.3f} | pairs cluster bootstrap p "
          f"{e_boot['E2 canopy']:.3f} ({n} draws), Holm {holm(e_boot)['E2 canopy']:.3f}")


def water():
    import spatial as r5
    fx, z = r5.fires(), r5.rasters()
    deltas = pd.read_csv(r5.CONF / "confirm_deltas.csv", index_col=0)
    registered = pd.read_csv(r5.CONF / "fire_severity.csv").set_index("fire_id").high_share
    ids = [f for f in deltas.index if f in z]
    masks = r5.inside_masks(z, ids)

    def rho(d, s):
        m = pd.concat([d.rename("d"), s.rename("s")], axis=1, join="inner").dropna()
        rng = np.random.default_rng(20201)
        bs = [spearmanr(*m.iloc[rng.integers(0, len(m), len(m))][["d", "s"]].to_numpy().T)[0] for _ in range(2000)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return f"{spearmanr(m.d, m.s)[0]:+.3f} ({lo:+.2f} to {hi:+.2f}), fires {len(m)}"

    # same H2 high-severity share definition as build.py
    shares = {}
    for masked in (False, True):
        s = {}
        for fid in ids:
            pre, post = z[fid]["pre_none"].astype(float), z[fid]["post_none"].astype(float)
            p = fx[fid]["properties"]
            d = (pre - post) * 1000 - float(p.get("dnbr_offst") or 0)
            ok = masks[fid] & np.isfinite(d) & ((np.abs(pre) >= r5.WATER) if masked else True)
            s[fid] = float((d[ok] >= float(p.get("high_threshold") or 660)).mean())
        shares[masked] = pd.Series(s)
    diff = (shares[True] - shares[False]).reindex(registered.index).dropna()
    print(f"H2 share rebuilt from the R1 Part B rasters: largest difference to the registered table "
          f"{np.abs(shares[False] - registered.reindex(shares[False].index)).max():.3f}; leaving out water cells changes "
          f"the share by median {diff.median():+.4f}, at most {diff.max():+.4f}")
    for g in ("open", "canopy"):
        print(f"   H2 {g:6s} registered {rho(deltas[g], registered)} | rebuilt {rho(deltas[g], shares[False])} | "
              f"without water {rho(deltas[g], shares[True])}")

    # keep the water mask effect apart from the era-specific threshold effect
    pa = pd.read_csv(r5.R1 / "r1_validation.csv")
    pa = pa[(pa.scale == "30 m") & (pa.composite == "median") & (pa.harmonise == "none")].set_index(["index", "offset"])
    pc = pd.read_csv(r5.R1 / "r1_partc.csv")
    pc = pc[(pc.scale == "30 m") & (pc.composite == "median")].set_index(["index", "offset"])
    c = r5.cells_of(r5.checklists(), z)
    print("\nH3 high x after (open | canopy): fixed or era-specific thresholds, with all cells or without water")
    for name, off in product(("dNBR", "RdNBR", "RBR"), ("none", "mtbs")):
        out = []
        for era, masked in ((False, False), (False, True), (True, False), (True, True)):
            thr = {fid: (pc.loc[(name, off), ["thr_moderate_new", "thr_high_new"]]
                         if era and int(f["properties"]["year"]) >= 2014
                         else pa.loc[(name, off), ["thr_moderate", "thr_high"]]).to_numpy(float) for fid, f in fx.items()}
            sev = pd.Series(index=c.index, dtype=object)
            for fid, k in c.groupby("fire_id"):
                pre, post = z[fid]["pre_none"].astype(float), z[fid]["post_none"].astype(float)
                o = float(fx[fid]["properties"]["dnbr_offst"] or 0) if off == "mtbs" else 0.0
                v = r5.sev_index(pre, post, name, o)
                v = np.where(np.abs(pre) >= r5.WATER, v, np.nan) if masked else v
                sev[k.index] = pd.cut(r5.at(v, k), [-np.inf, *thr[fid], np.inf], labels=["low", "moderate", "high"],
                                      right=False).astype(object)
            cc = c.assign(sev=sev.where(sev.notna(), None))
            est = [fit3(cc, g)[0]["high_after"][0] for g in ("open", "canopy")]
            out.append(f"{'era' if era else 'fixed'}{'-water' if masked else ''} {est[0]:+.2f} | {est[1]:+.2f}")
        print(f"   {name:5s} offset {off:4s}: " + ";  ".join(out), flush=True)
    print("What you should see: era-water reproduces r5_checks c1 (fire_r5/c1.txt).")


def edge():
    from pyproj import Transformer
    from shapely.geometry import Point, shape
    from shapely import transform as reproject
    fires = {f["properties"]["fire_id"]: f for f in json.loads((H3_OUT / "fires.geojson").read_text())["features"]}
    to = Transformer.from_crs(4326, 5070, always_xy=True).transform
    polys = {k: reproject(shape(f["geometry"]), lambda xy: np.column_stack(to(xy[:, 0], xy[:, 1]))).buffer(0)
             for k, f in fires.items()}
    c = pd.read_csv(H3_OUT / "checklists.csv")
    x, y = to(c.lon.to_numpy(float), c.lat.to_numpy(float))
    # stored perimeter is simplified to ~200m, not raw MTBS, so the edges are fuzzy
    c["inside"] = [polys[f].contains(Point(a, b)) for f, a, b in zip(c.fire_id, x, y)]
    c["metres_out"] = [0.0 if i else polys[f].boundary.distance(Point(a, b)) for f, a, b, i in zip(c.fire_id, x, y, c.inside)]
    known = set(pd.read_csv(PROC / "fire_ebd" / "checklists_ebd.csv", usecols=["SAMPLING EVENT IDENTIFIER"])["SAMPLING EVENT IDENTIFIER"])
    c["in_ebd"] = c.event.isin(known)
    print(f"GBIF checklist-fire pairs {len(c)}, distinct checklists {c.event.nunique()}, "
          f"checklists in two perimeters {int((c.groupby('event').fire_id.nunique() > 1).sum())}")
    print(pd.crosstab(c.inside.map({True: "inside stored perimeter", False: "outside"}),
                      c.in_ebd.map({True: "found in EBD", False: "not found"}), margins=True).to_string())
    q = c.loc[~c.inside, "metres_out"].quantile([0.5, 0.9, 0.99, 1.0]).round(0)
    print("distance outside the stored perimeter, m: median {:.0f}, 90% {:.0f}, 99% {:.0f}, max {:.0f}".format(*q))


def ebd_checks():
    import ebd
    raw = pd.read_csv(ebd.OUT / "checklists_ebd.csv", usecols=["SAMPLING EVENT IDENTIFIER", "PROTOCOL TYPE", "EFFORT DISTANCE KM",
                                                                "TIME OBSERVATIONS STARTED"])
    protocol = raw["PROTOCOL TYPE"].astype(str).str.strip().str.lower()
    no_distance = protocol.isin(["traveling", "travelling"]) & pd.to_numeric(raw["EFFORT DISTANCE KM"], errors="coerce").isna()
    bad = set(raw.loc[no_distance, "SAMPLING EVENT IDENTIFIER"])
    no_time = set(raw.loc[raw["TIME OBSERVATIONS STARTED"].isna(), "SAMPLING EVENT IDENTIFIER"])
    shapes = raw["TIME OBSERVATIONS STARTED"].dropna().astype(str).str.replace(r"\d", "9", regex=True).value_counts()
    print(f"loaded rows {len(raw)}; travelling without a distance {len(bad)}; no start time {len(no_time)}; "
          f"start-time formats {shapes.to_dict()}")

    with contextlib.redirect_stdout(io.StringIO()):
        within_5km = ebd.checklist_table(5.0)
        within_5km["matched_ring"] = ebd.in_matched_ring(within_5km)
        inside_1km = ebd.checklist_table(1.0)
    e1 = within_5km[(within_5km.zone == "inside") | within_5km.matched_ring]
    inside_1km = inside_1km[inside_1km.zone == "inside"].reset_index(drop=True)
    e2 = ebd.add_severity(inside_1km, window=3)
    print(f"in the E1 sample: {int(e1.event.isin(bad).sum())} without distance, {int(e1.event.isin(no_time).sum())} without "
          f"start time (counted as 8 am); in the E2 sample: {int(e2.event.isin(bad).sum())} and {int(e2.event.isin(no_time).sum())}")
    for label, sample, fit, term in (("E1", e1, ebd.fit_e1, "inside_after"), ("E2", e2, ebd.fit_e2, "high_after")):
        for group in ("open", "canopy"):
            for which, data in (("as registered", sample), ("without them", sample[~sample.event.isin(bad | no_time)])):
                with contextlib.redirect_stdout(io.StringIO()):
                    est = ebd.report(f"{label} {group}", fit(data.reset_index(drop=True), group), term)
                print(f"   {label} {group:6s} {which:14s}: {est.coef:+.3f} [{est.lo:+.3f}, {est.hi:+.3f}]")


def h4set():
    """Checks whether H4 bootstrap bias comes from species dropping out or just fewer unique fires per species, plus a jackknife."""
    props = {f["properties"]["fire_id"]: f["properties"]
             for f in json.loads((H3_OUT / "fires.geojson").read_text())["features"]}
    rows = h4_counts()
    names = pd.read_csv(CONF_OUT / "species_names.csv", index_col=0)["name"]
    excl = set(OPEN + CANOPY + WOOD + WATER)
    keys = [int(k) for k in names.index if int(k) not in excl]
    D = species_deltas(rows, props, keys)
    t = traits(keys)
    resp, n = h4_core(D, t, keys)
    tt = t.loc[resp.index]
    ok = tt["Habitat.Density"].notna()
    dens = tt.loc[ok, "Habitat.Density"]
    rho = spearmanr(resp[ok], dens)[0]
    cells = pd.Series({f: cell_of(props[f]) for f in D.index})
    uc = cells.unique()
    idx = {u: cells.index[cells == u].tolist() for u in uc}
    bs, kept, distinct = [], [], []
    for _ in range(2000):  # mirror test4's loop
        pick = [f for u in rng_h3h4.choice(uc, len(uc)) for f in idx[u]]
        rb = D.loc[pick, resp.index].median(axis=0, skipna=True)
        good = rb.notna() & ok
        bs.append(spearmanr(rb[good], tt.loc[good[good].index, "Habitat.Density"])[0])
        kept.append(int(good.sum()))
        # unique fires left per species in this resample
        distinct.append(D.loc[list(dict.fromkeys(pick)), resp.index].notna().sum(axis=0).median())
    bs, kept = np.array(bs), np.array(kept)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"H4 estimate: rho {rho:+.3f} over {int(ok.sum())} species, {len(D)} fires in {len(uc)} 1-degree cells")
    print(f"prespecified bootstrap (2000 draws, seed as in h3h4): percentile {lo:+.3f} to {hi:+.3f}, mean of draws "
          f"{bs.mean():+.3f}; basic interval {2 * rho - hi:+.3f} to {2 * rho - lo:+.3f}")
    print(f"species kept per draw: min {kept.min()}, median {np.median(kept):.0f}, max {kept.max()} of {int(ok.sum())}; "
          f"draws with all species: {np.mean(kept == ok.sum()):.1%}")
    print(f"distinct fires per species in a draw (median over species): median {np.median(distinct):.1f}, "
          f"against {n.median():.0f} in the data")
# if almost all species survive each draw, the downward shift is just noise from fewer unique fires
    full = bs[kept == ok.sum()]
    print(f"percentile interval over the draws that keep all species ({len(full)}): "
          f"{np.percentile(full, 2.5):+.3f} to {np.percentile(full, 97.5):+.3f}")
    jk = []
    for u in uc:  # leave-one-cell-out jackknife
        rest = D.loc[cells.index[cells != u], resp.index].median(axis=0, skipna=True)
        good = rest.notna() & ok
        jk.append(spearmanr(rest[good], tt.loc[good[good].index, "Habitat.Density"])[0])
    jk = np.array(jk)
    se = np.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean()) ** 2).sum())
    print(f"jackknife over {len(uc)} cells: SE {se:.3f}, rho +/- 1.96 SE: {rho - 1.96 * se:+.3f} to {rho + 1.96 * se:+.3f}; "
          f"leave-one-cell-out range {jk.min():+.3f} to {jk.max():+.3f}")


def records():
    """Counts GBIF records once per fire and year (using the biggest buffer) instead of summing nested queries."""
    best = {}
    for f in (PILOT_OUT / "birds_full.jsonl", CONF_OUT / "birds_full.jsonl", PROC / "fire_s5" / "birds_full.jsonl",
              PROC / "fire_r3" / "birds_buf5.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            k = (r["fire_id"], r["geom"], int(r["year"]))
            best[k] = max(best.get(k, 0), int(r["all"]))
    per_geom = pd.Series(best)
    print(f"queries: {len(per_geom):,}; sum over all (fire, geometry, year), as in the report: {per_geom.sum():,}")
    by_geom = per_geom.groupby(level=1).sum()
    print("records per geometry, summed over fires and years:", {g: f"{v:,}" for g, v in by_geom.items()})
    fy = per_geom.groupby(level=[0, 2]).max()  # take biggest geometry per fire-year
    print(f"records counted once per fire and year (largest geometry): {fy.sum():,} over {fy.index.get_level_values(0).nunique()} "
          f"fires")


def h2thresh():
    """Checks H2 with and without the two fires where MTBS had placeholder thresholds (9999 and -10)."""
    import birds as ct
    fires, b = ct.confirm_load()
    excl = pd.read_csv(ct.CONF_OUT / "exclusions.csv")
    full = ct.confirm_cells(b, fires, lambda y, fy: "before" if y < fy else "after")
    full = full.loc[full.index.intersection(excl.fire_id[excl.kept])]
    ev = full[ct.confirm_enough(full, "all", 100)]
    can_ok = (ev[("canopy", "in", "before")] >= 5) & (ev[("canopy", "ring", "before")] >= 5)
    sev = pd.read_csv(ct.CONF_OUT / "fire_severity.csv").drop_duplicates("fire_id").set_index("fire_id")
    bad = [f for f in ev.index if not (0 < float(fires[f].get("high_threshold") or 660) < 900)]
    print("evaluable fires with an invalid MTBS high threshold:",
          "; ".join(f"{fires[f].get('name') or f} ({fires[f].get('high_threshold')}, share {sev.high_share.get(f, np.nan):.2f})" for f in bad))
    rng = np.random.default_rng(20201)
    for name, d in (("open", ct.confirm_delta(ev, "open")), ("canopy", ct.confirm_delta(ev[can_ok], "canopy"))):
        m = pd.concat([d.rename("d"), sev.high_share], axis=1, join="inner").dropna()
        for label, mm in (("as registered", m), ("without them", m.drop(index=[f for f in bad if f in m.index]))):
            rho = spearmanr(mm.d, mm.high_share)[0]
            bs = [spearmanr(*mm.iloc[rng.integers(0, len(mm), len(mm))][["d", "high_share"]].to_numpy().T)[0] for _ in range(2000)]
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            print(f"H2 {name:6s} {label:14s}: Spearman {rho:+.3f} ({lo:+.2f} to {hi:+.2f}), {len(mm)} fires")


def h2fixed():
    """Rebuilds the high-severity shares for the two placeholder fires using 660 and reruns H2."""
    from scipy.stats import norm
    import birds as ct
    import spatial as r5
    fx, z = r5.fires(), r5.rasters()
    registered = pd.read_csv(ct.CONF_OUT / "fire_severity.csv").drop_duplicates("fire_id")
    sentinel = [f for f in registered.fire_id if f in fx and not (0 < float(fx[f]["properties"].get("high_threshold") or 660) < 900)]
    masks = r5.inside_masks(z, [f for f in sentinel if f in z])
    fixed = registered.set_index("fire_id").high_share.copy()
    for fid in sentinel:
        if fid not in z:
            print(f"{fid}: no raster, left as registered")
            continue
        p = fx[fid]["properties"]
        pre, post = z[fid]["pre_none"].astype(float), z[fid]["post_none"].astype(float)
        d = (pre - post) * 1000 - float(p.get("dnbr_offst") or 0)
        ok = masks[fid] & np.isfinite(d)
        as_used = float((d[ok] >= float(p["high_threshold"])).mean())
        fixed[fid] = float((d[ok] >= 660).mean())
        print(f"{p.get('name', fid)}: MTBS threshold {p['high_threshold']}; share as registered "
              f"{registered.set_index('fire_id').high_share[fid]:.3f}, rebuilt with it {as_used:.3f}, with 660 {fixed[fid]:.3f}")

    original_read = pd.read_csv

    def read_csv(path, *a, **k):
        df = original_read(path, *a, **k)
        if str(path).endswith("fire_severity.csv"):
            df = df.drop_duplicates("fire_id").assign(high_share=lambda t: t.fire_id.map(fixed))
        return df

    pd.read_csv = read_csv
    try:
        draws, screen = capture_draws(ct.confirm)
    finally:
        pd.read_csv = original_read
    for line in screen.splitlines():
        if line.startswith(("H1 open", "H1 canopy", "H2 open", "H2 canopy")):
            print(line)
    # first two captured draw lists are H2 open and canopy
    h2 = draws[:2]
    import re
    rows = {}
    for line in screen.splitlines():
        m = re.match(r"H2 (open|canopy): Spearman with high-severity share ([+-][\d.]+) \(95% ([+-][\d.]+) to ([+-][\d.]+)\)", line)
        if m:
            est, lo, hi = (float(m[i]) for i in (2, 3, 4))
            rows[f"H2 {m[1]}"] = 2 * norm.sf(abs(est) / ((hi - lo) / 3.92))
    approx = {"H1 open": 0.0005318, "H1 canopy": 0.02786, "H2 open": rows["H2 open"], "H2 canopy": rows["H2 canopy"],
              "H3 open": 1.16e-06, "H3 canopy": 3.247e-05, "H4": 5.751e-06}   # other tests unchanged
    print("\nseven-test Holm with the corrected H2 (normal approximation from the interval, as prespecified):")
    ha = holm(approx)
    for name in approx:
        print(f"   {name:10s} p {approx[name]:.2g} -> Holm {ha[name]:.3g}")
    print("Bootstrap p of the corrected H2 (draws of this run):",
          {n: round(p_boot(d)[0], 4) for n, d in zip(("H2 open", "H2 canopy"), h2)})
    # bootstrap/Wald p values for Table 2 brackets
    boot = {"H1 open": 2 / 2001, "H1 canopy": 0.006, "H3 open": 1.16e-06, "H3 canopy": 3.247e-05, "H4": 0.002}
    boot.update({n: p_boot(d)[0] for n, d in zip(("H2 open", "H2 canopy"), h2)})
    hb = holm(boot)
    print("seven-test Holm with bootstrap or Wald p:", {n: f"{hb[n]:.3g}" for n in approx})


# quick unit tests for the math helpers. cheap to run, catch the stupid stuff.
TESTS = []


def test(f):
    TESTS.append(f)
    return f


@test
def delta_hand_computed():
    """Group doubles inside after fire while ring stays flat -> delta should be log(2)."""
    import birds as ct
    c = {}
    for wh in ("in", "ring"):
        for t in ("before", "after"):
            c[("ref", wh, t)] = pd.Series([1000.0])
            c[("open", wh, t)] = pd.Series([200.0 if (wh, t) == ("in", "after") else 100.0])
    e = ct.CONFIRM_EPS
    want = np.log((200 + e) / (1000 + e)) - np.log((100 + e) / (1000 + e))
    got = float(ct.confirm_delta(c, "open").iloc[0])
    assert abs(got - want) < 1e-12 and abs(got - np.log(2)) < 0.01, (got, want)


@test
def delta_sign_ring():
    """If only the ring goes up, delta should be negative."""
    import birds as ct
    c = {(g, wh, t): pd.Series([1000.0 if g == "ref" else (300.0 if (wh, t) == ("ring", "after") else 100.0)])
         for g in ("ref", "open") for wh in ("in", "ring") for t in ("before", "after")}
    assert float(ct.confirm_delta(c, "open").iloc[0]) < -1.0


@test
def fit3_recovers_planted_effect():
    """Check that fit3 recovers a planted +1.0 high x after effect on simulated checklists."""
    rng = np.random.default_rng(1)
    n = 40000
    d = pd.DataFrame({"fire_id": rng.choice([f"F{i}" for i in range(40)], n),
                      "period": rng.choice(["before", "after"], n),
                      "sev": rng.choice(["low", "moderate", "high"], n, p=[0.6, 0.25, 0.15]),
                      "richness": rng.integers(3, 40, n)})
    d["cell"] = d.fire_id.str[1:].astype(int).floordiv(4).astype(str)
    level = dict(zip(sorted(set(d.fire_id + d.period)), rng.normal(-1, 0.5, 80)))
    after = (d.period == "after").astype(float)
    eta = ((d.fire_id + d.period).map(level) + 0.2 * (d.sev == "high") + 1.0 * (d.sev == "high") * after
           + 0.3 * (d.sev == "moderate") * after + 0.8 * np.log(d.richness))
    d["open"] = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    r, nn, nf = fit3(d, "open")
    assert abs(r["high_after"][0] - 1.0) < 0.25, r["high_after"]
    assert abs(r["log_rich"][0] - 0.8) < 0.15, r["log_rich"]
    assert r["high_after"][1] < r["high_after"][0] < r["high_after"][2]
    assert nf == 40


@test
def frame_indices_and_offset():
    """Hand-checked dNBR, RdNBR and RBR formulas with the MTBS offset subtracted."""
    import severity as r1
    t = {"p1": {("c", "none", "median"): (0.6, 0.1), "offset": 50.0, "fire": "A", "CBI": 2.0}}
    d = 0.5 - 0.05
    assert abs(r1.frame(t, "c", "none", "median", "dNBR", "mtbs").x.iloc[0] - d) < 1e-12
    assert abs(r1.frame(t, "c", "none", "median", "RdNBR", "mtbs").x.iloc[0] - d / np.sqrt(0.6)) < 1e-12
    assert abs(r1.frame(t, "c", "none", "median", "RBR", "none").x.iloc[0] - 0.5 / 1.601) < 1e-12
    t["p2"] = {("c", "none", "median"): (0.3, 0.2), "offset": np.nan, "fire": "B", "CBI": 1.0}
    assert len(r1.frame(t, "c", "none", "median", "RdNBR", "mtbs")) == 1  # missing offset -> skip
    assert len(r1.frame(t, "c", "none", "median", "RdNBR", "none")) == 2


@test
def cbi_classes():
    """Check CBI cutoffs at 1.25 and 2.25."""
    import severity as r1
    assert list(np.digitize([0.0, 1.24, 1.25, 2.24, 2.25, 3.0], r1.R1_CUTS)) == [0, 0, 1, 1, 2, 2]


@test
def accuracy_scores_hand_computed():
    """Check accuracy and Pontius disagreement against a hand-calculated confusion matrix."""
    import severity as me
    cm = np.array([[50, 10, 0], [5, 20, 5], [0, 5, 5]])
    s = me.scores(cm)
    assert abs(s[0] - 75 / 100) < 1e-12
    assert abs(s[1] - 50 / 60) < 1e-12 and abs(s[6] - 5 / 10) < 1e-12
    q = 0.5 * np.abs(cm.sum(1) / 100 - cm.sum(0) / 100).sum()
    assert abs(s[7] - q) < 1e-12 and abs(s[8] - (0.25 - q)) < 1e-12
    perfect = me.scores(np.diag([10, 20, 30]))
    assert perfect[0] == 1 and perfect[7] == 0 and perfect[8] == 0


@test
def error_matrix_columns_sum_to_one():
    import severity as me
    f = pd.DataFrame({"map": [0, 0, 1, 2, 2, 1, 0], "field": [0, 1, 1, 2, 1, 0, 0]})
    P = me.error_matrix(f)
    assert np.allclose(P.sum(0), 1) and abs(P[0, 0] - 2 / 3) < 1e-12


@test
def mpow_integer_and_fractional():
    import severity as me
    Q = np.array([[0.9, 0.1, 0.02], [0.08, 0.8, 0.08], [0.02, 0.1, 0.9]])
    P = Q @ Q
    assert np.allclose(me.mpow(P, 2), P @ P)
    half = me.mpow(P, 0.5)
    assert half is not None and np.allclose(half, Q, atol=1e-9)  # sqrt(Q^2) should give Q back
    bad = np.array([[0.5, 0.6, 0.0], [0.5, 0.4, 0.0], [0.0, 0.0, 1.0]])
    assert me.mpow(bad, 0.5) is None
    neg = np.array([[0.9, 0.2, 0.0], [0.1, 0.7, 0.2], [0.0, 0.1, 0.8]])
    assert me.mpow(neg, 0.5) is None
    assert me.grid(bad) == me.MAP_INTEGER


@test
def draw_follows_error_matrix():
    """Check SIMEX relabeling follows column probs of P (identity leaves classes untouched)."""
    import severity as me
    rng = np.random.default_rng(3)
    u = np.r_[np.zeros(60000), np.full(60000, 2.0), [np.nan]]
    assert np.array_equal(me.draw(u, np.eye(3), rng)[:-1], u[:-1])
    P = np.array([[0.8, 0.3, 0.05], [0.15, 0.5, 0.25], [0.05, 0.2, 0.7]])
    new = me.draw(u, P, rng)
    assert np.isnan(new[-1])
    for cls in (0, 2):
        freq = np.bincount(new[:-1][u[:-1] == cls].astype(int), minlength=3) / 60000
        assert np.allclose(freq, P[:, cls], atol=0.01), (cls, freq)


@test
def extrapolation_recovers_curve():
    import severity as me
    th = {lam: np.array([2 - 0.5 * lam + 0.1 * lam ** 2]) for lam in (0.0, 1.0, 2.0, 3.0)}
    assert abs(me.extrapolate(th, "quadratic")[0] - (2 + 0.5 + 0.1)) < 1e-9
    th2 = {lam: np.array([1.0 - 0.2 * lam]) for lam in (0.0, 1.0, 2.0, 3.0)}
    assert abs(me.extrapolate(th2, "linear")[0] - 1.2) < 1e-9
    th3 = {lam: np.array([np.exp(-0.3 * lam)]) for lam in (0.0, 1.0, 2.0, 3.0)}
    assert abs(me.extrapolate(th3, "loglinear")[0] - np.exp(0.3)) < 1e-9
    mixed = {0.0: np.array([0.1]), 1.0: np.array([-0.1]), 2.0: np.array([0.05]), 3.0: np.array([0.0])}
    assert np.isnan(me.extrapolate(mixed, "loglinear")[0])


@test
def predict_helpers():
    assert np.isfinite(logit_share(0, 10)) and np.isfinite(logit_share(10, 10))
    assert abs(logit_share(5, 10)) < 1e-12
    assert [size_word(g) for g in (0.019, 0.02, 0.05, 0.051)] == ["negligible", "small", "small", "substantial"]


@test
def per_fire_auc_rules():
    """Check minimum sample filter and AUC gain sign per fire."""
    rng = np.random.default_rng(5)
    y = np.r_[np.ones(10), np.zeros(10)]
    d = pd.DataFrame({"fire_id": "A", "cell": "c", "y": y.astype(int), "p_base": rng.random(20),
                      "p_full": y + 0.01 * rng.random(20)})
    small = pd.DataFrame({"fire_id": "B", "cell": "c", "y": [1, 1, 0, 0, 0], "p_base": 0.5, "p_full": 0.5})
    f = per_fire(pd.concat([d, small]), "y")
    assert list(f.fire_id) == ["A"] and abs(f.auc_full.iloc[0] - 1.0) < 1e-12


@test
def wilson_interval():
    """Quick check on the Wilson CI (16/21 -> 0.55 to 0.89)."""
    import birds as lc
    p, lo, hi = lc.wilson(16, 21)
    assert (round(p, 2), round(lo, 2), round(hi, 2)) == (0.76, 0.55, 0.89), (p, lo, hi)


def tests():
    failed = 0
    for f in TESTS:
        try:
            f()
            print(f"PASS  {f.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {f.__name__}\n" + "".join("      " + l for l in traceback.format_exc().splitlines(True)))
    print(f"\n{len(TESTS) - failed} of {len(TESTS)} passed")
    sys.exit(1 if failed else 0)


STEPS = {"controls": controls, "tests": tests,
         "event": event, "predict": predict_power, "bridge": bridge, "simex": simex, "h4": h4, "snapshot": snapshot,
         "r1keys": r1keys, "pvalues": pvalues, "water": water, "edge": edge, "ebd": ebd_checks, "h4set": h4set,
         "records": records, "h2thresh": h2thresh, "h2fixed": h2fixed}

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "simex":
        simex(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif step in STEPS:
        STEPS[step]()
    else:
        sys.exit(__doc__)
