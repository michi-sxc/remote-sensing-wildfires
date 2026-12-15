"""All figures for the report: 300 dpi png + pdf into figures/report/. `figures.py all`, or name them
one by one (`figures.py f0 f8`). one colorblind-safe palette everywhere: orange = open-country,
green = canopy, purple = woodpeckers, blue = waterbirds."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
FIG = ROOT / "figures"

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GROUP = {"open": "#d55e00", "canopy": "#009e73", "woodpecker": "#cc79a7", "water": "#0072b2"}
GNAME = {"open": "Open-country", "canopy": "Canopy", "woodpecker": "Woodpeckers", "water": "Waterbirds (control)"}
SEV3 = ["#f0956a", "#d24f27", "#8a1c10"]  # low / mod / high severity ramp
HEAT_RAMP = ["#fdf3ee", "#fad7c6", "#f5b597", "#f0956a", "#e2703f", "#d24f27", "#ae351a", "#8a1c10", "#5c1208"]
FIRE = "#8a1c10"  # map fire markers
THR = (0.166, 0.762)  # R1 field-calibrated cutoffs
W_FULL, W_HALF = 4.8, 2.35  # LNCS text width in inches (12.2 cm)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 6, "axes.labelsize": 7.5, "axes.labelcolor": INK2,
    "axes.labelpad": 4, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True,
    # clean look without tick marks
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "xtick.major.pad": 3.5, "ytick.major.pad": 3.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "text.color": INK, "legend.frameon": False,
    "legend.fontsize": 7, "legend.handletextpad": 0.4, "lines.solid_capstyle": "round",
    "grid.color": GRID, "grid.linewidth": 0.5, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 150,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote", name, flush=True)


def fires95():
    return json.loads((DATA / "fire_h3h4" / "fires.geojson").read_text())["features"]


def to_albers(lon, lat):
    from pyproj import Transformer
    return Transformer.from_crs(4326, 5070, always_xy=True).transform(lon, lat)


def panel_label(ax, s):
    ax.set_title(s, loc="left", pad=4)


# Fig 2: study area map
def f1():
    import shapefile
    from shapely.geometry import shape
    st = shapefile.Reader(str(ROOT / "data" / "raw" / "census_states" / "cb_2018_us_state_20m.shp"))
    west = {"WA", "OR", "CA", "ID", "NV", "MT", "WY", "UT", "CO", "AZ", "NM", "SD", "NE", "ND", "TX", "OK", "KS"}
    fig, ax = plt.subplots(figsize=(W_FULL * 0.62, W_FULL * 0.78))
    for rec, shp in zip(st.records(), st.shapes()):
        if rec["STUSPS"] not in west:
            continue
        g = shape(shp.__geo_interface__)
        for poly in getattr(g, "geoms", [g]):
            x, y = to_albers(*np.array(poly.exterior.coords).T)
            ax.fill(x, y, facecolor="#f6f5f2", edgecolor=AXIS, linewidth=0.5, zorder=1)
    # validation CBI plots
    p = pd.DataFrame(json.loads((DATA / "fire_pilot" / "cbi_plots.json").read_text()))
    p = p[p.CBI.notna() & p.Fireyear.between(1999, 2013) & (p.lon < -102)]
    import severity as r1_severity
    q = r1_severity.picotte()
    for d, lab in ((p, "CBI plots 1999–2013"), (q, "CBI plots 2014–2017")):
        x, y = to_albers(d.lon.to_numpy(), d.lat.to_numpy())
        old = "1999" in lab
        ax.scatter(x, y, s=12 if old else 6, marker="+" if old else "x", linewidths=0.8 if old else 0.7, color=MUTED if old else INK2, zorder=2, label=lab)
    for src, lab, face in (("pilot", "Fires 2012–2019 (47)", "white"), ("confirm", "Fires 2020–2022 (48)", FIRE)):
        fs = [f for f in fires95() if f["properties"]["src"] == src]
        x, y = to_albers(np.array([f["properties"]["longitude"] for f in fs]), np.array([f["properties"]["latitude"] for f in fs]))
        a = np.array([f["properties"]["acres"] for f in fs]) * 0.4047
        ax.scatter(x, y, s=6 + 26 * np.sqrt(a / 100000), facecolor=face, edgecolor=FIRE, linewidths=0.7, zorder=3, alpha=0.9, label=lab)
    # 5-deg lat/lon grid
    for lon in range(-125, -99, 5):
        lat = np.linspace(28, 52, 100)
        gx, gy = to_albers(np.full_like(lat, lon), lat)
        ax.plot(gx, gy, color=GRID, linewidth=0.4, zorder=0.5)
        bx, by = to_albers(lon, 30.6)
        if -2.4e6 < bx < -0.6e6:
            ax.text(bx, 1.07e6, f"{abs(lon)}°W", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    for lat in range(30, 51, 5):
        lon_ = np.linspace(-130, -95, 100)
        gx, gy = to_albers(lon_, np.full_like(lon_, lat))
        ax.plot(gx, gy, color=GRID, linewidth=0.4, zorder=0.5)
        ex = np.interp(-0.56e6, np.asarray(gx), np.asarray(gy))  # y-pos of lat label on right edge
        if 1.2e6 < ex < 3.2e6:
            ax.text(-0.57e6, ex, f"{lat}°N", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    # scale bar + north arrow
    sx, sy = -2.42e6, 1.27e6
    ax.plot([sx, sx + 250e3], [sy, sy], color=INK, linewidth=1.5, zorder=4)
    for t_, lab in ((0, "0"), (250e3, "250 km")):
        ax.plot([sx + t_, sx + t_], [sy, sy + 18e3], color=INK, linewidth=0.8, zorder=4)
        ax.text(sx + t_, sy + 30e3, lab, ha="center", va="bottom", fontsize=6.5, color=INK)
    nx, ny = -2.30e6, 1.52e6
    ax.annotate("", xy=(nx, ny + 120e3), xytext=(nx, ny), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0), zorder=4)
    ax.text(nx, ny + 135e3, "N", ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK)
    ax.set_aspect("equal")
    ax.set_xlim(-2.45e6, -0.55e6)
    ax.set_ylim(1.05e6, 3.25e6)
    ax.axis("off")
    # legend size references
    handles, labels = ax.get_legend_handles_labels()
    for a in (10000, 100000):
        handles.append(ax.scatter([], [], s=6 + 26 * np.sqrt(a / 100000), facecolor="#d4d4cf", edgecolor=MUTED, linewidths=0.6))
        labels.append(f"{a:,} ha burned")
    # reorder legend into 2 neat columns
    order = [0, 1, 4, 2, 3, 5]
    leg = ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(0.0, -0.01),
                    ncol=2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(INK2)
    for h in leg.legend_handles[3:5]:   # keep fire-set legend dots the same size
        h.set_sizes([30])
    save(fig, "f1_study_area")


# Fig 3: single-fire severity example (CZU)
def f2():
    from affine import Affine
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform as stf
    c = pd.read_csv(DATA / "fire_h3h4" / "checklists.csv")
    c = c[(c.richness >= 1) & (c.period == "after")]
    fx = {f["properties"]["fire_id"]: f for f in fires95()}
    cand = c[c.fire_id.isin([k for k, f in fx.items() if f["properties"]["src"] == "confirm"])].groupby("fire_id").size().sort_values()
    fid = cand.index[-1]
    f = fx[fid]
    z = np.load(DATA / "fire_r1" / "nbr" / f"{fid}.npz")
    pre, post = z["pre_none"].astype(float), z["post_none"].astype(float)
    off = float(f["properties"]["dnbr_offst"] or 0)
    with np.errstate(all="ignore"):
        rd = (pre - post - off / 1000) / np.sqrt(np.maximum(np.abs(pre), 0.001))
    t = Affine(*z["tf"])
    h, w = rd.shape
    from rasterio.features import geometry_mask
    from shapely.geometry import mapping
    gu0 = stf(Transformer.from_crs(4326, int(z["epsg"]), always_xy=True).transform, shape(f["geometry"]))
    near = ~geometry_mask([mapping(gu0.buffer(1000))], out_shape=rd.shape, transform=t)
    rd = np.where(near & (np.abs(pre) >= 0.05), rd, np.nan)  # mask water/bare rock
    ext = (t.c, t.c + w * t.a, t.f + h * t.e, t.f)
    epsg = int(z["epsg"])
    gu = stf(Transformer.from_crs(4326, epsg, always_xy=True).transform, shape(f["geometry"]))
    k = c[c.fire_id == fid]
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(k.lon.to_numpy(), k.lat.to_numpy())
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, W_FULL * 0.5), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("sev", HEAT_RAMP)
    im = axs[0].imshow(rd * 1000, extent=ext, cmap=cmap, vmin=0, vmax=1200, interpolation="nearest")
    cls = np.where(np.isfinite(rd), np.digitize(rd, THR), np.nan)
    axs[1].imshow(cls, extent=ext, cmap=ListedColormap(SEV3), norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3), interpolation="nearest")
    for ax in axs:
        for poly in getattr(gu, "geoms", [gu]):
            ax.plot(*poly.exterior.xy, color=INK, linewidth=0.6)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ok = k.open.to_numpy() == 1
    axs[1].scatter(x[~ok], y[~ok], s=9, facecolor="white", edgecolor=INK, linewidths=0.5, label="no open-country species", zorder=3)
    axs[1].scatter(x[ok], y[ok], s=9, facecolor=INK, edgecolor="white", linewidths=0.4, label="open-country species present", zorder=4)
    panel_label(axs[0], "a  RdNBR")
    panel_label(axs[1], "b  Severity class and post-fire checklists")
    cb = fig.colorbar(im, ax=axs[0], shrink=0.6, aspect=24, pad=0.03)
    cb.set_label("RdNBR (MTBS offset applied)", color=INK2)
    cb.outline.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c_) for c_ in SEV3]
    l1 = axs[1].legend(handles, ["low (< 166)", "moderate", "high (≥ 762)"], loc="upper left", bbox_to_anchor=(1.0, 1.0), title="Severity", title_fontsize=7.5)
    axs[1].add_artist(l1)
    axs[1].legend(loc="upper left", bbox_to_anchor=(1.0, 0.55), title="Checklists, years 1–5", title_fontsize=7.5)
    for ax in axs:
        ax.set_xlim(gu.bounds[0] - 3000, gu.bounds[2] + 3000)
        ax.set_ylim(gu.bounds[1] - 3000, gu.bounds[3] + 3000)
        x0, y0 = ax.get_xlim()[0] + 1000, ax.get_ylim()[0] + 1200
        ax.plot([x0, x0 + 5000], [y0, y0], color=INK, linewidth=1.5)
        ax.text(x0 + 2500, y0 + 500, "5 km", ha="center", fontsize=7, color=INK)
    # north arrow
    axs[0].annotate("", xy=(0.92, 0.9), xytext=(0.92, 0.76), xycoords="axes fraction", 
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    axs[0].text(0.92, 0.915, "N", transform=axs[0].transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=INK)
    print("   example fire", fid, f["properties"]["fire_name"], "after-fire checklists", len(k))
    save(fig, "f2_severity_example")


# Fig 4: Landsat vs CBI scatter
def f3():
    import severity as r1
    old = r1.variant_table(r1.R1_OUT / "plot_scenes.csv")
    new = r1.variant_table(r1.R1_OUT / "plot_scenes_2014.csv")
    v = ("c", "none", "median", "RdNBR", "mtbs")
    do, dn = r1.frame(old, *v), r1.frame(new, *v)
    fa, fb = r1.iso(do.x, do.cbi), r1.iso(dn.x, dn.cbi)
    xs = np.linspace(-0.3, 1.6, 400)
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, W_FULL * 0.42), sharey=True, constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("b", HEAT_RAMP[1:])
    axs[0].hexbin(do.x.clip(-0.3, 1.6) * 1000, do.cbi, gridsize=(38, 16), cmap=cmap, mincnt=1, linewidths=0.2, edgecolors="white")
    axs[0].plot(xs * 1000, fa.predict(xs), color=INK, linewidth=1.6)
    panel_label(axs[0], f"a  Field plots 1999–2013 ({len(do):,})")
    axs[0].text(0.98, 0.04, "cross-validated R² 0.41", transform=axs[0].transAxes, ha="right", color=INK2, fontsize=7)
    axs[1].scatter(dn.x.clip(-0.3, 1.6) * 1000, dn.cbi, s=4, color=MUTED, alpha=0.6, linewidths=0)
    axs[1].plot(xs * 1000, fa.predict(xs), color=INK, linewidth=1.6)
    axs[1].plot(xs * 1000, fb.predict(xs), color=INK2, linewidth=1.2, linestyle=(0, (4, 2)))
    fig.legend([plt.Line2D([], [], color=INK, linewidth=1.6), plt.Line2D([], [], color=INK2, linewidth=1.2, linestyle=(0, (4, 2)))],
               ["isotonic curve fitted on 1999–2013", "isotonic curve fitted on 2014–2017"], loc="outside lower center",
               ncol=2)
    panel_label(axs[1], f"b  Field plots 2014–2017 ({len(dn):,})")
    axs[1].text(0.98, 0.04, "transfer R² 0.36", transform=axs[1].transAxes, ha="right", color=INK2, fontsize=7)
    for ax in axs:
        for c_ in (1.25, 2.25):
            ax.axhline(c_, color=GRID, linewidth=0.8, zorder=0)
        ax.set_xlim(-300, 1600)
        ax.set_ylim(-0.05, 3.05)
        ax.set_xlabel("RdNBR (MTBS offset applied)")
    axs[0].set_ylabel("Composite Burn Index (field)")
    save(fig, "f3_severity_validation")


# extra: 72 severity variants
def f4():
    r = pd.read_csv(DATA / "fire_r1" / "r1_validation.csv")
    fig, ax = plt.subplots(figsize=(W_FULL, W_FULL * 0.33))
    rows = {"dNBR": 0, "RBR": 1, "RdNBR": 2}
    rng = np.random.default_rng(1)
    r["y"] = [rows[i] + rng.uniform(-0.18, 0.18) for i in r["index"]]
    for _, q in r.iterrows():
        y = q.y
        ax.scatter(q.cv_R2_common, y, s=14, facecolor=MUTED if q.composite == "median" else "white", edgecolor=MUTED, linewidths=0.6, zorder=2)
    marks = {("RdNBR", "mtbs", "30 m", "median", "none"): ("chosen product", INK), ("RdNBR", "none", "30 m", "median", "none"): ("H3 product", INK2),
             ("dNBR", "mtbs", "30 m", "median", "none"): ("H2 product", INK2)}
    for (ix, off, sc, comp, hm), (lab, col) in marks.items():
        q = r[(r["index"] == ix) & (r.offset == off) & (r.scale == sc) & (r.composite == comp) & (r.harmonise == hm)].iloc[0]
        ax.scatter(q.cv_R2_common, q.y, s=30, facecolor=col, edgecolor="white", linewidths=1.0, zorder=3)
        ax.annotate(lab, (q.cv_R2_common, q.y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7, color=col)
    ax.set_yticks(list(rows.values()), list(rows.keys()))
    ax.set_ylim(-0.6, 2.7)
    ax.set_xlabel("Cross-validated R² against CBI (4,320 plots common to all 72 variants)")
    ax.grid(axis="x")
    ax.scatter([], [], s=14, facecolor=MUTED, edgecolor=MUTED, label="median composite")
    ax.scatter([], [], s=14, facecolor="white", edgecolor=MUTED, label="paired scenes")
    ax.legend(loc="upper left", ncol=2)
    panel_label(ax, "Severity variants: index × composite × offset × pixel × harmonisation")
    save(fig, "f4_severity_variants")


# Fig 6: H1 burn vs ring per fire
def f5():
    import birds as ct
    fires, b = ct.confirm_load()
    excl = pd.read_csv(DATA / "fire_confirm" / "exclusions.csv")
    full = ct.confirm_cells(b, fires, lambda y, fy: "before" if y < fy else "after")
    full = full.loc[full.index.intersection(excl.fire_id[excl.kept])]
    ev = full[ct.confirm_enough(full, "all", 100)]
    sets = {"open": ev, "canopy": ev[(ev[("canopy", "in", "before")] >= 5) & (ev[("canopy", "ring", "before")] >= 5)],
            "woodpecker": ev, "water": ev[(ev[("water", "in", "before")] >= 5) & (ev[("water", "ring", "before")] >= 5)]}
    fig, ax = plt.subplots(figsize=(W_FULL * 0.78, W_FULL * 0.5))
    rng = np.random.default_rng(3)
    order = ["open", "canopy", "woodpecker", "water"]
# hardcoded from the confirmation run so CIs match the shared RNG stream
    registered = {"open": (0.342, 0.186, 0.573), "canopy": (-0.239, -0.518, -0.092),
                  "woodpecker": (0.481, 0.233, 0.650), "water": (-0.056, -0.259, 0.257)}
    for i, g in enumerate(order):
        d = ct.confirm_delta(sets[g], g).dropna()
        m, lo, hi = registered[g]
        assert abs(np.median(d) - m) < 0.0015, (g, np.median(d), m)
        y = len(order) - 1 - i
        ax.scatter(d.clip(-3, 3), y + rng.uniform(-0.22, 0.22, len(d)), s=11, color=GROUP[g], alpha=0.6,
                   edgecolors="white", linewidths=0.4, zorder=2)
        ax.plot([lo, hi], [y, y], color=INK, linewidth=1.8, solid_capstyle="round", zorder=4)
        ax.scatter([m], [y], s=30, color=INK, edgecolor="white", linewidths=1, zorder=5)
        ax.text(-2.95, y + 0.3, f"{m:+.2f} ({lo:+.2f} to {hi:+.2f}), {len(d)} fires", va="bottom", fontsize=7, color=INK2)
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.set_yticks(range(len(order)), [GNAME[g] for g in order][::-1])
    for t, g in zip(ax.get_yticklabels(), order[::-1]):
        t.set_color(INK)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.45, len(order) - 0.35)
    ax.set_xlabel("Δ, inside the burn against the 2–10 km ring, after against before\n(values beyond ±3 drawn at the edge)")
    ax.grid(axis="x")
    save(fig, "f5_h1_per_fire")


# extra: H3 across spatial scales
def h3_by_scale():
    from pyproj import Transformer
    from scipy.ndimage import uniform_filter
    import birds as h3h4
    c = pd.read_csv(DATA / "fire_h3h4" / "checklists.csv")
    c = c[c.richness >= 1].reset_index(drop=True)
    out = {}
    for size, lab in ((1, "90 m"), (3, "270 m"), (5, "450 m")):
        if size == 1:
            cc = c
        else:
            v = np.full(len(c), np.nan)
            for fid, k in c.groupby("fire_id"):
                z = np.load(DATA / "fire_h3h4" / "rdnbr" / f"{fid}.npz")
                a = z["rdnbr"].astype(float)
                ok = np.isfinite(a)
                s, n = uniform_filter(np.where(ok, a, 0.0), size, mode="constant"), uniform_filter(ok.astype(float), size, mode="constant")
                with np.errstate(all="ignore"):
                    m = np.where(n >= 0.5, s / n, np.nan)
                t0, _, t2, _, t4, t5 = z["tf"]
                x, y = Transformer.from_crs(4326, int(z["epsg"]), always_xy=True).transform(k.lon.to_numpy(), k.lat.to_numpy())
                col, row = ((x - t2) / t0).astype(int), ((y - t5) / t4).astype(int)
                inb = (row >= 0) & (row < a.shape[0]) & (col >= 0) & (col < a.shape[1])
                v[k.index[inb]] = m[row[inb], col[inb]]
            cc = c.assign(sev=pd.cut(v, [-np.inf, 316, 640, np.inf], labels=["low", "moderate", "high"], right=False))
        for g in ("open", "canopy"):
            out[(lab, g)] = h3h4.fit3(cc, g)[0]
            print("   fitted", lab, g, flush=True)
    return out


def f6():
    cache = DATA / "fire_h3h4" / "fig_h3_by_scale.json"
    if cache.exists():
        res = {tuple(k.split("|")): v for k, v in json.loads(cache.read_text()).items()}
    else:
        res = h3_by_scale()
        cache.write_text(json.dumps({"|".join(k): {t: list(map(float, e)) for t, e in v.items()} for k, v in res.items()}))
    fig, ax = plt.subplots(figsize=(W_FULL, W_FULL * 0.42))
    scales = ["90 m", "270 m", "450 m"]
    shapes = {"90 m": "o", "270 m": "s", "450 m": "D"}
    rows = [("open", "high_after", "Open-country, high severity"), ("open", "moderate_after", "Open-country, moderate"),
            ("canopy", "high_after", "Canopy, high severity"), ("canopy", "moderate_after", "Canopy, moderate")]
    for i, (g, term, lab) in enumerate(rows):
        y0 = len(rows) - 1 - i
        for j, s in enumerate(scales):
            e, lo, hi = res[(s, g)][term]
            y = y0 + (1 - j) * 0.22
            ax.plot(np.exp([lo, hi]), [y, y], color=GROUP[g], linewidth=1.8, solid_capstyle="round")
            ax.scatter(np.exp(e), y, marker=shapes[s], s=26, color=GROUP[g], edgecolor="white", linewidths=0.8, zorder=3,
                       label=s if i == 0 else None)
    ax.axvline(1, color=AXIS, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.4, 0.6, 1, 1.5, 2.5, 4, 6], ["0.4", "0.6", "1", "1.5", "2.5", "4", "6"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(rows)), [r[2] for r in rows][::-1])
    ax.set_xlabel("Odds ratio after vs before the fire, relative to low-severity locations (95% CI)")
    leg = ax.legend(title="Severity averaged over", loc="lower right", title_fontsize=7.5)
    for h in leg.legend_handles:
        h.set_color(MUTED)
    ax.grid(axis="x")
    panel_label(ax, "Checklist-level response to local severity (H3), 95 fires (33,368 open / 33,105 canopy checklists)")
    save(fig, "f6_h3_by_scale")


# Fig 8: H4 trait gradient
def f7():
    s = pd.read_csv(DATA / "fire_h3h4" / "h4_species.csv", index_col=0).dropna(subset=["density"])
    fig, ax = plt.subplots(figsize=(W_FULL * 0.85, W_FULL * 0.58))
    rng = np.random.default_rng(5)
    labs = {1: "dense", 2: "semi-open", 3: "open"}
    s["x"] = s.density + rng.uniform(-0.18, 0.18, len(s))
    for d in (1, 2, 3):
        q = s[s.density == d]
        ax.scatter(q.x, q.response, s=14, color=MUTED, alpha=0.75, edgecolors="white", linewidths=0.4, zorder=2)
        ax.plot([d - 0.28, d + 0.28], [q.response.median()] * 2, color=INK, linewidth=2, solid_capstyle="round", zorder=3)
    common = {"Poecile rufescens": "Chestnut-backed Chickadee", "Hesperiphona vespertina": "Evening Grosbeak",
              "Spinus lawrencei": "Lawrence's Goldfinch", "Zonotrichia leucophrys": "White-crowned Sparrow"}
    for _, q in pd.concat([s.nsmallest(2, "response"), s.nlargest(2, "response")]).iterrows():
        ax.annotate(common.get(q["name"], q["name"]), (q.x, q.response), xytext=(6, 0), textcoords="offset points",
                    fontsize=6.8, color=INK2, va="center", style="normal" if q["name"] in common else "italic")
    ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    n_per = s.groupby("density").size()  # show species counts under x-axis labels
    ax.set_xticks([1, 2, 3], [f"{labs[i]}\n{n_per[i]} species" for i in (1, 2, 3)])
    ax.set_xlabel("AVONET habitat density")
    ax.set_ylabel("Species response (median Δ across fires)")
    ax.set_ylim(-1.3, 1.1)
    ax.set_xlim(0.5, 3.75)
    ax.grid(axis="y")
    ax.text(0.0, 1.03, "Spearman +0.40 (95% +0.12 to +0.47); PGLS slope +0.15 (+0.08 to +0.22)", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=7, color=INK2)  # place stats text above the plot
    save(fig, "f7_h4_species")


# Fig A1: robustness overview
def f8():
    b = pd.read_csv(DATA / "fire_r1" / "r1_partb.csv")
    b = b[b.harmonise == "none"]
    # H1 robustness rows
    h1 = [("As prespecified (2–10 km ring)", (0.342, 0.186, 0.573), (-0.239, -0.518, -0.092)),
          ("June–July records only", (0.444, 0.269, 0.595), (-0.456, -0.564, -0.073)),
          ("Near ring 2–5 km", (0.396, 0.268, 0.555), (-0.423, -0.547, -0.087)),
          ("Far ring 5–10 km", (0.391, 0.134, 0.634), (-0.248, -0.595, -0.029)),
          ("Without logged fires", (0.342, 0.186, 0.619), (-0.234, -0.487, -0.088)),
          ("Balanced rings only (11 fires)", (0.745, 0.334, 1.177), (-0.228, -0.779, 0.359))]
    # H3 robustness rows
    h3 = [("As prespecified (RdNBR, 90 m)", (1.032, 0.616, 1.448), (-0.459, -0.676, -0.243)),
          ("Exact conditional logit", (1.027, 0.612, 1.437), (-0.455, -0.697, -0.266)),
          ("Without logged checklists", (1.041, 0.616, 1.467), (-0.364, -0.611, -0.117)),
          ("Without water-like cells (post hoc)", (1.086, 0.687, 1.484), (-0.480, -0.718, -0.242)),
          ("Sites surveyed before and after (prespecified, unmasked)", (0.558, -0.044, 1.160), (-0.282, -0.622, 0.058)),
          ("Sites surveyed before and after (water-masked)", (0.634, 0.028, 1.239), (-0.268, -0.648, 0.111)),
          ("Severity averaged, 270 m (water-masked)", (1.496, 1.091, 1.901), (-0.573, -0.985, -0.161)),
          ("Severity averaged, 450 m (water-masked)", (1.590, 1.367, 1.813), (-0.725, -1.271, -0.180))]
    for _, q in b.iterrows():
        lab = f"{q['index']}{' (MTBS offset)' if q.offset == 'mtbs' else ''}, field thresholds"
        h3.append((lab, (q.H3_open, q.H3_open_lo, q.H3_open_hi), (q.H3_canopy, q.H3_canopy_lo, q.H3_canopy_hi)))
    e = pd.read_csv(DATA / "fire_r5" / "c1_era_cutoffs.csv")
    for _, q in e.iterrows():
        lab = f"{q['index']}{' (MTBS offset)' if q.offset == 'mtbs' else ''}, era-specific thresholds"
        h3.append((lab, (q.H3_open, q.H3_open_lo, q.H3_open_hi), (q.H3_canopy, q.H3_canopy_lo, q.H3_canopy_hi)))
    fig, axs = plt.subplots(2, 1, figsize=(W_FULL, W_FULL * 1.18), gridspec_kw={"height_ratios": [len(h1), len(h3)], "hspace": 0.28})
    for ax, rows, title, xl in ((axs[0], h1, "a  Burn–ring contrast", "Δ, burn against ring, after against before"),
                                (axs[1], h3, "b  Local-severity effect", "High severity × after (log-odds)")):
        for i, (lab, o, c) in enumerate(rows):
            y = len(rows) - 1 - i
            for g, (e, lo, hi), dy in (("open", o, 0.14), ("canopy", c, -0.14)):
                ax.plot([lo, hi], [y + dy] * 2, color=GROUP[g], linewidth=1.6, solid_capstyle="round")
                ax.scatter(e, y + dy, s=16, color=GROUP[g], edgecolor="white", linewidths=0.6, zorder=3,
                           marker="o" if g == "open" else "s")
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.axhline(len(rows) - 1.5, color=GRID, linewidth=0.6)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=7)
        ax.set_xlabel(xl)
        ax.grid(axis="x")
        panel_label(ax, title)
    hs = [plt.Line2D([], [], color=GROUP[g], linewidth=1.6, marker="o" if g == "open" else "s", markersize=4)
          for g in ("open", "canopy")]
    fig.legend(hs, ["Open-country birds", "Canopy birds"], loc="lower center", bbox_to_anchor=(0.6, 0.0), ncol=2)
    fig.subplots_adjust(left=0.43, right=0.98, top=0.96, bottom=0.1)
    save(fig, "f8_robustness")


# extra: 2012-2019 vs 2020-2022 severity
def f9():
    r = pd.read_csv(DATA / "fire_h3h4" / "s6_fire_severity.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL * 0.8, W_FULL * 0.38), constrained_layout=True)
    rng = np.random.default_rng(9)
    sets = [("pilot", "2012–2019", "white"), ("confirm", "2020–2022", INK)]
    for ax, col, lab, log in ((axs[0], "high_share", "High-severity share of burned area", False),
                              (axs[1], "aw_patch_ha", "Area-weighted high-severity patch (ha)", True)):
        for i, (s, name, face) in enumerate(sets):
            v = r.loc[r.set == s, col]
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v.clip(lower=1) if log else v, s=12, facecolor=face, edgecolor=INK, linewidths=0.5, zorder=2)
            ax.plot([i - 0.28, i + 0.28], [v.median()] * 2, color=INK2, linewidth=2.2, zorder=3)
        ax.set_xticks([0, 1], [n for _, n, _ in sets])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel(lab)
        if log:
            ax.set_yscale("log")
        ax.grid(axis="y")
    panel_label(axs[0], "a  High-severity share (p = 0.01)")
    panel_label(axs[1], "b  High-severity patch size (p = 0.004)")
    axs[0].set_ylabel("Share of burned area, RdNBR ≥ 640")
    axs[1].set_ylabel("Area-weighted patch size (ha)")
    save(fig, "f9_fire_sets")


# extra: post-fire recovery curves
def f10():
    r = pd.read_csv(DATA / "fire_r4" / "r4a_trajectories.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, W_FULL * 0.4), sharey=True, constrained_layout=True)
    for ax, index in zip(axs, ("NBR", "NDVI")):
        for cls, colour in (("moderate", SEV3[1]), ("high", SEV3[2])):
            q = r[r["class"] == cls].groupby("since")[f"{index}_missing"].quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(q.index, q[0.25], q[0.75], color=colour, alpha=0.18, linewidth=0)
            ax.plot(q.index, q[0.5], color=colour, linewidth=2, marker="o", markersize=4)
            ax.text(5.08, q[0.5].iloc[-1], cls, color=INK2, fontsize=7, va="center")
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlim(0.8, 5.7)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Summers after the fire")
        ax.grid(axis="y")
        panel_label(ax, f"{'a' if index == 'NBR' else 'b'}  {index}")
    axs[0].set_ylabel("Share of first-summer loss still missing")
    save(fig, "f10_recovery")


# Fig 9: Fontaine & Kennedy comparison
def f11():
    import re
    from scipy.stats import spearmanr
    lit = DATA / "fire_lit"
    fk = pd.read_csv(lit / "fk2012_birds.csv")
    fk = fk[(fk.treatment == "high") & fk.our_key.notna()].assign(our_key=lambda d: d.our_key.astype(int))
    resp = pd.read_csv(lit / "responses.csv", index_col=0)
    resp["focal"] = resp.focal.fillna("")
    d = fk.merge(resp, left_on="our_key", right_index=True)
    out = (lit / "test_output.txt").read_text(encoding="utf-8")
    stats = {k: re.search(rf"^{k} .*?species (\d+); Spearman ([+-][\d.]+) \(95% ([+-][\d.]+) to ([+-][\d.]+)\)", out, re.M).groups()
             for k in ("C1", "C2")}
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, W_FULL * 0.62), constrained_layout=True)
    for ax, col, key, title in ((axs[0], "perimeter", "C1", "a  Whole burned area"),
                                (axs[1], "severity", "C2", "b  High against low severity")):
        q = d.dropna(subset=[col])
        for focal in ("", "open", "canopy", "woodpecker"):
            g = q[q.focal == focal]
            colour = MUTED if focal == "" else GROUP[focal]
            ax.hlines(g[col], g.lo, g.hi, color=colour, alpha=0.25, linewidth=0.8, zorder=1)
            ax.scatter(g.effect, g[col], s=16 if focal else 13, color=colour, edgecolors="white", linewidths=0.6,
                       zorder=3 if focal else 2, label=("Other species (tested)" if focal == "" else f"{GNAME[focal]} (focal, not tested)"))
        top, bottom = q.loc[q[col].idxmax()], q.loc[q[col].idxmin()]
        for is_top, row in ((True, top), (False, bottom)):
            if key == "C2" and is_top:
                ax.annotate(row.common, (row.effect, row[col]), xytext=(-6, 0), textcoords="offset points", ha="right",
                            va="center", fontsize=6.5, color=INK2)
            else:
                ax.annotate(row.common, (row.effect, row[col]), xytext=(6, 0), textcoords="offset points", ha="left",
                            va="center", fontsize=6.5, color=INK2)
        ax.set_xlabel("Field effect of high-severity fire")
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=0)
        ax.axvline(0, color=AXIS, linewidth=0.8, zorder=0)
        n, rho, lo, hi = stats[key]
        ax.grid(True)
        # rho subtitle under panel title
        from decimal import Decimal, ROUND_HALF_UP
        fmt2 = lambda v: f"{Decimal(str(float(v))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):+}"
        ax.set_title(title, loc="left", pad=15)
        ax.text(0.0, 1.015, f"ρ = {fmt2(rho)} ({fmt2(lo)} to {fmt2(hi)}), {n} tested species",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=INK2)
    axs[0].set_ylabel("eBird species response (median Δ)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, handletextpad=0.3, columnspacing=1.2)
    save(fig, "f11_literature")


# Fig 1: workflow & study design schematic
def f0():
    """Draws the workflow diagram and schematic burn/ring layout."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
    from matplotlib.path import Path as MPath
    from shapely.geometry import LineString, Point, Polygon

    BAND = "#f5f5f2"
    fig = plt.figure(figsize=(W_FULL, 6.5))

    # panel a: workflow
    ax = fig.add_axes([0.0, 0.43, 1.0, 0.53])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")
    W, H = 19.6, 8.4
    COL = {1: 12.6, 2: 34.4, 3: 56.2, 4: 78.0}
    ROW = {"A": 51.5, "B": 40.5, "C": 29.5, "D": 18.5}
    LANES = {"A": "Satellite", "B": "Field", "C": "Fires", "D": "Birds"}
    for k, (r, name) in enumerate(LANES.items()):
        ax.add_patch(Rectangle((0.3, ROW[r] - 5.5), 99.4, 11.0, facecolor=BAND if k % 2 == 0 else "white",
                               edgecolor="none", zorder=0))
        ax.text(1.0, ROW[r], name, fontsize=7, fontweight="bold", color=INK2, va="center", ha="left")

    def box(col, row, title, detail="", width=W):
        x, y = COL[col], ROW[row]
        ax.add_patch(FancyBboxPatch((x, y - H / 2), width, H, boxstyle="round,pad=0,rounding_size=0.9",
                                    facecolor="white", edgecolor=AXIS, linewidth=0.8, zorder=2))
        cx = x + width / 2
        if detail:
            ax.text(cx, y + 1.7, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, zorder=3)
            ax.text(cx, y - 1.5, detail, ha="center", va="center", fontsize=6.4, color=INK2, linespacing=1.1, zorder=3)
        elif title:
            ax.text(cx, y, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, zorder=3)

    def arrow(p0, p1):
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2",
                                                           color=INK2, linewidth=0.9, shrinkA=0, shrinkB=0), zorder=1)

    right = lambda c, w=W: COL[c] + w
    top = lambda r: ROW[r] + H / 2
    bottom = lambda r: ROW[r] - H / 2

    box(1, "A", "Landsat C2 L2", "summers before\nand after")
    box(2, "A", "NBR composites", "cloud-masked\nmedian")
    box(3, "A", "RdNBR", "90 m grid")
    box(4, "A", "")
    ax.text(COL[4] + W / 2, ROW["A"] + 2.0, "Severity classes", ha="center", va="center", fontsize=7.2,
            fontweight="bold", color=INK, zorder=3)
    for k, (colour, lab) in enumerate(zip(SEV3, ("low", "mod.", "high"))):
        x0 = COL[4] + 2.3 + k * 5.2
        ax.add_patch(Rectangle((x0, ROW["A"] - 1.9), 4.6, 2.0, facecolor=colour, edgecolor="none", zorder=3))
        ax.text(x0 + 2.3, ROW["A"] - 3.1, lab, ha="center", va="center", fontsize=5.8, color=INK2, zorder=3)
    box(3, "B", "CBI field plots", "4,817 + 889 plots\n(30 m validation)")
    box(1, "C", "MTBS perimeters", "forest wildfires\n2012–2022")
    box(2, "C", "Fire selection", "overlap and data\nrules: 95 fires")
    box(3, "C", "Zones", "burn; ring\n2–10 km outside")
    box(1, "D", "eBird records", "May–July,\n2008–2025")
    box(2, "D", "Checklists", "by event;\nspecies groups")
    box(3, "D", "Linked checklists", "severity class, zone (burn or ring)\nand period of each checklist",
        width=right(4) - COL[3])

    for r, cols in (("A", (1, 2, 3)), ("C", (1, 2)), ("D", (1, 2))):
        for c in cols:
            arrow((right(c), ROW[r]), (COL[c + 1], ROW[r]))
    cx3, cx4 = COL[3] + W / 2, COL[4] + W / 2
    arrow((cx3, top("B")), (cx3, bottom("A")))
    arrow((cx3, bottom("C")), (cx3, top("D")))
    arrow((cx4, bottom("A")), (cx4, top("D")))

    # bottom box listing tests
    y_hi, y_lo = 11.8, 0.6
    ax.add_patch(FancyBboxPatch((COL[1], y_lo), right(4) - COL[1], y_hi - y_lo, boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor=BAND, edgecolor=AXIS, linewidth=0.8, zorder=2))
    arrow(((COL[3] + right(4)) / 2, bottom("D")), ((COL[3] + right(4)) / 2, y_hi))
    ax.text(1.0, (y_hi + y_lo) / 2, "Analyses", fontsize=7, fontweight="bold", color=INK2, va="center")
    columns = [(COL[1] + 1.2, "Prespecified", ["H1 burn–ring contrast", "H2 dose–response", "H3 local severity",
                                                "H4 trait gradient"]),
               (COL[2] + 10.0, "Checks", ["robustness (R1–R5)", "field estimates", "map error", "prediction"]),
               (COL[3] + 17.0, "Registered on OSF", ["E1–E4: H1–H3 on", "complete checklists", "with survey effort"])]
    for x, head, lines in columns:
        ax.text(x, y_hi - 1.6, head, fontsize=6.2, color=MUTED, style="italic", va="center", zorder=3)
        for i, line in enumerate(lines):
            ax.text(x, y_hi - 3.75 - i * 2.05, line, fontsize=6.4, color=INK, va="center", zorder=3)
    fig.text(0.006, 0.995, "a", fontsize=9, fontweight="bold", color=INK, va="top")
    fig.text(0.034, 0.995, "Processing chain", fontsize=9, fontweight="bold", color=INK, va="top")

    # panel b: burn + ring schematic
    fig.text(0.006, 0.405, "b", fontsize=9, fontweight="bold", color=INK, va="top")
    fig.text(0.034, 0.405, "Design", fontsize=9, fontweight="bold", color=INK, va="top")
    axm = fig.add_axes([0.0, 0.135, 0.56, 0.255])
    th = np.linspace(0, 2 * np.pi, 240)
    rad = 1 + 0.16 * np.sin(3 * th + 0.4) + 0.08 * np.cos(5 * th + 1.2)
    burn = Polygon(np.c_[rad * np.cos(th), rad * np.sin(th)])
    inner, outer = burn.buffer(0.34, resolution=48), burn.buffer(1.3, resolution=48)
    ring = outer.difference(inner)
    ox, oy = outer.exterior.xy
    axm.fill(ox, oy, facecolor="#f1f0ec", edgecolor="none", zorder=0)
    ix, iy = inner.exterior.xy
    axm.fill(ix, iy, facecolor="white", edgecolor="none", zorder=0)
    for g in (inner, outer):
        gx, gy = g.exterior.xy
        axm.plot(gx, gy, color=MUTED, linewidth=0.7, linestyle=(0, (2.5, 2)), zorder=1)
    cell = 0.115
    centres = np.arange(-1.4, 1.4, cell) + cell / 2
    field = lambda a, b: np.exp(-((a - 0.3) ** 2 + (b - 0.22) ** 2) / 0.16) + 0.8 * np.exp(-((a + 0.42) ** 2 + (b + 0.38) ** 2) / 0.07)
    patches, colours, mods = [], [], []
    for a in centres:
        for b in centres:
            if burn.contains(Point(a, b)):
                k = int(np.digitize(field(a, b), [0.28, 0.62]))
                patches.append(Rectangle((a - cell / 2, b - cell / 2), cell, cell))
                colours.append(SEV3[k])
                if k == 1 and burn.buffer(-cell).contains(Point(a, b)):
                    mods.append((a, b))
    bx, by = burn.exterior.xy
    clip = PathPatch(MPath(np.c_[bx, by]), transform=axm.transData, facecolor="none", edgecolor="none")
    axm.add_patch(clip)
    cells = PatchCollection(patches, facecolor=colours, edgecolor="white", linewidth=0.3, zorder=2)
    axm.add_collection(cells)
    cells.set_clip_path(clip)
    axm.plot(bx, by, color=INK, linewidth=1.1, zorder=3)

    def on_ray(poly, deg):
        a = np.radians(deg)
        hit = LineString([(0, 0), (6 * np.cos(a), 6 * np.sin(a))]).intersection(poly.exterior)
        pts = [hit] if hit.geom_type == "Point" else list(hit.geoms)
        p = max(pts, key=lambda q: q.distance(Point(0, 0)))
        return np.array(p.coords[0])

    rng = np.random.default_rng(11)
    cand = rng.uniform(-2.6, 2.6, (900, 2))
    dots = [p for p in cand if ring.buffer(-0.06).contains(Point(p))][:32] + \
        [p for p in cand if burn.buffer(-0.1).contains(Point(p))][:8]
    dots = np.array(dots)
    target_dot = (on_ray(outer, -48) + on_ray(inner, -48)) / 2
    # plain leader lines so arrowheads don't look like checklist dots
    mods = np.array(mods)
    sev_c = mods[np.argmin(np.hypot(mods[:, 0] - 0.62, mods[:, 1] - 0.2))]
    axm.add_patch(Rectangle((sev_c[0] - cell / 2, sev_c[1] - cell / 2), cell, cell, facecolor="none",
                            edgecolor=INK, linewidth=0.9, zorder=3.6))
    sev_pt = sev_c + [cell / 2, 0]
    g0 = Point(on_ray(burn, -20))
    g1 = inner.exterior.interpolate(inner.exterior.project(g0))
    g0, g1 = np.array(g0.coords[0]), np.array(g1.coords[0])
    axm.annotate("", xy=g1, xytext=g0, zorder=3.6,
                 arrowprops=dict(arrowstyle="<|-|>,head_length=0.22,head_width=0.11", color=INK2, linewidth=0.6,
                                 shrinkA=0, shrinkB=0))
    lx = 2.75
    labels = [("ring 2–10 km", (on_ray(outer, 52) + on_ray(inner, 52)) / 2, 1.95),
              ("burn perimeter", on_ray(burn, 30), 1.1),
              ("severity per\n90 m cell", sev_pt, 0.2),
              ("2 km gap", (g0 + g1) / 2, -0.7),
              ("checklist", target_dot, -1.55)]
    leaders = [LineString([tuple(p), (lx - 0.1, ly)]) for _, p, ly in labels]
    dots = np.array([d for d in dots if min(seg.distance(Point(d)) for seg in leaders) > 0.16])
    dots = np.vstack([dots, target_dot])
    axm.scatter(dots[:, 0], dots[:, 1], s=6, color=INK, edgecolors="white", linewidths=0.4, zorder=4)
    for text, (px, py), ly in labels:
        axm.plot([px, lx - 0.1], [py, ly], color=MUTED, linewidth=0.6, zorder=3.5, solid_capstyle="butt")
        axm.text(lx, ly, text, fontsize=6.6, color=INK, va="center", ha="left", zorder=5, linespacing=1.05)
    axm.text(-2.55, -2.85, "Schematic, not to scale", fontsize=6, color=MUTED, va="center", style="italic")
    axm.set_xlim(-2.6, 4.9)
    axm.set_ylim(-3.0, 2.6)
    axm.set_aspect("equal")
    axm.set_anchor("W")
    axm.axis("off")

    # timeline schematic
    axt = fig.add_axes([0.575, 0.17, 0.425, 0.2])
    axt.set_xlim(-6.9, 5.7)
    axt.set_ylim(-0.6, 3.0)
    axt.axis("off")
    yb, yl = 2.15, 1.25
    for yy, name in ((yb, "eBird"), (yl, "Landsat")):
        axt.text(-6.85, yy, name, fontsize=6.6, fontweight="bold", color=INK2, va="center")
    axt.add_patch(Rectangle((-4.4, yb - 0.25), 3.8, 0.5, facecolor="#cfcec7", edgecolor="none"))
    axt.text(-2.5, yb, "before", ha="center", va="center", fontsize=6.4, color=INK)
    axt.add_patch(Rectangle((0.6, yb - 0.25), 4.8, 0.5, facecolor=INK, edgecolor="none"))
    axt.text(3.0, yb, "after (1–5)", ha="center", va="center", fontsize=6.4, color="white")
    for xv in (-1, 1):
        axt.add_patch(Rectangle((xv - 0.2, yl - 0.15), 0.4, 0.3, facecolor=SEV3[1], edgecolor="none"))
    axt.text(1.5, yl, "summer composites", fontsize=6.2, color=INK2, va="center")
    axt.plot([0, 0], [yl - 0.45, yb + 0.42], color=INK, linewidth=1.0)
    axt.text(0, yb + 0.5, "fire", ha="center", va="bottom", fontsize=6.6, color=INK)
    ya = yl - 0.55
    axt.plot([-4.45, 5.45], [ya, ya], color=AXIS, linewidth=0.7)
    for yr in range(-4, 6):
        axt.plot([yr, yr], [ya, ya - 0.12], color=AXIS, linewidth=0.7)
        if yr % 2 == 0 or yr in (-1, 1):
            axt.text(yr, ya - 0.2, "0" if yr == 0 else f"{'+' if yr > 0 else '−'}{abs(yr)}", ha="center", va="top",
                     fontsize=6.2, color=INK2)
    axt.text(0.5, ya - 0.95, "years relative to the fire", ha="center", va="top", fontsize=6, color=MUTED)

    save(fig, "f0_workflow")


# Fig 5: map accuracy + SIMEX
def f12():
    me = DATA / "fire_maperr"
    acc = pd.read_csv(me / "accuracy.csv")
    acc = acc[acc["product"] == "h3"]
    sp = json.loads((me / "simex_primary.json").read_text())
    boot = [json.loads(l) for l in (me / "boot.jsonl").read_text().splitlines()]
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, W_FULL * 0.5), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1]})
    ax = axs[0]
    rows = [(f"{kind} {cls}", f"{'PA' if kind == 'Producer' else 'UA'} {cls}") for cls in ("low", "moderate", "high")
            for kind in ("Producer", "User")]
    for k, (plots, colour, dy, name) in enumerate((("picotte", INK, -0.14, "2014–2017 plots"),
                                                   ("firesev", MUTED, 0.14, "1999–2013 plots"))):
        a = acc[acc.plots == plots].set_index("score")
        for i, (_, score) in enumerate(rows):
            r = a.loc[score]
            ax.plot([r.lo, r.hi], [i + dy] * 2, color=colour, linewidth=1.2, solid_capstyle="round")
            ax.scatter(r.value, i + dy, s=18, color=colour, zorder=3, label=name if i == 0 else None)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Accuracy (95% interval)")
    ax.grid(axis="x")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncol=2, handletextpad=0.2)
    panel_label(ax, "a  Accuracy of the class map")
    ax = axs[1]
    grid_used = sorted(float(k) for k in sp["open"]["means"])
    lam = np.linspace(-1, max(grid_used), 81)
    for o, colour, name in (("open", GROUP["open"], "Open-country"), ("canopy", GROUP["canopy"], "Canopy")):
        means = {float(k): v[0] for k, v in sp[o]["means"].items()}
        x = np.array(sorted(means))
        y = np.array([means[v] for v in x])
        ax.plot(lam, np.polyval(np.polyfit(x, y, 2), lam), color=colour, linewidth=1, linestyle=(0, (3, 2)))
        ax.scatter(x, y, s=16, color=colour, zorder=3)
        lo, hi = np.percentile([b[f"{o}_simex"][0] for b in boot], [2.5, 97.5])
        ax.plot([-1, -1], [lo, hi], color=colour, linewidth=1.4, solid_capstyle="round")
        ax.scatter(-1, sp[o]["quadratic"][0], s=34, color="white", edgecolors=colour, linewidths=1.6, zorder=4)
        ax.text(max(grid_used) + 0.14, y[-1], name, color=INK2, fontsize=7, va="center")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.axvline(0, color=AXIS, linewidth=0.8, linestyle=(0, (1, 2)))
    ax.set_xlim(-1.3, max(grid_used) + 0.9)
    ax.set_xticks([-1, *grid_used])
    ax.set_xlabel("Added map error λ")
    ax.set_ylabel("High × after (log-odds)")
    ax.grid(axis="y")
    panel_label(ax, "b  Correction for map error")
    save(fig, "f12_map_error")


# Fig 7: GBIF event study
def f13():
    ev = pd.read_csv(DATA / "fire_audit" / "event.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, W_FULL * 0.46), constrained_layout=True, sharey=True)
    styles = {"H3 map": dict(dx=-0.14, fill=True, name="Class map"),
              "E2 product": dict(dx=0.14, fill=False, name="Field-calibrated map")}
    for ax, (o, title) in zip(axs, (("open", "a  Open-country birds"), ("canopy", "b  Canopy birds"))):
        colour = GROUP[o]
        for product, st in styles.items():
            t = ev[(ev["product"] == product) & (ev.outcome == o)]
            x = t.year.to_numpy() + st["dx"]
            ax.vlines(x, t.lo, t.hi, color=colour, linewidth=1.1, alpha=1 if st["fill"] else 0.75)
            ax.scatter(x, t.est, s=20, zorder=3, color=colour if st["fill"] else "white", edgecolors=colour,
                       linewidths=1.2)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.axvline(0, color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.text(0.12, 0.98, "fire", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7, va="top")
        ax.set_xticks([-4, -3, -2, -1, 1, 2, 3, 4, 5], ["−4", "−3", "−2", "−1", "+1", "+2", "+3", "+4", "+5"])
        ax.set_xlim(-4.6, 5.6)
        ax.set_xlabel("Year relative to the fire")
        ax.grid(axis="y")
        panel_label(ax, title)
    axs[0].set_ylabel("High minus low severity (log-odds)")
    hs = [plt.Line2D([], [], linestyle="none", marker="o", markersize=4.5, color=INK2 if st["fill"] else "white",
                     markeredgecolor=INK2, markeredgewidth=1.1) for st in styles.values()]
    fig.legend(hs, [st["name"] for st in styles.values()], loc="outside lower center", ncol=2, handletextpad=0.2)
    save(fig, "f13_event_study")


# Fig 10: EBD re-analysis
def f14():
# EBD estimates from run_log + audit
    rows = [("Burn–ring contrast (E1)", (0.960, 0.616, 1.304), (-0.512, -0.663, -0.361)),
            ("Local-severity effect (E2)", (2.575, 1.963, 3.186), (-0.946, -1.690, -0.201)),
            ("Sites surveyed before and after (E3)", (2.659, 1.512, 3.806), (-1.184, -2.760, 0.393)),
            ("E3, observers as random effects*", (2.721, 2.286, 3.157), None),
            ("GBIF checklists, same map*", (2.12, 1.61, 2.63), (-0.99, -1.48, -0.50))]
    ev = pd.read_csv(DATA / "fire_ebd" / "event_ebd.csv")
    ev = ev[ev.analysis == "E2"]
    fig = plt.figure(figsize=(W_FULL, W_FULL * 0.92))
    gs = fig.add_gridspec(2, 2, height_ratios=[len(rows), 4.2], hspace=0.55, wspace=0.08,
                          left=0.08, right=0.98, top=0.95, bottom=0.19)
    ax = fig.add_subplot(gs[0, :])
    for i, (lab, o, c) in enumerate(rows):
        y = len(rows) - 1 - i
        for g, est, dy in (("open", o, 0.14), ("canopy", c, -0.14)):
            if est is None:
                continue
            e, lo, hi = est
            faint = "*" in lab or (lab.endswith("(E3)") and g == "canopy")   # E3 canopy wasn't registered
            ax.plot([lo, hi], [y + dy] * 2, color=GROUP[g], linewidth=1.6, solid_capstyle="round", alpha=0.55 if faint else 1)
            ax.scatter(e, y + dy, s=18, color="white" if faint else GROUP[g], edgecolors=GROUP[g], linewidths=1.1, zorder=3,
                       marker="o" if g == "open" else "s")
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=7)
    ax.set_xlabel("Effect on the log-odds of recording the group (95% interval)")
    ax.grid(axis="x")
    pos = ax.get_position()
    ax.set_position([0.43, pos.y0, 0.98 - 0.43, pos.height])
    ax.set_title("a  Registered tests on complete checklists", loc="left", x=-0.72, pad=4)
    for k, (o, title) in enumerate((("open", "b  Open-country birds"), ("canopy", "c  Canopy birds"))):
        axb = fig.add_subplot(gs[1, k], sharey=None if k == 0 else fig.axes[-1])
        t = ev[ev.outcome == o]
        axb.vlines(t.year, t.lo, t.hi, color=GROUP[o], linewidth=1.1)
        axb.scatter(t.year, t.est, s=16, color=GROUP[o], zorder=3, marker="o" if o == "open" else "s")
        axb.axhline(0, color=AXIS, linewidth=0.8)
        axb.axvline(0, color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
        axb.set_xticks([-4, -3, -2, -1, 1, 2, 3, 4, 5], ["−4", "", "−2", "", "+1", "", "+3", "", "+5"])
        axb.set_xlim(-4.6, 5.6)
        axb.set_ylim(-3.1, 3.5)
        axb.set_xlabel("Year relative to the fire")
        axb.grid(axis="y")
        axb.set_title(title, loc="left", pad=4)
        if k == 0:
            axb.set_ylabel("High minus low (log-odds)")
        else:
            axb.tick_params(labelleft=False)
    hs = [plt.Line2D([], [], color=GROUP[g], linewidth=1.6, marker="o" if g == "open" else "s", markersize=4)
          for g in ("open", "canopy")]
    hs.append(plt.Line2D([], [], color=MUTED, linewidth=0, marker="o", markersize=4, markerfacecolor="white",
                         markeredgecolor=INK2))
    fig.legend(hs, ["Open-country birds", "Canopy birds", "Not a registered test"], loc="lower center",
               bbox_to_anchor=(0.55, 0.0), ncol=3)
    save(fig, "f14_ebd")


ALL = {"f14": f14, "f0": f0, "f1": f1, "f2": f2, "f3": f3, "f4": f4, "f5": f5, "f6": f6, "f7": f7, "f8": f8, "f9": f9, "f10": f10, "f11": f11, "f12": f12,
       "f13": f13}

if __name__ == "__main__":
    for k in (ALL if len(sys.argv) < 2 or sys.argv[1] == "all" else sys.argv[1:]):
        ALL[k]()
