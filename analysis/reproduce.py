"""This is a compilation of different modules and functions for the analysis of the project.
I ran most of the tests individually in small python scripts, SNAP (or SNAP api) or in R, so the reproduce.py sort of organizes most steps (this was made pretty with DeepSeek).

Python handles the data, the rasters and the checks, R does the models. This file uses the Python files in analysis/py/ and the R scripts in analysis/r/. 

It runs the fast steps without any flags. RERUN=1 goes through the Python steps and the R fast steps again instead of printing their stored logs. 
If you add SLOW=1, you'll get the three slow R steps (S1, the 50-draw SIMEX correction, and the full EBD run).
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ANALYSIS = ROOT / "analysis" / "py"
RDIR = ROOT / "analysis" / "r"
PLOGS = ROOT / "data" / "processed" / "logs"
RLOGS = ROOT / "data" / "processed_R" / "logs"

RERUN = os.environ.get("RERUN") == "1"
SLOW = os.environ.get("SLOW") == "1"

CANDIDATES = [os.environ.get("RSCRIPT"), r"C:\Program Files\R\R-4.5.2\bin\Rscript.exe", "Rscript"]
def _find_rscript():
    import shutil
    for p in CANDIDATES:
        if not p:
            continue
        if p == "Rscript":
            if shutil.which("Rscript"):
                return "Rscript"
        elif Path(p).exists():
            return p
    return None

RSCRIPT = _find_rscript()
HAS_DATA = (ROOT / "data" / "processed" / "fire_h3h4" / "checklists.csv").exists()


def show(path, patterns):
    if not path.exists():
        print(f"   no log yet: {path.relative_to(ROOT)}")
        return
    raw = path.read_bytes()
    enc = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8" # late fix BOM autodetection
    lines = raw.decode(enc, errors="replace").splitlines()
    noise = ("was built under R version", "Loading required package", "Warning message", "`summarise()`")
    lines = [l for l in lines if not any(n in l for n in noise)]
    if patterns:
        lines = [l for l in lines if any(p.lower() in l.lower() for p in patterns)]
    print(f"[{path.relative_to(ROOT)}]")
    print("\n".join(lines) if lines else "   (nothing matched)")


def run(cmd, log, patterns, force=False, needs_data=True):
    tag = " ".join(str(c) for c in cmd[1:])
    if log.exists() and not force:
        print(f"   stored: {tag}")
        show(log, patterns)
        return
    if needs_data and not HAS_DATA:
        print(f"   skipped (data/processed not present; see README.md): {tag}")
        return
    print(f"-> {tag}", flush=True)
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        print(result.stdout[-2000:])
        print(result.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"{tag} failed")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(result.stdout, encoding="utf-8")
    if result.stderr.strip():
        (log.with_suffix(".err.txt")).write_text(result.stderr, encoding="utf-8")
    show(log, patterns)


def py(script, *args, log, patterns=(), slow=False, needs_data=True):
    if slow and not SLOW:
        show(PLOGS / log, patterns)
        return
    run([PY, str(ANALYSIS / script), *map(str, args)], PLOGS / log, patterns, force=RERUN, needs_data=needs_data)


def r(script, *args, log, patterns=(), slow=False):
    log_path = RLOGS / log
    if slow and not SLOW:
        show(log_path, patterns)
        return
    if log_path.exists() and not RERUN:
        print(f"   stored: {script} {' '.join(map(str, args))}")
        show(log_path, patterns)
        return
    if RSCRIPT is None:
        print(f"   skipped (Rscript not found): {script} {' '.join(map(str, args))}")
        return
    run([RSCRIPT, str(RDIR / script), *map(str, args)], log_path, patterns, force=RERUN, needs_data=True)


print("Python, merged files")
py("checks.py", "tests", log="checks_tests.txt", patterns=("PASS", "passed"), needs_data=False) if HAS_DATA else run([PY, str(ANALYSIS / "checks.py"), "tests"], PLOGS / "checks_tests.txt", ("PASS", "passed"), force=True, needs_data=False)
py("birds.py", "test3", log="birds_test3.txt", patterns=("H3 open", "H3 canopy", "high_after", "V3 placebo", "->"))
py("birds.py", "test4", log="birds_test4.txt", patterns=("H4:", "Spearman", "median response", "without wetland"))
py("birds.py", "confirm", log="birds_confirm.txt", patterns=("fires listed", "evaluable", "H1", "H2", "V1", "V2", "VERDICT"))
py("birds.py", "s3", log="birds_s3.txt", patterns=("S3", "Holm", "false"))
py("birds.py", "s4", log="birds_s4.txt", patterns=("S4 odds", "H3 open", "H3 canopy"))
py("severity.py", "accuracy", log="severity_accuracy.txt", patterns=("overall", "PA moderate", "PA high"))
py("severity.py", "area", log="severity_area.txt", patterns=("area-weighted", "median high share"))
py("severity.py", "report", log="severity_report.txt", patterns=("open:", "canopy:", "->"))
py("spatial.py", "t1", log="spatial_t1.txt", patterns=("T1", "near ring", "far ring", "->"))
py("spatial.py", "t4", log="spatial_t4.txt", patterns=("T4", "270", "450", "->"))
py("spatial.py", "traj", log="spatial_traj.txt", patterns=("R4", "class", "recovery"))
py("ebd.py", "selftest", log="ebd_selftest.txt", patterns=("E1:", "E2:", "passes"))

print("\nR, same results from the R scripts")
r("h3h4.R", "test3", log="h3h4_test3.txt", patterns=("H3 sample", "H3 open", "H3 canopy", "high_after", "V3 placebo", "->"))
r("h3h4.R", "test4", log="h3h4_test4.txt", patterns=("H4:", "Spearman", "median response", "without wetland"))
r("confirm_test.R", log="confirm.txt", patterns=("fires listed", "evaluable", "H1 open", "H1 canopy", "V1 placebo", "V2 waterbirds", "VERDICT", "H2 open", "H2 canopy"))
r("r2_stats.R", "s3", log="r2_s3.txt", patterns=("S3", "Holm", "false"))
r("r2_stats.R", "s4", log="r2_s4.txt", patterns=("S4 odds", "H3 open", "H3 canopy"))
r("r2_stats.R", "s6", log="r2_s6.txt", patterns=("S6 severity", "high_share", "median_rdnbr"))
r("r2_stats.R", "s2", log="r2_s2.txt", patterns=("S2:", "weighted slope", "Spearman", "->"))
r("r2_stats.R", "s1", log="r2_s1.txt", patterns=("S1 open", "S1 canopy", "high_after", "->"), slow=True)
r("predict.R", "run", log="predict.txt", patterns=("checklists", "open:", "canopy:", "placebo", "after minus"))
r("lit_compare.R", "run", log="lit.txt", patterns=("Control", "C1", "C2", "S1 sign"))
r("phylo.R", "test", log="phylo.txt", patterns=("species in tree", "PGLS", "Brownian", "within-family"))
r("map_error.R", "accuracy", log="map_accuracy.txt", patterns=("product on", "overall", "PA high", "PA moderate"))
r("map_error.R", "area", log="map_area.txt", patterns=("area-weighted", "median high share"))
r("map_error.R", "simex", "primary", "50", log="map_simex.txt", patterns=("primary open", "primary canopy"), slow=True)
r("ebd.R", "run", log="ebd.txt", patterns=("Linkage", "open, matched ring", "canopy, matched ring", "open: high_after", "canopy: high_after", "E1:", "E2:", "E3:", "E4:", "Holm"), slow=True)

print("\ndone")

