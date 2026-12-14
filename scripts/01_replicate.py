#!/usr/bin/env python3
"""
01_replicate.py -- corrected replication harness for
    Huangfu & Hall (2018), "Parallelizing the dual revised simplex method" (hsol: PAMI and SIP).

Sub-commands (run in this order):
    env      report CPU / core budget and say what can honestly be replicated on this machine
    build    clone hsol, build with  g++ -O2 -fopenmp  and PROVE that OpenMP threads are created
    fetch    download + checksum-verify the Hall test set, unzip it
    run      run hsol / pami1 / pami8 / sip8 on the test set (resumable, thread-verified, sane time limits)
    analyze  paper-vs-yours comparison (Table 5 columns, geometric means, iteration counts, profile plot)
             -- also works on the runs.csv from the ORIGINAL (broken) replication:  analyze --runs old/runs.csv

Why this exists (see DIAGNOSIS.md for the evidence):
    1. hsol's README: OpenMP pragmas are *comments* unless compiled with -fopenmp, and -O2 is recommended.
       A plain `g++ *.cpp` build is serial AND unoptimised, so "8 threads" silently means 1 thread.
    2. The paper used 8 threads on a 16-core workstation.  <4 real cores cannot reproduce parallel speedup.
    3. Linf_520c needs ~2,300 s (hsol) / ~6,400 s (pami1) in the paper -> a 1,800 s limit makes it TIMEOUT everywhere.
    4. Thread usage was never verified, so the failure was invisible.  Every row here records max OS threads seen.
"""
import argparse, csv, glob, gzip, hashlib, json, math, os, platform, random, re, shutil, zlib
import signal, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hsol_paper_data import T4, PAPER_MODELS, PAPER_MEANS

HSOL_REPO = "https://github.com/jajhall/hsol.git"
PINNED_COMMIT = "330fd9fb578273386ba9fdf3b7b3ddcc4f2be7e0"     # the commit used in the original replication
FACTOR_FIX_COMMIT = "89227be63204b95b35dc0c4cae2b225c7264e5f0"  # later HFactor.cpp fix (double-pivot guard)
TESTSET_URL = "https://webhomes.maths.ed.ac.uk/hall/HuHa13/HuHa13_TestSet.zip"
TESTSET_SHA256 = "61ca6f20be1b17531be882a7357774a3f04459b5306553c0cc69d46e1f5b432a"

CONFIG_KEYS = ["hsol", "pami1", "pami8", "sip8"]
PAPER_T_IDX = {"hsol": 0, "pami1": 1, "pami8": 2, "sip8": 3}   # column in T4
FIELDS = ["model", "configuration", "flag", "threads", "repeat", "return_code", "timed_out", "wall_time_s",
          "log_path", "status", "objective", "iterations", "hsol_time_s", "solver_status",
          "max_threads_observed", "strange_count", "limit_s", "loadavg1", "timestamp_utc"]

PROFILES = {
    "smoke": ["pilot87", "truss", "l30"],
    "core": [m for m in PAPER_MODELS if m != "Linf_520c"],
    "full": list(PAPER_MODELS),
}


# ----------------------------------------------------------------------------------------------- utilities
def sh(cmd, **kw):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def norm(name):
    s = re.sub(r"[^a-z0-9]", "", name.lower())
    return s[:-3] if s.endswith("mps") else s


def geomean(xs):
    xs = [x for x in xs if x is not None and x == x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def write_synthetic_mps(path, m, n, nnz_per_col, seed):
    """Small covering LP in the fixed-format MPS dialect hsol's loader expects (8-char names)."""
    rnd = random.Random(seed)
    cols = [[(i, round(rnd.uniform(0.5, 5.0), 2)) for i in rnd.sample(range(m), nnz_per_col)] for _ in range(n)]
    x0 = [rnd.random() for _ in range(n)]
    act = [0.0] * m
    for j, c in enumerate(cols):
        for i, v in c:
            act[i] += v * x0[j]
    with open(path, "w") as f:
        f.write("NAME          synth\nROWS\n N  COST\n")
        for i in range(m):
            f.write(" G  R%07d\n" % i)
        f.write("COLUMNS\n")
        for j, c in enumerate(cols):
            f.write("    %-8s  %-8s  %12.4f\n" % ("C%07d" % j, "COST", round(rnd.uniform(1, 10), 3)))
            for i, v in c:
                f.write("    %-8s  %-8s  %12.4f\n" % ("C%07d" % j, "R%07d" % i, v))
        f.write("RHS\n")
        for i in range(m):
            f.write("    %-8s  %-8s  %12.4f\n" % ("RHS", "R%07d" % i, round(act[i] * 0.9, 4)))
        f.write("ENDATA\n")


HSOL_LINE = re.compile(r"HsolRpIt - OPTIMAL\s+(\S+)\s+(\S+)\s+(\d+)\s+(\S+)")
HSOL_NOTOPT = re.compile(r"HsolRpIt - NOT-OPT status = (-?\d+)")


def run_one(binary, flag, mps, threads, limit_s, log_path, pin=False):
    """Run one hsol solve in its own process group, poll OS thread count, enforce a wall-clock limit."""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"
    if pin:
        env["OMP_PROC_BIND"], env["OMP_PLACES"] = "close", "cores"
    cmd = [str(binary)] + ([flag] if flag else []) + [str(Path(mps).resolve())]   # absolute path => no z-* pivot files
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    t0, max_thr, timed_out = time.perf_counter(), 1, False
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        while p.poll() is None:
            try:
                for line in open(f"/proc/{p.pid}/status"):
                    if line.startswith("Threads:"):
                        max_thr = max(max_thr, int(line.split()[1]))
                        break
            except OSError:
                pass
            if time.perf_counter() - t0 > limit_s:
                timed_out = True
                os.killpg(p.pid, signal.SIGKILL)
                break
            time.sleep(0.02)
        p.wait()
    wall = time.perf_counter() - t0
    txt = Path(log_path).read_text(errors="replace")
    r = dict(return_code=p.returncode, timed_out=timed_out, wall_time_s=round(wall, 3), max_threads_observed=max_thr,
             strange_count=txt.count("STRANGE"), status="TIMEOUT" if timed_out else "FAILED",
             objective="", iterations="", hsol_time_s="", solver_status="")
    m = HSOL_LINE.search(txt)
    if m and not timed_out:
        r.update(status="OPTIMAL", objective=float(m.group(2)), iterations=int(m.group(3)),
                 hsol_time_s=float(m.group(4)), solver_status=0)
    else:
        n = HSOL_NOTOPT.search(txt)
        if n and not timed_out:
            r.update(status="NOT_OPTIMAL", solver_status=int(n.group(1)))
    return r


# ----------------------------------------------------------------------------------------------- env
def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "os_cpu_count": os.cpu_count()}
    try:
        info["affinity_cpus"] = len(os.sched_getaffinity(0))
    except Exception:
        info["affinity_cpus"] = None
    quota = None
    try:
        a, b = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if a != "max":
            quota = int(a) / int(b)
    except Exception:
        try:
            q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            pr = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            quota = q / pr if q > 0 else None
        except Exception:
            pass
    info["cgroup_quota_cores"] = quota
    try:
        info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        info["cpu_model"] = "unknown"
    try:
        info["mem_gb"] = round(int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 1e6, 1)
    except Exception:
        info["mem_gb"] = None
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        info["threads_per_core"] = int(re.search(r"Thread\(s\) per core:\s+(\d+)", out).group(1))
    except Exception:
        info["threads_per_core"] = None
    cands = [c for c in (info["affinity_cpus"], info["os_cpu_count"]) if c]
    if quota:
        cands.append(quota)
    info["effective_cores"] = max(1, int(math.floor(min(cands)))) if cands else 1
    return info


def cmd_env(a):
    info = env_info()
    print(json.dumps(info, indent=2))
    c = info["effective_cores"]
    print("\nVERDICT")
    if c >= 8:
        print(f"  {c} usable CPUs: the paper's 8-thread experiments are meaningful here.")
        if info.get("threads_per_core") and info["threads_per_core"] > 1:
            print("  NOTE: these look like hyper-threads (vCPUs); expect somewhat lower speedup than 8 physical cores.")
    elif c >= 4:
        print(f"  {c} usable CPUs: pami8/sip8 will be thread-starved (paper: 8 threads). Results will under-state speedup.")
    else:
        print(f"  Only {c} usable CPU(s). Parallel speedup CANNOT be reproduced here (paper: 8 threads on 16 cores).")
        print("  Serial results (hsol, pami1) are still valid. Use a >=8 vCPU machine for pami8/sip8")
        print("  (e.g. GCP c2-standard-16 / n2-standard-16, AWS c5.4xlarge/c6i.4xlarge, Azure F16s).")
    Path(a.workdir).mkdir(parents=True, exist_ok=True)
    (Path(a.workdir) / "env.json").write_text(json.dumps(info, indent=2))


# ----------------------------------------------------------------------------------------------- build
def cmd_build(a):
    wd = Path(a.workdir).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    src = wd / "hsol_src"
    if not src.exists():
        sh(["git", "clone", "-q", HSOL_REPO, src])
    sh(["git", "-C", src, "checkout", "-q", "-f", a.commit])
    if a.factor_fix:
        sh(["git", "-C", src, "checkout", FACTOR_FIX_COMMIT, "--", "src/HFactor.cpp"])
    exe = wd / "hsol"
    cpp = sorted(glob.glob(str(src / "src" / "*.cpp")))
    flags = ["-O2", "-fopenmp"] + (["-march=native"] if a.native else [])
    sh(["g++"] + flags + ["-o", exe] + cpp)

    ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True).stdout
    if not re.search(r"lib(gomp|omp|iomp5)", ldd):
        sys.exit("BUILD CHECK FAILED: binary does not link an OpenMP runtime -> it would run serially. "
                 "Install g++ with OpenMP support (libgomp1) and rebuild.")
    print("  OK: OpenMP runtime linked:", re.search(r"(lib\S*(gomp|omp|iomp5)\S*)", ldd).group(1))

    # Runtime proof: threads must actually appear.
    test = wd / "selftest.mps"
    write_synthetic_mps(test, 2000, 6000, 6, 7)
    nthr = min(4, max(2, env_info()["effective_cores"]))
    ok = {}
    for flag in ("-pami", "-sip"):
        r = run_one(exe, flag, test, nthr, 600, wd / f"selftest{flag}.log")
        ok[flag] = r
        print(f"  self-test {flag:6s} OMP_NUM_THREADS={nthr}: status={r['status']} max_os_threads={r['max_threads_observed']} "
              f"time={r['hsol_time_s']}s iters={r['iterations']}")
        if r["status"] != "OPTIMAL":
            sys.exit(f"SELF-TEST FAILED: {flag} did not solve the synthetic LP (see {wd}/selftest{flag}.log)")
        if r["max_threads_observed"] < 2:
            sys.exit(f"SELF-TEST FAILED: {flag} never created more than one OS thread -> OpenMP not active.")
    plain = run_one(exe, "", test, 1, 600, wd / "selftest-plain.log")
    if plain["status"] != "OPTIMAL" or abs(plain["objective"] - ok["-pami"]["objective"]) > 1e-6 * max(1, abs(plain["objective"])):
        sys.exit("SELF-TEST FAILED: serial and PAMI objectives disagree.")
    gxx = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    info = {"commit": a.commit, "factor_fix_applied": a.factor_fix, "flags": flags, "compiler": gxx,
            "binary": str(exe), "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
            "openmp_threads_verified": True}
    (wd / "build_info.json").write_text(json.dumps(info, indent=2))
    print("\nBUILD OK ->", exe, "\n(build_info.json written)")


# ----------------------------------------------------------------------------------------------- fetch
def cmd_fetch(a):
    wd = Path(a.workdir).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    z = wd / "testset.zip"
    if not z.exists():
        print("  downloading", TESTSET_URL)
        urllib.request.urlretrieve(TESTSET_URL, z)
    h = hashlib.sha256(z.read_bytes()).hexdigest()
    print("  sha256:", h)
    if h != TESTSET_SHA256 and not a.ignore_sha:
        sys.exit(f"CHECKSUM MISMATCH (expected {TESTSET_SHA256}); use --ignore-sha to override.")
    out = wd / "testset"
    if not out.exists():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
    idx = index_models(out)
    missing = [m for m in PAPER_MODELS if norm(m) not in idx]
    print(f"  {len(idx)} MPS files found; missing from the paper's 30: {missing or 'none'}")


def index_models(root):
    idx = {}
    known = {norm(model) for model in PAPER_MODELS}
    for p in Path(root).rglob("*"):
        n = p.name.lower()
        if p.is_file() and (n.endswith((".mps", ".mps.gz")) or norm(n) in known):
            idx.setdefault(norm(n.replace(".gz", "")), p)
    return idx


def resolve_mps(root, model, cache):
    p = index_models(root).get(norm(model))
    if p is None:
        return None
    if p.suffix == ".gz":                       # hsol only reads plain-text MPS
        out = Path(cache) / (p.stem)
        if not out.exists():
            Path(cache).mkdir(parents=True, exist_ok=True)
            with gzip.open(p, "rb") as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        return out
    return p


# ----------------------------------------------------------------------------------------------- run
def cmd_run(a):
    wd = Path(a.workdir).resolve()
    exe = wd / "hsol"
    if not exe.exists():
        sys.exit("hsol binary not found; run `build` first.")
    info = env_info()
    cores = info["effective_cores"]
    threads = a.threads
    configs = list(CONFIG_KEYS)
    if cores < threads and not a.allow_oversubscribe:
        print(f"  WARNING: only {cores} usable CPU(s) < requested {threads} threads.")
        if cores < 4:
            configs = ["hsol", "pami1"]
            print("  -> running ONLY hsol and pami1 (serial). Parallel configs would be meaningless; "
                  "use --allow-oversubscribe to force them.")
        else:
            threads = cores
            print(f"  -> using {threads} threads for pami8/sip8 (labels stay 'pami8'/'sip8'; 'threads' column records the truth).")
    models = a.models.split(",") if a.models else PROFILES[a.profile]
    planned = None
    if a.run_plan:
        with open(a.run_plan, newline="") as plan_file:
            plan = list(csv.DictReader(plan_file))
        planned = {(row["model"], row["configuration"], int(row["repeat"])) for row in plan}
        if not a.models:
            models = list(dict.fromkeys(row["model"] for row in plan))
        if configs != CONFIG_KEYS or threads != 8:
            sys.exit("The observed run plan requires all four configurations with eight requested threads.")
    out_csv = wd / "runs.csv"
    done = set()
    if out_csv.exists() and not a.redo:
        for r in csv.DictReader(open(out_csv)):
            done.add((r["model"], r["configuration"], int(r["repeat"])))
    new_file = not out_csv.exists()
    f = open(out_csv, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    rnd = random.Random(a.seed)
    root = Path(a.testset) if a.testset else wd / "testset"
    for model in models:
        if model.startswith("synth"):
            mps = wd / f"{model}.mps"
            if not mps.exists():
                write_synthetic_mps(mps, 1500, 5000, 6, zlib.crc32(model.encode()) % 1000)
        else:
            mps = resolve_mps(root, model, wd / "gunzipped")
        if mps is None:
            print(f"  [skip] {model}: MPS file not found under {root}")
            continue
        pt = T4.get(model)
        small = pt is not None and pt[0] < 100
        reps = a.repeats_small if (small or pt is None) else a.repeats_large
        if planned is not None:
            reps = max((repeat for name, _, repeat in planned if name == model), default=0)
        for rep in range(1, reps + 1):
            order = list(configs)
            rnd.shuffle(order)                             # avoid systematic drift between configurations
            for cfg in order:
                task = (model, cfg, rep)
                if task in done or (planned is not None and task not in planned):
                    continue
                flag = {"hsol": "", "pami1": "-pami", "pami8": "-pami", "sip8": "-sip"}[cfg]
                thr = 1 if cfg in ("hsol", "pami1") else threads
                ptime = pt[PAPER_T_IDX[cfg]] if pt else 60
                limit = min(a.max_limit, max(a.min_limit, a.limit_mult * ptime))
                if a.limit_override:
                    limit = a.limit_override
                logp = wd / "logs" / f"{model}_{cfg}_run{rep}.log"
                r = run_one(exe, flag, mps, thr, limit, logp, pin=a.pin)
                r.update(model=model, configuration=cfg, flag=flag, threads=thr, repeat=rep, log_path=str(logp),
                         limit_s=round(limit), loadavg1=round(os.getloadavg()[0], 2),
                         timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                w.writerow({k: r.get(k, "") for k in FIELDS})
                f.flush()
                warn = ""
                if thr > 1 and r["status"] == "OPTIMAL" and r["max_threads_observed"] < 2:
                    warn = "   <-- NO PARALLEL THREADS OBSERVED (OpenMP inactive?)"
                print(f"  {model:13s} {cfg:6s} rep{rep}  {r['status']:8s} t={r['hsol_time_s'] or r['wall_time_s']!s:>9}s "
                      f"it={r['iterations']!s:>7} thr_seen={r['max_threads_observed']}{warn}", flush=True)
                if r["status"] == "TIMEOUT" and planned is None:
                    break
    f.close()
    print("\nrun complete ->", out_csv)


# ----------------------------------------------------------------------------------------------- analyze
def load_runs(path):
    rows = list(csv.DictReader(open(path)))
    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    for r in rows:
        r["t"] = num(r.get("hsol_time_s")) if num(r.get("hsol_time_s")) is not None else None
        r["it"] = num(r.get("iterations"))
        r["thr_seen"] = num(r.get("max_threads_observed"))
    return rows


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if n == 0 else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def cmd_analyze(a):
    rows = load_runs(a.runs)
    ok = [r for r in rows if r["status"] == "OPTIMAL" and r["t"] is not None]
    T, IT = {}, {}
    for r in ok:
        T.setdefault((r["model"], r["configuration"]), []).append(r["t"])
        IT.setdefault((r["model"], r["configuration"]), []).append(r["it"])
    T = {k: median(v) for k, v in T.items()}
    IT = {k: median(v) for k, v in IT.items()}
    models = [m for m in PAPER_MODELS if any((m, c) in T for c in CONFIG_KEYS)]
    timeouts = sorted({(r["model"], r["configuration"]) for r in rows if r["status"] == "TIMEOUT"})

    # speedup of X relative to Y = time_Y / time_X
    measures = [("PAMI 1 vs HSOL   (pami1/hsol)", "hsol", "pami1", PAPER_T_IDX["hsol"], PAPER_T_IDX["pami1"], PAPER_MEANS["pami1_vs_hsol"]),
                ("PAMI 8 vs PAMI 1 (parallel speedup)", "pami1", "pami8", PAPER_T_IDX["pami1"], PAPER_T_IDX["pami8"], PAPER_MEANS["pami8_vs_pami1"]),
                ("PAMI 8 vs HSOL", "hsol", "pami8", PAPER_T_IDX["hsol"], PAPER_T_IDX["pami8"], PAPER_MEANS["pami8_vs_hsol"]),
                ("SIP 8 vs HSOL", "hsol", "sip8", PAPER_T_IDX["hsol"], PAPER_T_IDX["sip8"], PAPER_MEANS["sip_vs_hsol"])]
    lines = ["# Replication report", "", f"runs file: `{a.runs}`   |   problems with data: {len(models)}/30", ""]
    lines += ["| measure | yours | paper (same problems) | paper (all 30, printed) | n | your problems >=2x | paper >=2x |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    per_problem = {m: {} for m in models}
    for label, base, cmp_, ib, ic, pm in measures:
        mine, theirs = [], []
        for m in models:
            tb, tc = T.get((m, base)), T.get((m, cmp_))
            if tb and tc:
                s = tb / tc
                mine.append(s)
                theirs.append(T4[m][ib] / T4[m][ic])
                per_problem[m][label] = s
        ge2 = f"{sum(s >= 2 for s in mine)}/{len(mine)}" if mine else "-"
        pge2 = f"{sum(s >= 2 for s in theirs)}/{len(theirs)}" if theirs else "-"
        lines.append(f"| {label} | **{geomean(mine):.2f}** | {geomean(theirs):.2f} | {pm:.2f} | {len(mine)} | {ge2} | {pge2} |")
    lines += ["", "(speedups are geometric means of time ratios; 'paper (same problems)' is recomputed from the paper's Table 4 "
              "restricted to exactly the problems you solved, so missing/timeout problems do not bias the comparison.)", ""]

    # --- diagnostics
    lines += ["## Diagnostics", ""]
    par = [r for r in ok if r["configuration"] in ("pami8", "sip8")]
    seen = [r["thr_seen"] for r in par if r["thr_seen"] is not None]
    if not par:
        lines.append("- No pami8/sip8 results present.")
    elif not seen:
        lines.append("- **Cannot verify thread usage**: this runs.csv has no `max_threads_observed` column (old format). "
                     "A pami8/pami1 ratio near 1.0 with identical iteration counts is the signature of a build without `-fopenmp`.")
    else:
        mn = median(seen)
        if mn < 2:
            lines.append(f"- **OpenMP was NOT active**: median OS thread count while running pami8/sip8 was {mn:.0f}. "
                         "Rebuild with `01_replicate.py build` (g++ -O2 -fopenmp).")
        else:
            lines.append(f"- Thread usage verified: median {mn:.0f} OS threads during pami8/sip8 runs.")
    p1p8 = [s for m in models for k, s in per_problem[m].items() if k.startswith("PAMI 8 vs PAMI 1")]
    if p1p8:
        g = geomean(p1p8)
        if 0.85 <= g <= 1.15:
            lines.append(f"- PAMI8/PAMI1 geometric mean = {g:.2f} (max {max(p1p8):.2f}): **no parallel speedup at all** -> parallel code path not executing in parallel.")
    if timeouts:
        lines.append("- Timeouts (excluded from the means): " + ", ".join(f"{m}/{c}" for m, c in timeouts))
    strange = sum(int(r.get("strange_count") or 0) for r in rows)
    lines.append(f"- 'STRANGE' double-pivot warnings from the patched factorisation across all logs: {strange}"
                 + (" (the unpatched factorisation would have mis-built bases on these runs)" if strange else ""))

    # --- iteration counts
    lines += ["", "## Iteration counts relative to hsol", "",
              "| model | pami/hsol (yours) | pami/hsol (paper) | sip/hsol (yours) | sip/hsol (paper) |", "|---|---:|---:|---:|---:|"]
    for m in models:
        h = IT.get((m, "hsol"))
        def rel(cfg):
            x = IT.get((m, cfg))
            return f"{x / h:.2f}" if x and h else "-"
        lines.append(f"| {m} | {rel('pami1')} | {T4[m][7] / T4[m][6]:.2f} | {rel('sip8')} | {T4[m][8] / T4[m][6]:.2f} |")

    # --- per problem table
    outdir = Path(a.runs).resolve().parent
    pp = outdir / "per_problem_speedups.csv"
    labels = [x[0] for x in measures]
    with open(pp, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["model"] + labels + ["paper_pami8_vs_pami1", "paper_pami8_vs_hsol", "paper_sip_vs_hsol"])
        for m in models:
            wr.writerow([m] + [f"{per_problem[m].get(l, float('nan')):.3f}" for l in labels] +
                        [round(T4[m][1] / T4[m][2], 3), round(T4[m][0] / T4[m][2], 3), round(T4[m][0] / T4[m][3], 3)])
    # --- performance profile (Fig. 3 style)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        common = [m for m in models if all((m, c) in T for c in CONFIG_KEYS)]
        if common:
            fig, ax = plt.subplots(figsize=(6, 4))
            taus = [1 + 0.02 * i for i in range(0, 201)]
            for c, ls in zip(CONFIG_KEYS, ["-", "--", "-.", ":"]):
                ratios = [T[(m, c)] / min(T[(m, k)] for k in CONFIG_KEYS) for m in common]
                ax.plot(taus, [100 * sum(r <= t for r in ratios) / len(ratios) for t in taus], ls, label=f"{c} (yours)")
            for c, ls in zip(CONFIG_KEYS, ["-", "--", "-.", ":"]):
                pr = [T4[m][PAPER_T_IDX[c]] / min(T4[m][PAPER_T_IDX[k]] for k in CONFIG_KEYS) for m in common]
                ax.plot(taus, [100 * sum(r <= t for r in pr) / len(pr) for t in taus], ls, color="grey", alpha=0.5,
                        label="paper" if c == "hsol" else None)
            ax.set_xlabel("within factor of best"); ax.set_ylabel("% of problems"); ax.set_xlim(1, 5)
            ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout()
            fig.savefig(outdir / "performance_profile.png", dpi=130)
            lines += ["", f"Performance profile on the {len(common)} problems solved by all four configurations: `performance_profile.png`"]
    except Exception as e:
        lines.append(f"(profile plot skipped: {e})")
    rep = outdir / "replication_report.md"
    rep.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:16]))
    print("\nwritten:", rep, "|", pp)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default="hsol_work")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env").set_defaults(fn=cmd_env)
    b = sub.add_parser("build")
    b.add_argument("--commit", default=PINNED_COMMIT)
    b.add_argument("--no-factor-fix", dest="factor_fix", action="store_false", help="keep the pinned commit's HFactor.cpp as-is")
    b.add_argument("--native", action="store_true", help="add -march=native (not in the README; off by default)")
    b.set_defaults(fn=cmd_build, factor_fix=True)
    fe = sub.add_parser("fetch")
    fe.add_argument("--ignore-sha", action="store_true")
    fe.set_defaults(fn=cmd_fetch)
    r = sub.add_parser("run")
    r.add_argument("--profile", choices=list(PROFILES), default="core",
                   help="smoke=3 small models, core=29 (all but Linf_520c), full=all 30 (needs hours)")
    r.add_argument("--run-plan", help="CSV of observed model, configuration and repeat combinations")
    r.add_argument("--models", help="comma list overriding --profile (names starting 'synth' generate a synthetic LP)")
    r.add_argument("--testset", help="directory containing the .mps files (default: <workdir>/testset)")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--repeats-small", type=int, default=3, help="repeats for problems with paper hsol time < 100 s")
    r.add_argument("--repeats-large", type=int, default=1)
    r.add_argument("--min-limit", type=float, default=1800, help="minimum per-run wall limit (s)")
    r.add_argument("--limit-mult", type=float, default=6.0, help="limit = mult x paper time for that configuration")
    r.add_argument("--max-limit", type=float, default=14400, help="cap on per-run limit (s)")
    r.add_argument("--limit-override", type=float, default=0, help="fixed limit for every run (testing)")
    r.add_argument("--allow-oversubscribe", action="store_true")
    r.add_argument("--pin", action="store_true", help="OMP_PROC_BIND=close OMP_PLACES=cores")
    r.add_argument("--redo", action="store_true")
    r.add_argument("--seed", type=int, default=1)
    r.set_defaults(fn=cmd_run)
    an = sub.add_parser("analyze")
    an.add_argument("--runs", default=None)
    an.set_defaults(fn=cmd_analyze)
    a = ap.parse_args()
    if a.cmd == "analyze" and not a.runs:
        a.runs = str(Path(a.workdir) / "runs.csv")
    a.fn(a)


if __name__ == "__main__":
    main()
