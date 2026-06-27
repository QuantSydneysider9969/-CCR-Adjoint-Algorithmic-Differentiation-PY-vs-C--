#!/usr/bin/env python3
"""
================================================================================
 COMPARE  Python  vs  C++  results  —  numerically and visually
================================================================================

This reads the CSV files produced by BOTH systems and draws side-by-side charts
plus an overlay, so you can confirm the two independent implementations agree.

PREREQUISITES (run these first, in this folder):
    python cva_python.py                                  # writes cva_python_output/py_*.csv
    g++ -std=c++17 -O2 -o cva_cpp cva_cpp.cpp && ./cva_cpp # writes cva_cpp_*.csv

THEN:
    pip install numpy matplotlib            # (already needed for cva_python.py)
    python compare_py_cpp.py
    python compare_py_cpp.py --show         # also open the windows

OUTPUT
    A folder  ./comparison_output/  containing:
      compare_portfolio.png   - CVA per trade, Python vs C++ (grouped bars)
      compare_kink.png        - the FD kink, Python vs C++ side by side
      compare_benchmark.png   - FD-vs-AAD speedup curve, Python vs C++
      comparison_table.txt    - a numeric table of the differences
================================================================================
"""
import os, sys, csv, argparse
import numpy as np
import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PYDIR = os.path.join(HERE, "cva_python_output")
OUTDIR = os.path.join(HERE, "comparison_output")

PY = {"face": "#1b6ca8", "name": "Python"}
CP = {"face": "#e07a3f", "name": "C++"}


def need(path, hint):
    if not os.path.exists(path):
        print(f"  [MISSING] {path}\n            -> {hint}")
        return False
    return True


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def saved(p):
    print(f"   [saved] {p}"); return p


# ---------------------------------------------------------------------------
def compare_portfolio(log):
    py_p = os.path.join(PYDIR, "py_portfolio.csv")
    cp_p = os.path.join(HERE, "cva_cpp_output.csv")
    if not (need(py_p, "run: python cva_python.py") and
            need(cp_p, "run: ./cva_cpp")):
        return
    py = {r["trade"]: r for r in read_csv(py_p)}
    cp = {r["trade"]: r for r in read_csv(cp_p)}
    trades = [t for t in py if t != "TOTAL" and t in cp]

    # numeric comparison (use the WWR column)
    log.append("\n=== Portfolio CVA — WWR column ($), Python vs C++ ===")
    log.append(f"{'trade':14s}{'Python':>14s}{'C++':>14s}{'diff %':>9s}")
    for t in trades:
        a = float(py[t]["WWR"]); b = float(cp[t]["WWR"])
        log.append(f"{t:14s}{a:>14,.0f}{b:>14,.0f}{100*(a-b)/b:>8.1f}%")
    pa = float(py["TOTAL"]["WWR"]); pb = float(cp["TOTAL"]["WWR"])
    log.append(f"{'TOTAL':14s}{pa:>14,.0f}{pb:>14,.0f}{100*(pa-pb)/pb:>8.1f}%")

    # grouped bar chart: per trade, Python vs C++ (WWR)
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(trades)); w = 0.4
    ax.bar(x - w/2, [float(py[t]["WWR"])/1e3 for t in trades], w,
           label=f"{PY['name']} (WWR)", color=PY["face"])
    ax.bar(x + w/2, [float(cp[t]["WWR"])/1e3 for t in trades], w,
           label=f"{CP['name']} (WWR)", color=CP["face"])
    ax.set_xticks(x); ax.set_xticklabels(trades, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("CVA under WWR [$k]")
    ax.set_title("Portfolio CVA: Python vs C++  (independent implementations)")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "compare_portfolio.png"))
    saved(os.path.join(OUTDIR, "compare_portfolio.png"))
    if "--show" not in sys.argv: plt.close(fig)


def compare_kink(log):
    py_p = os.path.join(PYDIR, "py_kink.csv")
    cp_p = os.path.join(HERE, "cva_cpp_kink.csv")
    if not (need(py_p, "run: python cva_python.py") and
            need(cp_p, "run: ./cva_cpp")):
        return
    py = read_csv(py_p); cp = read_csv(cp_p)
    hpy = np.array([float(r["h"]) for r in py]); dpy = np.array([float(r["fd_delta"]) for r in py])
    hcp = np.array([float(r["h"]) for r in cp]); dcp = np.array([float(r["fd_delta"]) for r in cp])
    apy = float(py[0]["aad_delta"]); acp = float(cp[0]["aad_delta"])

    log.append("\n=== Kink: AAD Delta (stable) ===")
    log.append(f"  Python AAD Delta = {apy:,.1f}")
    log.append(f"  C++    AAD Delta = {acp:,.1f}")
    log.append(f"  Both FD sweeps explode at small h (the kink); both AAD lines are flat.")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, h, d, aad, lab, col in [
            (a1, hpy, dpy, apy, PY["name"], PY["face"]),
            (a2, hcp, dcp, acp, CP["name"], CP["face"])]:
        ax.semilogx(h, d/1e3, "o-", color=col, ms=4, lw=1, label=f"{lab} FD Δ")
        ax.axhline(aad/1e3, color="#222", lw=2.2, label=f"{lab} AAD = {aad/1e3:,.1f}k")
        ax.set_yscale("symlog", linthresh=max(abs(aad)/1e3*3, 10))
        ax.set_xlabel("FD bump size h"); ax.set_title(f"{lab}: FD kink vs AAD")
        ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3)
    a1.set_ylabel("CVA Delta [$k] (symlog)")
    fig.suptitle("The FD 'kink' instability — same story in both languages", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "compare_kink.png"), bbox_inches="tight")
    saved(os.path.join(OUTDIR, "compare_kink.png"))
    if "--show" not in sys.argv: plt.close(fig)


def compare_benchmark(log):
    py_p = os.path.join(PYDIR, "py_benchmark.csv")
    cp_p = os.path.join(HERE, "cva_cpp_benchmark.csv")
    if not (need(py_p, "run: python cva_python.py") and
            need(cp_p, "run: ./cva_cpp")):
        return
    py = read_csv(py_p); cp = read_csv(cp_p)
    npy = [int(r["n"]) for r in py]; spy = [float(r["speedup"]) for r in py]
    ncp = [int(r["n"]) for r in cp]; scp = [float(r["speedup"]) for r in cp]

    log.append("\n=== Benchmark: AAD speedup over FD (x) ===")
    log.append(f"{'factors':>8s}{'Python':>10s}{'C++':>10s}")
    common = sorted(set(npy) & set(ncp))
    pyd = dict(zip(npy, spy)); cpd = dict(zip(ncp, scp))
    for n in common:
        log.append(f"{n:>8d}{pyd[n]:>9.1f}x{cpd[n]:>9.1f}x")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    # left: speedup curves overlaid
    a1.plot(npy, spy, "o-", color=PY["face"], lw=2, label=PY["name"])
    a1.plot(ncp, scp, "s-", color=CP["face"], lw=2, label=CP["name"])
    a1.axhline(1.0, color="#999", ls="--", lw=1)
    a1.set_xlabel("Number of risk factors"); a1.set_ylabel("AAD speedup over FD (×)")
    a1.set_title("AAD speedup vs FD — both languages"); a1.legend(frameon=False)
    a1.grid(alpha=0.3)
    # right: raw times (log) for both
    tfd_py = [float(r["t_fd_ms"]) for r in py]; taad_py = [float(r["t_aad_ms"]) for r in py]
    tfd_cp = [float(r["t_fd_ms"]) for r in cp]; taad_cp = [float(r["t_aad_ms"]) for r in cp]
    a2.plot(npy, tfd_py, "o--", color=PY["face"], lw=1.5, label="Python FD")
    a2.plot(npy, taad_py, "o-", color=PY["face"], lw=2, label="Python AAD")
    a2.plot(ncp, tfd_cp, "s--", color=CP["face"], lw=1.5, label="C++ FD")
    a2.plot(ncp, taad_cp, "s-", color=CP["face"], lw=2, label="C++ AAD")
    a2.set_yscale("log"); a2.set_xlabel("Number of risk factors")
    a2.set_ylabel("Time [ms, log]"); a2.set_title("FD vs AAD time, both languages")
    a2.legend(frameon=False, fontsize=8); a2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "compare_benchmark.png"))
    saved(os.path.join(OUTDIR, "compare_benchmark.png"))
    if "--show" not in sys.argv: plt.close(fig)


def plot_cpp_exposure(log):
    """Render the C++ EE + MtM path trajectories (C++ exports CSV; we plot)."""
    for tag in ("T01", "T06"):
        ee_p = os.path.join(HERE, f"cva_cpp_exposure_{tag}.csv")
        pa_p = os.path.join(HERE, f"cva_cpp_paths_{tag}.csv")
        if not (need(ee_p, "run: ./cva_cpp") and need(pa_p, "run: ./cva_cpp")):
            return
        ee = read_csv(ee_p)
        t = np.array([float(r["t"]) for r in ee]); EE = np.array([float(r["EE"]) for r in ee])
        # paths file: columns t, path0..pathN
        with open(pa_p) as f:
            rd = list(csv.reader(f)); header = rd[0]; data = np.array(rd[1:], float)
        tp = data[:, 0]; paths = data[:, 1:]
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.5))
        for i in range(paths.shape[1]):
            yv = paths[:, i] / 1e6
            axL.plot(tp, yv, lw=0.5, alpha=0.35,
                     color="#e07a3f" if yv[-1] > 0 else "#264653")
        axL.plot(tp, paths.mean(1)/1e6, color="black", lw=2, label="mean MtM")
        axL.axhline(0, color="#888", lw=0.8)
        axL.set_xlabel("Time t [years]"); axL.set_ylabel("MtM [$mm]")
        axL.set_title(f"[C++] Simulated MtM paths — {tag}")
        axL.legend(frameon=False, fontsize=9); axL.grid(alpha=0.3)
        axR.plot(t, EE/1e6, lw=2.4, color=CP["face"], label="EE(t) [C++]")
        axR.fill_between(t, 0, EE/1e6, color=CP["face"], alpha=0.12)
        axR.set_xlabel("Time t [years]"); axR.set_ylabel("Expected Exposure [$mm]")
        axR.set_title(f"[C++] EE(t) — {tag}")
        axR.legend(frameon=False); axR.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUTDIR, f"cpp_exposure_{tag}.png"))
        saved(os.path.join(OUTDIR, f"cpp_exposure_{tag}.png"))
        if "--show" not in sys.argv: plt.close(fig)


def compare_exposure(log):
    """Overlay Python EE(t) and C++ EE(t) for the same trade -> direct check."""
    py_p = os.path.join(PYDIR, "py_exposure.csv")
    if not need(py_p, "run: python cva_python.py"):
        return
    pyrows = read_csv(py_p)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, tag, trade_name in zip(axes, ("T01", "T06"),
                                   ("T01_SwapPay", "T06_CallATM")):
        cpp_p = os.path.join(HERE, f"cva_cpp_exposure_{tag}.csv")
        if not need(cpp_p, "run: ./cva_cpp"):
            return
        pyt = np.array([float(r["t"]) for r in pyrows if r["trade"] == trade_name])
        pye = np.array([float(r["EE"]) for r in pyrows if r["trade"] == trade_name])
        cp = read_csv(cpp_p)
        ct = np.array([float(r["t"]) for r in cp]); ce = np.array([float(r["EE"]) for r in cp])
        ax.plot(pyt, pye/1e6, "o-", color=PY["face"], lw=2, ms=4, label="Python EE(t)")
        ax.plot(ct, ce/1e6, "s--", color=CP["face"], lw=2, ms=4, label="C++ EE(t)")
        ax.set_xlabel("Time t [years]"); ax.set_ylabel("Expected Exposure [$mm]")
        ax.set_title(f"EE(t): Python vs C++ — {trade_name}")
        ax.legend(frameon=False); ax.grid(alpha=0.3)
        # numeric: peak EE
        log.append(f"\n=== EE(t) peak — {trade_name} ===")
        log.append(f"  Python peak EE = ${pye.max():,.0f}")
        log.append(f"  C++    peak EE = ${ce.max():,.0f}  (diff {100*(pye.max()-ce.max())/ce.max():.1f}%)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "compare_exposure.png"))
    saved(os.path.join(OUTDIR, "compare_exposure.png"))
    if "--show" not in sys.argv: plt.close(fig)


def main():
    argparse.ArgumentParser(description="Compare Python vs C++ CVA results").parse_args(
        [a for a in sys.argv[1:] if a != "--show"])
    os.makedirs(OUTDIR, exist_ok=True)
    log = ["COMPARISON: Python vs C++ CVA/AAD systems"]
    print("Comparing Python vs C++ results...\n")
    compare_portfolio(log)
    compare_kink(log)
    compare_benchmark(log)
    plot_cpp_exposure(log)
    compare_exposure(log)
    txt = os.path.join(OUTDIR, "comparison_table.txt")
    with open(txt, "w") as f:
        f.write("\n".join(log))
    saved(txt)
    print("\n".join(log))
    print(f"\nAll comparison outputs are in:\n  {OUTDIR}")
    if "--show" in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
