# CVA Sensitivities — AAD vs Finite Difference under Wrong-Way Risk
### Two standalone systems you can run independently

There are now **two completely self-contained programs**. Each is a single file.
You do **not** need the other one, and there are no shared folders or modules.

| System | File | Needs |
|--------|------|-------|
| Python | `cva_python.py` | Python 3 + `numpy` + `matplotlib` |
| C++    | `cva_cpp.cpp`   | any C++17 compiler (g++ or clang++) |

Both produce the same study: a 10-trade CVA table under wrong-way risk, an
FD-vs-AAD Greek cross-check, the FD "kink" instability demonstration, and a
speed benchmark.

---

## ▶ How to run the PYTHON system

**Step 1 — install the two libraries (one time):**
```bash
pip install numpy matplotlib
```

**Step 2 — run it:**
```bash
python cva_python.py
```

That's it. It prints everything to the screen and **saves the figures** into a
new folder called `cva_python_output/` created right next to the script. The
program prints the full path of every file it writes, e.g.:
```
   [saved] /your/folder/cva_python_output/1_portfolio_cva.png
```

**Options:**
```bash
python cva_python.py --show     # ALSO pop the charts open in a window
python cva_python.py --quick    # fewer simulation paths = faster first test
```

> **If you saw "no visualization" before:** the charts are **saved as PNG files**,
> not shown in a pop-up window by default (this is so it works on servers with no
> screen). Look in the `cva_python_output/` folder — the script prints its exact
> location at the end. Add `--show` if you want windows to open as well.

---

## ▶ How to run the C++ system

**Step 1 — compile (one simple command, works on any machine):**
```bash
g++ -std=c++17 -O2 -o cva_cpp cva_cpp.cpp
```
- On a Mac, `g++` is usually Apple clang — the same command works, or use:
  `clang++ -std=c++17 -O2 -o cva_cpp cva_cpp.cpp`
- On Windows with MinGW/MSYS2:
  `g++ -std=c++17 -O2 -o cva_cpp.exe cva_cpp.cpp`

**Step 2 — run it:**
```bash
./cva_cpp          # on Windows:  cva_cpp.exe
```

It prints everything to the screen and writes three CSV files into the current
folder: `cva_cpp_output.csv`, `cva_cpp_kink.csv`, `cva_cpp_benchmark.csv`.

> **If you saw a compiler error before:** it was almost certainly from the old
> build flags `-march=native` / `-O3`, which fail on some CPUs and virtual
> machines. This version uses plain **`-O2`** and a single source file, which
> compiles everywhere. Just use the exact command above. If `g++` is not found,
> install it first:
> - Ubuntu/Debian: `sudo apt-get install g++`
> - Mac: `xcode-select --install`
> - Windows: install MSYS2 or use WSL.

---

## ▶ Compare the two systems (numerically + visually)

After you have run BOTH systems (so their CSV files exist), run:

```bash
python compare_py_cpp.py            # writes charts into comparison_output/
python compare_py_cpp.py --show     # also opens the windows
```

This reads the CSVs from both systems and produces three side-by-side charts
(`comparison_output/`):
- `compare_portfolio.png` — CVA per trade, Python vs C++ bars
- `compare_kink.png` — the FD kink, Python vs C++ panels
- `compare_benchmark.png` — AAD-vs-FD speed, both languages

plus `comparison_table.txt` with the numeric differences. The two engines use
different random-number generators, so they agree to **within Monte-Carlo noise
(a few percent)** — which is exactly what validates two independent
implementations. Pre-rendered copies are in `comparison_figures/`.

---

## What each program shows

1. **CIR++ calibration** — fits the stochastic default-intensity model and checks
   the Feller condition (keeps intensity positive).
2. **Portfolio CVA table** — 10 trades priced under right-way (ρ=−0.5),
   independent (ρ=0), and wrong-way (ρ=+0.5) correlation. Wrong-way risk raises
   total CVA by roughly **+10%**.
3. **FD vs AAD cross-check** — both methods give the same Greeks (Delta, Vega,
   credit and correlation sensitivities), confirming AAD is exact.
4. **The kink** — finite-difference Delta swings by **millions** as the bump size
   changes, while AAD returns one stable number. This is the legacy engine's flaw.
5. **Benchmark** — AAD time stays roughly flat as risk factors grow while FD time
   rises linearly.

The two programs use independent random draws and a slightly different model
size, so their exact numbers differ by a few percent — but the story
(WWR ≈ +10%, FD ≈ AAD on Greeks, FD kink unstable, AAD scales better) is the same.

---

## Want the bigger version?

The original multi-file project (with the JAX prototype, the production C++ tape
split across headers, the Python-vs-C++ language benchmark, the thesis, and the
slides) is still available separately. These two single files are the simplified,
each-runs-on-its-own version you asked for.
