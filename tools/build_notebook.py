"""Assemble a portable teaching notebook directly from the research scripts."""
from pathlib import Path
import nbformat as nb

root = Path(__file__).resolve().parents[1]
cells = []


def md(body):
    cells.append(nb.v4.new_markdown_cell(body.strip()))


def code(body):
    cells.append(nb.v4.new_code_cell(body.strip()))


def source(filename):
    return (root / "code" / (filename + ".py")).read_text()


md(r"""
# How much does a learned liquidation rule cost?
**Maxwell Hanks** · Continuous-time optimal execution · Reproducible numerical companion

Suppose you must sell one unit by the end of the day. Trading quickly moves the execution price against you. Trading slowly leaves more inventory exposed to price changes. If a neural network chooses the next trade every 1/32 of a day, how much does it lose to an optimiser with continuous access to the market?

We will separate **the cost of the decision grid** from **the cost of learning the trades**, then test what happens when volatility changes faster than anticipated.

| Experiment | Independent comparison | What to look for |
|---|---|---|
| Quadratic impact | Almgren–Chriss formula | Exact liquidation, Gaussian shortfall |
| Square-root price concession | Scalar duration equation | Grid loss versus neural loss |
| Switching volatility | Two-state Bellman recursion | Sensitivity to the switching intensity |
| Numerical bounds | Integer arithmetic | A check on the six exported schedules |

**Run this notebook.** Choose Run All in a CPU Python environment with NumPy, SciPy, pandas, PyTorch and Matplotlib. The data are synthetic. This notebook includes the code for every figure. Internet access and a GPU are unnecessary once the packages are installed.

* In the repository, the notebook copies the 12 saved tensor files and training history into a working folder. Set `RETRAIN = True` to repeat training.
* On Kaggle, import this notebook directly. With no files attached it trains all 12 models. To skip training, optionally attach the repository as an input and set `SNAPSHOT` to the folder containing the weights and `training.csv`.
* The final cell creates a ZIP of the run, including vector figures, image previews, numerical tables and model weights. A fresh run replaces files in the same working folder.
""")
code('''
from pathlib import Path
import shutil
import sys
import pandas as pd
import scipy
import matplotlib
from IPython.display import display, Image, Markdown

RETRAIN = False
SNAPSHOT = None  # Optional path to the supplied results directory.
RUN = Path("execution_run")
RUN.mkdir(exist_ok=True)
''')
tr = source('train').replace('OUT = Path("results")', 'OUT = RUN / "results"')
ev = source('evaluate').replace("FIG = Path('Figures')", "FIG = RUN / 'Figures'")
ev = "\n".join(line for line in ev.splitlines() if not line.startswith(('from train import', 'from benchmarks import')))
code(tr[:tr.index('def net')] + '''
print("Python", sys.version.split()[0], "| NumPy", np.__version__, "| PyTorch", torch.__version__)
print("SciPy", scipy.__version__, "| pandas", pd.__version__, "| Matplotlib", matplotlib.__version__)
print("Intervals", N, "| training seeds", SEEDS)''')
md(r"""
## 1 · Compute the benchmarks before training
Use $q=T=\kappa=1$ and write $\rho=\lambda\sigma^2$. A trading rate $v$ changes inventory at $\dot X=-v$. We minimise
$$J=\int_0^1 (|v|^\delta+\rho X^2)\,dt, \qquad X_0=1,\quad X_1=0.$$

For $\delta=2$ the minimum is $\sqrt{\rho}\coth(\sqrt{\rho})$. At $\delta=3/2$ the price concession per share is $\sqrt{v}$ for a sale. Find a constant $e>0$ so that trading at $u_e(x)=[(e+\rho x^2)/(\delta-1)]^{1/\delta}$ takes one unit of time. Integrating the associated marginal cost gives the continuous value.

On a grid, linear inventory between $x$ and $y$ contributes $h\rho(x^2+xy+y^2)/3$ in risk. The tridiagonal Newton solver checks a convex lower bound after each update. This makes it possible to evaluate a network on the same decision grid without fitting any reference labels.
""")
bench = source("benchmarks")
code(bench[:bench.index('def grid')])
code(bench[bench.index('def grid'):bench.index('def switching')])
code('''
reference_rows = []
for p in [2, 1.5]:
    value, e = continuous(p, 4)
    for n in [8, 16, 32, 64, 128, 256]:
        optimum, nodes, residual = grid(p, 4, n)
        assert nodes[0] == 1 and nodes[-1] == 0 and (np.diff(nodes) < 0).all()
        reference_rows.append([p, n, value, optimum, optimum-value, residual])
mesh = pd.DataFrame(reference_rows, columns=["exponent", "N", "continuous", "grid", "loss", "solver bound"])
mesh["loss ratio"] = mesh.groupby("exponent")["loss"].shift() / mesh["loss"]
display(mesh.round({"continuous": 8, "grid": 8, "loss ratio": 3}))
''')
md("""
Doubling the number of intervals reduces grid loss by roughly a factor of four. The solver's estimated error is many orders smaller. Next we check the random shortfall, whose distribution is distinct from this deterministic cost.
""")
code(ev[:ev.index('def simulation')]+'''
def show_figure(name):
    display(Image(filename=str(FIG / (name + ".png")), width=850))''')
md(r"""
## 2 · Simulate 100,000 realised shortfalls
With constant volatility and a deterministic schedule, shortfall is impact cost minus $\sigma\int X\,dW$. Each interval needs a normal increment for price and an independent component for the changing inventory within the interval. We sample in batches to keep memory usage low. Expected shortfall at 95% is the average loss in the worst 5% of outcomes.
""")
code(ev[ev.index('def simulation'):ev.index('@torch.no_grad()')] + '''
simulation()
show_figure("benchmark")
moments = pd.read_csv(OUT / "simulation.csv", index_col="type")
display(moments.round(6))
se = np.sqrt(moments.loc["theory", "variance"] / 100_000)
print("Mean discrepancy in standard errors", round((moments.loc["sample", "mean"] - moments.loc["theory", "mean"]) / se, 3))''')
md("""
Now compare the two trading rates. Both price laws charge one unit at rate one. Beyond that rate, square-root impact makes early sales less costly than under a linear price concession.
""")
code('\n'.join(source('profiles').splitlines()[2:]) + '\nshow_figure("profiles")')
md(r"""
## 3 · Build a policy with exact liquidation
At each decision, $m$ intervals remain. The network starts with the TWAP retention fraction $1-1/m$ and multiplies it by a factor between zero and one. This sells at least the TWAP amount, never exceeds inventory and forces liquidation at $m=1$.

The dimensionless input $z=\rho x^{2-\delta}r^\delta$ accounts for inventory and remaining time $r$. The quadratic solution is homogeneous in inventory. Under the power law, order size influences relative risk.
""")
code(tr[tr.index('def net'):tr.index('def chain')])
md(r"""
### Give the trader new information
Volatility switches between low and high regimes with intensity $\beta$ in either direction. The conditional risk coefficient after time $s$ is $\bar\rho+(\rho_i-\bar\rho)e^{-2\beta s}$. Integrating it against squared inventory accounts for switches within a trading interval.

The chain is simulated during training. At evaluation time, backward induction sums over the possible transitions. A network sees time and the current regime. It cannot see the transition intensity or future switches.
""")
code(tr[tr.index('def chain'):tr.index('# Precompute')])
code(tr[tr.index('# Precompute'):tr.index('def train(')])
md("""
## 4 · Optimise the policy directly
The constant-risk networks see batches of 128 orders with initial risk sampled uniformly from zero to nine. The switching networks see 256 paths per update. The nominal model uses intensity one. The mixture model draws one intensity per order from 0.1, 1 and 8. The score at a checkpoint is for evaluation only. All comparisons use the last update, with three initialisations per experiment.
""")
code(tr[tr.index('def train('):tr.index('if __name__')])
code('''
files = ["training.csv"] + [f"{name}_{seed}.pt" for name in MODELS for seed in SEEDS]
candidates = [Path(SNAPSHOT)] if SNAPSHOT is not None else [Path("results"), Path("../results")]
found = next((d for d in candidates if all((d / f).is_file() for f in files)), None)
if RETRAIN or found is None:
    train_all()
else:
    for f in files:
        if (found / f).resolve() != (OUT / f).resolve():
            shutil.copyfile(found / f, OUT / f)
    print("Loaded 12 saved models and their checkpoint history.")
history = pd.read_csv(OUT / "training.csv")
assert len(history) == len(MODELS) * len(SEEDS) * len(CHECKPOINTS)
display(history[history["update"] == 1500].pivot(index="model", columns="seed", values="cost").round(8))
''')
md(r"""
## 5 · Measure the two sources of loss
For reference cost $C$, the relative loss in basis points is $10^4(J/C-1)$. These units refer to the objective. To isolate the effect of learning, set $C$ equal to the best grid cost. To measure the entire implementation cost, use the continuous optimum.

The shaded regions below span all three seeds. The right panel tests 90 initial risks. The comparison table also includes an extrapolation to risk 16.
""")
part = ev.split('@torch.no_grad()')
code('@torch.no_grad()'+part[1]+'''
deterministic()
show_figure("learning")''')
code('''
df = pd.read_csv(OUT / "deterministic.csv")
table = df[df.panel == "table"]
cols = ["continuous", "grid", "network", "grid_bp", "continuous_bp"]
display(table.groupby(["model", "risk"])[cols].median().round(7))
central = table[table.risk == 4].groupby("model")[cols].median()
central["grid share (%)"] = 100 * (central.grid-central.continuous) / (central.network-central.continuous)
display(central[["grid share (%)"]].round(4))
display(Markdown("**Largest grid loss in the 90-point sweep (bp)**"))
display(df[df.panel == "sweep"].groupby("model")[["grid_bp"]].max().round(6))
''')
md("""
Most of the central example's loss comes from trading only 32 times. Extrapolation is less reliable, especially under quadratic cost. The next cell lets you inspect a different order without retraining. Changing this cell leaves the paper's tables unchanged.
""")
code('''
POWER = 1.5      # 1.5 or 2
RISK = 6.0       # Try 0, 4, 9 or 16
SEED = 29
assert POWER in (1.5, 2) and 0 <= RISK <= 16
with torch.no_grad():
    model = restore("lq" if POWER == 2 else "power", SEED)
    J, path = schedule(model, POWER, torch.tensor([float(RISK)]))
best, optimal_path, _ = grid(POWER, RISK, N)
comparison = pd.DataFrame({"grid": optimal_path, "learned": path[0].numpy()})
comparison["TWAP"] = np.linspace(1, 0, N+1)
comparison.index.name = "decision"
display(comparison.loc[[0, 1, 4, 8, 16, 24, 31, 32]].round(6))
print(f"Excess grid cost {1e4*(J.item()/best-1):.5f} bp")
''')
md(r"""
## 6 · Stress the switching assumption
First remove the $1/r$ singularity in the continuous Riccati equation. Then compare four rules with the grid optimum calibrated to each actual intensity.

* **Fixed** uses the exact grid policy for intensity one in every market.
* **Nominal** learns from that same environment.
* **Mixture** learns across three environments without observing their intensity.
* **Blind** follows the optimal deterministic schedule for the stationary mean risk.

Fixed versus nominal separates a modelling error from a learning error. The regime-blind schedule tests whether reacting to the current state is useful when that state is short-lived.
""")
code(bench[bench.index('def switching'):])
code('@torch.no_grad()'+part[2].split("if __name__")[0]+'''
stochastic()
switch = pd.read_csv(OUT / "switching.csv")
loss = switch.pivot_table(index="intensity", columns="policy", values="grid_bp", aggfunc="median")
reference = switch.groupby("intensity")[["continuous", "grid"]].first()
display(reference.join(loss[["fixed","nominal","mixture","blind"]]).round(5))
''')
code('\n'.join(source('regimes').splitlines()[2:]) + '\nshow_figure("regimes")')
md("""
As switching accelerates, the first trade in the two states converges toward a common decision. At intensity 16 the blind schedule beats both trained policies. Using the correct conditional law still gives the lowest grid cost. Randomising the training environment helps in some markets and hurts in others.
""")
md(r"""
## 7 · Check the six saved schedules with integer arithmetic
For any $e>0$, the inequality $|v|^\delta+4x^2\ge p_e(x)v-e$ yields a lower bound on the continuous optimum. We round the marginal cost down at 100,000 midpoint nodes and subtract a curvature allowance. We round the impact cost of the exported schedules up. Their difference bounds total loss, including trading frequency.

These bounds apply only to the six schedules at initial risk four, stored as integer multiples of $10^{-12}$. The script in the repository also runs independently using just the Python standard library.
""")
cert = source("certify")
code(cert[:cert.index("if __name__")])
from textwrap import dedent
body = dedent(cert.split("if __name__=='__main__':")[1]).replace("folder = Path('results')","folder = OUT").replace("        print(*res)","")
code(body+'''
bounds_df = pd.read_csv(OUT / "bounds.csv")
outcomes = bounds_df[["model", "seed"]].copy()
outcomes["absolute upper"] = bounds_df.gap_times_1e9_ceil / 1e9
outcomes["relative upper (bp)"] = bounds_df.relative_gap_times_1e8_ceil / 1e4
display(outcomes)
''')
md("""
## 8 · Export the run
The archive contains the trained parameters, the checkpoint log, per-seed comparisons, 32-interval schedules, the six bounds and four figures in both PDF and PNG. On Kaggle, save a version of the notebook to retain these files as outputs.

**Interpretation.** For a single order with known constant parameters, the scalar optimiser is already practical. The feedback network is useful here as an approximation whose cost can be measured. With changing volatility, incorrect persistence can cost more than approximating the optimal decision. None of the synthetic experiments tests real fills or predicts trading profits.

**Further reading** · [Almgren and Chriss](https://doi.org/10.21314/JOR.2001.041) · [Power-law impact](https://doi.org/10.1080/135048602100056) · [Hamiltonian formulation](https://arxiv.org/abs/1210.6372) · [Direct policy learning](https://arxiv.org/abs/1611.07422)
""")
code('''
import zipfile
assert len(outcomes) == 6 and len(df) == 570 and len(switch) == 48
assert (df.network >= df.grid - 1e-11).all() and (df.grid >= df.continuous - 1e-11).all()
assert (switch.grid_bp >= -1e-8).all()
bundle = Path("execution_results.zip")
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
    for f in files + ["simulation.csv", "deterministic.csv", "mesh.csv", "switching.csv",
                      "bounds.csv", "schedules.csv"]:
        archive.write(OUT / f, "results/" + f)
    for name in ["benchmark", "profiles", "learning", "regimes"]:
        for suffix in [".png", ".pdf"]:
            archive.write(FIG / (name + suffix), "Figures/" + name + suffix)
with zipfile.ZipFile(bundle) as archive:
    assert archive.testzip() is None
    print(f"{bundle.name} contains {len(archive.namelist())} files. All integrity checks passed.")
''')
book = nb.v4.new_notebook(cells=cells)
book.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
book.metadata.language_info = {"name":"python", "version":"3.12"}
for i, cell in enumerate(cells):
    cell.id = f"execution-{i:02d}"
    if cell.cell_type == 'code':
        compile(cell.source, f"cell-{i}", 'exec')
nb.validate(book)
nb.write(book, root / "notebooks" / "optimal_execution.ipynb")
