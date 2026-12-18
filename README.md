# Continuous-time optimal execution

**Maxwell Hanks** · [Paper](main.pdf) · [Executed notebook](notebooks/optimal_execution.ipynb) · [LaTeX](main.tex) · [Results guide](results/README.md)

How much does a learned execution rule cost when a trader can revise an order only at fixed times? This project solves the quadratic liquidation problem via the Hamilton–Jacobi–Bellman equation, computes an independent power-law benchmark and evaluates feedback policies under both constant and switching volatility.

![Optimal trading rates and time-grid costs](Figures/profiles.png)

For a unit order at risk coefficient four, the six exported schedules on a 32-interval grid cost at most 1.59 bp above the continuous quadratic optimum and 3.98 bp above the power-law optimum, respectively. The time grid explains most of the loss. These figures are percentages expressed in basis points of a synthetic objective. They do not estimate realised trading profits.

## Start with the notebook

Open [optimal_execution.ipynb](notebooks/optimal_execution.ipynb) to inspect the saved outputs. Run it locally from the repository or the notebooks folder to use the supplied weights. In Section 5, change the risk, exponent and seed to inspect an individual order. The notebook writes to `execution_run/` and creates `execution_results.zip` in the current working directory.

For Kaggle, import the notebook into a Python CPU session and run all cells. It contains the experiment and plotting functions. With no attachments, the notebook trains all 12 models. To use the saved weights, attach the results folder as a dataset and set `SNAPSHOT` in the first cell to the directory containing `training.csv` and the tensor files. No downloads are needed inside the notebook if its dependencies are installed.

## Reproduce from the terminal

Run from the repository root. Python 3.12 is the reference interpreter. On Windows, activate the virtual environment using its Scripts directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The default run uses the supplied weights, regenerates the CSVs and figures and runs the tests. It replaces generated results in place. To repeat optimisation and replace the saved weights too, use `python reproduce.py --train`. Add `--pdf` to compile the manuscript with latexmk. The numerical tables are typeset in the manuscript, so a run with changed assumptions requires editing the reported values as well.

To verify the six cost bounds alone, run `python3 code/certify.py`. This uses standard-library integer and rational arithmetic and reads the exported inventories without loading any model. See [the environment notes](ENVIRONMENT.md) for tested versions.

## Where to look

| Path | Contents |
|---|---|
| [main.tex](main.tex) and [references.bib](references.bib) | Editable manuscript and bibliography |
| [Figures/](Figures/) | All four figures, each in vector PDF and PNG |
| [code/benchmarks.py](code/benchmarks.py) | Scalar duration equation, convex grid solver and coupled Riccati system |
| [code/train.py](code/train.py) | Neural policies, Monte Carlo training and switching grid recursion |
| [code/evaluate.py](code/evaluate.py) | Shortfall simulation, policy comparisons and Figures 1 and 3 |
| [code/profiles.py](code/profiles.py) and [code/regimes.py](code/regimes.py) | Figures 2 and 4 |
| [code/certify.py](code/certify.py) | Independent cost bounds in Appendix A |
| [results/](results/) | Trained state dictionaries, reference outputs and data dictionary |
| [tests/](tests/) | Nine checks including exact state-path enumeration and convex benchmarks |
| [tools/](tools/) | Build and run the standalone notebook from the research scripts |

## Test a model assumption

![First-sale fractions and losses when the switching rate changes](Figures/regimes.png)

The fixed policy uses the unit-intensity grid optimiser in every environment. The nominal network learns under the same assumption. Their similar errors at high intensity point to misspecification. A policy using only mean variance becomes competitive because a rapidly changing regime carries less information about future exposure.

## Edit and rebuild

Run `latexmk -pdf main.tex` for the paper. For Overleaf, upload the LaTeX archive with `main.tex`, `references.bib` and the PDF files in `Figures/`. For code changes, run `python tools/build_notebook.py` to regenerate the notebook from the scripts, then `python tools/execute.py notebooks/optimal_execution.ipynb` to refresh its outputs in a local IPython process. The build step replaces any direct notebook edits. Run `python -m unittest discover -s tests -v` to check the saved reference experiment.
