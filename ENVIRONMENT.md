# Numerical environment

The reference run used CPython 3.12.10 on macOS with CPU tensors, double precision and one PyTorch computation thread. The numerical code uses no external services or data feeds.

| Package | Reference version |
|---|---|
| NumPy | 2.4.4 |
| SciPy | 1.18.0 |
| PyTorch | 2.14.1 |
| Matplotlib | 3.10.8 |
| pandas | 3.0.2 |
| IPython | 9.15.0 |
| nbformat | 5.11.1 |
| JupyterLab | 4.6.4 |

The portable requirements use version ranges to allow different hardware and Kaggle environments. A clean retraining run reproduced all 168 checkpoint values on the reference machine. Different platforms, BLAS libraries and package versions can change the last digits or the fitted parameters. Prefer the supplied weights for a like-for-like evaluation. The six exported schedules can be checked using only the Python standard library.

The paper was compiled with pdfLaTeX and BibTeX through latexmk on TeX Live 2026. It uses Latin Modern and standard maths, table, reference and graphics packages. The figures are vector PDFs. The repository also includes PNGs for web previews.
