"""Recompute figures, tables and checks, optionally training from scratch."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true",
                        help="Replace the 12 saved weights and training history.")
    parser.add_argument("--pdf", action="store_true", help="Rebuild main.pdf with latexmk.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    scripts = ["evaluate", "profiles", "regimes", "certify"]
    if args.train:
        scripts.insert(0, "train")
    for script in scripts:
        print(f"Running {script}.py", flush=True)
        subprocess.run([sys.executable, f"code/{script}.py"], check=True, cwd=root)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                   check=True, cwd=root)
    if args.pdf:
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                        "main.tex"], check=True, cwd=root)


if __name__ == "__main__":
    main()
