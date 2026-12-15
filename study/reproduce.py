"""Rebuild the study in a fresh output directory and verify published CSVs."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the archive checks are active.")
    runs = REPO / "runs"
    runs.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="replication-", dir=runs))
    print("Working directory", out, flush=True)
    for folder in ("buffers", "evaluation"):
        shutil.copytree(HERE / folder, out / folder, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("collect.py", "phase_inference.py"):
        shutil.copyfile(HERE / name, out / name)

    def run(script, *args):
        subprocess.run([sys.executable, "-B", script, *args], cwd=out, check=True)

    run(HERE / "replay_audit.py", REPO)
    run("buffers/analysis.py", REPO)
    run("evaluation/summarize.py", "--archived")
    run("collect.py", REPO)
    run("phase_inference.py", out / "evaluation")
    for folder in (REPO / "paper/plot-data", HERE / "data"):
        for csv in sorted(folder.glob("*.csv")):
            expected = pd.read_csv(csv)
            actual = pd.read_csv(out / "data" / csv.name)
            def ordered(df):
                keys = [k for k in df if df[k].dtype.kind in "Oiub"]
                return df.sort_values(keys, ignore_index=True) if keys else df
            pd.testing.assert_frame_equal(ordered(actual), ordered(expected),
                                          check_dtype=False, check_exact=False,
                                          rtol=1e-7, atol=1e-8)
            print("Verified", csv.name, flush=True)


if __name__ == "__main__":
    main()
