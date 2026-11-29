"""Run an existing repository script with the real ASCII-path engine runtime.

Example: python -m tools.run_native --vendor ../demo/vendor test_evaluation.py
Script arguments are passed after the script name. Training/evaluation outputs
and checkpoint inputs are resolved before entering the temporary directory.
"""
import argparse
from pathlib import Path
import runpy
import sys

from tools.vizdoom_runtime import engine_runtime


def absolute_script_arguments(script, arguments, directory):
    """Keep outputs/checkpoint inputs outside the temporary engine directory."""
    args = list(arguments)
    name = Path(script).name
    option = "--output-dir" if name == "train.py" else "--out" if name == "evaluate.py" else None
    if option:
        matched = False
        for k, value in enumerate(args):
            if value == option and k+1 < len(args):
                args[k+1] = str((directory/args[k+1]).resolve())
                matched = True
                break
            if value.startswith(option+"="):
                args[k] = option+"="+str((directory/value.split("=",1)[1]).resolve())
                matched = True
                break
        if not matched:
            default = "runs" if name == "train.py" else "results/eval.csv"
            args += [option, str((directory/default).resolve())]
    if name == "evaluate.py" and "--checkpoints" in args:
        start = args.index("--checkpoints")+1
        while start < len(args) and not args[start].startswith("--"):
            args[start] = str((directory/args[start]).resolve())
            start += 1
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path)
    parser.add_argument("script", type=Path)
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script = args.script.resolve()
    vendor = args.vendor.resolve() if args.vendor else None
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(script.parent))
    script_args = absolute_script_arguments(script, args.script_args, Path.cwd())
    sys.argv = [str(script), *script_args]
    with engine_runtime(vendor):
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
