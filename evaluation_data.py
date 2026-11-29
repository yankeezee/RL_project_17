"""Shared episode-key validation; never silently deduplicate scientific outcomes."""
import csv
import math
from pathlib import Path

KEY_FIELDS = ("method", "train_regime", "train_seed", "condition", "eval_seed")
FIELDS = ["method", "train_regime", "train_seed", "condition", "eval_seed",
          "return", "hit", "outcome", "length", "missing_fraction", "fire_actions"]


def integer(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer, not a boolean")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid integer {field}: {value!r}") from error
    if str(value).strip() not in (str(result), f"{result}.0"):
        raise ValueError(f"Invalid integer {field}: {value!r}")
    return result


def episode_key(row):
    return (row["method"], row["train_regime"], int(row["train_seed"]),
            row["condition"], int(row["eval_seed"]))


def cell_key(row):
    return episode_key(row)[:4]


def validate_rows(rows):
    checked, seen = [], set()
    for index, original in enumerate(rows):
        row = dict(original)
        required = set(KEY_FIELDS) | {"hit", "return", "outcome", "missing_fraction"}
        if not required.issubset(row) or any(row[k] is None for k in required):
            raise ValueError(f"Incomplete evaluation row {index}")
        for key in ("method", "train_regime", "condition"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"Invalid {key} in row {index}")
        for key in ("train_seed", "eval_seed", "hit"):
            row[key] = integer(row[key], key)
        if row["hit"] not in (0, 1) or row["outcome"] not in ("hit", "miss", "timeout"):
            raise ValueError(f"Invalid hit/outcome in row {index}")
        if (row["outcome"] == "hit") != bool(row["hit"]):
            raise ValueError(f"Hit/outcome disagree in row {index}")
        for key in ("return", "missing_fraction"):
            row[key] = float(row[key])
            if not math.isfinite(row[key]):
                raise ValueError(f"Nonfinite {key} in row {index}")
        if not 0 <= row["missing_fraction"] <= 1:
            raise ValueError(f"Invalid missing_fraction in row {index}")
        for key in ("length", "fire_actions"):
            if key in row:
                row[key] = integer(row[key], key)
                if row[key] < 0:
                    raise ValueError(f"Negative {key} in row {index}")
        identity = episode_key(row)
        if identity in seen:
            raise ValueError(f"Duplicate evaluation episode key: {identity}")
        seen.add(identity)
        checked.append(row)
    return checked


def read_episode_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Evaluation CSV header differs from the episode schema")
        rows = list(reader)
    return validate_rows(rows)
