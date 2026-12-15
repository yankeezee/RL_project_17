"""Generate a small static manifest for the Pages demo from verified records."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def build():
    clips = {}
    for path in sorted((ROOT / "validation/defense_20261202/videos").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        assert row["matched_archived_episode_metrics"] and row["shared_delivery_prefix"]
        series = "Kaggle" if row["series"] == "leon" else "Laptop"
        video = (series.lower() + ".mp4" if row["eval_seed"] == 9000001
                 else "vizdoom_replays/" + path.stem + ".mp4")
        assert (DOCS / video).read_bytes() == path.with_suffix(".mp4").read_bytes()
        clip = {"src": video, "seed": row["train_seed"]}
        masks = []
        for method, policy in row["policies"].items():
            steps = policy["steps"]
            masks.append("".join("1" if s["delivered"] else "0" for s in steps))
            clip[method] = {"outcome": policy["result"]["outcome"], "length": len(steps)}
        clip["mask"] = max(masks, key=len)
        assert all(clip["mask"].startswith(m) for m in masks)
        clips.setdefault(series, {})[row["eval_seed"]] = clip

    results = {}
    for field in ("performance", "contrasts"):
        with (ROOT / "paper/plot-data" / (field + ".csv")).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = r["panel"] + "/" + r["condition"]
                entry = results.setdefault(key, {}).setdefault(r["series"], {})
                if field == "performance":
                    entry[r["method"]] = int(r["hits"])
                    entry["n"] = int(r["n"])
                else:
                    assert int(r["ids"]) * 3 == entry["n"]
                    entry[r["metric"]] = [round(float(r[k]), 6) for k in
                                          ("point_pp", "cross_lo", "cross_hi")]
    assert len(results) == 14 and sum(map(len, clips.values())) == 8
    for series in results.values():
        for v in series.values():
            assert abs((v["grouped"] - v["per"]) * 100 / v["n"] - v["gap"][0]) < 1e-5
    return json.dumps({"clips": clips, "results": results}, indent=2) + "\n"


if __name__ == "__main__":
    (DOCS / "study-data.json").write_text(build(), encoding="utf-8", newline="\n")
