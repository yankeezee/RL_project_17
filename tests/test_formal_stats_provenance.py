import csv
import json
from pathlib import Path
import sys

import pytest

from evaluation_data import FIELDS
import paired_stats
from provenance import file_sha256


def test_even_full_grid_smoke_policies_are_not_formal_study_results(tmp_path, monkeypatch):
    path = tmp_path/"eval.csv"
    policies = {}
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS)
        writer.writeheader()
        for method in ["per","grouped"]:
            for training_seed in range(3):
                policies[json.dumps([method,"burst25_L4",training_seed],separators=(",",":"))] = {
                    "verified_training_manifest":True, "experiment_kind":"pipeline_smoke"}
                for episode_seed in range(9_000_000,9_000_100):
                    writer.writerow(dict(method=method,train_regime="burst25_L4",train_seed=training_seed,
                        condition="burst25_L8",eval_seed=episode_seed,hit=0,**{"return":-.1},
                        outcome="miss",length=10,missing_fraction=.25,fire_actions=1))
    Path(str(path)+".manifest.json").write_text(json.dumps({"status":"complete",
        "csv_sha256":file_sha256(path),"policies":policies}))
    monkeypatch.setattr(sys,"argv",["paired_stats.py",str(path),"--n_boot","100"])
    with pytest.raises(SystemExit):
        paired_stats.main()
