"""Real-engine pipeline verification; not a study run or policy comparison."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

from tools.vizdoom_runtime import engine_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    vendor = args.vendor.resolve() if args.vendor else None
    if output.exists():
        raise FileExistsError("Use a new smoke output directory")
    output.mkdir(parents=True)
    sys.stdout.reconfigure(encoding="utf-8")
    started = perf_counter()
    with engine_runtime(vendor) as vzd:
        import numpy as np
        import torch
        import train
        import evaluate
        from env import pilot_seeds
        from evaluation_data import read_episode_csv, episode_key
        from provenance import file_sha256
        torch.set_num_threads(1)  # runtime setting shared by all small CPU checks
        results = {}
        for method in ("uniform", "per", "mixture", "grouped"):
            model = train.train(seed=2, sampler=method, condition="burst25_L4",
                total_steps=64, learning_starts=8, batch_size=8, buffer_capacity=128,
                target_sync_every=2, log_every=16, output_dir=output,
                eval_episodes=2, replay_sample_details=True, experiment_kind="pipeline_smoke")
            assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
            name = f"ddqn_{method}_burst25_L4_seed2"
            config = json.loads((output/f"{name}_config.json").read_text(encoding="utf-8"))
            assert config["status"] == "complete" and config["optimizer_steps"] == 15
            assert config["checkpoint_sha256"] == file_sha256(output/f"{name}.pt")
            rows = [json.loads(line) for line in (output/"diagnostics"/f"{name}.batches.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(rows) == 15 and rows[0]["decisions"] == 8 and rows[-1]["decisions"] == 64
            assert np.isclose(rows[0]["beta"], .475) and rows[-1]["beta"] == 1
            for row in rows:
                assert np.isclose(sum(g["contribution_to_batch_mean"] for g in row["groups"].values()), row["weighted_huber_batch_mean"])
                if method in ("uniform", "grouped"):
                    assert np.isclose(row["sampler_outage_probability"], row["buffer_outage_fraction"])
            frozen = json.loads((output/f"{name}_frozen"/"analysis"/"summary.json").read_text(encoding="utf-8"))
            assert np.isclose(frozen["methods"]["grouped"]["expected_outage_mass"], frozen["buffer_outage_fraction"])
            results[method] = {"training_decisions":64, "optimizer_steps":15,
                               "all_parameters_finite":True, "curve_reference_episodes":2,
                               "checkpoint_sha256":config["checkpoint_sha256"],
                               "batch_diagnostic_rows":len(rows), "frozen_all_four_methods_checked":True}

        # Smoke checkpoints cannot silently enter formal evaluation.
        try:
            evaluate.find_checkpoints([output])
        except ValueError as error:
            assert "smoke" in str(error)
        else:
            raise AssertionError("Smoke checkpoints accepted as study checkpoints")
        evaluation_file = output/"pilot_eval.csv"
        def evaluate_n(n):
            previous = sys.argv
            sys.argv = ["evaluate.py", "--checkpoints", str(output), "--conditions", "burst25_L8",
                        "--n_seeds", str(n), "--allow-smoke", "--seed-scope", "pilot", "--out", str(evaluation_file)]
            try:
                evaluate.main()
            finally:
                sys.argv = previous
        evaluate_n(1)
        assert len(read_episode_csv(evaluation_file)) == 4
        evaluate_n(2)
        rows = read_episode_csv(evaluation_file)
        assert len(rows) == len({episode_key(r) for r in rows}) == 8
        assert {r["eval_seed"] for r in rows} == set(pilot_seeds(2))
        before = evaluation_file.read_bytes()
        evaluate_n(2)
        assert evaluation_file.read_bytes() == before
        report = {"real_vizdoom":True, "experiment_kind":"pipeline_smoke",
                  "vizdoom":vzd.__version__, "numpy":np.__version__, "torch":torch.__version__,
                  "methods":results, "native_pilot_evaluation_episodes":8,
                  "resume_extension_unique_keys":True, "completed_resume_adds_zero_rows":True,
                  "formal_evaluation_rejects_smoke_checkpoints":True,
                  "final_held_out_seed_set_used":False,
                  "main_protocol_performance_claim":False, "wall_seconds":perf_counter()-started}
        (output/"SMOKE_VALIDATION.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
