"""Synthetic full-capacity microbenchmark of the integrated array adapter.

Every method starts with identical contents/priorities and applies the same
external update trace. This isolates operation cost; it is not an RL run.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from replay import ReplayBuffer


def stats(times):
    milliseconds=np.asarray(times)*1000
    return {"median_ms":float(np.median(milliseconds)),"p95_ms":float(np.quantile(milliseconds,.95))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batches",type=int,default=100)
    args=parser.parse_args()
    if args.batches <= 0:
        parser.error("batches must be positive")
    rng=np.random.default_rng(5413)
    base=ReplayBuffer(50_000,49,"per")
    obs=np.zeros(49,dtype=np.float32)
    for k in range(base.capacity):
        base.push(obs,0,0,obs,False,k%4==0)
    base.update_priorities(np.arange(base.capacity),rng.lognormal(0,1,base.capacity))
    trace=[(rng.integers(base.capacity,size=64),rng.normal(size=64)) for _ in range(args.batches+20)]
    results,final_hashes={},[]
    for method in ("uniform","per","mixture","grouped"):
        replay=deepcopy(base)
        replay.sampler=method
        sample_rng=np.random.default_rng(5413)
        samples,updates=[],[]
        for k,(indices,td) in enumerate(trace):
            start=perf_counter()
            replay.sample(64,sample_rng,.7)
            elapsed=perf_counter()-start
            update_start=perf_counter()
            replay.update_priorities(indices,td)
            update_elapsed=perf_counter()-update_start
            if k>=20:
                samples.append(elapsed)
                updates.append(update_elapsed)
        final_hashes.append(hashlib.sha256(replay.snapshot()["raw_priority"].tobytes()).hexdigest())
        results[method]={"sampling_including_array_payload":stats(samples),
                         "priority_refresh":stats(updates)}
    assert len(set(final_hashes))==1
    report={"synthetic":True,"scope":"adapter operation cost only; no engine, learner or efficacy inference",
            "capacity":50_000,"observation_dimension":49,"batch_size":64,"beta":.7,
            "warmup_batches":20,"measured_batches":args.batches,"seed":5413,
            "numpy":np.__version__,"platform":platform.platform(),
            "ndarray_bytes_including_observations":base.metadata_bytes,
            "memory_excludes":"Python overhead, batch temporaries and process RSS",
            "same_final_priorities_for_shared_update_trace":True,"methods":results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
