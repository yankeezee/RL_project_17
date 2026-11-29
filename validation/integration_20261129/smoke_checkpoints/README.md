# Pipeline smoke checkpoints

These four tiny state_dict files were generated in actual ViZDoom by the common
learner: 64 decisions and 15 optimizer updates per method, seed 2, L4 bursts.
They demonstrate serialization/evaluation plumbing only. They are not study
policies and cannot support a policy-performance comparison.

Each original config records experiment_kind=pipeline_smoke, exact source and
asset hashes, runtime versions and the checkpoint SHA-256. The default evaluator
rejects these checkpoints. Use explicit pilot scope for diagnostic evaluation;
write a new CSV rather than appending to the archived acceptance dataset.
