> Historical project notes. See the [current study and materials](README.md) for the completed experiments.

# Shared replay integration implemented

Base: main 9056806. Uniform, PER, mixture and grouped replay now use the same
Double DQN learner. Priority validation, terminal targets, evaluation resume,
episode uniqueness and provenance have regression coverage. Diagnostic logs,
frozen-buffer analysis and Windows native-runtime support are included.

Executed acceptance: **155 passed**, zero failures/errors/skips; four actual
ViZDoom runs of 64 decisions and 15 optimizer steps each; eight unique pilot
evaluation episodes; extension and completed-resume checks passed. The existing
native evaluation script also passed. See validation/integration_20261129/README.md.

The three delegated agents completed the initial audit. They reached a usage
limit before implementation edits; the orchestrator implemented and validated
the integration. No claim of independent agent review of the final changes is made.

## Team follow-up — 30 November

Pulled 29bbe9a (Linux/WSL runtime path) and 3b09a20 (common four-sampler pilot).
The pilot covers 100,000 decisions per method, only training seed 0 and L4
bursts. The published summaries are curve-reference evaluation in L4, not the
primary L8 held-out comparison. Pilot models and raw replay/frozen data are not
in the upload; their byte identities and source distributions cannot yet be
independently verified from it.

The agreed bootstrap interpretation is recorded in docs/BOOTSTRAP_DECISION.md.
The resampling algorithm is preserved; report metadata and limitations are
explicit, including that the CI is not conditional training-only uncertainty.

Full comparative training, final held-out evaluation and a primary effect/CI
remain to be done. NEXT_STEPS.md records remaining work and continuation commands.

Native follow-up: serial and two spawned Windows workers produced identical
episode metrics for 16 pilot-scope episodes each, using the original smoke
models. Completed parallel resume preserved CSV bytes. This does not validate
the missing 100k-pilot models or imply a Linux native rerun. Evidence is in
validation/team_followup_20261130/.

Final follow-up suite: **178 passed in 16.02s**, zero failures/errors/skips.
The pilot audit passed for all 16 supplied files and 11 declared source files.
The bootstrap function AST and mixed-array numerical replicates match the
pre-reporting version. No new main-study training or final held-out run was started.
