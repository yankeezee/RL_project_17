# Independent test and runtime audit — 30 November 2026

Baseline checkout: `3b09a20` (includes Linux/WSL runtime change `29bbe9a`). Implementation files were not edited by this agent. Only `tests/test_bootstrap_reporting.py` was added after root explicitly assigned it; logs are outside the checkout.

## Executed

- Full baseline: `PYTHONPATH=../demo/vendor python -m pytest -q -p no:cacheprovider --basetemp ../team_review_20261130/tests/pytest_tmp --junitxml=../team_review_20261130/tests/pytest.xml`: **155 passed in14.87s**. Actual PowerShell commands and output are in `pytest.txt`.
- After reporting-only changes, targeted `tests/test_bootstrap_reporting.py`: **7 passed in0.77s**, log/XML `bootstrap_reporting.*`. Four cases check nonconstant3x100 arrays, positive/negative contrasts, exact replicate equality with the old numerical algorithm, including1001 resamples across the chunk boundary. Two cases verify compare metadata,90% reporting, quantiles and the two scope caveats. One isolated branch-selection unit check verifies the non-Windows installed-package path imports directly without copying or changing cwd/sys.path.
- `wsl --list --quiet`: exit0, no registered distribution output. No actual Linux/WSL engine run is claimed.

Runtime used: Python3.13.11, NumPy2.4.2, PyTorch2.10.0+cpu; local vendor ViZDoom1.3.3 was available for imports. No dependency upgrades.

## Findings

1. No regression was found by the executed155-check baseline or seven targeted reporting checks. This is scoped evidence, not proof for every platform.
2. `tools/vizdoom_runtime.py` now directly imports installed ViZDoom on non-Windows when vendor is None. The branch-selection unit test passes. Real Linux/WSL native linkage, engine startup and filesystem behavior remain unverified on this Windows host.
3. Explicit vendor on non-Windows still enters the copied-runtime path. Its portability, including any platform wheel library subdirectories, is not tested here. This is a gap, not a reproduced failure; no speculative implementation change was made.
4. The nested bootstrap numerical output was checked against the pre-reporting algorithm on mixed arrays and retained exactly. Reporting now labels90% rather than hardcoded95%, records resample count/seed/method, and explicitly states shared-case dependence is not preserved and this is not training-only uncertainty. This validates numerical backward compatibility and reporting clarity, not the statistical adequacy of the design.

## Coordination

Root owns implementation/documentation and final combined suite; another agent adds pilot/source checks. Root separately runs native multiprocessing checks. This agent deliberately did not launch a concurrent engine run or repeat the full suite after adding its tests. Nov29 native tests and short training smoke are earlier evidence on their then-current code, not a substitute for native platform tests on this checkout.
