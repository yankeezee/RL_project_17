# Журнал интеграции — 29 ноября 2026

База: main9056806; проверенная standalone реализация и первый100-test suite
перенесены в общий checkout. Протокол, сеть, reward, observation encoding,
default update budget и nested bootstrap не менялись.

## Оркестрация

Пользователь запросил researcher/tests/paper и оркестратора. Агенты завершили
первоначальный аудит; при переходе к реализации все три упёрлись в usage limit
до правок кода. Оркестратор выполнил интеграцию, проверки и документацию сам.
Отчёт предыдущего read-only аудита сохранён отдельно; его5 failures — исходная
воспроизведённая база, не итог исправленной версии.

## Выполненные изменения

- Root replay.py теперь adapter к outage_replay для uniform/per/mixture/grouped.
  Сохранён array push/sample API, caller RNG и общая learner логика.
- Max-abs duplicate priority refresh, atomic finite validation и stale-ID checks.
- Root networks.py не оценивает terminal next states:0*NaN больше не портит target.
- Train guards для нечисловых TD/loss/gradients до optimizer.step; ресурсы закрываются
  при ошибке, run помечается failed и не перезаписывается случайно.
- Обновления всех sampler используют общую loss/schedule pipeline. Uniform
  priorities обновляются только как diagnostic bookkeeping, P(i)=1/N неизменно.
- Full batch JSONL, optional per-draw JSONL, текущие group shares/probabilities,
  actual weighted Huber, replay counts, sampler/update time и ndarray bytes.
- Автоматический frozen source и расчёт всех4 методов на нём.
- Evaluation exact unique IDs, missing-only resume, checkpoint/config/env/assets
  provenance, duplicate rejection в stats. Formal CLI отделён от diagnostics.
- Pilot-seed mode для plumbing checks, без использования финального test set.
- Source hashes нормализуют LF; binary/data hashes сохраняют точные bytes.
- Windows ASCII-runtime wrapper сохраняет реальные assets и разрешает output
  paths до смены cwd, чтобы результаты не потерялись во временной папке.

## Реальные проверки по итерациям

1. Перенесённые100 checks + adapter/target cases: **123 passed**.
2. После eval-integrity/finite guards: **146 passed,2 failed**. Failures были в
   unit-fixture metadata: sandbox давал namespace-only vizdoom без version.
   Metadata fixture явно помечена unit-fixture; настоящий движок этим не заменяется.
3. Исправленный suite: **148 passed in10.43s**.
4. Real-engine smoke v1: все4 метода, по64 decisions/15 optimizer steps,
   finite parameters,2 curve episodes на метод; затем8 pilot evaluation episodes.
   Resume1→2 не создал дубликатов, повтор2→2 не дописал ни одной строки.
5. Исходный test_evaluation.py повторно реально выполнен: **PASS**, включая
   engine timeout75 и deterministic seed check, null smoke40/40.
6. Обнаружено Git i/lf vs workingtree crlf в env sources. Введена canonical LF
   source identity; native smoke повторён в новой output directory для проверки
   окончательной provenance-схемы. Его финальный результат и итоговый suite
   записываются ниже после завершения.

Full test_env.py прошёл в исходном аудите того же env (80+150 episodes,
12 kills/12 hits, channel missingness .251). Env source в интеграции не менялся;
повтор полного набора не заявляется.

## Ограничения и открытые решения

Текущие native runs — pipeline smoke, не сравнительный training experiment.
Legacy PER CSV оставлены неизменными и не считаются corrected-policy evidence.
Нет полного24-policy grid, primary effect/CI, GPU validation или полного train resume.
Четыре sampler могут дать разные trajectories даже при одном seed; replay RNG
ownership сохранён как у прежнего learner, а не незаметно изменён для одного метода.
Bootstrap estimand/общая pilot политика требуют решения команды перед main runs.

## Итоговая проверка интеграции

- **155 passed in 19.173s**, failures=errors=skipped=0. Сохранены stdout и JUnit XML.
- Native smoke v2: четыре sampler, по64 decisions/15 updates; finite weights,
 15 диагностических batch на метод, проверенные beta endpoints и group loss.
- Оценка4 моделей на2 pilot seed IDs дала8 уникальных эпизодов. Resume1→2
  добавил только недостающие строки; повтор2→2 сохранил CSV byte-for-byte.
  Итоговый held-out набор не использовался.
- После изменения только provenance-схемы checkpoint SHA всех4 методов совпали
  с предыдущим native запуском. Canonical LF устраняет ложное несовпадение
  source identity при Git autocrlf, не меняя траектории обучения.
- Synthetic adapter benchmark: capacity50k/obs49/batch64,20 warm-up +100 measured
  batches; grouped sampling median0.717ms, refresh1.191ms. NumPy arrays27,292,896
  bytes без Python overhead/RSS. Общая последовательность refresh дала одинаковые
  final priorities у всех методов. Это стоимость операций, не сравнение efficacy.
- Опубликованы исходные smoke logs, четыре небольших checkpoint с configs,
  pilot CSV/manifest, common frozen source и пять явно подписанных графиков.
  validation/integration_20261129/README.md содержит команды воспроизведения.

Следующий шаг: review команды, общий pilot и решение об estimand; затем full
training grid и frozen-policy evaluation. Новых изменений sampler/protocol
для улучшения итогового held-out результата не вводилось.

## Продолжение команды — 30 ноября 2026

Подтянуты без merge-конфликтов29bbe9a (Linux/WSL runtime) и3b09a20 (общий
100k pilot4 sampler, один training seed). User сообщил, что implementation
части партнёров выполнены, и согласовал сохранение planned nested bootstrap с
прозрачными ограничениями и выводами только о проверенной постановке.
Три агента отдельно проверяют pilot, тесты и исследовательское описание;
оркестратор интегрирует изменения и выполняет native parallel verification.

### Цикл 1: интерпретация и маркировка bootstrap

- Проблема: ограничения shared-case resampling не видны в CLI; format_comparison
  жёстко печатал95%, даже если compare(level=.9) вычислял90% интервал.
- Изменение: датированное решение docs/BOOTSTRAP_DECISION.md, metadata метода,
  n_boot/seed/level и явные caveats в отчёте. Numerical sampler не менялся.
- Проверка: baseline155 passed in14.87s; новые7 targeted checks passed in0.77s.
  Неконстантные3×100 массивы, оба знака contrast и1001 bootstrap repeats сравнили
  с прежним алгоритмом: replicates совпали точно.90% label/quantiles корректны.
- Результат: сохранена численная процедура, исправлена ложная подпись уровня и
  раскрыто, что CI не является training-only при fixed100 cases. Решение30Nov
  после публикации pilot29Nov не выдаётся за новую preregistration.
- Следующий шаг: проверить новую runtime/integration path и аудит pilot artifacts.

### Цикл 2: настоящая parallel evaluation

- Проблема: multiprocessing оставался непроверенной интеграцией на этом хосте.
- Изменение: реализация pool не менялась; добавлены сохранённые acceptance
  artifacts и воспроизводимые команды для serial/parallel сравнения.
- Проверка: четыре исходных64-decision smoke-модели, clean иL8,2 pilot IDs,
  по16 эпизодов с1 и2 worker. Все episode metrics совпали по полным keys;
  completed2-worker resume не изменил ни одного CSV byte. Held-out не использован.
- Результат: закрыта Windows native multiprocessing проверка.16 misses/0hits/
  0timeouts здесь относятся к smoke-моделям и не являются оценкой100k pilot.
  Linux/WSL локально не повторялся: зарегистрированных WSL distributions нет.
  Non-Windows import path проверен изолированным unit test, без claim nativeLinux.
- Следующий шаг: проверить фактически опубликованные pilot CSV/config/source
  identities и явно отделить недоступные checkpoint/raw sources.

### Цикл 3: воспроизводимый аудит опубликованного pilot

- Проблема: статус описывал pilot как будущую задачу, а опубликованные сводки
  могли быть ошибочно приняты за primaryL8 comparison либо начало300k run.
- Изменение: scripts/audit_pilot.py проверяет16 артефактов, common config,
  source fingerprints в checkout и recorded Git revision,100 log clocks/23751
  updates, post-warm-up finite telemetry и согласованность loss/frozen summaries.
  Missing .pt/raw diagnostics/frozen CSV отмечены явно. Обновлены README,
  manuscript Section7 и NEXT_STEPS; добавлен график actual telemetry без CI.
- Проверка: настоящий audit CLI завершилсяEXIT0; все11 declared source files
  совпали с checkout и29bbe9a. Все4 config/clocks/summaries прошли проверки.
  LF-normalization старого cfg объяснила отличие Windows/Linux config hashes;
  binary/data hashes и asset guards не ослаблялись. Figure отрендерена и просмотрена.
- Результат: по23751 обновлению взвешенные доли buffer/sample/expected уPER
  .270293/.288184/.288311; уgrouped .270230/.270166/.270230. Это описательная
  allocation-телеметрия разных collector buffers, не efficacy effect или CI.
  В pilot beta1 к100k, в300k study beta.6 на100k; простой prefix equivalence нет.
  User подтвердил, что отсутствующих файлов, вероятно, нет; старые модели не
  восстанавливались задним числом и final held-out результаты не подбирались.
- Следующий шаг: итоговый объединённый suite и публикация. Далее нужны новый
  полный training/evaluation grid с сохранёнными артефактами и common budget;
  недоступные pilot files не заменяются выдуманными результатами.

Итог после трёх содержательных циклов: **178 passed in16.02s**,0 failures/errors/
skips (baseline155 +7 reporting/runtime +16 pilot-audit cases). Проверка AST
hierarchical_bootstrap против3b09a20 также показала полное совпадение. Первый
targeted audit-test запуск остановился на ACL pytest temporary directory до
выполнения тестов; повтор с доступным temp/разрешённым запуском дал16 passed,
без изменения проверяемой реализации. Итоговый suite и XML сохранены отдельно.

Новых изменений formulas/protocol и новых main runs не было. Следующий внешний
этап — полный24-policy experiment с сохранёнными .pt/diagnostics и100 shared
held-out cases. Существующий pilot ограничен доступными сводками; отсутствие
его моделей не скрывается и не устраняется фиктивной реконструкцией.

## Training budget check (Leon) — 1 December 2026

The 100k common pilot does not show learning above random: greedy curve-reference
hit rate 0.05-0.09 for the four samplers versus 0.062 for a random agent on the
same 100 curve-reference seeds (burst25_L4, 5 repetitions, range 0.03-0.11).
Before fixing the budget of the 24 main runs, one uniform agent (burst25_L4,
train seed 0) is trained for 200k and for 300k decisions in parallel on Kaggle
(`kaggle/budget_check.ipynb`, code revision 680a144, both runs labelled `pilot`).
For uniform replay the 200k run is an exact prefix of the 300k run, verified
from the logs. The protocol and decision rule were written before the check:
`docs/BUDGET_DECISION.md`. A local smoke test of the notebook (6k / 8k
decisions, 5 evaluation episodes) confirmed parallel launch, prefix identity
and the decision output; it is not a result. No main run has been started.

Result (Kaggle CPU, 27 min): greedy curve-reference hit rate 0.09 at 200k and
0.10 at 300k, below the pre-registered learning threshold of 0.15 (random:
0.062). Prefix identity confirmed. The training hit rate (exploration 0.05)
rises slowly from 0.075 at 100k to 0.145 at 300k. Outcome: rule 1, the grid is
not launched; a common change for all samplers must be agreed and recorded
before repeating the check. Cost: about 21 min per 300k run on Kaggle CPU.

Learning diagnostic (2 December 2026): four 300k pilot runs on one Kaggle CPU
session (uniform burst25_L4 seeds 1 and 2, uniform clean seed 0, PER burst25_L4
seed 0) to tell an unlucky seed from a general learning problem. Reading rule
fixed beforehand in `docs/BUDGET_DECISION.md`. A local smoke test (6k decisions)
checked the notebook mechanics only.
Result (33 min): uniform burst25_L4 seeds 1 and 2 reach 0.11 and 0.10 (seed 0:
0.10), uniform clean seed 0 reaches 0.23 and PER burst25_L4 seed 0 reaches 0.17
(threshold 0.15, random 0.062). Learning is slow and still rising at 300k. The
pre-written cases do not match exactly; the budget decision is left to the team
(details in `docs/BUDGET_DECISION.md`).

Learner check (2 December 2026): one common learner change (learning rate 5e-4,
target copy every 250 updates) tested on four 300k pilot runs, seed 0 (uniform,
PER and grouped under burst25_L4, uniform clean). Adoption rule fixed beforehand
in `docs/BUDGET_DECISION.md`. A local 6k-decision smoke test checked the
mechanics and the recorded settings only.
Result (31 min): greedy hit rates 0.21 (uniform burst, was 0.10), 0.26 (PER
burst, was 0.17), 0.19 (grouped burst), 0.26 (uniform clean, was 0.23). Mean
paired change +0.077 and 4/4 runs above 0.15: the tested learner is adopted by
the pre-registered rule. Budget stays at 300k (curves still rising). Pending
team confirmation before the 24 main runs.

Consistency review (2 December 2026): the pilot and all budget/learner checks
trained on main-run training seeds (0-2) and selected on curve-reference seeds,
contrary to the proposal's disjoint-seed rule; the learner choice is therefore
provisional until repeated on disjoint seeds. Kaggle-trained checkpoints fail the
asset-hash check of `evaluate.py` on Windows (cfg line endings), so evaluation
must run on Linux. Details in `docs/BUDGET_DECISION.md`.

Confirmatory learner check (2 December 2026): to comply with the disjoint-seed
rule, both learners are retrained on train seed 10 (episodes disjoint from the
main runs) and selected on the pilot seeds with `evaluate.py --seed-scope pilot`;
8 runs in two parallel Kaggle sessions, replay diagnostics kept. Protocol and
adoption rule fixed beforehand in `docs/BUDGET_DECISION.md`. A local smoke test
(6k decisions, 3 pilot seeds) checked training, pilot-seed evaluation and the
recorded settings only.

Learner sensitivity analysis (2 December 2026): grid learning rate {1e-4, 2.5e-4,
5e-4, 1e-3} x target copy {1000, 250, 100}, uniform and PER under burst25_L4,
train seeds 20-21 (disjoint), 48 runs in 12 Kaggle sessions, selection on pilot
seeds with `evaluate.py`. Design and selection rule fixed beforehand in
`docs/BUDGET_DECISION.md`; it supersedes the confirmatory check for the decision.
Confirmatory check result (32 min, seed 10, pilot seeds, threshold 0.17 from a
random rate of 0.074): proposal / tested learner 0.12/0.15 (uniform burst),
0.08/0.28 (PER burst), 0.10/0.12 (grouped burst), 0.04/0.23 (uniform clean).
Mean change +0.110 but only 2/4 runs above threshold: the rule is not met. The
decision rests on the sensitivity analysis, as fixed beforehand.

Learner sensitivity analysis result (2 December 2026): 48 runs, all complete.
Mean pilot greedy hit (uniform + PER, burst25_L4, seeds 20-21) by learning rate x
target copy {1000, 250, 100}: 1e-4 0.085/0.155/0.133; 2.5e-4 0.175/0.233/0.160;
5e-4 0.168/0.165/0.172; 1e-3 0.118/0.105/0.167. Best (2.5e-4, 250) = 0.233 (4/4
runs >= 0.17), +0.148 over the proposal default: adopted by the pre-registered
rule for all main runs (300k budget unchanged), pending team confirmation. Noisy
surface (one-run SE about 0.04, maximum over 12 cells), no independent
replication of the selected cell; the held-out evaluation of the main grid is the
first independent test. Full table in `docs/BUDGET_DECISION.md`.

Replay log size (2 December 2026): the per-update replay log is about 125 MB per
300k run (about 3 GB for the 24 main runs). Decision: keep every update, as
required by the proposal and `INTEGRATION.md`, and gzip the file after training
(lossless, about 6x smaller: 129 MB -> 21.6 MB). Keeping one update every 10,000
decisions was rejected because the outage allocation ratio sums the draws of all
updates. Decompress with `gunzip` before `scripts/plot_diagnostics.py`. The
downloaded pilot/sweep logs in `results/lz/` are compressed the same way.

Main-grid notebooks (2 December 2026): six Kaggle notebooks in `kaggle/main/`
(one per regime and train seed, four samplers in parallel = 24 runs), generated
by `kaggle/main/build_main.py`: code `680a144`, 300k decisions, label `training`,
learner 2.5e-4 / target copy 250, run checks, gzip of the replay logs and a
manifest per notebook. A local smoke test (6k decisions, `pipeline_smoke`) covered
training, checks, compression and rerun. Not launched: waiting for team
confirmation of the learner. Held-out evaluation follows later on Kaggle.

Main grid launched (2 December 2026, 14:18): Leon launched the six `kaggle/main/`
notebooks (24 runs, learner 2.5e-4 / target copy 250, 300k decisions, code
`680a144`). The team's confirmation of the learner change was not yet recorded
at launch. Outputs are downloaded to `results/main/` (not tracked by git).

Main grid complete (2 December 2026, about 15:20): all six notebooks finished on
Kaggle (4 CPUs each, 25-29 min per run). The 24 downloads in `results/main/` were
checked: status complete, label `training`, 300k decisions, 73,751 updates,
learner 2.5e-4 / 250, commit `680a144` with a clean worktree, checkpoint hashes
equal to the configs and manifests, and each gzipped replay log decompresses to
its recorded SHA-256 with one line per update. Two downloads were cut off the
first time and were downloaded again. Curve-reference greedy hit rates (not
held-out) range from 0.08 to 0.47; they are not study results.

Held-out evaluation notebook (2 December 2026): `kaggle/evaluate/`, built by
`kaggle/evaluate/build_eval.py`. It reads the six main-grid outputs as Kaggle
kernel sources and checks each checkpoint against its manifest. It then runs
`evaluate.py` with the 24 policies plus the random agent, the 4 test conditions
and the 100 held-out seeds (10,000 episodes). After that it runs `paired_stats.py`
(primary comparison, all planned pairs for hit/return/miss/timeout, and a summary)
and writes a run manifest. It was tested locally on smoke checkpoints with pilot
seeds only. Its input check passes on the 24 real checkpoints. Not launched yet;
the held-out seeds are used once.

Held-out evaluation (2 December 2026, launched 15:37, complete 15:45): Kaggle
notebook `lonzhu/rl17-heldout-eval` (`kaggle/evaluate/`), run once. 10,000
episodes (24 policies + random, 4 test conditions, held-out seeds 9,000,000 to
9,000,099). CSV hash, manifest (`status complete`, `seed_scope held-out`) and report
hashes checked locally. Outputs: `results/heldout/` (not tracked).
Primary (pre-registered): grouped - PER hit rate, trained burst25_L4, tested
burst25_L8 = 0.217 - 0.170 = +0.047, seed-level +0.050 / -0.030 / +0.120, 95%
nested paired bootstrap CI [-0.043, +0.140]: unresolved (CI contains 0).
Secondary, same training regime: grouped - PER +0.053 on burst25_L4 (CI
[-0.010, +0.117]), +0.057 on clean (CI [-0.053, +0.157]), +0.080 on indep25 (CI
[+0.017, +0.147], the only interval of the 32 hit comparisons that excludes 0;
no multiplicity correction). Grouped - mixture on L8: +0.050, CI [-0.010, +0.110].
Clean-trained grouped and PER are the same policy (identical weights, identical
1,200 episodes): with no outage transitions in the buffer, grouped replay has
one group and reduces exactly to PER, so those comparisons are 0 by construction.
Random agent hit rate: 0.07 in every condition. Replay-allocation evidence
(does PER oversample outage transitions?) still has to be computed from the
replay logs; the proposal requires it together with the performance contrast.

Replay allocation of the main grid (2 December 2026): `scripts/plot_diagnostics.py`
run on all 24 replay logs (each decompressed and checked against its recorded
SHA-256 first) and on the 24 frozen buffers; outputs in `results/main/analysis/`.
Whole-run outage allocation ratio (draws / time-matched buffer share) under
burst25_L4 training, seeds 0/1/2: PER 1.115 / 1.107 / 1.120, mixture 1.047 /
1.058 / 1.061, grouped 1.001 / 1.000 / 0.999, uniform 0.998 / 0.998 / 1.000.
PER's replay outage share is about 0.30 against a buffer share of about 0.27.
The ratio is stable over the three thirds of training (PER 1.09-1.14). On the
final frozen buffers, PER gives 1.13-1.18 on the PER runs' own buffers. Clean runs have no outage transitions
(ratio undefined). Reading: PER does oversample outage transitions, in 3/3 seeds,
by about 11 %; the held-out performance contrast is positive but unresolved.

Final results folder (2 December 2026): `results/final/` (tracked) holds the
Areg-style per-run files, the six notebook manifests, the held-out CSV with its
manifest and the `paired_stats.py` reports, `all_runs.csv`, `heldout_by_policy.csv`,
`replay_allocation.csv` and the diagnostic figures, built by
`results/final/collect_final.py`. The whole-run allocation totals recomputed by
the script match `plot_diagnostics.py` exactly.

Git byte preservation (2 December 2026): `.gitattributes` now marks
`results/final/**` and `results/lz/csv/**` as `-text`, like `validation/**` and
`runs/**`. In commit `642cff3`, git had converted the CRLF line endings of the
`results/lz/csv` files to LF, so the evaluation CSV hashes no longer matched
their manifests. The original bytes are restored. Checked from the git index:
every evaluation CSV now matches the `csv_sha256` in its manifest.

Report figures and tables (2 December 2026): `results/final/make_report_figures.py`
builds `results/final/report/`. It makes three figures (learning curves; a joint
view of allocation, sample efficiency and held-out hit rate; held-out hit rate by
condition) and four CSV tables (all 128 planned comparisons through
`paired_stats.compare`, held-out means, sample efficiency, wall-clock). The
primary comparison in `comparisons.csv` equals `stats_primary_hit.txt`.
Burst-trained means (3 seeds), sample efficiency (mean training hit rate over
0-300k, descriptive, not pre-registered): uniform 0.118, PER 0.131, mixture 0.135,
grouped 0.144. Cost: grouping adds no measurable cost over PER (sampler 1.25 vs
1.27 ms per batch under bursts; training 27.0 vs 26.9 min). A "first decision
with training hit >= 0.15" column was tried and dropped: early noise in the
100-episode rate makes it meaningless.

Checkpoints shared in git (2 December 2026): the 24 final checkpoints (34 KB
each, 0.8 MB in total) are added to `results/final/checkpoints/`, so the team can
get them without Kaggle. Each SHA-256 was checked against `checkpoint_sha256`
in its training config. `collect_final.py` now copies them as well, with the
same check. A rerun reproduced every other file in `results/final/`
byte-for-byte. The replay logs and frozen buffers (about 0.6 GB) stay out of git.

Main results table and paired-difference plot (2 December 2026), as the team
asked: `results/final/report/main_results_table.{md,csv}` gives the held-out hit
rate per method × test condition for both training regimes (mean of 3 seeds with
the seed min-max, plus the random agent). `results/final/report/paired_differences_ci.png`
shows all 32 planned hit-rate comparisons with their 95 % nested paired bootstrap
CI and the seed-level differences, with the primary comparison marked. Both are
built by `make_report_figures.py`; the values equal `comparisons.csv` and the
`paired_stats.py` reports.

Paired-difference plot redesigned (2 December 2026): one figure per training
regime (`paired_differences_ci.png` for L4-burst training,
`paired_differences_ci_clean.png` for clean training). Each figure groups the rows
by method pair and shows the mean, the CI and the seed-level differences, with
the values written next to each row and the primary comparison highlighted.
Same numbers as before.

L8 demo preparation (2 December 2026), as the team asked: `watch.py` has a new
`--checkpoint` option (greedy play of a trained `.pt`, same policy code as
`evaluate.py`) and `--no-window`. The guide is `results/final/demo/README.md`:
the grouped and PER agents trained with L4 bursts, training seed 0, on held-out
L8 seeds where both agents lose at least 20 % of their frames. Suggested seeds:
9000087 (grouped hits, PER misses), 9000072 (the opposite) and 9000016 (both
hit). `watch.py` reproduced the outcome, return, length and lost-frame share of
these 6 episodes exactly as in `eval_heldout.csv`. The guide asks for a balanced
demo. With training seed 0 on L8, grouped hit and PER did not in 18 episodes,
and the reverse happened in 13; among the heavy-loss episodes PER hits more
often (9 vs 4).

L8 demo videos (2 December 2026): `results/final/demo/make_demo_gif.py` made
three side-by-side GIFs (grouped vs PER, trained with L4 bursts, training seed 0,
held-out L8 seeds 9000087, 9000072 and 9000016). The frames come from ViZDoom's
screen buffer, one per decision at the native resolution, with no window, and
a banner marks lost observations. The outcome, return, length and lost-frame
share of all 6 episodes were checked against `eval_heldout.csv`. The guide keeps
the balance rule: 9000087 (grouped hits) is shown with 9000072 (PER hits).

Correction to the L8 demo (2 December 2026). Leon noticed that the agents
seemed to fire before losing vision. That was true: the first seed choice (at
least 20 % lost images over the episode) also kept episodes where the bursts
come after the shot. The agent has one rocket, which leaves about 2 decisions
after FIRE is pressed. New criterion: at least one lost image among the 4
observations in the agent's history when it first presses FIRE. We replayed
all 100 held-out L8 seeds for both agents (training seed 0); the outcomes are
identical to `eval_heldout.csv`. Neither shot is affected in 77 episodes; only
grouped's in 15; only PER's in 3; both in 5. In those 5, PER hits 3 times
(9000093, 9000099, 9000035), grouped once (9000087), and both miss once
(9000079). The new GIFs are 9000087 (grouped hits) and 9000099 (PER hits),
which share the same situation, a burst at the start of the episode. They add a
timeline of lost images, the FIRE press and the rocket launch. The GIFs for
9000072 and 9000016 were removed: their bursts came after the shot.

Final presentation (2 December 2026): a 14-slide deck for the 12-minute talk,
made as a claude.ai Slides artifact (https://claude.ai/artifact/CsdEeZFtjpBd2eXqn1UuB7,
private until shared). It follows the proposal: question and hypothesis, task,
samplers, design and pre-registered test, learner tuning, runs, then the
results (allocation, primary test, full grid, main table, joint view and cost),
the L8 demo with both episodes, and the conclusion and limits. Its speaker
notes run about 9.5 minutes. The source files are copied in `docs/presentation/`.

Joint figure redesigned (2 December 2026): Leon found the joint view hard to
read. `joint_allocation_efficiency_hit.png` now has one row per method and three
side-by-side measures (outage replay against the fair share, the mean training
hit rate and the held-out hit rate on L8 bursts). Each row shows the mean as a
big dot, every seed and the seed range, with the value written beside it and
the reference lines labelled. Same numbers. Slide 12 of the presentation uses
it.

Presentation (2 December 2026): all animations removed at Leon's request. The
elements no longer rise in on arrival, and there were no slide-to-slide
transitions.

Presentation (2 December 2026): the slide-4 sampler formulas are now
LaTeX-style images (uniform, PER with its priority, mixture, grouped PER), drawn
with matplotlib mathtext in the Computer Modern font by
`docs/presentation/make_formulas.py`. The formulas are those of the proposal.

Presentation script (2 December 2026): `docs/presentation/SCRIPT.md` gathers
the speaker notes of the 14 slides into one file to read or print, with an
estimated time per slide (1,371 words, about 9.5 minutes of speech).

Demo GIFs for Google Slides (2 December 2026): Google Slides refuses images over
25 megapixels, counting every frame of an animated GIF, and the 9000099 GIF was
25.5 MP. `results/final/demo/shrink_for_google_slides.py` writes
`*_gslides.gif` versions under 20 MP. The GIF header no longer has a semicolon.

