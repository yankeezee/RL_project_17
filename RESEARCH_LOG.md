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
