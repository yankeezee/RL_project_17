# Что готово и чего не хватает для статьи

29 ноября 2026. Черновик `RESEARCH_DRAFT.md` написан на английском.
Проверенный code snapshot: `origin/main` `9056806`.

## Структура

Abstract → Introduction → planned Methods → actual implementation status →
legacy preliminary evidence → limitations → data provenance/references.
Планируемый протокол отделён от реально доступных результатов.

## Что удалось подтвердить чтением данных

- Есть только два legacy PER seed0 run: clean и burst L4. По 300 CSV строк,
  300000 решений и 73751 optimizer updates. Последнее число согласуется с
  включением update на decision 5000.
- В последнем burst окне buffer tag share .26764632, observed replay .3040625,
  expected PER .3078064564. Expected allocation ratio 1.1500493, excess ~4.02 п.п.
- Это усреднение последних 250 updates, не финальный frozen snapshot.
- Loss contributions по группам складываются в total loss с погрешностью <1e-9.
- Git относит CSV к `fc5cfc9`, до исправлений среды `fdcdd6e`.
- Clean summary return .15306 > reported hit rate .13 — несогласованность
  учёта kills при +1/kill и отрицательной time penalty. Не считать .13 валидным
  результатом нового environment. Старый terminal-only detector — возможное
  объяснение, но без checkpoint/episode logs это не окончательный диагноз.

## Что принципиально нельзя написать

Нет данных для primary grouped-minus-PER hit-rate difference, CI, улучшения
grouping, сравнения mixture или трёх training seeds. 300 строк одного training
log не являются 300 независимыми повторами. Synthetic replay validation и
12 эпизодов необученной эвристики не доказывают research hypothesis.

25% frame outages не равны доле outage-tagged transitions: при current-or-next
правиле stationary nonterminal tag rate для p=.25,L4 равен .3125; reset/terminal
и короткие эпизоды меняют фактическую buffer share. Сравниваем replay именно с
time-matched buffer tag share, не с фиксированными .25.

## Следующая редакция после интеграции

1. Подключить grouped и mixture к общему learner: main CLI сейчас только uniform/per.
2. Зафиксировать исправленную среду, payload/duplicate convention, seeds и config
   manifests; rerun единым протоколом. Старые CSV сохранить как legacy pilot.
3. Добавить финальные checkpoint hashes, episode-level paired held-out CSV,
   полноценную сетку 4×2×3 training runs и 100 shared eval seeds/condition.
4. Проверить provenance/resume: уникальные seed IDs, полнота grids, checkpoint
   identity; row count не заменяет проверку множеств seeds.
5. До main runs явно определить bootstrap estimand. Текущий nested алгоритм
   пересэмплирует evaluation IDs отдельно внутри training row; общий eval seed
   между всеми rows создаёт shared effects. Это вопрос постановки uncertainty,
   не основание молча менять предложенный протокол или выбирать более удобный CI.
6. Добавить fresh diagnostics (raw numerators/denominators, replay exposure,
   frozen common buffer) и приложить фактический test report агента-тестировщика.

Получены промежуточные executed checks от оркестратора: test_evaluation.py
прошёл с настоящим движком, no-op timeout действительно 75 решений. Предыдущее
подозрение о сокращении лимита из-за start16 повторять как ошибку нельзя.
Targeted audit:10 checks,5 pass/5 fail — duplicates priorities, NaN priority,
false-complete eval duplicate rows, silent conflicting statistics duplicates,
terminal NaN Q edge case. Это audit findings, не новые policy outcomes.
Отдельно реально выполнен native PER smoke:64 решения,15 optimizer steps,
восемь warm-up decisions,batch8/capacity128,2 curve-reference episodes;
параметры конечны. Это shortened pipeline verification, не новый main run.
Добавлена figure legacy_per_telemetry.png с явной оговоркой про старые correlated
250-update windows одной PER seed0. Инварианты сверены с LEGACY_DATA_CHECK.json.
Конечный test_env status:EXIT0, ALL CHECKS PASSED. Это80 random-policy episodes
по четырём conditions и150 kill-accounting episodes;12 реальных kills=12 counted
hits. Normalization наблюдалась[-1.00,.95], paired masks/seed partitions прошли,
long-channel missing fraction=.251. Эти числа добавлены только как validation,
не performance обученного агента. Оба existing scripts PASS; targeted failures
остаются настоящими открытыми ошибками. Команды и трассы — tests/TEST_REPORT.md.
Внешние ссылки на PER/Double DQN/ViZDoom проверены; результаты
других упомянутых в proposal новых работ не пересказываются без проверки источника.


## Обновление после интеграции

Первоначальные5 failures исправлены и закрыты новыми regression checks.
Итог155 tests passed; все4 native smoke64/15 прошли. Это не main training
results. Текущий статус вынесен в Section6 черновика; Sections3/5 отражают
исторический аудит main9056806. Не оставлять их как описание финального
release без соответствующей редакции перед submission.

## Обновление 30 ноября

Подтянуты29bbe9a/3b09a20: Linux/WSL runtime и общий100k pilot4 методов.
Section7 теперь описывает single-seedL4 pilot отдельно от legacy/smoke/main.
Curve hit rates .05/.09/.05/.07 не являются primaryL8 comparison.
Pilot beta1 к100k отличается от beta.6 на100k в300k study schedule.
Недоступны .pt, raw diagnostics и frozen source: записанный hash не заменяет файл.
Решение по bootstrap принято: сохранить nested algorithm, раскрыть shared-case
ограничение, не называть CI fixed-test training-only и не обобщать за tested setup.
Chronology: уточнение30Nov после опубликованного29Nov pilot; не preregistration.
