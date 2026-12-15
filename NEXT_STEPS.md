> Historical project notes. See the [current study and materials](README.md) for the completed experiments.

# Следующие задачи — обновлено 30 ноября 2026

Интеграция четырёх sampler и исправления data integrity выполнены; фактические
результаты запусков фиксируются в RESEARCH_LOG.md и validation/.

В GitHub уже есть общий pilot от Areg: четыре sampler ×100k decisions,
train seed0, burst25_L4. Это выполненная задача, не просьба повторить pilot.
Сводки используют100 curve-reference episodes наL4, не основной held-outL8.

Решение о статистике принято: сохраняем planned nested paired bootstrap,
ограничиваем выводы проверенной постановкой и явно раскрываем ограничения.
Он пересэмплирует eval cases внутри training rows, поэтому его CI нельзя
подписывать как training-only uncertainty при фиксированном наборе100 кейсов.
Crossed-вариант не вводится. Детали: docs/BOOTSTRAP_DECISION.md.

1. Pilot .pt и исходные diagnostics/frozen source недоступны; пользователь
   подтвердил, что файлов, вероятно, нет. Это ограничение сохранённого pilot.
   Если исходные файлы найдутся, проверить их по уже записанным хешам. При новых
   запусках сразу сохранять полный набор; не пересоздавать старый config задним
   числом и не выдавать новый checkpoint за исходный.
2. Вместе: записать общий budget main runs по pilot timing. Proposal default —
   300k decisions; pilot100k сам по себе не означает согласованное сокращение.
3. Выполнить4 sampler ×2 regimes ×3 seeds с final checkpoints и provenance.
   Полного24-policy набора в опубликованных файлах пока нет.
4. Leon: выполнить100 paired held-out episodes наcondition для final policies,
   сохранив manifest, уникальные keys и полную сетку training/eval seeds.
   Проверить parallel execution нацелевой Linux/WSL машине отдельно отWindows.
5. Рассчитать primary grouped-minus-PER hit rate (trainL4 → testL8), все3 seed
   differences и planned CI; сохранять null outcomes и ограничения интерпретации.

Команды из корня checkout:

```bash
python -m pytest -q
python -m scripts.audit_pilot
python -m scripts.plot_pilot --output results/pilot_telemetry.png
python -m scripts.native_integration_smoke --output runs/new_pipeline_smoke
python train.py --sampler grouped --condition burst25_L4 --seed 0 --output-dir runs/study
python evaluate.py --checkpoints runs/study --out results/study_eval.csv --workers 6
python paired_stats.py results/study_eval.csv
```

На Windows с Unicode path используйте tools.run_native или smoke helper:

```bash
python -m tools.run_native --vendor ../demo/vendor test_evaluation.py
python -m scripts.native_integration_smoke --vendor ../demo/vendor --output runs/new_smoke
```

`--vendor` нужен только если библиотека установлена в локальную папку, а не в
обычное Python окружение. Новая output directory обязательна для нового run.
Formal evaluation не принимает pipeline_smoke checkpoints; plumbing smoke использует
pilot IDs и не трогает финальные held-out seed IDs. Документация: INTEGRATION.md.
