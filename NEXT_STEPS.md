# Следующие задачи

Интеграция четырёх sampler и исправления data integrity выполнены; фактические
результаты запусков фиксируются в RESEARCH_LOG.md и validation/.

1. Areg: проверить общий corrected learner и выбрать одинаковые условия pilot
   для всех методов. Default budget/архитектура уже соответствуют proposal.
2. Leon: подтвердить evaluation manifest/unique seed contract, проверить набор
   training/held-out checkpoints и запуск multiprocessing на целевой машине.
3. Вместе: до main runs зафиксировать uncertainty estimand при общих evaluation
   seed IDs. Nested bootstrap сохранён; crossed-альтернатива не вводилась.
4. Выполнить согласованный pilot, затем 4 sampler ×2 regimes ×3 seeds с final
   checkpoints и provenance. Полное обучение в текущем этапе не запускалось.
5. После этого выполнить100 paired held-out episodes на condition и primary
   grouped-minus-PER contrast (burst-trained L4 → test L8), сохраняя null outcomes.

Команды из корня checkout:

```bash
python -m pytest -q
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
