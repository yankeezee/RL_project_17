from scripts.plot_diagnostics import origin_label


def test_recorded_smoke_and_synthetic_plots_have_explicit_origins():
    assert "SYNTHETIC" in origin_label(True, {}, "fallback")
    assert "PIPELINE SMOKE" in origin_label(False, {"experiment_kind":"pipeline_smoke"}, "fallback")
    assert "PILOT" in origin_label(False, {"experiment_kind":"pilot"}, "fallback")
    assert origin_label(False, {}, "Replay diagnostics") == "Replay diagnostics"
