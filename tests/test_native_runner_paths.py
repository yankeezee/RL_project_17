from tools.run_native import absolute_script_arguments


def test_default_training_outputs_stay_in_original_workspace(tmp_path):
    args = absolute_script_arguments("train.py", ["--sampler","grouped"], tmp_path)
    assert args[-2:] == ["--output-dir", str((tmp_path/"runs").resolve())]


def test_explicit_relative_evaluation_paths_are_absolutized(tmp_path):
    args = absolute_script_arguments("evaluate.py",
        ["--checkpoints","models/a.pt","models/b.pt","--out","outputs/eval.csv","--workers","1"], tmp_path)
    assert args[1:3] == [str((tmp_path/"models/a.pt").resolve()),str((tmp_path/"models/b.pt").resolve())]
    assert args[4] == str((tmp_path/"outputs/eval.csv").resolve())


def test_training_equals_form_and_nonwriting_script(tmp_path):
    args = absolute_script_arguments("train.py", ["--output-dir=outputs"], tmp_path)
    assert args == ["--output-dir="+str((tmp_path/"outputs").resolve())]
    assert absolute_script_arguments("test_env.py", [], tmp_path) == []
