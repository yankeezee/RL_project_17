"""Load the actual ViZDoom engine from an ASCII temporary runtime on Windows.

Call before importing env/train/evaluate, in a fresh Python process. The source
may be an installed wheel or an explicit local vendor directory. Assets and
scenario cfg are copied byte-for-byte; no substitute environment is provided.
"""
from contextlib import contextmanager
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile


@contextmanager
def engine_runtime(vendor=None):
    if "vizdoom" in sys.modules:
        raise RuntimeError(
            "Start the engine bootstrap before importing env/train/evaluate"
        )

    # Linux / WSL: use the installed ViZDoom package directly.
    if os.name != "nt" and vendor is None:
        yield importlib.import_module("vizdoom")
        return

    # Windows: preserve the existing temporary runtime workaround.
    if vendor is None:
        specification = importlib.util.find_spec("vizdoom")

        if specification is None or specification.origin is None:
            raise RuntimeError(
                "Install ViZDoom or pass --vendor pointing to its local wheel directory"
            )

        source = Path(specification.origin).parent
    else:
        source = Path(vendor).resolve() / "vizdoom"

    if not (source / "__init__.py").is_file():
        raise RuntimeError("ViZDoom package is absent or unreadable")

    previous = Path.cwd()

    with tempfile.TemporaryDirectory(
        prefix="rl_vizdoom_",
        ignore_cleanup_errors=True
    ) as temporary:

        runtime = Path(temporary).resolve()

        assert runtime.parent == Path(tempfile.gettempdir()).resolve()

        if os.name == "nt" and not str(runtime).isascii():
            raise RuntimeError(
                "Choose an ASCII temporary directory for this Windows ViZDoom wheel"
            )

        package = runtime / "vizdoom"
        package.mkdir()

        for path in source.iterdir():
            if path.is_file():
                shutil.copy2(path, package / path.name)

        scenarios = package / "scenarios"
        scenarios.mkdir()

        for name in ("predict_position.cfg", "predict_position.wad"):
            shutil.copy2(
                source / "scenarios" / name,
                scenarios / name
            )

        added = [str(runtime)] + (
            [str(Path(vendor).resolve())]
            if vendor is not None else []
        )

        for entry in reversed(added):
            sys.path.insert(0, entry)

        os.chdir(runtime)

        try:
            yield importlib.import_module("vizdoom")
        finally:
            os.chdir(previous)

            for entry in added:
                sys.path.remove(entry)