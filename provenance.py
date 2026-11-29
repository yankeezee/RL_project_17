"""Small, deterministic file fingerprints for training and evaluation provenance."""
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_sha256(path):
    """Hash UTF-8 source with LF endings so Git autocrlf cannot change identity."""
    source = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def source_fingerprints():
    names = ["train.py", "replay.py", "networks.py", "env/doom_env.py",
             "env/outage.py", "env/seeds.py", "provenance.py"]
    names += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "outage_replay").glob("*.py"))]
    return {name: source_sha256(ROOT / name) for name in names if (ROOT / name).exists()}


def environment_fingerprints():
    names = ["env/doom_env.py", "env/outage.py", "env/seeds.py", "networks.py"]
    return {name: source_sha256(ROOT / name) for name in names}


def asset_fingerprints():
    import vizdoom as vzd
    paths = [Path(vzd.scenarios_path) / "predict_position.cfg",
             Path(vzd.scenarios_path) / "predict_position.wad",
             Path(vzd.install_path) / "freedoom2.wad"]
    return {path.name: file_sha256(path) for path in paths}


def git_revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def git_worktree_dirty():
    result = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    return bool(result.stdout.strip()) if result.returncode == 0 else None
