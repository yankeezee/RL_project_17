"""Compare archived policies and observation channels in native ViZDoom."""
import argparse
import base64
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import shutil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time
from urllib.parse import parse_qs, urlsplit

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "validation/defense_20261202"))
from build_videos import SERIES, sha
from tools.vizdoom_runtime import engine_runtime

ACTIONS = ("Wait", "Turn left", "Turn right", "Fire")
METHODS = ("grouped", "per")
CONDITIONS = ("clean", "indep25", "burst25_L4", "burst25_L8")
ENGINE_LOCK = Lock()


@dataclass(frozen=True)
class Channel:
    condition: str
    loss: int = 25
    length: int = 8
    start: int = 4

    def create(self):
        from env import make_outage
        from env.outage import BurstOutage, IndependentOutage

        if self.condition == "independent":
            return IndependentOutage(p=self.loss / 100)
        if self.condition == "burst":
            return BurstOutage(p=self.loss / 100, L=self.length)
        if self.condition == "scheduled":
            return ScheduledOutage(self.start, self.length)
        return make_outage(self.condition)


class ScheduledOutage:
    """Withhold a specific interval of decisions, counted from one."""

    def __init__(self, start, length):
        self.start = start
        self.end = start + length

    def reset(self, rng):
        self.decision = 1
        return True

    def step(self):
        self.decision += 1
        return not self.start <= self.decision < self.end


def parse_run(query):
    def value(key, default):
        return query.get(key, [default])[0]

    series = value("series", "leon")
    condition = value("condition", "burst25_L8")
    seed = int(value("seed", "9000001"))
    reference = value("reference", "0")
    if series not in SERIES or not 0 <= seed <= 2**31 - 1 or reference not in ("0", "1"):
        raise ValueError("Invalid policy series, seed or reference setting.")
    if condition not in (*CONDITIONS, "independent", "burst", "scheduled"):
        raise ValueError("Unknown observation channel.")
    loss = int(value("loss", "25")) if condition in ("independent", "burst") else 25
    length = int(value("length", "8")) if condition in ("burst", "scheduled") else 8
    start = int(value("start", "4")) if condition == "scheduled" else 4
    if not 0 <= loss <= 50 or not 1 <= length <= 24:
        raise ValueError("Loss must be 0–50% and outage length 1–24 decisions.")
    if condition == "scheduled" and (start < 2 or start + length > 76):
        raise ValueError("The scheduled gap must fit within decisions 2–75.")
    clean = condition == "clean" or (condition in ("independent", "burst") and loss == 0)
    return series, Channel(condition, loss, length, start), seed, reference == "1" and not clean


def checkpoint_pair(series, engine):
    from evaluate import build_policy
    from provenance import asset_fingerprints

    label, train_seed, data, checkpoint_dir, _ = SERIES[series]
    manifest = json.loads(data.with_suffix(".csv.manifest.json").read_text(encoding="utf-8"))
    expected_assets = manifest["provenance"]["assets_sha256"]
    cfg = Path(engine.scenarios_path) / "predict_position.cfg"
    if sha(cfg.read_bytes()) != expected_assets[cfg.name]:
        # Only the dedicated temporary scenario copy is modified.
        lf = cfg.read_bytes().replace(b"\r\n", b"\n")
        for candidate in (lf, lf.replace(b"\n", b"\r\n")):
            if sha(candidate) == expected_assets[cfg.name]:
                cfg.write_bytes(candidate)
                break
    if asset_fingerprints() != expected_assets:
        raise ValueError("Scenario assets do not match the selected evaluation manifest.")
    policies = {}
    for method in METHODS:
        identity = json.dumps([method, "burst25_L4", train_seed], separators=(",", ":"))
        checkpoint = checkpoint_dir / f"ddqn_{method}_burst25_L4_seed{train_seed}.pt"
        policies[method] = build_policy({"kind": "checkpoint", "path": checkpoint,
                                         "checkpoint_sha256": manifest["policies"][identity]["checkpoint_sha256"]})
    return label, train_seed, policies


def observer_frame(env):
    pixels = env.game.get_state().screen_buffer
    if pixels.shape[0] == 3:
        pixels = pixels.transpose(1, 2, 0)
    buffer = BytesIO()
    image = Image.fromarray(pixels)
    image.thumbnail((320, 240))
    image.save(buffer, format="WEBP", quality=60, method=2)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def episode_pair(series, channel, seed, reference, engine, emit):
    from env import PredictPositionEnv

    label, train_seed, policies = checkpoint_pair(series, engine)
    runs = {method: (method, channel) for method in METHODS}
    if reference:
        runs.update({f"{method}_clean": (method, Channel("clean")) for method in METHODS})
    emit({"type": "start", "label": label, "trainSeed": train_seed, "seed": seed, "runs": list(runs)})
    with ExitStack() as stack:
        environments = {}
        observations = {}
        results = {}
        metrics = {}
        for run, (_, treatment) in runs.items():
            env = PredictPositionEnv(outage=treatment.create())
            stack.callback(env.close)
            environments[run] = env
            observations[run] = env.reset(seed=seed)
        for step in range(75):
            frames = {}
            for run, env in environments.items():
                if run in results:
                    continue
                action = policies[runs[run][0]](observations[run])
                frames[run] = {"image": observer_frame(env), "delivered": bool(env.delivered),
                               "age": int(env.age) if env.initialized else None,
                               "action": ACTIONS[action]}
                observations[run], _, done, info = env.step(action)
                if done:
                    results[run] = "Hit" if info["hit"] else "Timeout" if info["timeout"] else "Miss"
                    metrics[run] = {"decisions": info["t"], "missing": env.n_missing}
            emit({"type": "frame", "step": step + 1, "policies": frames, "outcomes": results})
            if len(results) == len(runs):
                break
            time.sleep(.095)
    emit({"type": "end", "outcomes": results, "metrics": metrics})


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def __init__(self, *args, engine, **kwargs):
        self.engine = engine
        super().__init__(*args, **kwargs)

    def do_GET(self):
        target = urlsplit(self.path)
        if target.path == "/":
            data = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if target.path != "/api/run":
            self.send_error(404)
            return
        try:
            series, channel, seed, reference = parse_run(parse_qs(target.query, max_num_fields=12))
        except ValueError:
            self.send_error(400, "Invalid policy series, outage settings or seed")
            return
        def emit(event):
            self.wfile.write((json.dumps(event, ensure_ascii=True) + "\n").encode())
            self.wfile.flush()

        if not ENGINE_LOCK.acquire(blocking=False):
            self.send_error(503, "ViZDoom is running another episode. Try again shortly.")
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            episode_pair(series, channel, seed, reference, self.engine, emit)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except Exception as error:
            self.log_error("%s", error)
            try:
                emit({"type": "error", "message": "ViZDoom could not complete this episode."})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
        finally:
            ENGINE_LOCK.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    local_vendor = REPO.parent / "demo/vendor"
    parser.add_argument("--vendor", default=local_vendor if local_vendor.is_dir() else None, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with engine_runtime(args.vendor) as engine, TemporaryDirectory(prefix="vizdoom_scenario_") as temporary:
        scenarios = Path(temporary)
        original = Path(engine.scenarios_path)
        for name in ("predict_position.cfg", "predict_position.wad"):
            shutil.copyfile(original / name, scenarios / name)
        engine.scenarios_path = str(scenarios)
        with ThreadingHTTPServer((args.host, args.port), partial(Handler, engine=engine)) as server:
            print(f"ViZDoom {engine.__version__} listening on http://{args.host}:{args.port}/", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
