"""Run two archived policies in native ViZDoom and stream observer frames locally."""
import argparse
import base64
from contextlib import ExitStack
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
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def episode_pair(series, condition, seed, engine, emit):
    from env import PredictPositionEnv, make_outage

    label, train_seed, policies = checkpoint_pair(series, engine)
    emit({"type": "start", "label": label, "trainSeed": train_seed, "seed": seed})
    with ExitStack() as stack:
        environments = {}
        observations = {}
        results = {}
        for method in METHODS:
            env = PredictPositionEnv(outage=make_outage(condition))
            stack.callback(env.close)
            environments[method] = env
            observations[method] = env.reset(seed=seed)
        for step in range(75):
            frames = {}
            for method, env in environments.items():
                if method in results:
                    continue
                action = policies[method](observations[method])
                frames[method] = {"image": observer_frame(env), "delivered": bool(env.delivered),
                                  "age": int(env.age) if env.initialized else None,
                                  "action": ACTIONS[action]}
                observations[method], _, done, info = env.step(action)
                if done:
                    results[method] = "Hit" if info["hit"] else "Timeout" if info["timeout"] else "Miss"
            emit({"type": "frame", "step": step + 1, "policies": frames, "outcomes": results})
            if len(results) == len(METHODS):
                break
            time.sleep(.095)
    emit({"type": "end", "outcomes": results})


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
        query = parse_qs(target.query)
        series = query.get("series", ["leon"])[0]
        condition = query.get("condition", ["burst25_L8"])[0]
        try:
            seed = int(query.get("seed", ["9000001"])[0])
            if series not in SERIES or condition not in CONDITIONS or not 0 <= seed <= 2**31 - 1:
                raise ValueError
        except ValueError:
            self.send_error(400, "Invalid policy series, outage condition or seed")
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
            episode_pair(series, condition, seed, self.engine, emit)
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
