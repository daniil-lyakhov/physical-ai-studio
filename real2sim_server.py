#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HTTP policy server for the real2sim kit's sim eval (real2sim/eval.sh): ``GET /info``, ``POST /chunk``.

Same protocol as real2sim/eval/policy_server_ov.py, but serves an in-process Studio policy (eager, any device,
quantized or not). The start noise of every chunk is seeded from a hash of the request, so two models that get the
same frames, state and task also get the same noise (common random numbers for paired comparisons).

Usage::

    env/bin/python real2sim_server.py iMaxxgx/pi05-bucket-sort-runs/s26c/step16000.ckpt --port 8865
    bash real2sim/eval.sh runs/eval_fp http://127.0.0.1:8865 900001 20 5
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CAMERAS = ("overview", "gripper")


def image(b64: str):
    """Base64 JPEG/PNG -> float [1, 3, H, W] RGB in [0, 1]."""
    import cv2
    import numpy as np
    import torch

    bgr = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255.0


def parse(req: dict):
    """real2sim request (``{overview, gripper, state, task}``) -> Observation."""
    import torch

    from physicalai.data import Observation

    return Observation(
        images={cam: image(req[cam]) for cam in CAMERAS},  # by name: a camera swap fails silently
        state=torch.tensor(req["state"], dtype=torch.float32)[None],
        task=[req["task"]],
    )


def serve(
    policy, port: int = 0, info: dict | None = None, parse: Callable = parse
) -> tuple[ThreadingHTTPServer, str]:
    """Serve ``policy`` on 127.0.0.1:``port`` (0: a free port) in a daemon thread; returns (server, url).

    ``parse(request dict) -> Observation`` is the benchmark's request format (any path, POST); GET returns ``info``.
    Patches ``policy.model.predict_action_chunk`` to take the request-seeded noise; call ``server.shutdown()`` when done.
    """
    import torch

    from physicalai.data.constants import NOISE

    c, lock, noise = policy.config, threading.Lock(), {}
    predict = policy.model.predict_action_chunk  # after quantize(): may be e.g. NNCF's hook wrapper
    policy.model.predict_action_chunk = lambda batch: predict({**batch, NOISE: noise["x"]})
    info = {"policy": "pi05-studio", "cameras": CAMERAS, "device": str(policy.device)} | (info or {})

    def chunk(body: bytes) -> tuple[list, float]:
        req = json.loads(body)
        obs = parse(req)
        if "episode" in req:  # SO-101: an episode counter of the eval process, not part of the observation
            body = json.dumps(req | {"episode": None}).encode()
        gen = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(body).digest()[:8], "little"))
        x = torch.randn((1, c.chunk_size, c.max_action_dim), generator=gen)
        with lock:
            t = time.perf_counter()
            noise["x"] = x.to(policy.device)
            with torch.inference_mode():
                actions = policy.predict_action_chunk(obs)
            ms = 1000 * (time.perf_counter() - t)
        return actions.float().cpu().reshape(-1, actions.shape[-1]).tolist(), ms

    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj: dict) -> None:
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:  # noqa: N802
            self._send(info)

        def do_POST(self) -> None:  # noqa: N802
            try:
                actions, ms = chunk(self.rfile.read(int(self.headers["Content-Length"])))
                self._send({"actions": actions, "infer_ms": round(ms, 1)})
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                # 200 + "error": eval_dash.py stops the episode; an HTTP error status would make it retry for 90 min
                self._send({"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="Lightning .ckpt (local or HF '<org>/<repo>/<file>'), or an HF pi05 repo")
    p.add_argument("--port", type=int, default=8865)
    p.add_argument("--device", default=None, help="default: cuda -> xpu -> cpu")
    args = p.parse_args()

    from pi05_quant_rank import DEFAULTS, load_policy

    policy = load_policy(DEFAULTS | {"checkpoint": args.checkpoint, "device": args.device})
    _, url = serve(policy, args.port, {"ckpt": args.checkpoint})
    print(f"serving {args.checkpoint} on {url}", file=sys.stderr, flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
