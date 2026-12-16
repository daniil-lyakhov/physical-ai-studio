# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SO-101 parity gate (so101_bench_plan.md step 0): the Studio server (rank_so101.parse over HTTP) vs the bench's
scripts/pi05_server.py model path (LeRobot PI05Policy), same PNG requests, same noise. Prints max |diff| per request.

    env/bin/python so101_parity.py [n_frames]
"""

import base64
import hashlib
import json
import sys
import urllib.request

import cv2
import numpy as np
import torch

import calibration
import rank_so101
import real2sim_server
from pi05_quant_rank import load_config, load_policy

REPO = rank_so101.DEFAULTS["checkpoint"]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4

studio = load_policy(load_config("pi05_quant_rank_so101.toml") | {"device": "cuda:0"})
server, url = real2sim_server.serve(studio, parse=rank_so101.parse)

from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402

ref = PI05Policy.from_pretrained(REPO).to("cuda:1").eval()
over = {"device_processor": {"device": "cuda:1"}}
pre, post = make_pre_post_processors(ref.config, pretrained_path=REPO, preprocessor_overrides=over, postprocessor_overrides=over)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

for i, obs in enumerate(calibration.frames(n, "so101")):
    imgs = {c: (obs.images[c][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for c in rank_so101.CAMERAS}
    png = {c: base64.b64encode(cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))[1].tobytes()).decode() for c, im in imgs.items()}
    req = {"images_png_base64": list(png.values()), "camera_names": list(png), "instruction": obs.task[0],
           "state": obs.state[0].tolist(), "num_steps": 10, "episode": i}  # fmt: skip
    body = json.dumps(req).encode()
    with opener.open(urllib.request.Request(url, data=body), timeout=300) as r:
        got = np.array(json.loads(r.read())["actions"])

    key = json.dumps(req | {"episode": None}).encode()  # = real2sim_server's noise key
    gen = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    noise = torch.randn((1, studio.config.chunk_size, studio.config.max_action_dim), generator=gen).to("cuda:1")
    batch = {"observation.state": obs.state.float(), "task": obs.task}
    batch |= {f"observation.images.{c}": torch.from_numpy(im).permute(2, 0, 1)[None].float() / 255 for c, im in imgs.items()}
    with torch.inference_mode():
        chunk = ref.predict_action_chunk(pre(batch), noise=noise)
        want = torch.stack([post(chunk[:, t]) for t in range(chunk.shape[1])], 1)[0].float().cpu().numpy()
    print(f"{i}: {obs.task[0][:40]!r} shape {got.shape} vs {want.shape}, max|diff| {np.abs(got - want).max():.3f}, "
          f"range {np.abs(want).max():.1f}", flush=True)  # fmt: skip
server.shutdown()
