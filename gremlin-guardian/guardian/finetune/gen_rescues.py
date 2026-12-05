"""Generate recovery demos: gremlin break, then the scripted expert rescue. Seeds 1000+ (eval uses 5000+)."""

import sys
import time

import numpy as np

from harness import DATA_OUT, make_break, rescue  # noqa: F401
from app import policy, pre, post

N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
rng = np.random.default_rng(1)
kept = 0
for i in range(N * 2):
    if kept >= N:
        break
    seed, brk = 1000 + i, make_break(rng)
    t0 = time.time()
    frames = rescue(policy, pre, post, seed, brk)
    if frames is None:
        print(f"seed {seed} rescue failed {time.time() - t0:.0f}s", flush=True)
        continue
    np.savez_compressed(DATA_OUT / f"gen_{seed}.npz", top=np.stack([f[0] for f in frames]),
                        state=np.stack([f[1] for f in frames]), action=np.stack([f[2] for f in frames]), seed=seed)
    kept += 1
    print(f"seed {seed} rescued {len(frames)} frames {time.time() - t0:.0f}s  ({kept}/{N})", flush=True)
