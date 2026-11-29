"""Run the paired three-car trigger experiment, verify it and draw its figure."""
import argparse
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import osqp
import scipy
import torch

from restore_weights import restore_weights
from event_trigger import CACHE_SIZE, HARD_TOL, ROOT, HoldGate, filter_joint
from run_ab import REPLICAS, SEEDS, STEPS, load_inputs, paired_draws, rollout, sim


def gather(out, repeats):
    if repeats < 1:
        raise ValueError("At least one timing pass is required.")
    expected = json.loads((ROOT/"reference/frozen.json").read_text(encoding="utf8"))
    inputs = json.loads((ROOT/"reference/baseline/prior_hashes.json").read_text(encoding="utf8"))["input"]
    for name, digest in expected["source_files"].items():
        assert hashlib.sha256((ROOT/"reference"/name).read_bytes()).hexdigest() == digest
    restore_weights()
    for name, digest in inputs.items():
        source = ROOT/"reference/baseline/source_data"/name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    actor, tables, scene, _ = load_inputs()
    u, n = paired_draws(SEEDS, 2 * REPLICAS, STEPS, 3)
    blocks = {"original":list(range(1,REPLICAS+1)), "fresh":list(range(REPLICAS+1,2*REPLICAS+1))}
    cfg = dict(seeds=SEEDS, blocks=blocks, steps=STEPS, dt_s=sim.DT, goal_radius_m=.20,
               cache_size=CACHE_SIZE, mix_components=True, ranking="squared GP-predicted planar speed",
               hard_tolerance=HARD_TOL, soft_tolerance=1e-8, change_threshold_mps=1e-6,
               original_C_array_check=True, rng_prefix=20261127, inputs_sha256=inputs,
               python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
               scipy=scipy.__version__, osqp=osqp.__version__, device="CPU", torch_threads=torch.get_num_threads(),
               timings_s={}, random_draws_sha256={})
    for sample, replicas in blocks.items():
        destination = out/sample
        destination.mkdir(parents=True, exist_ok=False)
        sl = slice(replicas[0]-1, replicas[-1])
        uniforms, noise = u[:,:,sl], n[:,:,sl]
        cfg["random_draws_sha256"][sample] = {
            name:hashlib.sha256(a.tobytes()).hexdigest() for name,a in (("actor",uniforms),("sensor",noise))}
        times = {"C":[], "D":[]}
        seen = {}
        for k in range(repeats if sample == "original" else 1):
            order = "CD" if (k + int(sample == "fresh")) % 2 == 0 else "DC"
            for method in order:
                controller = filter_joint if method == "C" else HoldGate(tables)
                with torch.inference_mode():
                    start = perf_counter()
                    z = rollout("C", actor, tables, scene, uniforms, noise, controller)
                    elapsed = perf_counter() - start
                times[method].append(elapsed)
                fingerprint = {key:hashlib.sha256(val.tobytes()).hexdigest() for key,val in z.items()}
                if sample == "original" and method == "C":
                    assert fingerprint == expected["original_C_arrays"], "The archived baseline did not match."
                if method in seen:
                    assert fingerprint == seen[method], "Deterministic replay mismatch."
                else:
                    seen[method] = fingerprint
                    np.savez_compressed(destination/(method+".npz"), **z)
                print(f"{sample}, pass {k+1}, {method}: {elapsed:.3f} s", flush=True)
        cfg["timings_s"][sample] = times
    (out/"config.json").write_text(json.dumps(cfg, indent=2)+"\n",encoding="utf8")


def run(out, repeats=1):
    from inspect_traces import analyze
    from plot_events import draw
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix="event_work_") as stage:
        workspace = Path(stage)/"results"
        workspace.mkdir()
        gather(workspace, repeats)
        summary = analyze(workspace)
        draw(workspace)
        workspace.rename(out)
    for sample in summary:
        c, d = summary[sample]["C"], summary[sample]["D"]
        print(f"{sample}: team events {c['request']} -> {d['request']}, "
              f"joint corrections {c['qp']} -> {d['qp']} of {d['steps']} team steps")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=None)
    parser.add_argument("--timing-repeats",type=int,default=1)
    args = parser.parse_args()
    unique = datetime.now().strftime("rerun_%Y%m%d_%H%M%S_%f")
    run(args.out or ROOT/unique, args.timing_repeats)
