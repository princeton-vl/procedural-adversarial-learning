"""Train and evaluate the paper's models: 4 environments x 5 methods x 5 seeds.

    python experiments/run.py train ENV METHOD SEED
    python experiments/run.py calibrate ENV              # tilted's beta; needs train ENV muon 0
    python experiments/run.py eval ENV METHOD SEED ARM   # ARM in test or a SEARCH below
    python experiments/run.py all ENV METHOD SEED        # train, then every ARM
    python experiments/run.py cross ENV                  # after every eval of ENV
    python experiments/run.py table

ENV in normal, pose, chair11, chair60 (chair-simple and chair-full in the paper); METHOD in
adamw, muon, tilted, cvar, adv (Simple-PAT); SEED in 0-4. Run `calibrate ENV` before training
tilted on ENV. Outputs go to runs/ENV/METHOD/.

SEARCHES: CMA-ES, DIRECT-L, differential evolution, TuRBO, genetic algorithm and uniform
sampling, 1e6 queries each. Single-model worst case = max over the six searches. Cross-model
worst case = max(single-model worst case, loss on the worst points of all six searches of every
run of ENV). The 65,536-scene test set (arm test) gives the typical case only. Normals is
reported in degrees, pose in mm, chair in BCE.
"""

import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu

from adv_proc.search import cmaes, de, direct_l, ga, turbo, uniform
from adv_proc.training import (PopulationSampler, TrainConfig, UNet, UNetGlobal,
                               UniformSampler, cvar, mean, tilted, train)
from adv_proc.training.losses.normal import per_scene_angle_error, per_scene_cosine_loss
from adv_proc.training.losses.pose import mpjpe_mm, pose_loss
from adv_proc.training.losses.seg import bce
from adv_proc.training.optim import BETAS, _warmup_cosine, build_muon

ENVS = ["normal", "pose", "chair11", "chair60"]
METHODS = ["adamw", "muon", "tilted", "cvar", "adv"]
SEARCHES = {"cmaes": cmaes, "direct_l": direct_l, "de": de, "turbo": turbo, "ga": ga,
            "uniform": uniform}
ARMS = ["test", *SEARCHES]
STEPS, BATCH, LR, MUON_LR = 20_000, 256, 3e-4, 0.02
ALPHA = 0.05
BUDGET, N_TEST, TEST_SEED = 1_000_000, 65_536, 12345
CALIB_BATCHES, CALIB_SEED = 64, 777
CHUNK = {"normal": 1024, "pose": 128, "chair11": 128, "chair60": 128}
UNIT = {"normal": 180 / math.pi, "pose": 1.0, "chair11": 1.0, "chair60": 1.0}
RUNS = Path("runs")


def build(env_name, device="cuda"):
    """(env, model, loss_fn, fitness_fn)."""
    if env_name == "normal":
        from adv_proc.environments.normal import NormalEnvironment
        return (NormalEnvironment(res=64, ss=2, device=device), UNet(base=128, levels=2, out_ch=3),
                lambda p, t: per_scene_cosine_loss(p, t["normal"], t["mask"]),
                lambda p, t: per_scene_angle_error(p, t["normal"], t["mask"]))
    torch.backends.cudnn.benchmark = True
    if env_name == "pose":
        from adv_proc.environments.human_pose import HumanPoseEnvironment
        return (HumanPoseEnvironment(res=256, device=device),
                UNetGlobal(base=32, levels=4, out_ch=68),
                lambda p, t: pose_loss(p, t["keypoints"], t["visible"]),
                lambda p, t: mpjpe_mm(p, t["keypoints"], t["visible"]))
    from adv_proc.environments.chair_seg import ChairSegEnvironment, ChairSegSingleEnvironment
    cls = ChairSegSingleEnvironment if env_name == "chair11" else ChairSegEnvironment
    f = lambda p, t: bce(p, t["chair"])  # noqa: E731
    return cls(res=256, device=device), UNet(base=32, levels=4, out_ch=1, normalize=False), f, f


def stem(env_name, method, seed):
    return RUNS / env_name / method / f"seed{seed}"


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def read_json(path):
    return json.loads(path.read_text())


def gpu():
    return {"gpu": torch.cuda.get_device_name()}


def load(env_name, method, seed, device="cuda"):
    env, model, _, fitness_fn = build(env_name, device)
    model.load_state_dict(torch.load(stem(env_name, method, seed).with_suffix(".pt"),
                                     map_location=device))
    return env, model.to(device).eval(), fitness_fn


def objective(env_name, env, model, fitness_fn, device="cuda"):
    """u (n, d) in [0,1]^d -> per-scene error (n,), generated and scored CHUNK scenes at a time."""
    @torch.no_grad()
    def f(u):
        out = []
        for i in range(0, len(u), CHUNK[env_name]):
            x = torch.as_tensor(np.asarray(u[i:i + CHUNK[env_name]]), dtype=torch.float32)
            img, tgt = env.generate(x)
            pred = model(img.to(device)).float()
            out.append(fitness_fn(pred, {k: v.to(device) for k, v in tgt.items()}).float().cpu().numpy())
        return np.concatenate(out)
    return f


def fit(env_name, method, seed, steps=STEPS, device="cuda"):
    torch.manual_seed(seed)
    env, model, loss_fn, fitness_fn = build(env_name, device)
    if method == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=0.0)
        sched = _warmup_cosine(opt, LR, steps)
    else:
        opt, sched = build_muon(model, steps, muon_lr=MUON_LR, adam_lr=LR)
    if method == "adv":
        sampler = PopulationSampler(env.C, k=16, lam=14, n_ballast=32, seed=seed)
    else:
        sampler = UniformSampler(env.C, seed=seed)
    if method == "cvar":
        reduction = cvar(ALPHA)
    elif method == "tilted":
        reduction = tilted(read_json(RUNS / env_name / "beta.json")["beta"])
    else:
        reduction = mean
    cfg = TrainConfig(optimizer=opt, loss_fn=loss_fn, fitness_fn=fitness_fn, steps=steps,
                      batch_size=BATCH, device=device, lr_scheduler=sched, reduction=reduction)
    train(model, env, sampler, cfg)
    return model.eval()


def run_train(env_name, method, seed, steps=STEPS):
    t = time.time()
    model = fit(env_name, method, seed, steps)
    out = stem(env_name, method, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    write_json(out.parent / f"seed{seed}_train.json", {**gpu(), "seconds": time.time() - t})


def run_eval(env_name, method, seed, arm, budget=BUDGET, n_test=N_TEST):
    t = time.time()
    env, model, fitness_fn = load(env_name, method, seed)
    f = objective(env_name, env, model, fitness_fn)
    out = stem(env_name, method, seed)
    if arm == "test":
        g = torch.Generator(device="cpu").manual_seed(TEST_SEED)
        u = torch.rand(n_test, env.C, generator=g).numpy()
        y = f(u)
        np.save(out.parent / f"seed{seed}_test_losses.npy", y)
        i = int(np.argmax(y))
        res = {"score": float(y[i]), "x": u[i].tolist(), "evals": len(y),
               "test_max": float(y.max()), "test_median": float(np.median(y))}
    else:
        r = SEARCHES[arm](env.C, f, budget)
        trace = out.parent / f"seed{seed}_{arm}_trace.npy"
        np.save(trace, r.trace)  # (queries so far, worst so far) after each optimizer step
        res = {"score": float(r.score), "x": np.asarray(r.x).tolist(), "evals": int(r.evals),
               "trace": trace.name}
    write_json(out.parent / f"seed{seed}_{arm}.json",
               {**res, "arm": arm, "unit": UNIT[env_name], **gpu(), "seconds": time.time() - t})


def mean_ess(losses, beta):
    """Mean over batches of the effective sample size of the softmax(beta * loss) weights."""
    w = torch.softmax(beta * losses, dim=1)
    return float((w.sum(1) ** 2 / (w ** 2).sum(1)).mean())


def calibrate(env_name, batches=CALIB_BATCHES):
    """Tilted's beta: its weights have the mean effective sample size of CVaR's top
    round(ALPHA * BATCH) scenes, over 64 uniform batches scored by muon seed 0 in bf16."""
    t = time.time()
    env, model, loss_fn, _ = build(env_name)
    model.load_state_dict(torch.load(stem(env_name, "muon", 0).with_suffix(".pt"), map_location="cuda"))
    model = model.cuda().eval()
    g = torch.Generator(device="cpu").manual_seed(CALIB_SEED)
    losses = []
    with torch.no_grad():
        for _ in range(batches):
            u = torch.rand(BATCH, env.C, generator=g)
            batch = []
            for i in range(0, BATCH, CHUNK[env_name]):
                img, tgt = env.generate(u[i:i + CHUNK[env_name]])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(img.cuda())
                    batch.append(loss_fn(pred, {k: v.cuda() for k, v in tgt.items()}).float().cpu())
            losses.append(torch.cat(batch))
    losses = torch.stack(losses).double()
    target = round(ALPHA * BATCH)
    lo, hi = 1e-6, 1e12
    if mean_ess(losses, hi) > target:
        raise SystemExit(f"mean ESS is still {mean_ess(losses, hi):.2f} at beta {hi:g}")
    for _ in range(200):  # bisection in log space
        mid = math.sqrt(lo * hi)
        if mean_ess(losses, mid) > target:
            lo = mid
        else:
            hi = mid
    beta = math.sqrt(lo * hi)
    np.save(RUNS / env_name / "beta_losses.npy", losses.numpy())
    write_json(RUNS / env_name / "beta.json",
               {"beta": beta, "mean_ess": mean_ess(losses, beta), "target_ess": target,
                "loss_mean": float(losses.mean()), "loss_max": float(losses.max()),
                **gpu(), "seconds": time.time() - t})


def finished(env_name):
    """[(method, seed)] with every arm evaluated, in METHODS order."""
    have = []
    for m in METHODS:
        for p in sorted((RUNS / env_name / m).glob("seed*.pt")):
            s = p.stem.removeprefix("seed")
            if all((p.parent / f"seed{s}_{a}.json").exists() for a in ARMS):
                have.append((m, s))
    return have


def arm_json(env_name, method, seed, arm):
    return read_json(stem(env_name, method, seed).parent / f"seed{seed}_{arm}.json")


def cross(env_name):
    rs = finished(env_name)
    pool = np.array([arm_json(env_name, m, s, a)["x"] for m, s in rs for a in SEARCHES],
                    dtype=np.float32)
    # Pad to whole CHUNKs: the generators' output depends slightly on the call size.
    n, c = len(pool), CHUNK[env_name]
    padded = np.concatenate([pool, np.repeat(pool[-1:], -n % c, axis=0)])
    loss, out = np.zeros((len(rs), n)), {}
    for k, (m, s) in enumerate(rs):
        env, model, fitness_fn = load(env_name, m, s)
        loss[k] = objective(env_name, env, model, fitness_fn)(padded)[:n]
        single = max(arm_json(env_name, m, s, a)["score"] for a in SEARCHES)
        out[f"{m}/seed{s}"] = {"single": single, "cross": max(single, float(loss[k].max()))}
        del env, model
        torch.cuda.empty_cache()
    np.savez(RUNS / env_name / "cross.npz", pool=pool, loss=loss,
             runs=np.array([f"{m}/seed{s}" for m, s in rs]))
    write_json(RUNS / env_name / "cross.json", {"unit": UNIT[env_name], "runs": out, **gpu()})


def table():
    fmt = lambda xs: f"{st.mean(xs):.4g} ± {st.stdev(xs):.2g}" if len(xs) > 1 else f"{xs[0]:.4g}"  # noqa: E731
    cols = ["single", "cross", "test_max", "test_median"]
    for e in ENVS:
        p = RUNS / e / "cross.json"
        if not p.exists():
            print(f"{e}: no cross.json yet\n")
            continue
        c = read_json(p)
        u = c["unit"]
        rows = {}
        for m in METHODS:
            seeds = [k.split("seed")[1] for k in c["runs"] if k.startswith(m + "/")]
            if len(seeds) == 0:
                continue
            tests = [arm_json(e, m, s, "test") for s in seeds]
            rows[m] = {"single": [u * c["runs"][f"{m}/seed{s}"]["single"] for s in seeds],
                       "cross": [u * c["runs"][f"{m}/seed{s}"]["cross"] for s in seeds],
                       "test_max": [u * t["test_max"] for t in tests],
                       "test_median": [u * t["test_median"] for t in tests]}
        print(f"== {e}   mean ± sd over seeds; p: two-sided exact Mann-Whitney U against adv")
        print(f"  {'method':7}" + "".join(f"{col:>22}" for col in cols) + f"{'p single':>10}{'p cross':>10}")
        for m, r in rows.items():
            line = f"  {m:7}" + "".join(f"{fmt(r[col]):>22}" for col in cols)
            if m != "adv" and "adv" in rows:
                for col in ["single", "cross"]:
                    line += f"{mannwhitneyu(rows['adv'][col], r[col], method='exact').pvalue:>10.2g}"
            print(line)
        print()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["table"]:
        table()
    elif len(a) == 2 and a[0] == "cross" and a[1] in ENVS:
        cross(a[1])
    elif len(a) == 2 and a[0] == "calibrate" and a[1] in ENVS:
        calibrate(a[1])
    elif len(a) == 4 and a[0] == "train" and a[1] in ENVS and a[2] in METHODS:
        run_train(a[1], a[2], int(a[3]))
    elif len(a) == 5 and a[0] == "eval" and a[1] in ENVS and a[2] in METHODS and a[4] in ARMS:
        run_eval(a[1], a[2], int(a[3]), a[4])
    elif len(a) == 4 and a[0] == "all" and a[1] in ENVS and a[2] in METHODS:
        run_train(a[1], a[2], int(a[3]))
        for arm in ARMS:
            run_eval(a[1], a[2], int(a[3]), arm)
    else:
        sys.exit(__doc__)
