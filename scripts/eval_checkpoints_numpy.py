# -*- coding: utf-8 -*-
"""Torch-free evaluation of DQN checkpoints / V-net / Greedy on RideHailingEnv.

Numpy forward pass of the MLPs (weights read from the .pt zip via ptload),
environment = the project's own src.abm.gym_env.RideHailingEnv (unmodified).
Also records "policy agreement with Greedy": share of assignment decisions
(n_candidates > 0) in which the policy picked candidate index 0 (= nearest driver).
"""
import sys, os, json, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("REPO", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "shim"))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)
import numpy as np, yaml, pandas as pd
from ptload import load as pt_load

CFG = yaml.safe_load(open(f"{REPO}/experiments/configs/abm_calibrated.yaml"))
TARGETS = json.load(open(f"{REPO}/data/calibration/targets.json"))
ZONES = json.load(open(f"{REPO}/data/calibration/zones.json"))
MODELS = f"{REPO}/experiments/models"


class MLP:
    def __init__(self, state_dict, prefix):
        idx, self.layers = 0, []
        while f"{prefix}.net.{idx}.weight" in state_dict:
            self.layers.append((state_dict[f"{prefix}.net.{idx}.weight"],
                                state_dict[f"{prefix}.net.{idx}.bias"]))
            idx += 2
        assert self.layers, f"no layers found under {prefix}"

    def n_params(self):
        return int(sum(W.size + b.size for W, b in self.layers))

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        for i, (W, b) in enumerate(self.layers):
            x = x @ W.T + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        return x


def flat(ck, key):
    return {f"{key}.{k}": np.asarray(v, dtype=np.float32) for k, v in ck[key].items()}


class QPolicy:
    def __init__(self, path, k_max=50):
        ck = pt_load(path)
        self.net = MLP(flat(ck, "q_online"), "q_online")
        self.k_max = k_max

    def act(self, obs):
        n = int(obs["n_candidates"])
        if n <= 0:
            return self.k_max
        state = np.asarray(obs["state"], dtype=np.float32)
        cand = np.asarray(obs["candidates"], dtype=np.float32)[:n]
        sa = np.concatenate([np.tile(state, (n, 1)), cand], axis=1)
        return int(np.argmax(self.net(sa).squeeze(-1)))


class VPolicy:
    def __init__(self, path, env, alpha=1.0, gamma=0.95, pickup_norm_km=1.5):
        ck = pt_load(path)
        self.net = MLP(flat(ck, "v_online"), "v_online")
        self.env, self.alpha, self.gamma = env, alpha, gamma
        self.pickup_norm_km = pickup_norm_km

    def act(self, obs):
        cands = self.env._candidates
        if not cands:
            return self.env.K_MAX
        ids = [int(c.driver.driver_id) for c in cands]
        pickups = [float(c.pickup_dist_km) for c in cands]
        dest_zone = int(cands[0].passenger.dest_zone)
        step = int(self.env._model.schedule.steps)
        now, after = [], []
        for did, pk in zip(ids, pickups):
            now.append(self.env.get_driver_state(driver_id=did))
            t_after = step + int(np.ceil(pk / 1.5)) + 10
            after.append(self.env.get_driver_state(
                driver_id=did, override_zone=dest_zone, override_time_step=t_after))
        v_now = self.net(np.stack(now).astype(np.float32)).squeeze(-1)
        v_after = self.net(np.stack(after).astype(np.float32)).squeeze(-1)
        r = 1.0 - self.alpha * (np.asarray(pickups, dtype=np.float32) / self.pickup_norm_km)
        return int(np.argmax(r + self.gamma * v_after - v_now))


class GreedyPolicy:
    def __init__(self, k_max=50):
        self.k_max = k_max

    def act(self, obs):
        return 0 if int(obs["n_candidates"]) > 0 else self.k_max


def run_episode(env, policy, seed):
    obs, info = env.reset(seed=seed)
    done, total_r = False, 0.0
    n_dec = n_agree = 0
    while not done:
        a = policy.act(obs)
        if int(obs["n_candidates"]) > 0:
            n_dec += 1
            n_agree += int(a == 0)
        obs, r, term, trunc, info = env.step(a)
        total_r += float(r)
        done = term or trunc
    s = dict(info.get("episode_summary", {}) or {})
    s["reward"] = total_r
    s["n_decisions"] = n_dec
    s["n_agree_greedy"] = n_agree
    s["agreement_greedy"] = n_agree / n_dec if n_dec else float("nan")
    return s


def make_env():
    from src.abm.gym_env import RideHailingEnv
    return RideHailingEnv(config=CFG, targets=TARGETS, zones_data=ZONES)


def make_policy(which, env):
    if which == "greedy":
        return GreedyPolicy(env.K_MAX)
    if which.startswith("dqn_"):
        return QPolicy(f"{MODELS}/{which}.pt", env.K_MAX)
    if which.startswith("v_"):
        return VPolicy(f"{MODELS}/{which}.pt", env)
    raise ValueError(which)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="10000:10030")
    ap.add_argument("--methods", default="greedy,dqn_ep300,v_best")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = a.seeds.split(":")
    seeds = list(range(int(lo), int(hi)))
    rows = []
    env = make_env()
    for m in a.methods.split(","):
        pol = make_policy(m, env)
        for sd in seeds:
            t0 = time.time()
            s = run_episode(env, pol, sd)
            s.update(method=m, seed=sd, wall_s=time.time() - t0)
            rows.append(s)
            print(f"  {m:10s} seed={sd}: CR={s['CR']:.4f} agree={s['agreement_greedy']:.3f} ({s['wall_s']:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out)
