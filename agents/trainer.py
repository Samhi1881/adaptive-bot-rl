"""Training loop shared by every learning agent.

- Carries the next action forward (needed by SARSA; harmless for the others).
- Stores `terminated` only as terminal; truncation keeps bootstrapping.
- Per-episode metrics go to an optional callback (used later for WebSocket streaming),
  to TensorBoard if `tb_dir` is given, and are returned as a list of dicts.
- `stop_event` (threading.Event) is checked every step; stopping is safe and returns the
  partial history. Optional periodic validation keeps the best checkpoint by validation return.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from environment.action_executor import ACTION_NAMES, N_ACTIONS
from evaluation.metrics import mean_return


def train(agent, env, episodes: int, seed: int = 0, callback: Optional[Callable[[dict], None]] = None,
          stop_event: Optional[threading.Event] = None, tb_dir: Optional[str] = None, ma_window: int = 50,
          eval_env_factory: Optional[Callable[[], object]] = None, eval_every: int = 0, eval_episodes: int = 5,
          best_path: Optional[str] = None, checkpoint_path: Optional[str] = None, checkpoint_every: int = 0,
          start_episode: int = 0) -> List[dict]:
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    writer = None
    if tb_dir:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(tb_dir)
    history: List[dict] = []
    recent = deque(maxlen=ma_window)
    best_val = -np.inf
    t_start = time.time()
    try:
        for ep in range(episodes):
            if stop_event is not None and stop_event.is_set():
                break
            ep_idx = start_episode + ep
            obs, _ = env.reset(seed=seed * 1_000_003 + ep_idx)
            action = agent.act(obs)
            ret, steps = 0.0, 0
            acts = np.zeros(N_ACTIONS)
            losses, tds, qs = [], [], []
            stopped = False
            while True:
                nxt, r, term, trunc, info = env.step(action)
                done = term or trunc
                # Terminal states never bootstrap, so no next action is needed. A truncated episode
                # still bootstraps from s', so SARSA gets the action the policy would take there
                # (selected here but not executed because the episode is over).
                next_action = None if term else agent.act(nxt)
                st = agent.observe(obs, action, r, nxt, term, trunc, next_action)
                if st:
                    if "loss" in st:
                        losses.append(st["loss"])
                    tds.append(st["td_error"])
                    qs.append(st["q_mean"])
                acts[action] += 1
                ret += r
                steps += 1
                if done:
                    break
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break
                obs, action = nxt, next_action
            if stopped:
                break
            recent.append(ret)
            rec = {
                "episode": ep_idx + 1, "reward": float(ret), "reward_ma": float(np.mean(recent)),
                "length": steps, "terminated": bool(term),
                "loss": float(np.mean(losses)) if losses else None,
                "td_error": float(np.mean(tds)) if tds else None,
                "q_mean": float(np.mean(qs)) if qs else None,
                "exploration": float(agent.exploration_parameter),
                "action_dist": {n: float(acts[i] / max(acts.sum(), 1)) for i, n in enumerate(ACTION_NAMES)},
                "env_steps": agent.env_steps, "elapsed_s": time.time() - t_start,
            }
            if eval_env_factory and eval_every and (ep_idx + 1) % eval_every == 0:
                val = mean_return(agent, eval_env_factory, seeds=range(10_000, 10_000 + eval_episodes))
                rec["val_reward"] = val
                if best_path and val > best_val:
                    best_val = val
                    agent.save(best_path)
                    rec["new_best"] = True
            if checkpoint_path and checkpoint_every and (ep_idx + 1) % checkpoint_every == 0:
                agent.save(checkpoint_path)
            history.append(rec)
            if writer:
                for k in ("reward", "reward_ma", "length", "loss", "td_error", "q_mean", "exploration", "val_reward"):
                    if rec.get(k) is not None:
                        writer.add_scalar(f"train/{k}", rec[k], rec["episode"])
                for n, v in rec["action_dist"].items():
                    writer.add_scalar(f"actions/{n}", v, rec["episode"])
            if callback:
                callback(rec)
    finally:
        if writer:
            writer.close()
    return history
