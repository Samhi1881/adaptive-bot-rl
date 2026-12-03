"""Dataset-backed window source (IoT-SFC v8, via data_pipeline.preprocess).

Modes
  natural : replay consecutive recorded windows of the chosen split. The dataset
            runs attacks one at a time, so each window is mostly benign OR attack.
  mixed   : controlled simultaneous scenario. Benign background windows are
            combined with the malicious part of 1-3 attack sessions overlaid at
            random times and intensities. This is SIMULATED traffic assembled
            from real recorded components, not something present in the data.

Ground truth (record counts per class, attack type) is used internally for
action effects, rewards and evaluation only; observations contain traffic
features alone.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data_pipeline.features import FEATURE_NAMES, STAT_NAMES, features_from_stats

from .attack_traits import traits_for
from .state_builder import FeatureScaler
from .window import TrafficWindow


class DatasetWindowSource:
    feature_names = FEATURE_NAMES

    def __init__(self, processed_dir: str | Path, split: str = "train", mode: str = "natural",
                 episode_length: int = 128, holdout_attack_types: Sequence[str] = (), only_attack_types: Sequence[str] = (),
                 overlay: Optional[dict] = None):
        if mode not in ("natural", "mixed"):
            raise ValueError("mode must be 'natural' or 'mixed'")
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train/val/test")
        if episode_length < 4:
            raise ValueError("episode_length must be >= 4")
        pdir = Path(processed_dir)
        wpath, mpath = pdir / "windows.parquet", pdir / "preprocess_config.json"
        if not wpath.exists() or not mpath.exists():
            raise FileNotFoundError(
                f"Processed dataset not found in {pdir}. Run data_pipeline.download / preprocess first.")
        meta = json.loads(mpath.read_text())
        df = pd.read_parquet(wpath)
        df = df[df["split"] == split].sort_values("window_id").reset_index(drop=True)
        if df.empty:
            raise ValueError(f"no windows in split {split!r}")
        self.split, self.mode, self.episode_length = split, mode, episode_length
        self.scaler = FeatureScaler.from_dict(meta["scaler"])
        self.capacity = float(meta["capacity_records_per_window"])
        self._ben_median = float(meta["benign_median_records_per_window"])
        self.window_seconds = float(meta["params"]["window_seconds"])
        self.overlay = {"intensity_range": (0.5, 1.0), "max_events": 3, **(overlay or {})}

        self._df = df
        self._ben = df[[f"ben__{s}" for s in STAT_NAMES]].to_numpy(dtype=np.float64)
        self._mal = df[[f"mal__{s}" for s in STAT_NAMES]].to_numpy(dtype=np.float64)
        self._atype = df["attack_type"].to_numpy()
        self._sess_cls = df["session_class"].to_numpy()
        self._sess_id = df["session_id"].to_numpy()
        self._ix = {s: i for i, s in enumerate(STAT_NAMES)}

        hold = {h.strip().lower() for h in holdout_attack_types}
        only = {h.strip().lower() for h in only_attack_types}   # mixed mode: overlay ONLY these classes
        if hold & only:
            raise ValueError("holdout_attack_types and only_attack_types overlap")
        # background pool: benign-only windows; attack pool: sessions with attacks
        self._benign_pool = np.flatnonzero(self._sess_cls == "none")
        self._attack_sessions: Dict[int, np.ndarray] = {}
        for sid in np.unique(self._sess_id[self._sess_cls != "none"]):
            idx = np.flatnonzero(self._sess_id == sid)
            cls0 = self._sess_cls[idx[0]]
            if cls0 not in hold and (not only or cls0 in only):
                self._attack_sessions[int(sid)] = idx
        if mode == "mixed":
            if len(self._benign_pool) == 0:
                raise ValueError(f"mixed mode needs benign background windows in split {split!r}")
            if not self._attack_sessions:
                raise ValueError(f"mixed mode needs attack sessions in split {split!r}")
        self._plan: List[TrafficWindow] = []
        self._pos = 0
        self._rng = np.random.default_rng(0)

    # --------------------------------------------------------------- window assembly
    def _assemble(self, t: int, ben_row: np.ndarray, mal_rows: List[Tuple[np.ndarray, str]]) -> TrafficWindow:
        mal_tot = np.sum([m for m, _ in mal_rows], axis=0) if mal_rows else np.zeros(len(STAT_NAMES))
        tot = ben_row + mal_tot
        feats = features_from_stats({s: np.array([tot[i]]) for s, i in self._ix.items()})[0]
        n = self._ix["n"]
        legit_n, mal_n = float(ben_row[n]), float(mal_tot[n])
        meta = {"mal_rate_limit_eff": 0.0, "mal_challenge_eff": 0.0, "mal_targetability": 0.0,
                "mal_severity": 1.0, "legit_burstiness": float(np.clip((legit_n / self._ben_median - 1.0) / 4.0, 0, 1))}
        atype = "none"
        if mal_n > 0:
            vols = np.array([m[n] for m, _ in mal_rows])
            w = vols / vols.sum()
            tr = [traits_for(a) for _, a in mal_rows]
            meta["mal_rate_limit_eff"] = float(w @ [x.rate_limit_eff for x in tr])
            meta["mal_challenge_eff"] = float(w @ [x.challenge_eff for x in tr])
            meta["mal_severity"] = float(w @ [x.severity for x in tr])
            meta["mal_targetability"] = float(np.clip(1.0 - mal_tot[self._ix["n_src"]] / max(mal_n, 1.0), 0, 1))
            atype = mal_rows[int(np.argmax(vols))][1]
        return TrafficWindow(features=feats, legit_volume=legit_n, mal_volume=mal_n, attack_type=atype,
                             legit_class="recorded_benign", t=t, meta=meta)

    # --------------------------------------------------------------- source API
    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        L = self.episode_length
        self._pos = 0
        if self.mode == "natural":
            N = len(self._df)
            start = int(self._rng.integers(0, max(N - L, 0) + 1))
            idx = np.arange(start, min(start + L, N))
            self._plan = [self._assemble(t, self._ben[i], [(self._mal[i], self._atype[i])] if self._mal[i][0] > 0 else [])
                          for t, i in enumerate(idx)]
            return
        # mixed
        pool = self._benign_pool
        start = int(self._rng.integers(0, len(pool)))
        bg = pool[(start + np.arange(L)) % len(pool)]
        sids = list(self._attack_sessions)
        events = []
        for _ in range(int(self._rng.integers(1, self.overlay["max_events"] + 1))):
            sid = sids[int(self._rng.integers(0, len(sids)))]
            sess = self._attack_sessions[sid]
            dur = int(min(self._rng.integers(max(L // 5, 2), max(L // 2, 3) + 1), L))
            a = int(self._rng.integers(0, L - dur + 1))
            off = int(self._rng.integers(0, len(sess)))
            lo, hi = self.overlay["intensity_range"]
            events.append((a, a + dur, sess, off, float(self._rng.uniform(lo, hi))))
        self._plan = []
        for t in range(L):
            rows = []
            for a, b, sess, off, inten in events:
                if a <= t < b:
                    j = sess[(off + t - a) % len(sess)]
                    if self._mal[j][0] > 0:
                        rows.append((self._mal[j] * inten, self._atype[j]))
            self._plan.append(self._assemble(t, self._ben[bg[t]], rows))

    def next_window(self) -> Optional[TrafficWindow]:
        if not self._plan and self._pos == 0:
            raise RuntimeError("reset() must be called before next_window()")
        if self._pos >= len(self._plan):
            return None
        w = self._plan[self._pos]
        self._pos += 1
        return w
