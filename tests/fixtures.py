"""SYNTHETIC TEST FIXTURE ONLY.

Generates a small CSV that follows the REAL IoT-SFC column layout (names from the dataset's data dictionary:
`ts, uid, orig_h, ..., attack, type_of_attack, log_type, sensor_ip, label_source, window_id, ...`) so the
preprocessing code and the dataset-backed environment can be unit-tested without the 12.6 GB file.

It reproduces structural features that matter to the code: records from several log types (dns rows have
empty conn columns), `ambiguous_*` rows labelled 0, official `window_id`s for attack rows, attacks found by a
heuristic without a window id, unsorted timestamps, Zeek-style missing values, optional exact duplicates, and
twin conn/dns rows that share a timestamp and 5-tuple but are DISTINCT records.

It is NOT IoT-SFC: it makes no claim about that dataset's statistics and must never be used to report results.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# (label, sessions, records/s, proto, service, conn_state, dst ports, n sources, label_source)
ATTACKS = [
    ("HttpFlood", 3, 40, "tcp", "http", "SF", [80], 3, "window"),
    ("synFlood", 3, 60, "tcp", None, "S0", [80, 443], 200, "window"),
    ("slowloris", 2, 6, "tcp", "http", "S1", [80], 5, "window"),
    ("HydraBruteForce", 1, 10, "tcp", "ssh", "REJ", [22], 2, "window"),
    ("udpFlood", 3, 50, "udp", None, "S0", [53, 123], 100, "window"),
    ("scanning", 2, 30, "tcp", None, "REJ", list(range(1, 200)), 2, "scan_heuristic"),
]
N_OFFICIAL_WINDOWS = sum(a[1] for a in ATTACKS if a[8] == "window")        # 12

COLUMNS = ["ts", "uid", "orig_h", "orig_p", "resp_h", "resp_p", "proto", "service", "duration", "orig_bytes",
           "resp_bytes", "orig_pkts", "resp_pkts", "conn_state", "attack", "type_of_attack", "log_type",
           "sensor_ip", "backup_folder", "label_source", "window_id", "attacker_role"]


def make_zeek_csv(path: Path, seed: int = 0, session_s: int = 120, gap_s: int = 120, benign_rate: int = 10,
                  duplicates: bool = False, ts_as_string: bool = False, rename: dict | None = None,
                  ambiguous_rate: int = 2) -> Path:
    rng = np.random.default_rng(seed)
    t0 = 1_743_700_000.0
    order = []
    for name, n_sess, *_ in ATTACKS:
        order += [name] * n_sess
    rng.shuffle(order)
    spec = {a[0]: a for a in ATTACKS}
    rows, uid = [], [0]
    n_twins = [0]

    def nxt():
        uid[0] += 1
        return f"C{uid[0]:09d}"

    def row(ts, src, sp, dst, dp, proto, svc, dur, ob, rb, op, rp, state, attack, atype, log, lsrc, wid, role):
        return dict(ts=ts, uid=nxt(), orig_h=src, orig_p=sp, resp_h=dst, resp_p=dp, proto=proto, service=svc,
                    duration=dur, orig_bytes=ob, resp_bytes=rb, orig_pkts=op, resp_pkts=rp, conn_state=state,
                    attack=attack, type_of_attack=atype, log_type=log, sensor_ip="10.0.0.254",
                    backup_folder="2025-04-03_12", label_source=lsrc, window_id=wid, attacker_role=role)

    def benign(t_a, t_b):
        n = int((t_b - t_a) * benign_rate)
        for x in np.sort(rng.uniform(t_a, t_b, n)):
            src, sp = f"10.0.0.{rng.integers(1, 40)}", int(rng.integers(1024, 65000))
            if rng.random() < 0.7:                                   # dns.log record: conn columns empty
                rows.append(row(x, src, sp, "192.168.1.10", 53, "udp", None, None, None, None, None, None, None,
                                0, "normal", "dns", "background", None, ""))
            else:                                                    # conn.log record
                rows.append(row(x, src, sp, "192.168.1.10", int(rng.choice([80, 443, 1883, 53])),
                                str(rng.choice(["tcp", "udp"], p=[.8, .2])), rng.choice(["http", "ssl", "mqtt", "dns", None]),
                                float(rng.exponential(0.5)), float(rng.integers(50, 2000)), float(rng.integers(50, 5000)),
                                int(rng.integers(1, 20)), int(rng.integers(1, 20)), "SF", 0, "normal", "conn",
                                "background", None, ""))
                if rng.random() < 0.05:                              # twin: same ts and 5-tuple, DIFFERENT record
                    rows.append(row(x, src, sp, "192.168.1.10", rows[-1]["resp_p"], "udp", None, None, None, None,
                                    None, None, None, 0, "normal", "dns", "background", None, ""))
                    n_twins[0] += 1

    def ambiguous(t_a, t_b):
        for x in np.sort(rng.uniform(t_a, t_b, int((t_b - t_a) * ambiguous_rate))):
            rows.append(row(x, "192.168.0.2", int(rng.integers(1024, 65000)), "10.0.0.5", 8080, "tcp", None, 0.1, 10.0,
                            10.0, 1, 1, "SF", 0, "normal", "conn",
                            str(rng.choice(["ambiguous_no_window", "ambiguous_responder"])), None, "originator"))

    t, wid = t0, 0
    benign(t, t + gap_s); ambiguous(t, t + gap_s)
    t += gap_s
    for name in order:
        _, _, rate, proto, svc, state, ports, nsrc, lsrc = spec[name]
        this_wid = None
        if lsrc == "window":
            this_wid, wid = wid, wid + 1
        for x in np.sort(rng.uniform(t, t + session_s, int(session_s * rate))):
            rows.append(row(x, f"172.16.{rng.integers(0, 4)}.{rng.integers(1, nsrc + 1)}", int(rng.integers(1024, 65000)),
                            "192.168.1.10", int(rng.choice(ports)), proto, svc, float(rng.exponential(0.05)),
                            float(rng.integers(0, 120)), float(rng.integers(0, 50)), int(rng.integers(1, 4)),
                            int(rng.integers(0, 3)), state, 1, name, "conn", lsrc, this_wid, "originator"))
        benign(t, t + session_s); ambiguous(t, t + session_s)
        t += session_s
        benign(t, t + gap_s)
        t += gap_s

    df = pd.DataFrame(rows, columns=COLUMNS).sort_values("ts", kind="stable").reset_index(drop=True)
    # Zeek writes conn records at connection END with ts = start, so the file is NOT sorted by ts
    perm = np.arange(len(df))
    for i in rng.choice(len(df) - 1, size=len(df) // 50, replace=False):    # local swaps, a true permutation
        perm[i], perm[i + 1] = perm[i + 1], perm[i]
    df = df.iloc[perm].reset_index(drop=True)
    df.loc[rng.random(len(df)) < 0.03, "duration"] = np.nan
    if duplicates:
        df = pd.concat([df, df.iloc[100:130]]).sort_index(kind="stable").reset_index(drop=True)
    if ts_as_string:
        df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    if rename:
        df = df.rename(columns=rename)
    df.to_csv(path, index=False)
    df.attrs["n_twins"] = n_twins[0]
    make_zeek_csv.last_twins = n_twins[0]
    return path
