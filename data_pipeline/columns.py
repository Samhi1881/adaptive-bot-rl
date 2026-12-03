"""Tolerant mapping from logical fields to the dataset's real column names.

The exact schema of IoT-SFC could not be inspected in the development
environment (download host blocked), so nothing here assumes literal names.
Resolution order for each logical field:
  1. explicit user override (--column-map JSON),
  2. exact match after normalisation (lower-case, alphanumerics only),
  3. a UNIQUE column that ends with a candidate right after a separator (e.g. "conn.ts").
Ambiguous or missing fields are reported, never guessed.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

CANDIDATES: Dict[str, List[str]] = {
    "ts": ["ts", "timestamp", "time", "datetime"],
    "src_ip": ["id.orig_h", "orig_h", "src_ip", "source_ip", "srcip", "src_addr", "source_address"],
    "dst_ip": ["id.resp_h", "resp_h", "dst_ip", "dest_ip", "dstip", "dst_addr", "destination_address"],
    "dst_port": ["id.resp_p", "resp_p", "dst_port", "dest_port", "destination_port"],
    "proto": ["proto", "protocol"],
    "service": ["service"],
    "duration": ["duration"],
    "orig_bytes": ["orig_bytes", "src_bytes", "orig_ip_bytes"],
    "resp_bytes": ["resp_bytes", "dst_bytes", "resp_ip_bytes"],
    "orig_pkts": ["orig_pkts", "src_pkts"],
    "resp_pkts": ["resp_pkts", "dst_pkts"],
    "conn_state": ["conn_state", "connection_state"],
    "label": ["label", "is_attack", "binary_label", "attack_label", "attack"],
    "attack_type": ["type_of_attack", "attack_type", "attack_category", "attack_name", "attack_cat"],
    # IoT-SFC extras (data_dictionary_v7.csv): identity / label-provenance columns
    "src_port": ["id.orig_p", "orig_p", "src_port", "source_port"],
    "uid": ["uid"],
    "log_type": ["log_type"],
    "sensor_ip": ["sensor_ip"],
    "label_source": ["label_source"],
    "window_id": ["window_id"],
}
REQUIRED = ("ts", "label")
OPTIONAL_USED = tuple(k for k in CANDIDATES if k not in REQUIRED)


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _sep_suffix(column: str, cand: str) -> bool:
    """True if `column` ends with `cand` immediately after a separator ('.', '_', '-', ':', space, '/')."""
    c, k = column.lower(), cand.lower()
    return len(c) > len(k) and c.endswith(k) and c[-len(k) - 1] in "._-: /"


def resolve_columns(columns: Iterable[str], overrides: Optional[Dict[str, str]] = None) -> Dict[str, dict]:
    """-> {logical: {"column": str|None, "status": "override|exact|suffix|missing|ambiguous", "options": [...]}}"""
    cols = list(columns)
    by_norm: Dict[str, List[str]] = {}
    for c in cols:
        by_norm.setdefault(norm(c), []).append(c)
    out: Dict[str, dict] = {}
    overrides = overrides or {}
    for logical, cands in CANDIDATES.items():
        if logical in overrides:
            col = overrides[logical]
            if col not in cols:
                raise ValueError(f"column-map override {logical!r} -> {col!r} is not a column of the file")
            out[logical] = {"column": col, "status": "override", "options": [col]}
            continue
        hit = None
        for cand in cands:
            m = by_norm.get(norm(cand), [])
            if len(m) == 1:
                hit = (m[0], "exact", m)
                break
        if hit is None:
            suffix = sorted({c for c in cols for cand in cands if _sep_suffix(c, cand)})
            if len(suffix) == 1:
                hit = (suffix[0], "suffix", suffix)
            elif len(suffix) > 1:
                out[logical] = {"column": None, "status": "ambiguous", "options": suffix}
                continue
        out[logical] = ({"column": hit[0], "status": hit[1], "options": hit[2]} if hit
                        else {"column": None, "status": "missing", "options": []})
    return out


def require(resolution: Dict[str, dict]) -> Dict[str, str]:
    """Return {logical: column} for resolved fields; raise with an actionable message if required ones fail."""
    bad = [k for k in REQUIRED if resolution[k]["column"] is None]
    if bad:
        detail = "; ".join(f"{k}: {resolution[k]['status']} {resolution[k]['options']}" for k in bad)
        raise ValueError(
            f"Cannot resolve required column(s) [{detail}]. Run `python -m data_pipeline.inspect_schema <csv>` "
            "and pass --column-map '{\"ts\": \"<name>\", \"label\": \"<name>\"}'."
        )
    return {k: v["column"] for k, v in resolution.items() if v["column"] is not None}
