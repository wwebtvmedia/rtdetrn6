#!/usr/bin/env python3
"""Construit stats/stats_history.jsonl et stats/errors_log.jsonl depuis
stats/train_log_extracts.txt.

Source : grep du train.log distant (TRACE / Epoch complete / Total Loss /
overrides / AUTO-GUARD / Loaded checkpoint / erreurs). Idempotent. Un 'run'
est segmenté par chaque 'Loaded checkpoint' (clé = run+epoch, pas de
collision entre lignées qui rejouent les mêmes epochs).

Chaque entrée = une epoch :
  {run, epoch, ts, mu_std, total, drift, consistency, contrastive, diversity,
   recon_p3, mu_floor, mu_floor_target, mu_max_abs, mu_min/p5/p50/p95,
   mu_ref_mse, encback, decback, cls_between, cls_within, gap_rms, zgen_std,
   gen_sharp, anchor_dist, ch_std, ch_std_min, ch_std_max, probe_psnr, knobs}

Log base uniquement (JSONL) — pas de SQL. errors_log.jsonl recueille toutes
les lignes d'erreur / auto-actions (ERROR, Traceback, CUDA, AUTO-*).

Usage: python3 scripts/collect_stats.py   (après avoir rafraîchi les extracts)
"""
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "stats" / "train_log_extracts.txt"
DST = ROOT / "stats" / "stats_history.jsonl"
DST_ERR = ROOT / "stats" / "errors_log.jsonl"

RE_LOAD = re.compile(r"^(\d\d:\d\d:\d\d) - INFO - Loaded checkpoint from epoch (\d+)")
# tête structurelle de la TRACE + contrastive ; le milieu est libre (mu_floor,
# recon_p3, div, ordre variable selon les phases) -> champs extraits par tokens
RE_TRACE = re.compile(
    r"^(?P<ts>\d\d:\d\d:\d\d) - INFO - TRACE ep(?P<ep>\d+): "
    r"anchor_dist=(?P<anchor>[\d.]+)% \| ch_std=(?P<ch>[\d.]+) "
    r"\[(?P<chmin>[\d.]+)\.\.(?P<chmax>[\d.]+)\] target=(?P<target>[\d.]+)"
    r".*?contrastive=[\d.]+"
)
# tokens optionnels de la ligne TRACE (présents périodiquement)
RE_TOK = {
    "recon_p3": re.compile(r"\brecon_p3=([\d.]+)"),
    "mu_floor": re.compile(r"\bmu_floor=([\d.]+)"),
    "probe_psnr": re.compile(r"\bprobe_psnr=([\d.]+)dB"),
    "psnr_live": re.compile(r"\bpsnr_live=([\d.]+)dB"),
    "psnr_ema": re.compile(r"\bpsnr_ema=([\d.]+)dB"),
    "guard_consistency": re.compile(r"\bguard:consistency=([\d.]+)"),
}
RE_TREND = re.compile(r"\btrend=(?P<trend>[A-Za-z0-9_+\-().]+)")
RE_MUSTAT = re.compile(
    r"mu\[min=(?P<mu_min>-?[\d.]+) p5=(?P<mu_p5>-?[\d.]+) "
    r"p50=(?P<mu_p50>-?[\d.]+) p95=(?P<mu_p95>-?[\d.]+) max=(?P<mu_max>-?[\d.]+)\]"
)
# SONDES epNNN: mu_std_batch[min max moy] mu_max_abs=X recon_p3[min max moy] (chaque epoch)
RE_SONDES = re.compile(
    r"^(?P<ts>\d\d:\d\d:\d\d) - INFO - SONDES ep(?P<ep>\d+): "
    r"mu_std_batch\[min=(?P<mu_std_min>[\d.]+) max=(?P<mu_std_max>[\d.]+) moy=(?P<mu_std_moy>[\d.]+)\] "
    r"mu_max_abs=(?P<mu_max_abs>[\d.]+)"
    r"(?: recon_p3\[min=(?P<rc_min>[\d.]+) max=(?P<rc_max>[\d.]+) moy=(?P<rc_moy>[\d.]+)\])?"
)
RE_MUREF = re.compile(r"mu_ref_mse=(?P<mu_ref_mse>[\d.]+)")
RE_ATTR = re.compile(r"attr\[encback=(?P<encback>[\d.]+) decback=(?P<decback>[\d.]+)\]")
RE_CLS = re.compile(r"cls\[between=(?P<between>[\d.]+) within=(?P<within>[\d.]+)\]")
RE_COHERE = re.compile(
    r"cohere\[gap_rms=(?P<gap_rms>[\d.]+) zgen_std=(?P<zgen_std>[\d.]+) "
    r"gen_sharp=(?P<gen_sharp>[\d.]+)\]"
)
RE_EPOCH = re.compile(r"✅ Epoch (\d+) complete!")
RE_METRICS = re.compile(
    r"Total Loss: (?P<total>[\d.]+) \| drift: (?P<drift>[\d.]+) \| "
    r"consistency: (?P<cons>[\d.]+)(?: \| contrastive: (?P<ctr>[\d.]+))?"
    r"(?: \| diversity: (?P<div>[\d.]+))?(?: \| recon_p3: (?P<recon_p3>[\d.]+))?"
    r"(?: \| mu_std: (?P<mu>[\d.]+))?"
)
RE_OVR = re.compile(r"^(\d\d:\d\d:\d\d) - INFO - config_overrides applied: (.+)$")

# log base des erreurs / auto-actions (kinds dans l'ordre de priorité)
ERROR_KINDS = [
    ("TRACEBACK", re.compile(r"Traceback \(most recent call last\)")),
    ("ERROR", re.compile(r" - ERROR - |RuntimeError|CUDA (?:error|out of memory)|NaN|Overflow")),
    ("AUTO-PHASE3", re.compile(r"AUTO-PHASE3")),
    ("AUTO-HEAL", re.compile(r"AUTO-HEAL")),
    ("AUTO-GUARD", re.compile(r"AUTO-GUARD")),
    ("AUTO-ARCHIVE", re.compile(r"AUTO-ARCHIVE")),
    ("WARN", re.compile(r" - WARNING - ")),
]


def main():
    lines = SRC.read_text(errors="replace").splitlines()
    run = 0
    rows = {}
    last_key = None
    knobs = None
    errors = []

    for ln in lines:
        if RE_LOAD.search(ln):
            run += 1
            knobs = None
            last_key = None
            continue
        # log base des erreurs : ts en tête de ligne si présent
        kind = next((k for k, rx in ERROR_KINDS if rx.search(ln)), None)
        if kind and "TRACE ep" not in ln:
            mts = re.match(r"^(\d\d:\d\d:\d\d) - (?:INFO|WARNING|ERROR) - (.*)$", ln)
            errors.append({
                "run": run,
                "ts": mts.group(1) if mts else "",
                "kind": kind,
                "msg": (mts.group(2) if mts else ln).strip()[:220],
            })
            continue
        m = RE_OVR.match(ln)
        if m:
            knobs = m.group(2)
            continue
        m = RE_EPOCH.search(ln)
        if m:
            key = (run, int(m.group(1)))
            rows.setdefault(key, {"run": run, "epoch": key[1]})
            last_key = key
            continue
        m = RE_TRACE.search(ln)
        if m:
            key = (run, int(m.group("ep")))
            row = rows.setdefault(key, {"run": run, "epoch": key[1]})
            row["ts"] = m.group("ts")
            row["anchor_dist"] = float(m.group("anchor"))
            row["ch_std"] = float(m.group("ch"))
            row["ch_std_min"] = float(m.group("chmin"))
            row["ch_std_max"] = float(m.group("chmax"))
            row["mu_floor_target"] = float(m.group("target"))
            for field, rx in RE_TOK.items():
                mt = rx.search(ln)
                if mt:
                    row[field] = float(mt.group(1))
            # blocs périodiques : mu[...] (max -> mu_pct_max, SONDES possède mu_max_abs), mu_ref_mse, attr, cls, cohere
            ms = RE_MUSTAT.search(ln)
            if ms:
                for k, v in ms.groupdict().items():
                    row["mu_pct_max" if k == "mu_max" else k] = float(v)
            for rx, names in ((RE_MUREF, ("mu_ref_mse",)),
                              (RE_ATTR, ("encback", "decback")),
                              (RE_CLS, ("cls_between", "cls_within")),
                              (RE_COHERE, ("gap_rms", "zgen_std", "gen_sharp"))):
                mb = rx.search(ln)
                if mb:
                    for k, v in mb.groupdict().items():
                        if v is not None:
                            row[k] = float(v)
            m_tr = RE_TREND.search(ln)
            if m_tr:
                row["trend"] = m_tr.group("trend")
            continue
        m = RE_SONDES.search(ln)
        if m:
            key = (run, int(m.group("ep")))
            row = rows.setdefault(key, {"run": run, "epoch": key[1]})
            row.setdefault("ts", m.group("ts"))
            for k, v in m.groupdict().items():
                if k not in ("ts", "ep") and v is not None:
                    row[k] = float(v)
            continue
        m = RE_METRICS.search(ln)
        if m and last_key:
            row = rows.setdefault(last_key, {"run": run, "epoch": last_key[1]})
            for k, v in m.groupdict().items():
                if v is not None:
                    row[k] = float(v)
            continue

    out = [rows[k] for k in sorted(rows, key=lambda k: (k[0], k[1]))]
    with open(DST, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
        print(f"{len(out)} epochs -> {DST}")
    with open(DST_ERR, "w") as f:
        for e in errors:
            f.write(json.dumps(e) + "\n")
    print(f"{len(errors)} error/auto-action lines -> {DST_ERR}")
    per = defaultdict(list)
    for r in out:
        per[r["run"]].append(r)
    for rid in sorted(per):
        eps = per[rid]
        mu = [r.get("mu_std") for r in eps if r.get("mu_std")]
        pr = [r.get("probe_psnr") for r in eps if r.get("probe_psnr")]
        a = [r["anchor_dist"] for r in eps if "anchor_dist" in r]
        e0, e1 = min(r["epoch"] for r in eps), max(r["epoch"] for r in eps)
        print(f"  run{rid}: ep{e0}-{e1}"
              f" | mu_std {mu[0] if mu else '-'}->{mu[-1] if mu else '-'}"
              f" | probes {' '.join(str(p) for p in pr) if pr else '-'}"
              f" | anchor {a[0] if a else '-'}->{a[-1] if a else '-'}")


if __name__ == "__main__":
    main()
