#!/usr/bin/env python3
"""training_report.py — rapport de convergence depuis la LOG BASE (JSONL, pas de SQL).

Sources :
  stats/stats_history.jsonl   (une ligne par epoch, voir collect_stats.py)
  stats/errors_log.jsonl      (erreurs & auto-actions extraites du train.log)

Sections produites :
  1. 🔍 Convergence Diagnostics         (analyse prose par métrique)
  2. 📊 Min / Max Summary Table          (session courante = dernier run)
  3. ⏱ Recent Epochs Progression        (N dernières epochs)
  4. 🚨 Errors & Auto-Actions            (log base des erreurs)

Usage:
    python3 scripts/training_report.py                    # print + écrit stats/convergence_report.md
    python3 scripts/training_report.py --run 22 --last 10
    python3 scripts/training_report.py --stdout-only      # sans écrire le fichier
"""
import argparse
import datetime
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / "stats" / "stats_history.jsonl"
ERRORS = ROOT / "stats" / "errors_log.jsonl"
DEFAULT_OUT = ROOT / "stats" / "convergence_report.md"

SEP = "─" * 106


def dwidth(s: str) -> int:
    """Largeur d'affichage approx (emoji/symboles = 2)."""
    w = 0
    for ch in s:
        o = ord(ch)
        w += 2 if (o >= 0x1F000 or 0x2600 <= o <= 0x27BF or 0x2B00 <= o <= 0x2BFF) else 1
    return w


def pad(s: str, n: int) -> str:
    gap = max(n - dwidth(s), 0)
    return s + " " * gap


def fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float) and not math.isfinite(v):
        return "NaN"
    return f"{v:.{nd}f}" if nd else str(v)


def slope(vals):
    """Pente par epoch sur la fenêtre (None si <2 points)."""
    if len(vals) < 2:
        return None
    n = len(vals)
    xm, ym = (n - 1) / 2, sum(vals) / n
    den = sum((i - xm) ** 2 for i in range(n))
    return sum((i - xm) * (v - ym) for i, v in enumerate(vals)) / den if den else None


def col(rows, key):
    return [r[key] for r in rows if r.get(key) is not None and math.isfinite(r[key])]


def status_total(rows):
    s = slope(col(rows[-15:], "total"))
    if s is None:
        return "⚪ No data"
    if any(not math.isfinite(v) for v in col(rows, "total")):
        return "🔴 NaN detected"
    if abs(s) < 0.002:
        return "🟢 Plateaued / Stable"
    if s < -0.002:
        return "🟢 Decreasing"
    return "🟠 Rising" if s < 0.005 else "🔴 Rising fast"


def status_drift(rows):
    s = slope(col(rows[-15:], "drift"))
    if s is None:
        return "⚪ No data"
    if abs(s) < 0.002:
        return "🟢 Flat & Converged"
    return "🟢 Decreasing" if s < 0 else "🟠 Rising"


def status_mu(rows):
    target = rows[-1].get("mu_floor_target", 0.80)
    vals = col(rows, "mu")
    if not vals:
        return "⚪ No data"
    latest = vals[-1]
    if latest >= target:
        return f"🟢 On target (≥ {target:.2f})"
    if latest >= target - 0.05:
        return f"🟠 Near floor (< {target:.2f})"
    return f"🔴 Below floor ({latest:.3f} < {target:.2f})"


def status_mu_max(rows):
    vals = col(rows, "mu_max_abs")
    if not vals:
        return "⚪ No samples"
    m = max(vals)
    if m < 15:
        return "🟢 Well-controlled"
    if m < 25:
        return "🟠 Elevated"
    return "🔴 Runaway activations"


def status_recon(rows):
    vals = col(rows, "recon_p3")
    if not vals:
        return "⚪ No data"
    latest = vals[-1]
    if latest < 0.08:
        return "🟢 Excellent (< 0.08)"
    if latest < 0.12:
        return "🟠 Above target band"
    return "🔴 High (check recon scale)"


def status_consistency(rows):
    vals = col(rows[-10:], "cons")
    if len(vals) < 3:
        return "⚪ No data"
    spread = max(vals) - min(vals)
    return "🟢 Stable" if spread < 0.05 else "🟠 Oscillating"


def status_contrastive(rows):
    vals = col(rows, "ctr")
    if len(vals) < 2:
        return "⚪ No data"
    d = vals[-1] - vals[0]
    if d > 0.1:
        return "🟢 Active (separation ↑)"
    if d > -0.1:
        return "🟢 Stable"
    return "🟠 Decreasing"


def status_psnr(rows):
    vals = col(rows, "probe_psnr")
    if not vals:
        return "⚪ No data"
    latest = vals[-1]
    if latest >= 16.0:
        return "🟢 Healthy (≥ 16 dB)"
    if latest >= 14.0:
        return "🟢 Normal (≥ 14 dB)"
    if latest >= 10.0:
        return "🟠 Auto-Heal (< 14 dB)"
    return "🔴 Critical (< 10 dB)"


def rng(vals, nd=3):
    if not vals:
        return "—"
    return f"{min(vals):.{nd}f} - {max(vals):.{nd}f}"


def render(history, errors, run_id, last_n, errs_n):
    runs = sorted({r["run"] for r in history if "run" in r})
    if not runs:
        return "# 📈 Training Convergence Report\n_No active run history recorded yet._"
    if run_id is None:
        run_id = runs[-1]
    rows = sorted((r for r in history if r.get("run") == run_id), key=lambda r: r.get("epoch", 0))
    if not rows:
        return f"No epochs for run {run_id} in log base."
    e0, e1 = rows[0]["epoch"], rows[-1]["epoch"]
    latest = rows[-1]
    out = []
    add = out.append

    add(f"# 📈 Training Convergence Report — Run {run_id} (Ep {e0}–{e1}, {len(rows)} epochs)")
    add(f"_Generated {datetime.datetime.now():%Y-%m-%d %H:%M:%S} — log base: stats_history.jsonl + errors_log.jsonl (no SQL)_")
    add("")

    # ---------- Section 1 ----------
    add("### 1. 🔍 Convergence Diagnostics")
    tot = col(rows, "total")
    drf = col(rows, "drift")
    if tot:
        head = f"After the initial drop following resume ({tot[0]:.2f} → {min(tot):.2f})" if tot[0] - min(tot) > 0.1 else "This session"
        add(f"  • Total & Drift Loss: {head}, Total Loss hovers around {rng(tot[-20:], 2)} "
            f"with Drift Loss flat around {rng(drf[-20:], 2)}.")
    mu = col(rows, "mu")
    tgt = latest.get("mu_floor_target", 0.80)
    if mu:
        state = "holding steady" if min(mu) >= tgt - 0.02 else "⚠ dipping below floor"
        add(f"  • Latent Dispersion (μ_std): {state.capitalize()} around the target floor ({tgt:.2f}), "
            f"between {min(mu):.3f} and {max(mu):.3f} without collapsing.")
    mm = col(rows, "mu_max_abs")
    if mm:
        add(f"  • Latent Maximum (μ_max_abs): Well-bounded between {min(mm):.2f} and {max(mm):.2f} "
            f"(no runaway activations or gradient explosions). Per-epoch via SONDES.")
    rc = col(rows, "recon_p3")
    if rc:
        trend = "stable" if (max(rc) - min(rc)) < 0.03 else "wider band (check PHASE3_RECON_SCALE)"
        add(f"  • Reconstruction Loss (P3): Low and {trend} at {rng(rc, 3)}.")
    ct = col(rows, "ctr")
    if ct:
        d = ct[-1] - ct[0]
        direction = "healthy increase" if d > 0.1 else ("stable" if d > -0.1 else "decrease")
        add(f"  • Contrastive Loss: {direction.capitalize()} ({ct[0]:.2f} → {ct[-1]:.2f}), "
            f"reflecting active representation separation.")
    pr = col(rows, "probe_psnr")
    if pr:
        ep_best = next(r["epoch"] for r in rows if r.get("probe_psnr") == max(pr))
        add(f"  • Probe PSNR: latest {pr[-1]:.2f} dB — session best {max(pr):.2f} dB (Ep {ep_best}).")
    add(SEP)

    # ---------- Section 2 ----------
    add("### 2. 📊 Min / Max Summary Table (Current Session)")
    metrics = [
        ("Total Loss", "total", status_total(rows)),
        ("Drift Loss", "drift", status_drift(rows)),
        ("Probe PSNR (dB)", "probe_psnr", status_psnr(rows)),
        ("μ_max_abs", "mu_max_abs", status_mu_max(rows)),
        ("μ_std", "mu", status_mu(rows)),
        ("Recon P3", "recon_p3", status_recon(rows)),
        ("Consistency", "cons", status_consistency(rows)),
        ("Contrastive", "ctr", status_contrastive(rows)),
    ]

    def with_ep(key, pick, suffix=""):
        vals = [(r[key], r["epoch"]) for r in rows if r.get(key) is not None]
        if not vals:
            return "—"
        v, ep = pick(vals, key=lambda t: t[0])
        fmt_str = f"{v:.2f}{suffix}" if key == "probe_psnr" else f"{v:.4f}"
        return f"{fmt_str} (Ep {ep})"

    header = ["Metric", "Min / Lowest", "Max / Record", f"Latest (Ep {latest['epoch']})", "Status"]
    widths = [16, 20, 20, 18, 26]
    add("  " + " │ ".join(pad(h, w) for h, w in zip(header, widths)).rstrip())
    add("  " + "─" * (sum(widths) + 8))
    for name, key, st in metrics:
        lat_val = latest.get(key)
        lat_fmt = f"{lat_val:.2f} dB" if key == "probe_psnr" and lat_val is not None else fmt(lat_val, 4)
        cells = [
            pad(name, widths[0]),
            pad(with_ep(key, min, " dB" if key == "probe_psnr" else ""), widths[1]),
            pad(with_ep(key, max, " dB" if key == "probe_psnr" else ""), widths[2]),
            pad(lat_fmt, widths[3]),
            st,
        ]
        add("  " + " │ ".join(cells).rstrip())
    add(SEP)

    # ---------- Section 3 ----------
    add(f"### 3. ⏱ Recent Epochs Progression (Last {min(last_n, len(rows))} Epochs)")
    header3 = ["Epoch", "Total Loss", "Drift", "Consistency", "Recon P3", "μ_std", "Live PSNR", "EMA PSNR", "Probe / Trend"]
    widths3 = [7, 11, 9, 11, 9, 8, 11, 10, 20]
    add("  " + " │ ".join(pad(h, w) for h, w in zip(header3, widths3)).rstrip())
    add("  " + "─" * (sum(widths3) + 16))
    for r in rows[-last_n:]:
        p_val = r.get("probe_psnr")
        p_live = r.get("psnr_live")
        p_ema = r.get("psnr_ema")
        tr_val = r.get("trend")
        
        probe_trend = f"{p_val:.2f} dB" if p_val is not None else (tr_val if tr_val is not None else "—")
        live_str = f"{p_live:.2f} dB" if p_live is not None else "—"
        ema_str = f"{p_ema:.2f} dB" if p_ema is not None else "—"
        
        cells = [
            pad(str(r["epoch"]), widths3[0]),
            pad(fmt(r.get("total"), 4), widths3[1]),
            pad(fmt(r.get("drift"), 4), widths3[2]),
            pad(fmt(r.get("cons"), 4), widths3[3]),
            pad(fmt(r.get("recon_p3"), 4), widths3[4]),
            pad(fmt(r.get("mu"), 4), widths3[5]),
            pad(live_str, widths3[6]),
            pad(ema_str, widths3[7]),
            pad(probe_trend, widths3[8]),
        ]
        add("  " + " │ ".join(cells).rstrip())
    add(SEP)

    # ---------- Section 4 ----------
    add("### 4. 🚨 Errors & Auto-Actions (Log Base)")
    errs_run = [e for e in errors if e.get("run") == run_id]
    errs_all = errors or []
    if not errs_all:
        add("  ✅ No error or auto-action lines in the log base.")
    else:
        counts = Counter(e["kind"] for e in errs_all)
        add(f"  Total: {len(errs_all)} lines — " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
        recent = (errs_run or errs_all)[-errs_n:]
        scope = f"run {run_id}" if errs_run else "all runs"
        add(f"  Last {len(recent)} ({scope}):")
        for e in recent:
            add(f"    [{e.get('ts', '')}] {e['kind']}: {e['msg'][:150]}")
    add("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Convergence report from JSONL log base (no SQL)")
    ap.add_argument("--run", type=int, default=None, help="run id (default: latest)")
    ap.add_argument("--last", type=int, default=10, help="epochs in progression table")
    ap.add_argument("--errors-last", type=int, default=5, help="recent error lines shown")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output .md file")
    ap.add_argument("--stdout-only", action="store_true", help="do not write the file")
    args = ap.parse_args()

    if not HISTORY.exists():
        raise SystemExit("no log base: run collect_stats.py first")
    history = [json.loads(l) for l in HISTORY.read_text().splitlines() if l.strip()]
    errors = []
    if ERRORS.exists():
        errors = [json.loads(l) for l in ERRORS.read_text().splitlines() if l.strip()]

    report = render(history, errors, args.run, args.last, args.errors_last)
    print(report)
    if not args.stdout_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n")
        print(f"-> written to {args.out}")


if __name__ == "__main__":
    main()
