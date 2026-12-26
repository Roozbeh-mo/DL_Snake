"""Collect Phase-2 evaluation results into one comparison table (JSON + Markdown)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
RUNS_DIR = ROOT / "experiments" / "runs"


def _load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _significance(a: Dict[str, Any], b: Dict[str, Any], n_a: int = 500, n_b: int = 500) -> Dict[str, float]:
    diff = a["mean"] - b["mean"]
    se = math.sqrt(a["std"] ** 2 / n_a + b["std"] ** 2 / n_b)
    z = diff / se if se > 0 else 0.0
    return {
        "diff": round(diff, 4),
        "se": round(se, 4),
        "z": round(z, 2),
        "ci95_low": round(diff - 1.96 * se, 4),
        "ci95_high": round(diff + 1.96 * se, 4),
    }


def _row(name: str, label: str, config: Dict[str, Any], eval_data: Dict[str, Any], train: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    s = eval_data["score"]
    return {
        "name": name,
        "label": label,
        "description": config.get("description", ""),
        "overrides": config.get("overrides", {}),
        "train_seed": config.get("seed"),
        "episodes_trained": config.get("episodes"),
        "train_seconds": train.get("train_seconds") if train else None,
        "training_summary": train.get("training_summary") if train else None,
        "eval": {
            "score": s,
            "steps": eval_data["steps"],
            "death_causes": eval_data["death_causes"],
            "decision_quality": eval_data["decision_quality"],
            "loop_and_stuck": eval_data["loop_and_stuck"],
            "reward": eval_data["reward"],
            "model": eval_data["model"],
            "elapsed_seconds": eval_data.get("elapsed_seconds"),
        },
    }


def main() -> int:
    baseline = _load(RESULTS_DIR / "baseline_eval.json")
    if baseline is None:
        raise SystemExit("run experiments/evaluate.py for the baseline first")
    rows: List[Dict[str, Any]] = [
        _row("baseline", "Baseline (models/dqn_model.pt, 1500 ep, original run)", {"description": "Stored project baseline model (unchanged)"}, baseline, None)
    ]

    run_names = [
        "control_repro",
        "exp_gamma_099",
        "exp_eps_decay_0997",
        "exp_batch_128",
        "exp_repeat_penalty_050",
        "exp_neurons_256",
        "val_control_seed2027",
        "val_gamma_099_seed2027",
    ]
    for name in run_names:
        config = _load(RUNS_DIR / name / "config.json")
        eval_data = _load(RUNS_DIR / name / "eval.json")
        summary = _load(RUNS_DIR / name / "summary.json")
        if config is None or eval_data is None or summary is None:
            continue
        rows.append(_row(name, name, config, eval_data, summary))

    control = next((r for r in rows if r["name"] == "control_repro"), None)
    for row in rows:
        row["vs_baseline"] = _significance(row["eval"]["score"], baseline["score"])
        if control is not None and row is not control:
            row["vs_control"] = _significance(row["eval"]["score"], control["eval"]["score"])
        else:
            row["vs_control"] = None

    comparison = {
        "evaluation_conditions": baseline.get("eval_conditions") or baseline.get("settings") or "see experiments/evaluate.py",
        "rows": rows,
    }
    out_json = RESULTS_DIR / "comparison.json"
    out_json.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown summary table
    lines = []
    header = "| Model | Train config change | Mean | Median | Std | Min | Max | Δ vs Baseline | Δ vs Control | Self-death % | Wall % | Timeout % | Reckless fatal % |"
    lines.append(header)
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        s = row["eval"]["score"]
        causes = row["eval"]["death_causes"]
        b = causes["broad"]
        pct = causes["broad_pct"]
        r = row["eval"]["decision_quality"]
        change = row["overrides"] or "— (same as baseline)"
        if isinstance(change, dict):
            parts = []
            for sec, vals in change.items():
                for k, v in vals.items():
                    parts.append(f"{sec}.{k}={v}")
            change = ", ".join(parts) if parts else "— (control)"
        vb = row["vs_baseline"]
        vc = row["vs_control"]
        lines.append(
            "| {name} | {change} | {mean:.2f} | {median:.1f} | {std:.2f} | {mn} | {mx} | {db:+.2f} | {dc} | {sd:.1f} | {wd:.1f} | {td:.1f} | {rk:.1f} |".format(
                name=row["name"],
                change=change,
                mean=s["mean"],
                median=s["median"],
                std=s["std"],
                mn=s["min"],
                mx=s["max"],
                db=vb["diff"],
                dc=(f"{vc['diff']:+.2f}" if vc else "—"),
                sd=pct.get("self_collision", 0.0),
                wd=pct.get("wall", 0.0),
                td=pct.get("timeout_no_food", 0.0),
                rk=100.0 * r.get("fatal_reckless_share", 0.0),
            )
        )
    (RESULTS_DIR / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out_json} and {RESULTS_DIR / 'comparison_table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
