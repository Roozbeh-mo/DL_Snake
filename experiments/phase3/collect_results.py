"""Collect Phase 3 evaluation results, compute 95% CIs, and draw charts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "experiments" / "phase3"
RESULTS = P3 / "results"
BASELINE_EVAL = ROOT / "experiments" / "results" / "baseline_eval.json"
STAGE2_EVAL = ROOT / "experiments" / "runs" / "exp_gamma_099" / "eval.json"
VALIDATION_NAMES = {"val_control_gamma099_seed2027", "val_state_enhanced_seed2027", "val_action_masking_seed2027"}


def _load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def ci95(mean: float, std: float, n: int) -> Dict[str, float]:
    se = std / math.sqrt(n) if n > 0 else 0.0
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "se": round(se, 4),
        "ci95_low": round(mean - 1.96 * se, 4),
        "ci95_high": round(mean + 1.96 * se, 4),
    }


def diff_ci(a: Dict[str, Any], b: Dict[str, Any], n_a: int = 500, n_b: int = 500) -> Dict[str, float]:
    diff = a["mean"] - b["mean"]
    se = math.sqrt(a["std"] ** 2 / n_a + b["std"] ** 2 / n_b)
    return {
        "diff": round(diff, 4),
        "se": round(se, 4),
        "ci95_low": round(diff - 1.96 * se, 4),
        "ci95_high": round(diff + 1.96 * se, 4),
    }


def _row(name: str, label: str, eval_data: Dict[str, Any], config: Dict[str, Any], summary: Dict[str, Any] | None, stage: str) -> Dict[str, Any]:
    s = eval_data["score"]
    n = int(eval_data.get("episodes", 500))
    return {
        "name": name,
        "label": label,
        "stage": stage,
        "description": config.get("description", ""),
        "config": {
            "seed": config.get("seed"),
            "episodes": config.get("episodes"),
            "gamma": config.get("gamma"),
            "encoder": config.get("encoder", "legacy"),
            "action_masking": config.get("action_masking", False),
            "reward_override": config.get("reward_override", {}),
            "trap_penalty": config.get("trap_penalty", 0.0),
            "threads": config.get("threads"),
        },
        "train_seconds": (summary or {}).get("train_seconds"),
        "eval": {
            "episodes": n,
            "score": s,
            "score_ci95": ci95(s["mean"], s["std"], n),
            "steps": eval_data["steps"],
            "death_causes": eval_data["death_causes"],
            "decision_quality": eval_data["decision_quality"],
            "loop_and_stuck": eval_data["loop_and_stuck"],
            "reward": eval_data["reward"],
        },
        "per_episode_scores": [r["score"] for r in eval_data.get("per_episode", [])],
    }


def _discover_runs() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for group_dir in sorted(P3.iterdir()):
        runs_dir = group_dir / "runs"
        if not runs_dir.is_dir():
            continue
        for run_dir in sorted(runs_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            config = _load(run_dir / "config.json")
            eval_data = _load(run_dir / "eval.json")
            if config is None or eval_data is None:
                continue
            summary = _load(run_dir / "summary.json")
            stage = "validation" if run_dir.name in VALIDATION_NAMES or run_dir.name.startswith("val_") else "round1"
            rows.append(_row(run_dir.name, run_dir.name, eval_data, config, summary, stage))
    return rows


def _charts(rows: List[Dict[str, Any]], control: Dict[str, Any] | None, baseline: Dict[str, Any], stage2: Dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    charts_dir = RESULTS / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    order = [r for r in rows if r["name"] not in ("untrained_masked", "untrained_unmasked")]
    means = [r["eval"]["score"]["mean"] for r in order]
    lows = [r["eval"]["score"]["mean"] - r["eval"]["score_ci95"]["ci95_low"] for r in order]
    highs = [r["eval"]["score_ci95"]["ci95_high"] - r["eval"]["score"]["mean"] for r in order]
    names = [r["name"] for r in order]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    colors = ["#7f7f7f" if r["stage"] == "baseline" else "#1f77b4" if r["stage"] == "stage2" else "#2ca02c" if r["stage"] == "round1" else "#ff7f0e" for r in order]
    ax.bar(range(len(order)), means, yerr=[lows, highs], capsize=4, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Mean score (500 greedy episodes)")
    ax.set_title("Phase 3 experiments: mean score with 95% CI")
    ax.grid(axis="y", alpha=0.3)
    for i, m in enumerate(means):
        ax.text(i, m + 0.5, f"{m:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(charts_dir / "mean_scores_ci95.png", dpi=140)
    plt.close(fig)

    # Death causes stacked bars
    causes = ["self_collision", "wall", "timeout_no_food", "win", "other"]
    labels = ["Self collision", "Wall", "Timeout", "Win", "Other"]
    colors_c = ["#d62728", "#ff7f0e", "#9467bd", "#2ca02c", "#7f7f7f"]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    bottom = np.zeros(len(order))
    for cause, label, color in zip(causes, labels, colors_c):
        vals = np.array([r["eval"]["death_causes"]["broad_pct"].get(cause, 0.0) for r in order])
        if vals.sum() == 0:
            continue
        ax.bar(range(len(order)), vals, bottom=bottom, label=label, color=color)
        bottom += vals
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Share of episodes (%)")
    ax.set_title("Phase 3: termination causes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(charts_dir / "death_causes.png", dpi=140)
    plt.close(fig)

    # Score distribution box plot
    data = [r["per_episode_scores"] for r in order if r["per_episode_scores"]]
    if data:
        fig, ax = plt.subplots(figsize=(12, 5.5))
        ax.boxplot(data, labels=[r["name"] for r in order if r["per_episode_scores"]])
        ax.set_xticklabels([r["name"] for r in order if r["per_episode_scores"]], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Score per episode")
        ax.set_title("Phase 3: score distribution on 500 fixed seeds")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(charts_dir / "score_distribution.png", dpi=140)
        plt.close(fig)


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    baseline_eval = _load(BASELINE_EVAL)
    stage2_eval = _load(STAGE2_EVAL)
    if baseline_eval is None or stage2_eval is None:
        raise SystemExit("baseline or stage2 eval not found")
    baseline_row = _row("baseline", "Baseline (models/dqn_model.pt)", baseline_eval, {"description": "Stored project baseline (unchanged)"}, None, "baseline")
    stage2_row = _row("stage2_best", "Stage 2 best (gamma 0.99)", stage2_eval, {"seed": 2026, "episodes": 1500, "gamma": 0.99}, None, "stage2")
    rows: List[Dict[str, Any]] = [baseline_row, stage2_row]
    rows.extend(_discover_runs())
    untrained = _load(P3 / "action_masking" / "untrained_masking_eval.json")
    if untrained:
        for key, label in (("untrained_masked", "Untrained agent + action masking (no learning)"), ("untrained_unmasked", "Untrained agent (no learning)")):
            if key in untrained:
                rows.append(_row(key, label, untrained[key], {"description": "Untrained control"}, None, "control"))

    control = next((r for r in rows if r["name"] == "control_gamma099"), None)
    for row in rows:
        s = row["eval"]["score"]
        row["vs_baseline"] = diff_ci(s, baseline_row["eval"]["score"])
        row["vs_stage2_best"] = diff_ci(s, stage2_row["eval"]["score"])
        row["vs_control"] = None if row is control else diff_ci(s, control["eval"]["score"]) if control else None

    comparison = {"evaluation": {"episodes": 500, "seed_start": 100000, "epsilon": 0.0}, "rows": rows}
    (RESULTS / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "| Model | Config change | Mean | 95% CI | Median | Std | Min | Max | Δ vs Baseline | Δ vs Stage2 | Self % | Wall % | Timeout % | Fatal reckless | Train s |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        s = row["eval"]["score"]
        ci = row["eval"]["score_ci95"]
        pct = row["eval"]["death_causes"]["broad_pct"]
        r = row["eval"]["decision_quality"]
        c = row["config"]
        parts = []
        if c.get("encoder", "legacy") != "legacy":
            parts.append(f"encoder={c['encoder']}")
        if c.get("action_masking"):
            parts.append("masking=True")
        for k, v in (c.get("reward_override") or {}).items():
            parts.append(f"{k}={v}")
        if c.get("trap_penalty"):
            parts.append(f"trap_penalty={c['trap_penalty']}")
        change = ", ".join(parts) if parts else "—"
        vb = row["vs_baseline"]["diff"]
        vs2 = row["vs_stage2_best"]["diff"]
        minutes = f"{row['train_seconds']:.0f}" if row["train_seconds"] else "—"
        lines.append(
            f"| {row['name']} | {change} | {s['mean']:.2f} | {ci['ci95_low']:.2f}..{ci['ci95_high']:.2f} | "
            f"{s['median']:.1f} | {s['std']:.2f} | {s['min']} | {s['max']} | {vb:+.2f} | {vs2:+.2f} | "
            f"{pct.get('self_collision', 0.0):.1f} | {pct.get('wall', 0.0):.1f} | {pct.get('timeout_no_food', 0.0):.1f} | "
            f"{r['fatal_reckless']} ({100 * r['fatal_reckless_share']:.1f}%) | {minutes} |"
        )
    (RESULTS / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    _charts(rows, control, baseline_row, stage2_row)
    print(f"\nwrote {RESULTS / 'comparison.json'}, comparison_table.md and charts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
