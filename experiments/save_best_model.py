"""Copy the best Phase-2 model to models/optimized/ without touching the baseline."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "experiments" / "runs"
RESULTS_DIR = ROOT / "experiments" / "results"
OUT_DIR = ROOT / "models" / "optimized"

BASELINE_MODEL = ROOT / "models" / "dqn_model.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    baseline_eval = json.loads((RESULTS_DIR / "baseline_eval.json").read_text(encoding="utf-8"))
    candidates: List[Dict[str, Any]] = [
        {
            "name": "baseline",
            "model_path": BASELINE_MODEL,
            "eval": baseline_eval,
            "train_seed": None,
            "overrides": {},
            "train_seconds": None,
            "description": "Stored project baseline model (unchanged)",
        }
    ]
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        eval_path = run_dir / "eval.json"
        config_path = run_dir / "config.json"
        summary_path = run_dir / "summary.json"
        model_path = run_dir / "models" / "dqn_model.pt"
        if not (eval_path.exists() and config_path.exists() and model_path.exists()):
            continue
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.exists()
            else {}
        )
        candidates.append(
            {
                "name": run_dir.name,
                "model_path": model_path,
                "eval": eval_data,
                "train_seed": config.get("seed"),
                "overrides": config.get("overrides", {}),
                "train_seconds": summary.get("train_seconds"),
                "description": config.get("description", ""),
                "checkpoint_path": run_dir / "models" / "checkpoints" / "dqn_checkpoint.pt",
            }
        )
    ranked = sorted(candidates, key=lambda c: c["eval"]["score"]["mean"], reverse=True)
    best = ranked[0]
    print("ranking by 500-episode greedy mean score:")
    for c in ranked:
        print(f"  {c['name']:28s} mean={c['eval']['score']['mean']:.2f}")

    if best["name"] == "baseline":
        print("baseline is still the best; nothing copied.")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_model = OUT_DIR / "dqn_model_stage2_best.pt"
    shutil.copy2(best["model_path"], out_model)
    meta: Dict[str, Any] = {
        "stage": "AI Performance Optimization (Phase 2)",
        "selected_by": "highest mean score on 500 fixed greedy episodes (epsilon=0), seeds 100000..100499",
        "source_run": best["name"],
        "source_model": str(best["model_path"].relative_to(ROOT)),
        "saved_model": str(out_model.relative_to(ROOT)),
        "train_seed": best["train_seed"],
        "overrides": best["overrides"],
        "description": best["description"],
        "eval_conditions": best["eval"].get("eval_conditions"),
        "score": best["eval"]["score"],
        "steps": best["eval"]["steps"],
        "death_causes": {
            "broad": best["eval"]["death_causes"]["broad"],
            "broad_pct": best["eval"]["death_causes"]["broad_pct"],
            "detailed": best["eval"]["death_causes"]["detailed"],
        },
        "decision_quality": best["eval"]["decision_quality"],
        "reward": best["eval"]["reward"],
        "baseline_model_sha256": sha256(BASELINE_MODEL),
        "saved_model_sha256": sha256(out_model),
        "baseline_untouched": True,
    }
    checkpoint_path = best.get("checkpoint_path")
    if checkpoint_path and Path(checkpoint_path).exists():
        out_ckpt = OUT_DIR / "dqn_checkpoint_stage2_best.pt"
        shutil.copy2(checkpoint_path, out_ckpt)
        meta["saved_checkpoint"] = str(out_ckpt.relative_to(ROOT))
        meta["saved_checkpoint_sha256"] = sha256(out_ckpt)
    (OUT_DIR / "STAGE2_BEST_MODEL.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"copied best model ({best['name']}) to {out_model}")
    print(f"baseline sha256={meta['baseline_model_sha256']}")
    print(f"best sha256={meta['saved_model_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
