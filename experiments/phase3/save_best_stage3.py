"""Select and save the best Phase 3 model without touching earlier models."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "experiments" / "phase3"
OUT_DIR = ROOT / "models" / "optimized"
BASELINE_FILES = [
    ROOT / "models" / "dqn_model.pt",
    ROOT / "models" / "checkpoints" / "dqn_checkpoint.pt",
]
STAGE2_FILES = [
    OUT_DIR / "dqn_model_stage2_best.pt",
    OUT_DIR / "dqn_checkpoint_stage2_best.pt",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot(paths: List[Path]) -> Dict[str, str]:
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths if p.exists()}


def main() -> int:
    comparison = json.loads((P3 / "results" / "comparison.json").read_text(encoding="utf-8"))
    before_baseline = _snapshot(BASELINE_FILES)
    before_stage2 = _snapshot(STAGE2_FILES)

    candidates: List[Dict[str, Any]] = []
    for row in comparison["rows"]:
        if row["stage"] != "round1":
            continue
        name = row["name"]
        model = P3 / "models" / f"{name}.pt"
        checkpoint = P3 / "models" / f"{name}_checkpoint.pt"
        if not model.exists():
            continue
        candidates.append({"row": row, "model": model, "checkpoint": checkpoint})

    if not candidates:
        raise SystemExit("no Phase 3 round-1 candidates found")

    # Rank by mean score, then lower std, then fewer self-collision deaths.
    def key(c: Dict[str, Any]):
        row = c["row"]
        return (
            row["eval"]["score"]["mean"],
            -row["eval"]["score"]["std"],
            -row["eval"]["death_causes"]["broad_pct"].get("self_collision", 0.0),
        )

    ranked = sorted(candidates, key=key, reverse=True)
    print("Phase 3 ranking (mean, std, self-collision %):")
    for c in ranked:
        r = c["row"]
        print(
            f"  {r['name']:28s} mean={r['eval']['score']['mean']:.2f} "
            f"std={r['eval']['score']['std']:.2f} "
            f"self={r['eval']['death_causes']['broad_pct'].get('self_collision', 0.0):.1f}%"
        )
    best = ranked[0]
    row = best["row"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_model = OUT_DIR / "dqn_model_stage3_best.pt"
    out_ckpt = OUT_DIR / "dqn_checkpoint_stage3_best.pt"
    shutil.copy2(best["model"], out_model)
    if best["checkpoint"].exists():
        shutil.copy2(best["checkpoint"], out_ckpt)

    meta: Dict[str, Any] = {
        "stage": "Intelligent Decision Making & Self-Collision Reduction (Phase 3)",
        "selected_by": "highest mean score on 500 fixed greedy episodes; tie-break lower std and self-collision share",
        "source_run": row["name"],
        "source_group": best["model"].parent.parent.name,
        "source_model": str(best["model"].relative_to(ROOT)),
        "saved_model": str(out_model.relative_to(ROOT)),
        "config": row["config"],
        "description": row["description"],
        "train_seconds": row["train_seconds"],
        "score": row["eval"]["score"],
        "score_ci95": row["eval"]["score_ci95"],
        "steps": row["eval"]["steps"],
        "death_causes": {
            "broad": row["eval"]["death_causes"]["broad"],
            "broad_pct": row["eval"]["death_causes"]["broad_pct"],
        },
        "decision_quality": row["eval"]["decision_quality"],
        "vs_baseline": row["vs_baseline"],
        "vs_stage2_best": row["vs_stage2_best"],
        "saved_model_sha256": sha256(out_model),
        "baseline_untouched": before_baseline == _snapshot(BASELINE_FILES),
        "stage2_untouched": before_stage2 == _snapshot(STAGE2_FILES),
        "baseline_hashes": before_baseline,
        "stage2_hashes": before_stage2,
    }
    if out_ckpt.exists():
        meta["saved_checkpoint"] = str(out_ckpt.relative_to(ROOT))
        meta["saved_checkpoint_sha256"] = sha256(out_ckpt)
    (OUT_DIR / "STAGE3_BEST_MODEL.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if not (meta["baseline_untouched"] and meta["stage2_untouched"]):
        raise SystemExit("ERROR: earlier model files changed!")
    print(f"copied best model ({row['name']}) to {out_model}")
    print(f"baseline untouched={meta['baseline_untouched']} stage2 untouched={meta['stage2_untouched']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
