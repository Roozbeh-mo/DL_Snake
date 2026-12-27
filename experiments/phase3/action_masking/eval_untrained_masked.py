"""Evaluate untrained agents with and without action masking.

This control shows that action masking alone (no learning) does not play Snake
well: the agent survives slightly longer but still scores near zero.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENTS_DIR.parents[1]
for entry in (str(PROJECT_ROOT), str(EXPERIMENTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from ai.agent import DQNAgent  # noqa: E402
from ai.state_encoder import StateEncoder  # noqa: E402
from config import Settings  # noqa: E402
from phase3_evaluate import evaluate_agent  # noqa: E402


def main() -> int:
    raw = json.loads((PROJECT_ROOT / "data" / "settings.json").read_text(encoding="utf-8"))
    settings = Settings.from_dict(raw)
    settings.validate()
    out_dir = Path(__file__).resolve().parent
    results = {}
    for label, masking in (("untrained_masked", True), ("untrained_unmasked", False)):
        agent = DQNAgent(18, 3, settings.training, device="cpu", seed=2026, action_masking=masking)
        agent.epsilon = 0.0
        summary = evaluate_agent(
            agent, StateEncoder(), settings, episodes=500, seed_start=100000
        )
        # Drop per-episode records to keep the file small.
        summary.pop("per_episode", None)
        summary["model"] = {
            "label": label,
            "action_masking": masking,
            "trained_episodes": 0,
            "encoder": "legacy",
            "epsilon": 0.0,
        }
        results[label] = summary
        s = summary["score"]
        print(
            f"[{label}] mean={s['mean']:.4f} median={s['median']:.2f} max={s['max']} "
            f"steps={summary['steps']['mean']:.1f} causes={summary['death_causes']['broad']} "
            f"fatal_reckless={summary['decision_quality']['fatal_reckless']}",
            flush=True,
        )
    (out_dir / "untrained_masking_eval.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
