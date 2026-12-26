"""Train on KDDTrain+, evaluate on KDDTest+ and write the metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import load
from .detector import HybridDetector
from .evaluate import evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="network-intrusion-ml", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder, fetched if missing")
    parser.add_argument("--max-false-alarms", type=float, default=0.01,
                        help="share of normal traffic each detector may flag (default 0.01)")
    parser.add_argument("--output", type=Path, default=Path("metrics.json"))
    args = parser.parse_args(argv)
    if not 0 < args.max_false_alarms < 1:
        parser.error("--max-false-alarms must be between 0 and 1")

    train, test = load("train", args.data), load("test", args.data)
    detector = HybridDetector(args.max_false_alarms).fit(train)
    known = set(train.names)
    metrics = {name: evaluate(flags, test, known) for name, flags in detector.predict(test).items()}
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"{'':<12}{'recall':>8}{'unseen':>8}{'false alarms':>14}{'precision':>11}")
    for name, m in metrics.items():
        print(f"{name:<12}{m['recall']:>8.3f}{m['recall_unseen_attacks']:>8.3f}"
              f"{m['false_alarm_rate']:>14.3f}{m['precision']:>11.3f}")
    return 0
