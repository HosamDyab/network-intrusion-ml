"""The tests use generated traffic, so CI does not download the dataset."""

import json

import numpy as np
import pytest

from intrusion_ml.cli import main
from intrusion_ml.dataset import FILES, parse
from intrusion_ml.detector import HybridDetector
from intrusion_ml.evaluate import evaluate


def lines(kind, count, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        row = ["0", "tcp", "http", "SF"] + ["0"] * 37
        row[4], row[5] = str(rng.integers(200, 400)), str(rng.integers(2000, 9000))
        row[22] = str(rng.integers(1, 10))
        if kind == "neptune":
            row[3], row[4], row[5], row[22] = "S0", "0", "0", str(rng.integers(200, 400))
        elif kind == "mailbomb":  # not part of the training data
            row[2], row[4], row[22] = "smtp", str(rng.integers(10**7, 10**8)), str(rng.integers(300, 500))
        out.append(",".join([*row, kind, "20"]))
    return out


@pytest.fixture(scope="module")
def detector():
    return HybridDetector(0.02).fit(parse(lines("normal", 1500) + lines("neptune", 500)))


def test_parse():
    data = parse(lines("neptune", 3))
    assert data.numeric.shape == (3, 38)
    assert data.categorical[0].tolist() == ["tcp", "http", "S0"]
    assert data.categories.tolist() == ["dos"] * 3 and data.is_attack.all()


def test_known_attack_is_found(detector):
    assert detector.predict(parse(lines("neptune", 100, 1)))["classifier"].mean() == 1


def test_unseen_attack_looks_more_anomalous_than_normal_traffic(detector):
    attack = detector.scores(parse(lines("mailbomb", 100, 1)))["anomaly"]
    normal = detector.scores(parse(lines("normal", 100, 1)))["anomaly"]
    assert np.median(attack) > np.quantile(normal, 0.8)


def test_false_alarms_stay_near_the_budget(detector):
    assert detector.predict(parse(lines("normal", 1000, 9)))["hybrid"].mean() < 0.08


def test_unknown_category_values_are_tolerated(detector):
    row = lines("normal", 1)[0].replace("http", "brand_new_service")
    assert len(detector.predict(parse([row]))["hybrid"]) == 1


def test_evaluate():
    data = parse(lines("normal", 2) + lines("neptune", 1) + lines("mailbomb", 1))
    result = evaluate(np.array([True, False, True, False]), data, {"normal", "neptune"})
    assert result["recall"] == 0.5 and result["false_alarm_rate"] == 0.5
    assert result["recall_unseen_attacks"] == 0 and result["recall_by_category"]["probe"] is None


def test_cli(tmp_path, capsys):
    (tmp_path / FILES["train"]).write_text("\n".join(lines("normal", 300) + lines("neptune", 100)))
    (tmp_path / FILES["test"]).write_text("\n".join(
        lines("normal", 50, 2) + lines("neptune", 50, 2) + lines("mailbomb", 5, 2)))
    out = tmp_path / "metrics.json"
    assert main(["--data", str(tmp_path), "--output", str(out)]) == 0
    assert set(json.loads(out.read_text())) == {"classifier", "anomaly", "hybrid"}
