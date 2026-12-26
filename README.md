![network-intrusion-ml, by Hosam Dyab](docs/banner.webp)

# network-intrusion-ml

[![CI](https://github.com/HosamDyab/network-intrusion-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/HosamDyab/network-intrusion-ml/actions/workflows/ci.yml)

Detects network attacks on the NSL-KDD benchmark with two models: a classifier for attacks it has seen, and an anomaly detector that only knows normal traffic. The question behind it: what happens when an attack appears that was not in the training data?

![network-intrusion-ml running in a terminal](docs/screenshot.webp)

## Install and run

```bash
git clone https://github.com/HosamDyab/network-intrusion-ml && cd network-intrusion-ml
pip install .
network-intrusion-ml          # fetches the data, trains, evaluates
```

```text
              recall  unseen  false alarms  precision
classifier     0.786   0.626         0.036      0.966
anomaly        0.548   0.397         0.011      0.985
hybrid         0.800   0.673         0.038      0.966
```

## How it works

```mermaid
flowchart LR
    C[Connection records] --> E[Encoder<br/>one-hot, log scale]
    E --> G[Gradient boosting<br/>known attacks]
    E --> I[Isolation Forest<br/>trained on normal only]
    G --> T1[Threshold:<br/>1% false alarms]
    I --> T2[Threshold:<br/>1% false alarms]
    T1 --> O[Hybrid: either one]
    T2 --> O
```

## Results

Trained on KDDTrain+ (125,973 connections), tested on KDDTest+ (22,544), which contains 17 attack types that do not occur in the training data.

| Recall by category | Classifier | Anomaly | Hybrid |
|---|---|---|---|
| Denial of service | 92.0% | 68.7% | 92.9% |
| Probing | 93.1% | 77.4% | 97.6% |
| Remote to local | 31.9% | 1.1% | 32.0% |
| User to root | 71.6% | 9.0% | 76.1% |
| **Attack types never seen in training** | 62.6% | 39.7% | **67.3%** |

Overall accuracy of the hybrid is 87.0%. The numbers worth discussing are below that average:

- **Remote-to-local attacks are mostly missed.** Guessing a password looks like a normal login in connection statistics. Finding it needs host logs.
- **False alarms in the test are about 4%, not the 1% budget**, because the test traffic differs from the training traffic. The same drift happens in production.
- **The anomaly detector adds 5 points on unseen attacks** at almost no cost in false alarms.

`--max-false-alarms 0.05` raises recall on unseen attacks to 85.2%, at 10.5% false alarms.

## Limits

NSL-KDD is based on traffic simulated in 1998. It is useful for comparing methods, but a model trained on it should not guard a current network.

## Tests

![Test run of network-intrusion-ml, shortened](docs/tests.webp)

## Development

```bash
pip install -e ".[dev]"
pytest && ruff check .
```

Data: M. Tavallaee, E. Bagheri, W. Lu, A. Ghorbani, *A detailed analysis of the KDD CUP 99 data set*, IEEE CISDA 2009. The tests use generated traffic and need no download.

MIT, see [LICENSE](LICENSE).
