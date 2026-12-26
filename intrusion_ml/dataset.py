"""NSL-KDD: 41 features per connection, plus the attack name."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt"}
CATEGORICAL = (1, 2, 3)  # protocol, service, flag

CATEGORIES = {
    "dos": "apache2 back land mailbomb neptune pod processtable smurf teardrop udpstorm worm",
    "probe": "ipsweep mscan nmap portsweep saint satan",
    "r2l": "ftp_write guess_passwd httptunnel imap multihop named phf sendmail snmpgetattack snmpguess "
           "spy warezclient warezmaster xlock xsnoop",
    "u2r": "buffer_overflow loadmodule perl ps rootkit sqlattack xterm",
}
ATTACK_CATEGORY = {name: category for category, names in CATEGORIES.items() for name in names.split()}


@dataclass(frozen=True)
class Connections:
    categorical: np.ndarray
    numeric: np.ndarray
    names: np.ndarray

    @property
    def is_attack(self) -> np.ndarray:
        return self.names != "normal"

    @property
    def categories(self) -> np.ndarray:
        return np.array([ATTACK_CATEGORY.get(n, "normal" if n == "normal" else "other") for n in self.names])

    def __len__(self) -> int:
        return len(self.names)

    def select(self, mask: np.ndarray) -> Connections:
        return Connections(self.categorical[mask], self.numeric[mask], self.names[mask])


def parse(lines: list[str]) -> Connections:
    rows = [line.strip().split(",") for line in lines if line.strip()]
    return Connections(
        categorical=np.array([[r[i] for i in CATEGORICAL] for r in rows]),
        numeric=np.array([[float(v) for i, v in enumerate(r[:41]) if i not in CATEGORICAL] for r in rows]),
        names=np.array([r[41] for r in rows]))


def load(split: str, folder: Path = Path("data")) -> Connections:
    path = folder / FILES[split]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + FILES[split].replace("+", "%2B"), path)
    return parse(path.read_text().splitlines())
