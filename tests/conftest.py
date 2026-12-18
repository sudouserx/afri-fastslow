import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)


def write_mock_config(tmp_path, n_boot=300):
    """The real experiment config, pointed at the synthetic fixtures."""
    with open(os.path.join(ROOT, "configs", "experiment.yaml")) as f:
        raw = yaml.safe_load(f)
    raw["dataset"] = {"name": "fixture", "local_path": os.path.join(FIX, "afrimgsm")}
    raw["flores"] = {**raw["flores"], "local_path": os.path.join(FIX, "flores"), "n": 10}
    raw["models_file"] = os.path.join(ROOT, "configs", "models.yaml")
    raw["results_dir"] = str(tmp_path / "results")
    raw["analysis"]["n_boot"] = n_boot
    path = tmp_path / "experiment.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    return str(path)


@pytest.fixture
def mock_config(tmp_path):
    return write_mock_config(tmp_path)
