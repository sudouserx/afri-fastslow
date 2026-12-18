import os

import pytest
import yaml

from conftest import ROOT
from fastslow.config import load_config


def test_main_config_loads_and_expands():
    cfg = load_config(os.path.join(ROOT, "configs", "experiment.yaml"))
    assert cfg.expand_langs(["@core"]) == ["amh", "orm", "hau", "swa", "yor"]
    assert len(cfg.expand_langs(["@all"])) == 19
    assert set(cfg.expand_langs(["@african_extra"])) | set(cfg.expand_langs(["@core"])) == \
        set(cfg.expand_langs(["@african_all"]))
    # Thinking-off tasks must be parsed as the string "off", not YAML's boolean false.
    modes = {t["mode"] for j in cfg.jobs for t in j.tasks if t["type"] == "generate"}
    assert modes == {"off", "budget"}
    # Every job dependency exists and the graph has no cycles.
    ids = {j.id for j in cfg.jobs}
    order, seen = [], set()

    def visit(jid, stack=()):
        assert jid not in stack, f"cycle at {jid}"
        if jid in seen:
            return
        for d in cfg.job(jid).needs:
            visit(d, stack + (jid,))
        seen.add(jid)
        order.append(jid)

    for j in ids:
        visit(j)


def test_duplicate_outputs_rejected(tmp_path):
    with open(os.path.join(ROOT, "configs", "experiment.yaml")) as f:
        raw = yaml.safe_load(f)
    raw["models_file"] = os.path.join(ROOT, "configs", "models.yaml")
    dup = dict(raw["jobs"][2])
    dup["id"] = "duplicate"
    raw["jobs"].append(dup)
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="written by both"):
        load_config(str(p))
