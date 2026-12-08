from collections import Counter
from pathlib import Path

import yaml

from ova.finetune.plan import FEATURES, NEW_FEATURES, plan_cells

ROOT = Path(__file__).resolve().parents[2]


def test_new_features_exist_and_quote_no_live_line():
    assert set(NEW_FEATURES) == {"car_state", "trip_calls", "remember_honest", "no_invented_targets", "fresh_reply"}
    scen = yaml.safe_load((ROOT / "scenarios" / "live-dev.yaml").read_text(encoding="utf-8"))["scenarios"]
    live = [t["user"].casefold() for s in scen for t in s["turns"]]
    for f in NEW_FEATURES:
        assert not any(line.strip(" .?!") in FEATURES[f].casefold() for line in live if len(line) > 12)


def test_plan_cells_weights_raise_a_feature_share():
    cells = plan_cells(600, 3, weights={f: 3 for f in NEW_FEATURES})
    counts = Counter(f for c in cells for f in c.features)
    new = sum(counts[f] for f in NEW_FEATURES) / len(NEW_FEATURES)
    old = sum(counts[f] for f in FEATURES if f not in NEW_FEATURES) / (len(FEATURES) - len(NEW_FEATURES))
    assert new > 2 * old


def test_plan_cells_without_weights_is_unchanged():
    # the unweighted path is the default path (adding features changes the plan itself; that is expected)
    assert plan_cells(50, 7) == plan_cells(50, 7, weights=None)


def test_scenario_files_include_live_dev():
    from ova.finetune.__main__ import SCENARIO_FILES

    assert Path("scenarios/live-dev.yaml") in SCENARIO_FILES


def test_parse_weights():
    from ova.finetune.__main__ import parse_weights

    assert parse_weights(None) is None
    assert parse_weights("new=3") == dict.fromkeys(NEW_FEATURES, 3)
    assert parse_weights("status=2,car_state=4") == {"status": 2, "car_state": 4}
