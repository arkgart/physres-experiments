import json
from pathlib import Path

import pandas as pd

from synthetic_dry_run import (
    make_pad_provenance_contract,
    make_synthetic_long_scores,
    run,
)


def _contains_exact_promote(value) -> bool:
    if isinstance(value, dict):
        return any(_contains_exact_promote(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_exact_promote(item) for item in value)
    return value == "PROMOTE"


def test_synthetic_long_table_has_exact_five_fold_coverage():
    scores, outer, inner, summary = make_synthetic_long_scores(55)
    assert len(scores) == 12_000
    assert scores["scheduled_cell_id"].nunique() == 2_400
    assert set(scores["analysis_outer_fold"]) == set(outer)
    assert set(inner) == set(outer)
    counts = scores.groupby("scheduled_cell_id")["analysis_outer_fold"].nunique()
    assert counts.eq(5).all()
    assert scores["pad_model_id"].nunique() == 25
    assert scores["artifact_status"].eq(
        "SYNTHETIC_SOFTWARE_ACCEPTANCE_ONLY__NO_PHYSICAL_EVIDENCE"
    ).all()
    receipts = make_pad_provenance_contract(scores, outer, inner)
    assert len(receipts) == 25
    assert summary["status"].startswith("SYNTHETIC_SOFTWARE_ACCEPTANCE")


def test_synthetic_dry_run_executes_hardened_pipeline(tmp_path: Path):
    result = run(tmp_path, seed=77, bootstraps=12)
    assert result["verdict"] in {
        "SYNTHETIC_PIPELINE_PASS",
        "SYNTHETIC_PIPELINE_FAIL",
    }
    assert result["verdict"] != "PROMOTE"
    for artifact_path in result["paths"].values():
        assert Path(artifact_path).is_file()

    report = json.loads(Path(result["paths"]["analysis"]).read_text(encoding="utf-8"))
    analysis = report["analysis"]
    assert not _contains_exact_promote(report)
    assert analysis["schedule_contract_audit"]["schedule_artifact"]["verified"] is True
    assert analysis["schedule_contract_audit"]["expected_cell_count"] == 2_400
    assert analysis["pad_provenance_audit"]["verified"] is True
    assert analysis["pad_provenance_audit"]["n_models"] == 25
    assert analysis["pad_provenance_audit"]["proves_upstream_training_execution"] is False
    assert result["verdict"] != "PROMOTE"
    score_csv = pd.read_csv(result["paths"]["scores"])
    oof_csv = pd.read_csv(result["paths"]["oof"])
    marker = "SYNTHETIC_SOFTWARE_ACCEPTANCE_ONLY__NO_PHYSICAL_EVIDENCE"
    assert score_csv["artifact_status"].eq(marker).all()
    assert oof_csv["artifact_status"].eq(marker).all()
