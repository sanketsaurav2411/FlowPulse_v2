"""Data validation and artifact consistency tests (runs offline on saved artifacts)."""
import csv
import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROWS = 66_935_021


def test_dataset_config_verified():
    cfg_path = REPO_ROOT / "configs" / "dataset_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["reported_rows"] == EXPECTED_ROWS
    assert cfg["actual_row_count"] == EXPECTED_ROWS
    assert cfg["reported_attributes"] == 55
    assert cfg["verified_benign_rows"] + cfg["verified_attack_rows"] == EXPECTED_ROWS
    assert cfg["verified_attack_labels_total"] == 32


def test_restored_dataset_validation_artifacts():
    val_json = REPO_ROOT / "results" / "dataset_validation" / "final_dataset_validation.json"
    part_csv = REPO_ROOT / "results" / "dataset_validation" / "parquet_partition_summary.csv"
    assert val_json.is_file(), f"Missing {val_json}"
    assert part_csv.is_file(), f"Missing {part_csv}"

    val = json.loads(val_json.read_text(encoding="utf-8"))
    assert val["data_rows_scanned"] == EXPECTED_ROWS
    assert val["csv_header_columns"] == 55
    assert val["same_column_order_as_parquet_reference"] is True
    assert val["rows_with_wrong_field_count"] == 0
    assert val["scan_completed"] is True

    with part_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 67
    assert sum(int(r["rows"]) for r in rows) == EXPECTED_ROWS
    assert sum(1 for r in rows if r["schema_matches_first"] == "True") == 14
    assert sum(1 for r in rows if r["schema_matches_first"] == "False") == 53


def test_category_counts_csv_equals_parquet():
    cat_csv = REPO_ROOT / "results" / "tables" / "baseline_category_counts_20261028T081359Z.csv"
    assert cat_csv.is_file()
    counts = defaultdict(lambda: {"CSV": 0, "Parquet": 0})
    with cat_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["column"] in ("Label", "Attack"):
                counts[(r["column"], r["value"])][r["storage_format"]] = int(r["count"])
    attack_keys = [k for k in counts if k[0] == "Attack"]
    assert len(attack_keys) == 32
    for key, pair in counts.items():
        assert pair["CSV"] == pair["Parquet"], f"CSV vs Parquet mismatch for {key}: {pair}"
    assert sum(counts[k]["CSV"] for k in attack_keys) == EXPECTED_ROWS
