import json
from pathlib import Path

import pandas as pd
import pytest

from flatvalue.data import split


def processed_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": pd.array(
                ["2023-12", "2023-11", "2023-12", "2024-01", "2023-11"],
                dtype="string",
            ),
            "city": pd.Categorical(
                ["krakow", "lodz", "gdansk", "krakow", "radom"],
            ),
            "square_meters": [52.0, 40.0, 61.5, 33.0, 70.0],
            "price": [780_000.0, 400_000.0, 900_000.0, 520_000.0, 450_000.0],
        }
    )


def write_train_config(path: Path, start: str, end: str) -> Path:
    path.write_text(
        f'window:\n  train_start: "{start}"\n  train_end: "{end}"\n',
        encoding="utf-8",
    )
    return path


@pytest.fixture
def batches_dir(tmp_path: Path) -> Path:
    out = tmp_path / "batches"
    split.write_batches(processed_frame(), out)
    return out


def test_one_file_per_month(batches_dir: Path) -> None:
    files = sorted(path.name for path in batches_dir.glob("*.parquet"))
    assert files == ["2023-11.parquet", "2023-12.parquet", "2024-01.parquet"]


def test_batch_holds_only_its_month(batches_dir: Path) -> None:
    batch = pd.read_parquet(batches_dir / "2023-12.parquet")
    assert set(batch["month"]) == {"2023-12"}
    assert sorted(batch["city"]) == ["gdansk", "krakow"]


def test_batch_keeps_dtypes(batches_dir: Path) -> None:
    batch = pd.read_parquet(batches_dir / "2023-11.parquet")
    assert batch["city"].dtype == "category"
    assert batch["month"].dtype == "string"


def test_manifest_counts_and_hashes(batches_dir: Path) -> None:
    payload = json.loads((batches_dir / split.MANIFEST_NAME).read_text())
    assert payload["total_rows"] == 5
    assert {month: info["rows"] for month, info in payload["batches"].items()} == {
        "2023-11": 2,
        "2023-12": 2,
        "2024-01": 1,
    }
    info = payload["batches"]["2024-01"]
    assert info["sha256"] == split.file_sha256(batches_dir / info["file"])


def test_manifest_round_trip(batches_dir: Path) -> None:
    manifest = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    assert manifest.total_rows == 5
    assert manifest.batches["2023-11"].file == "2023-11.parquet"


def test_rerun_gives_identical_manifest(batches_dir: Path, tmp_path: Path) -> None:
    again = tmp_path / "again"
    split.write_batches(processed_frame(), again)
    first = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    second = split.Manifest.load(again / split.MANIFEST_NAME)
    assert first == second


def test_months_in_window(batches_dir: Path) -> None:
    manifest = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    assert manifest.months("2023-08", "2023-12") == ["2023-11", "2023-12"]
    with pytest.raises(ValueError, match="no batches"):
        manifest.months("2025-01", "2025-06")


def test_data_version_is_stable_and_order_free(batches_dir: Path) -> None:
    manifest = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    version = split.data_version(manifest, ["2023-11", "2023-12"])
    assert version == split.data_version(manifest, ["2023-12", "2023-11"])
    assert len(version) == split.DATA_VERSION_LENGTH


def test_data_version_changes_with_window(batches_dir: Path) -> None:
    manifest = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    short = split.data_version(manifest, ["2023-11"])
    assert short != split.data_version(manifest, ["2023-11", "2023-12"])


def test_data_version_changes_with_content(tmp_path: Path) -> None:
    frame = processed_frame()
    split.write_batches(frame, tmp_path / "a")
    frame.loc[0, "price"] += 1
    split.write_batches(frame, tmp_path / "b")
    versions = [
        split.data_version(
            split.Manifest.load(tmp_path / name / split.MANIFEST_NAME), ["2023-12"]
        )
        for name in ("a", "b")
    ]
    assert versions[0] != versions[1]


def test_data_version_rejects_unknown_month(batches_dir: Path) -> None:
    manifest = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    with pytest.raises(ValueError, match="not in the manifest"):
        split.data_version(manifest, ["2022-01"])


def test_training_data_version_reads_window(batches_dir: Path, tmp_path: Path) -> None:
    config = write_train_config(tmp_path / "train.yaml", "2023-08", "2023-12")
    manifest = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    expected = split.data_version(manifest, ["2023-11", "2023-12"])
    assert split.training_data_version(batches_dir, config) == expected


def test_load_batches_concatenates(batches_dir: Path) -> None:
    frame = split.load_batches(batches_dir, ["2023-11", "2023-12"])
    assert len(frame) == 4
    assert set(frame["month"]) == {"2023-11", "2023-12"}


def test_load_batches_detects_changed_file(batches_dir: Path) -> None:
    batch = pd.read_parquet(batches_dir / "2023-12.parquet")
    batch.loc[0, "price"] = 1.0
    batch.to_parquet(batches_dir / "2023-12.parquet", index=False)
    with pytest.raises(ValueError, match="manifest hash"):
        split.load_batches(batches_dir, ["2023-12"])


def test_write_batches_requires_month(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="month"):
        split.write_batches(processed_frame().drop(columns="month"), tmp_path)


def test_write_batches_rejects_missing_month(tmp_path: Path) -> None:
    frame = processed_frame()
    frame.loc[0, "month"] = pd.NA
    with pytest.raises(ValueError, match="missing"):
        split.write_batches(frame, tmp_path)


def test_simulate_new_batch_copies_file(batches_dir: Path, tmp_path: Path) -> None:
    incoming = tmp_path / "incoming"
    target = split.simulate_new_batch("2024-01", batches_dir, incoming)
    assert target == incoming / "2024-01.parquet"
    assert split.file_sha256(target) == split.file_sha256(
        batches_dir / "2024-01.parquet"
    )


def test_simulate_new_batch_rejects_unknown_month(
    batches_dir: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="not in the manifest"):
        split.simulate_new_batch("2030-01", batches_dir, tmp_path / "incoming")


def test_main_writes_batches_and_logs_version(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "features.parquet"
    processed_frame().to_parquet(source, index=False)
    config = write_train_config(tmp_path / "train.yaml", "2023-11", "2023-12")
    out = tmp_path / "batches"
    caplog.set_level("INFO")
    args = ["--input", str(source), "--batches-dir", str(out)]
    code = split.main([*args, "--train-config", str(config)])
    assert code == 0
    assert (out / split.MANIFEST_NAME).exists()
    assert "training data version" in caplog.text


def test_main_release(batches_dir: Path, tmp_path: Path) -> None:
    incoming = tmp_path / "incoming"
    code = split.main(
        [
            "--batches-dir",
            str(batches_dir),
            "--release",
            "2023-12",
            "--incoming-dir",
            str(incoming),
        ]
    )
    assert code == 0
    assert (incoming / "2023-12.parquet").exists()


def test_main_missing_input_returns_error(tmp_path: Path) -> None:
    code = split.main(
        ["--input", str(tmp_path / "nope.parquet"), "--batches-dir", str(tmp_path)]
    )
    assert code == 2
