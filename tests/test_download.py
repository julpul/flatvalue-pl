import subprocess
from pathlib import Path

import pytest

from flatvalue.data import download

CREDENTIAL_ENV_KEYS = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")


@pytest.fixture(autouse=True)
def isolate_home_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in CREDENTIAL_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(download, "PROJECT_ROOT", tmp_path)


def test_full_project_period() -> None:
    assert download.month_range("2023-08", "2024-06") == [
        (2023, 8),
        (2023, 9),
        (2023, 10),
        (2023, 11),
        (2023, 12),
        (2024, 1),
        (2024, 2),
        (2024, 3),
        (2024, 4),
        (2024, 5),
        (2024, 6),
    ]


def test_single_month_range() -> None:
    assert download.month_range("2024-03", "2024-03") == [(2024, 3)]


def test_start_after_end_raises() -> None:
    with pytest.raises(ValueError, match="after end month"):
        download.month_range("2024-06", "2023-08")


def test_invalid_month_labels_raise() -> None:
    with pytest.raises(ValueError, match="Invalid month label"):
        download.month_range("2023-13", "2024-06")
    with pytest.raises(ValueError, match="Invalid month label"):
        download.month_range("08-2023", "2024-06")


def test_sales_file_names() -> None:
    assert download.sales_file_names("2023-08", "2023-09") == [
        "apartments_pl_2023_08.csv",
        "apartments_pl_2023_09.csv",
    ]
    assert download.sales_file_names("2023-12", "2024-01") == [
        "apartments_pl_2023_12.csv",
        "apartments_pl_2024_01.csv",
    ]


def test_missing_credentials_raise() -> None:
    with pytest.raises(download.KaggleAuthError, match="No Kaggle credentials"):
        download.describe_credentials()


def test_env_username_key_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", "user")
    monkeypatch.setenv("KAGGLE_KEY", "key")
    assert "environment variables" in download.describe_credentials()


def test_env_token_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", "user")
    monkeypatch.setenv("KAGGLE_KEY", "key")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "token")
    assert "KAGGLE_API_TOKEN" in download.describe_credentials()


def test_kaggle_json_fallback(tmp_path: Path) -> None:
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "kaggle.json").write_text("{}")
    assert "kaggle.json" in download.describe_credentials()


def test_main_missing_credentials_returns_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raise_auth_error() -> str:
        raise download.KaggleAuthError("no credentials")

    monkeypatch.setattr(download, "describe_credentials", raise_auth_error)
    assert download.main(["--raw-dir", str(tmp_path / "raw")]) == 2


def test_main_download_failure_returns_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_download(*_args: object, **_kwargs: object) -> None:
        raise download.KaggleDownloadError("boom")

    monkeypatch.setattr(download, "describe_credentials", lambda: "test creds")
    monkeypatch.setattr(download, "run_kaggle_download", fail_download)
    assert download.main(["--raw-dir", str(tmp_path / "raw")]) == 2


def test_main_skips_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for name in download.sales_file_names("2023-08", "2023-08"):
        (raw_dir / name).write_text("city,price\nWarsaw,100\n")

    calls: list[tuple[str, str, Path]] = []
    monkeypatch.setattr(download, "describe_credentials", lambda: "test creds")
    monkeypatch.setattr(
        download,
        "run_kaggle_download",
        lambda dataset, file_name, destination: calls.append(
            (dataset, file_name, destination)
        ),
    )
    assert (
        download.main(
            [
                "--dataset",
                "owner/ds",
                "--start-month",
                "2023-08",
                "--end-month",
                "2023-08",
                "--raw-dir",
                str(raw_dir),
            ]
        )
        == 0
    )
    assert calls == []


def test_main_downloads_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"

    def fake_download(dataset: str, file_name: str, destination: Path) -> None:
        (destination / file_name).write_text("city,price\nWarsaw,100\n")

    monkeypatch.setattr(download, "describe_credentials", lambda: "test creds")
    monkeypatch.setattr(download, "run_kaggle_download", fake_download)
    assert download.main(["--raw-dir", str(raw_dir)]) == 0
    assert (raw_dir / "apartments_pl_2023_08.csv").is_file()


def test_run_kaggle_download_non_zero_exit_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        assert "-m" in command and "kaggle" in command
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="401 auth")

    monkeypatch.setattr(download.subprocess, "run", fake_run)
    with pytest.raises(download.KaggleDownloadError, match="401 auth"):
        download.run_kaggle_download("owner/ds", "apartments_pl_2023_08.csv", tmp_path)


def test_run_kaggle_download_asks_for_unzipped_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(download.subprocess, "run", fake_run)
    download.run_kaggle_download("owner/ds", "apartments_pl_2023_08.csv", tmp_path)
    assert "--unzip" in commands[0]
