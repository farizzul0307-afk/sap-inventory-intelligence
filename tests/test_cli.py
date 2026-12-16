from sapintel.cli import main


def test_generate_and_detect(tmp_path):
    out = tmp_path / "data"
    assert main(["generate", "--days", "120", "--materials", "6", "--out", str(out)]) == 0
    assert (out / "material_documents.csv").exists()
    flagged = tmp_path / "flagged.csv"
    assert main(["detect", str(out / "material_documents.csv"), "--out", str(flagged)]) == 0
    assert flagged.exists()


def test_full_run_writes_report(tmp_path):
    out = tmp_path / "run"
    assert main(["run", "--days", "200", "--materials", "6", "--test-days", "30", "--out", str(out)]) == 0
    assert (out / "summary.md").exists()
    assert len(list((out / "figures").glob("*.png"))) == 4
