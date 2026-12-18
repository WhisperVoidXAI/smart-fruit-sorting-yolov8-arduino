import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import analyze_training  # noqa: E402


def test_summary_matches_training_log(tmp_path):
    summary = analyze_training.main(["--out", str(tmp_path)])
    assert summary["epochs"] == 90
    assert summary["best_epoch"] == 75
    assert 0.86 < summary["best"]["mAP@0.5"] < 0.87
    assert summary["best"]["mAP@0.5:0.95"] >= summary["final"]["mAP@0.5:0.95"]
    assert (tmp_path / "metrics.png").stat().st_size > 10_000
    assert (tmp_path / "losses.png").stat().st_size > 10_000


def test_readme_links_point_to_existing_files():
    import re

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in re.findall(r"\]\(((?!https?://)[^)#]+)\)", readme):
        assert (ROOT / target).exists(), target
