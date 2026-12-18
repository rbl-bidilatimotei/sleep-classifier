import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_matches_tracked_reports_without_site_packages(tmp_path: Path) -> None:
    """Check that the demo reproduces from a different working directory.

    Args:
        tmp_path (Path): Empty directory supplied by pytest.
    """
    subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts/build_results_demo.py"), "--check"],
        cwd=tmp_path,
        check=True,
    )


def test_demo_includes_both_weightings_and_recovery_evidence() -> None:
    """Check that both views and the recovery outcome appear in the HTML."""
    html = (ROOT / "docs/demo/index.html").read_text(encoding="utf-8")
    pooled, equal = html.split('<div class="view equal">', maxsplit=1)

    assert 'id="pooled" checked' in pooled
    assert 'id="equal"' in pooled
    assert "#pooled:checked ~ .pooled, #equal:checked ~ .equal" in pooled
    assert "45.50%" in pooled and "43.74%" in pooled
    assert "50.22%" in equal and "42.82%" in equal
    assert "Accepted reply lost</th><td>76</td><td>77</td><td>1</td><td>0</td>" in equal
