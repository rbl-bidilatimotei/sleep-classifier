import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_ci_contract import REVISION, make_wheel
from test_cpu_bundle_contract import cpu_bundle_dir as cpu_bundle_dir

from sleep_classifier import bundle_loader


@pytest.fixture
def package_inputs(
    cpu_bundle_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path]:
    """Prepare a verified synthetic bundle and wheel without opening a service.

    Args:
        cpu_bundle_dir (Path): Small CPU bundle with synthetic parity metadata.
        tmp_path (Path): Private package and reference directory.
        monkeypatch (pytest.MonkeyPatch): Guards for checkpoint and runtime operations.
    """

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import check_recovery_package as preflight

    manifest_path = cpu_bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["bundle_id"] = preflight.BUNDLE_ID
    manifest["runtime"]["source_revision"] = REVISION
    manifest_path.write_text(json.dumps(manifest))
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(manifest))
    (tmp_path / "uv.lock").write_bytes((cpu_bundle_dir / "uv.lock").read_bytes())

    additions = {name: b"# synthetic" for name in preflight._REQUIRED_MODULES}
    wheel, _ = make_wheel(tmp_path, additions=additions)
    monkeypatch.setattr(preflight, "REFERENCE", reference)
    monkeypatch.setattr(preflight, "ROOT", tmp_path)
    monkeypatch.setattr(bundle_loader.torch, "load", Mock(side_effect=AssertionError("model load")))
    monkeypatch.setattr(
        bundle_loader.RuntimeIdentity, "verify", Mock(side_effect=AssertionError("runtime load")),
    )
    return cpu_bundle_dir, wheel, manifest_path


def test_preflight_validates_a_matching_pair(package_inputs: tuple[Path, Path, Path]) -> None:
    """Verify the actual file digests and wheel identity without restoring weights.

    Args:
        package_inputs (tuple[Path, Path, Path]): Bundle, wheel, and manifest paths.
    """
    from check_recovery_package import check_package

    bundle, wheel, _ = package_inputs
    report = check_package(bundle, wheel, REVISION)
    assert report["scope"] == "offline_package_preflight"
    assert report["wheel"]["source_revision"] == REVISION
    assert len(report["wheel_sha256"]) == 64


@pytest.mark.parametrize("change", ["bundle_revision", "wheel_revision", "source", "references",
                                    "lock", "missing_modules", "id"])
def test_preflight_rejects_mismatched_packaging(
    package_inputs: tuple[Path, Path, Path], tmp_path: Path, change: str,
) -> None:
    """Reject a wrong source, build context, runtime revision, or incomplete recovery wheel.

    Args:
        package_inputs (tuple[Path, Path, Path]): Bundle, wheel, and manifest paths.
        tmp_path (Path): Synthetic build context.
        change (str): One changed input in an otherwise valid pair.
    """
    from check_recovery_package import _REQUIRED_MODULES, check_package

    bundle, wheel, manifest_path = package_inputs
    manifest = json.loads(manifest_path.read_text())
    if change == "bundle_revision":
        manifest["runtime"]["source_revision"] = "b" * 40
    elif change == "wheel_revision":
        wheel, _ = make_wheel(
            tmp_path, additions={
                **{name: b"# synthetic" for name in _REQUIRED_MODULES},
                "sleep_classifier/_bundle_runtime.json": json.dumps({
                    "source_revision": "b" * 40, "project_version": "0.1.0",
                    "python_requires": ">=3.11,<3.13",
                }).encode(),
            },
        )
    elif change == "source":
        manifest["provenance"]["source_checkpoint_sha256"] = "b" * 64
    elif change == "references":
        manifest["backend_validation"]["reference_rows_sha256"] = "b" * 64
    elif change == "id":
        manifest["bundle_id"] = "historical-cpu"
    elif change == "lock":
        (tmp_path / "uv.lock").write_text("different lock")
    else:
        wheel, _ = make_wheel(tmp_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        check_package(bundle, wheel, REVISION)
