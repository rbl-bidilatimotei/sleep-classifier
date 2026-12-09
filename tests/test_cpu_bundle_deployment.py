import stat
from pathlib import Path

import pytest
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_cpu_bundle_contract import cpu_bundle_dir as cpu_bundle_dir

from sleep_classifier.bundle_deployment import CPUBundleDeployment
from sleep_classifier.bundle_loader import inspect_bundle


def test_deployment_copy_keeps_original_private_and_is_readable(
    cpu_bundle_dir: Path, tmp_path: Path,
) -> None:
    """Prepare a non-root readable mount without changing original bytes or permissions.

    Args:
        cpu_bundle_dir (Path): Synthetic validated CPU bundle.
        tmp_path (Path): Temporary deployment directory.
    """
    cpu_bundle_dir.chmod(0o700)
    original = {entry.name: entry.read_bytes() for entry in cpu_bundle_dir.iterdir()}
    destination = tmp_path / "deploy"
    assert CPUBundleDeployment(cpu_bundle_dir, destination).prepare() == destination
    assert stat.S_IMODE(cpu_bundle_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(destination.stat().st_mode) == 0o555
    assert inspect_bundle(destination) == inspect_bundle(cpu_bundle_dir)
    for entry in destination.iterdir():
        assert entry.read_bytes() == original[entry.name]
        assert stat.S_IMODE(entry.stat().st_mode) == 0o444
    with pytest.raises(FileExistsError):
        CPUBundleDeployment(cpu_bundle_dir, destination).prepare()


def test_deployment_cannot_publish_inside_source(cpu_bundle_dir: Path) -> None:
    """Keep deployment operations outside the immutable original bundle.

    Args:
        cpu_bundle_dir (Path): Synthetic CPU bundle.
    """
    with pytest.raises(ValueError, match="outside"):
        CPUBundleDeployment(cpu_bundle_dir, cpu_bundle_dir / "nested").prepare()


def test_deployment_rejects_original_mps_profile(bundle_dir: Path, tmp_path: Path) -> None:
    """Require CPU validation rather than copying a relabeled MPS bundle for serving.

    Args:
        bundle_dir (Path): Original version-one MPS fixture.
        tmp_path (Path): Temporary deployment directory.
    """
    with pytest.raises(ValueError, match="CPU bundle"):
        CPUBundleDeployment(bundle_dir, tmp_path / "deploy").prepare()
