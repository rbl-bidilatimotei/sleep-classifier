import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.bundle_publication import publish_directory
from sleep_classifier.bundle_validation import sha256_bytes


class CPUBundleDeployment:
    """Create a separate, readable CPU bundle copy for a non-root container mount."""

    def __init__(self, source: Path, destination: Path) -> None:
        """Retain immutable source and fresh deployment locations.

        Args:
            source (Path): Complete validated CPU bundle.
            destination (Path): Fresh directory outside the source bundle.
        """
        self.source = source
        self.destination = destination


    def prepare(self) -> Path:
        """Verify and atomically publish a read-only copy without changing the original bundle."""
        if self.destination.exists() or self.destination.is_symlink():
            raise FileExistsError("Deployment directory exists; select a fresh path")
        if self.destination.resolve().is_relative_to(self.source.resolve()):
            raise ValueError("Deployment copy must stay outside the original bundle")
        manifest = inspect_bundle(self.source)
        if (manifest["schema_version"] != "1.1.0"
                or manifest["runtime"]["validated_device"] != "cpu"):
            raise ValueError("CPU deployment requires a validated version-1.1 CPU bundle")
        before = sha256_bytes((self.source / "manifest.json").read_bytes())
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=".cpu-deployment-", dir=self.destination.parent,
        ) as temporary:
            staged = Path(temporary) / "bundle"
            shutil.copytree(self.source, staged)
            if (inspect_bundle(staged) != manifest
                    or sha256_bytes((staged / "manifest.json").read_bytes()) != before
                    or sha256_bytes((self.source / "manifest.json").read_bytes()) != before):
                raise ValueError("CPU bundle changed while creating its deployment copy")
            for entry in staged.iterdir():
                entry.chmod(0o444)
            # macOS requires the moved directory to remain owner-writable during rename
            staged.chmod(0o755)
            publish_directory(staged, self.destination)
            self.destination.chmod(0o555)
        return self.destination
