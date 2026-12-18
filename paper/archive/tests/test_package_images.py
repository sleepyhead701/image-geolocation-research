from pathlib import Path
import zipfile

import pytest

from scripts.package_images import package_images


def test_image_bundle_preserves_parent_label_and_file_bytes(tmp_path):
    root = tmp_path / "compressed_dataset"
    (root / "Japan").mkdir(parents=True)
    (root / "Japan/a.jpg").write_bytes(b"original image bytes")
    path = package_images(root, tmp_path / "upload.zip")
    with zipfile.ZipFile(path) as archive:
        assert archive.namelist() == ["compressed_dataset/Japan/a.jpg"]
        assert archive.read(archive.namelist()[0]) == b"original image bytes"
    with pytest.raises(FileExistsError):
        package_images(root, path)


def test_image_bundle_cannot_be_written_inside_dataset(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    with pytest.raises(ValueError, match="outside"):
        package_images(root, root / "upload.zip")
