from pathlib import Path
import zipfile

import pytest

from geobaseline.bootstrap import stage_bundle


@pytest.mark.parametrize("packed", [False, True])
def test_stage_accepts_extracted_folder_and_zip(tmp_path, packed):
    source = tmp_path / "source"
    source.mkdir()
    (source / "summary.json").write_text("{}")
    (source / "manifest.csv").write_text("original")
    if packed:
        archive_path = tmp_path / "source.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for path in source.iterdir():
                archive.write(path, path.name)
        source = archive_path
    destination = stage_bundle(source, tmp_path / "working", "summary.json")
    assert (destination / "manifest.csv").read_text() == "original"
    (destination / "manifest.csv").write_text("edited")
    stage_bundle(source, destination, "summary.json")
    assert (destination / "manifest.csv").read_text() == "edited"


def test_stage_rejects_wrong_nesting(tmp_path):
    with pytest.raises(ValueError, match="containing"):
        stage_bundle(tmp_path, tmp_path / "working", "summary.json")


def test_stage_rejects_archive_path_escape(tmp_path):
    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../outside.txt", "bad")
    with pytest.raises(ValueError, match="escapes"):
        stage_bundle(archive_path, tmp_path / "working", "summary.json")
    assert not (tmp_path / "outside.txt").exists()
