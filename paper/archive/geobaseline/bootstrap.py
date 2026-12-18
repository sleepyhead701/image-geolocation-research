"""Stage user-uploaded source/split bundles from read-only Kaggle Input."""
from pathlib import Path
import shutil
import zipfile


def stage_bundle(source, destination, marker):
    """Accept an intact ZIP or a directory Kaggle has already extracted.

    Existing staged files are reused, preserving edited configs on resume.
    A directory must be the bundle root containing `marker`, not its parent.
    """
    source, destination = Path(source), Path(destination)
    if (destination / marker).is_file():
        return destination
    if source.resolve() == destination.resolve():
        raise ValueError(f"Source and destination match but {marker} is missing.")
    if source.is_dir():
        if not (source / marker).is_file():
            raise ValueError(f"Select the directory containing {marker}: {source}")
        shutil.copytree(source, destination, dirs_exist_ok=True)
    elif source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            destination_root = destination.resolve()
            for name in archive.namelist():
                target = (destination / name).resolve()
                if target != destination_root and destination_root not in target.parents:
                    raise ValueError(f"Archive path escapes destination: {name}")
            archive.extractall(destination)
    else:
        raise ValueError(f"Bundle must be an existing ZIP or extracted directory: {source}")
    if not (destination / marker).is_file():
        raise ValueError(f"Expected {marker} at bundle root. Check uploaded directory nesting: {source}")
    return destination
