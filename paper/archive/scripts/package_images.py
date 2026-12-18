"""Package image folders as ZIP64 for upload, without recompressing JPEGs."""
import argparse
from pathlib import Path
import zipfile


def package_images(data_root, output):
    root, output = Path(data_root).resolve(), Path(output).resolve()
    if not root.is_dir():
        raise ValueError(f"Missing dataset directory: {root}")
    if output == root or root in output.parents:
        raise ValueError("Output ZIP must be outside the dataset directory.")
    paths = sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix())
    if not paths:
        raise ValueError("Dataset is empty.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive mode avoids replacing an existing complete upload bundle.
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for i, path in enumerate(paths, 1):
            archive.write(path, (Path(root.name) / path.relative_to(root)).as_posix())
            if i % 5000 == 0:
                print(f"Packaged {i}/{len(paths)} files", flush=True)
    print(f"Saved {output} ({output.stat().st_size:,} bytes)", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="compressed_dataset")
    parser.add_argument("--output", default="dist/geoguessr_images.zip")
    args = parser.parse_args()
    package_images(args.data_root, args.output)
