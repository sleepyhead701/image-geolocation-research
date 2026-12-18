"""Pinned asset downloads and bounded inspection of official model archives."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

import requests


def get(url, *, limit=4_000_000):
    with requests.get(url, stream=True, timeout=(12, 45)) as response:
        response.raise_for_status()
        data = bytearray()
        for block in response.iter_content(65536):
            data.extend(block)
            if len(data) > limit:
                raise ValueError("Metadata response exceeds its declared size budget")
    return bytes(data)


class RemoteZip(io.RawIOBase):
    """Fetch central-directory/config byte ranges, never a complete weight ZIP."""
    def __init__(self, url, size):
        self.url, self.size, self.pos, self.bytes_read = url, size, 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if not 0 <= self.pos <= self.size:
            raise ValueError("Invalid archive seek")
        return self.pos

    def read(self, n=-1):
        n = min(self.size - self.pos, self.size - self.pos if n < 0 else n)
        if n > 300000:
            raise ValueError("Refuse an unbounded archive probe")
        if not n:
            return b""
        with requests.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos+n-1}"},
                          stream=True, timeout=(12, 40)) as response:
            if response.status_code != 206:
                raise ValueError("Server did not honour Range; full download refused")
            data = response.raw.read(n + 1)
        if len(data) != n:
            raise ValueError("Unexpected archive byte-range length")
        self.pos += n
        self.bytes_read += n
        return data


def inspect_archive(repo, revision, info):
    stream = RemoteZip(f"https://huggingface.co/{repo}/resolve/{revision}/{info['rfilename']}", info["size"])
    with zipfile.ZipFile(stream) as archive:
        members = [{"name": m.filename, "size": m.file_size} for m in archive.infolist()]
        configs = {m.filename: json.loads(archive.read(m)) for m in archive.infolist()
                   if m.filename.endswith("adapter_config.json") and m.file_size < 20000}
    return {"archive": info["rfilename"], "size": info["size"], "members": members,
            "configs": configs, "probe_bytes_read": stream.bytes_read}


def expected_sha(info):
    return info.get("lfs", {}).get("sha256") or info.get("lfs", {}).get("oid")


def download_file(repo, revision, info, root):
    """Atomic download with the SHA256 advertised by the model host, if given."""
    name = PurePosixPath(info["rfilename"])
    if name.is_absolute() or ".." in name.parts or "\\" in str(name):
        raise ValueError("Unsafe asset filename")
    target = Path(root).joinpath(*name.parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    wanted = expected_sha(info)

    def check(path):
        sha = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        if info.get("size") is not None and path.stat().st_size != info["size"]:
            raise ValueError("Checkpoint size differs from the pinned metadata")
        if wanted and sha != wanted:
            raise ValueError("Checkpoint SHA256 differs from the pinned metadata")
        return sha

    if target.exists():
        return check(target)
    temp = target.with_name(target.name + ".partial")
    with requests.get(f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
                      stream=True, timeout=(12, 60)) as response:
        response.raise_for_status()
        with temp.open("wb") as stream:
            for block in response.iter_content(1024 * 1024):
                stream.write(block)
    sha = check(temp)
    temp.replace(target)
    return sha


def extract_adapter(archive_path, output, member_root):
    """Only tensor weights and adapter JSON are materialised; no ZIP code runs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    allowed = {"adapter_config.json", "adapter_model.bin", "adapter_model.safetensors"}
    hashes = {}
    with zipfile.ZipFile(archive_path) as archive:
        selected = [m for m in archive.infolist() if m.filename.startswith(member_root + "/")
                    and m.filename[len(member_root) + 1:] in allowed]
        names = [m.filename.rsplit("/", 1)[-1] for m in selected]
        if (len(names) != len(set(names)) or "adapter_config.json" not in names
                or not any(n.startswith("adapter_model.") for n in names)):
            raise ValueError("The archive does not contain exactly one usable adapter")
        for member in selected:
            target = output / member.filename.rsplit("/", 1)[-1]
            temp = target.with_name(target.name + ".partial")
            with archive.open(member) as source, temp.open("wb") as dest:
                shutil.copyfileobj(source, dest, 1024 * 1024)
            sha = hashlib.file_digest(temp.open("rb"), "sha256").hexdigest()
            if target.exists() and hashlib.file_digest(target.open("rb"), "sha256").hexdigest() != sha:
                temp.unlink()
                raise ValueError("Refuse to overwrite a different extracted adapter")
            temp.replace(target)
            hashes[target.name] = sha
    return hashes
