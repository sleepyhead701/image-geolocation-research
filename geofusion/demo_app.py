"""Offline presentation app for verified GeoGuessr test examples."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageOps

from geobaseline.preprocessing import mask_interface, overlapping_tiles


PROJECT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("demo_web")
COUNTRIES = (
    "Vietnam", "Japan", "Kenya", "Norway", "Peru", "Italy", "Brazil",
    "South Africa", "India", "New Zealand", "United States", "France",
    "Canada", "Mexico", "Colombia", "Chile", "Argentina", "Australia",
    "Indonesia", "Thailand", "South Korea", "Taiwan", "Turkey", "Greece",
    "Spain", "Portugal", "Germany", "Poland", "Romania", "Sweden",
    "Finland", "Iceland", "United Kingdom", "Tunisia", "Botswana", "Mongolia",
)
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_UPLOAD_PIXELS = 20_000_000
UPLOAD_FORMATS = {"JPEG", "PNG", "WEBP"}


def decode_uploaded_image(data: bytes) -> Image.Image:
    if not data:
        raise ValueError("Chưa chọn ảnh để dự đoán")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in UPLOAD_FORMATS:
                raise ValueError("Chỉ nhận ảnh JPEG, PNG hoặc WebP")
            if min(source.size) < 32 or max(source.size) > 10_000 or source.width * source.height > MAX_UPLOAD_PIXELS:
                raise ValueError("Kích thước ảnh không hợp lệ hoặc quá lớn")
            source.load()
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Không đọc được ảnh JPEG, PNG hoặc WebP") from error


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidates(manifest: Path, data_root: Path, selected_paths: list[str] | None = None) -> list[dict]:
    by_country = {}
    by_path = {}
    with manifest.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["split"] == "test":
                by_path[row["relative_path"]] = row
                if row["label"] in COUNTRIES:
                    by_country.setdefault(row["label"], []).append(row)
    if selected_paths is not None:
        if len(selected_paths) != len(set(selected_paths)):
            raise ValueError("Duplicate image in demo case list")
        rows = []
        for relative_path in selected_paths:
            if relative_path not in by_path:
                raise ValueError("Demo case is not in the prepared test split: " + relative_path)
            rows.append(by_path[relative_path])
    else:
        rows = [min(by_country[country], key=lambda item: item["sha256"])
                for country in COUNTRIES if by_country.get(country)]
    chosen = []
    for row in rows:
        relative = Path(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe path in prepared manifest")
        image = data_root / relative
        if not image.is_file():
            raise FileNotFoundError(image)
        chosen.append({
            "id": f"case-{len(chosen) + 1:02d}",
            "relative_path": row["relative_path"],
            "label": row["label"],
            "sha256": row["sha256"],
            "split": "test",
        })
    if len(chosen) < 3:
        raise ValueError("Need at least three labelled test images")
    return chosen


def select_showcase(pool: list[dict], results: dict) -> list[dict]:
    available = [case for case in pool if case["id"] in results]
    if not available:
        return [{**case, "role": "Ca mẫu"} for case in pool[:3]]
    used = set()

    def take(predicate, label):
        for case in available:
            if case["id"] not in used and predicate(case, results[case["id"]]):
                used.add(case["id"])
                return {**case, "role": label}
        return None

    correct = lambda c, r: r["predictions"][0]["country"] == c["label"]
    changed = lambda c, r: r["global_predictions"][0]["country"] != r["predictions"][0]["country"]
    first = take(lambda c, r: c["label"] == "Vietnam" and correct(c, r), "Khởi động")
    first = first or take(correct, "Khởi động")
    second = take(lambda c, r: changed(c, r) and correct(c, r), "Rerank cải thiện")
    second = second or take(changed, "Rerank đổi hạng")
    second = second or take(correct, "Ca so sánh")
    third = take(lambda c, r: not correct(c, r), "Phân tích lỗi")
    third = third or take(lambda c, r: True, "Ca bổ sung")
    showcase = [item for item in (first, second, third) if item]
    for case in pool:
        if len(showcase) == 3:
            break
        if case["id"] not in used:
            used.add(case["id"])
            showcase.append({**case, "role": "Ca mẫu"})
    return showcase


def save_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class DemoState:
    def __init__(self, args):
        self.data_root = args.data_root.resolve()
        selected_paths = None
        if args.cases.is_file():
            case_data = json.loads(args.cases.read_text(encoding="utf-8"))
            selected_paths = case_data["relative_paths"]
            if not isinstance(selected_paths, list) or not all(isinstance(item, str) for item in selected_paths):
                raise ValueError("Expected relative_paths to be a list of image paths")
        self.pool = candidates(args.manifest, self.data_root, selected_paths)
        self.by_id = {case["id"]: case for case in self.pool}
        self.cache_path = args.cache
        self.checkpoint_hash = file_sha256(args.checkpoint) if args.checkpoint else None
        if args.checkpoint:
            from .demo_inference import DemoPredictor
            self.predictor = DemoPredictor(args.checkpoint, args.models_root, args.device)
        else:
            self.predictor = None
        self.lock = threading.Lock()
        self.results = {}
        if self.cache_path.is_file():
            cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if self.checkpoint_hash is None or cache.get("checkpoint_sha256") == self.checkpoint_hash:
                for case in self.pool:
                    saved = cache.get("results", {}).get(case["id"])
                    if saved and saved.get("image_sha256") == case["sha256"]:
                        self.results[case["id"]] = saved["prediction"]

    def path_for(self, case: dict) -> Path:
        path = (self.data_root / case["relative_path"]).resolve()
        if not path.is_relative_to(self.data_root):
            raise ValueError("Image escapes data root")
        return path

    def predict(self, case_id: str) -> dict:
        if self.predictor is None:
            raise RuntimeError("Start the app with --checkpoint to run inference")
        case = self.by_id[case_id]
        path = self.path_for(case)
        if file_sha256(path) != case["sha256"]:
            raise ValueError("Image SHA256 differs from prepared manifest")
        with self.lock:
            result = self.predictor.predict(path)
            self.results[case_id] = result
            self.persist()
        return result

    def predict_uploaded(self, image: Image.Image) -> dict:
        if self.predictor is None:
            raise RuntimeError("Start the app with --checkpoint to run inference")
        with self.lock:
            return self.predictor.predict_image(image, mask_ui=False)

    def persist(self):
        saved = {case_id: {"image_sha256": self.by_id[case_id]["sha256"], "prediction": result}
                 for case_id, result in self.results.items()}
        save_json(self.cache_path, {"checkpoint_sha256": self.checkpoint_hash, "results": saved})

    def public_state(self) -> dict:
        showcase = select_showcase(self.pool, self.results)
        return {
            "model_ready": self.predictor is not None,
            "seed": self.predictor.seed if self.predictor else None,
            "candidates": len(self.pool),
            "cases": [{**case, "prediction": self.results.get(case["id"])} for case in showcase],
        }

    def image_bytes(self, case_id: str, view: str) -> bytes:
        case = self.by_id[case_id]
        with Image.open(self.path_for(case)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image = mask_interface(image)
        if view.startswith("crop") and view[4:] in ("0", "1", "2", "3"):
            image = overlapping_tiles(image)[int(view[4:])]
        elif view != "masked":
            raise KeyError(view)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=88)
        return output.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version = "GeoDemo/1.0"

    @property
    def state(self) -> DemoState:
        return self.server.demo_state

    def reply(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status: int, value: dict):
        self.reply(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/state":
            return self.json_reply(200, self.state.public_state())
        if path.startswith("/api/view/"):
            parts = path.split("/")
            if len(parts) != 5 or parts[3] not in self.state.by_id:
                return self.json_reply(404, {"error": "Unknown case"})
            try:
                return self.reply(200, self.state.image_bytes(parts[3], parts[4]), "image/jpeg")
            except (KeyError, ValueError):
                return self.json_reply(404, {"error": "Unknown view"})
        name = "index.html" if path == "/" else path.removeprefix("/static/") if path.startswith("/static/") else ""
        if name in ("index.html", "app.css", "app.js"):
            types = {"index.html": "text/html; charset=utf-8", "app.css": "text/css; charset=utf-8",
                     "app.js": "text/javascript; charset=utf-8"}
            return self.reply(200, (WEB / name).read_bytes(), types[name])
        self.json_reply(404, {"error": "Not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/predict/upload":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.json_reply(400, {"error": "Kích thước tệp không hợp lệ"})
            if length > MAX_UPLOAD_BYTES:
                return self.json_reply(413, {"error": "Ảnh vượt quá giới hạn 12 MB"})
            if length <= 0:
                return self.json_reply(400, {"error": "Chưa chọn ảnh để dự đoán"})
            try:
                image = decode_uploaded_image(self.rfile.read(length))
            except ValueError as error:
                return self.json_reply(400, {"error": str(error)})
            try:
                return self.json_reply(200, {"prediction": self.state.predict_uploaded(image)})
            except (OSError, RuntimeError, ValueError) as error:
                return self.json_reply(500, {"error": str(error)})
        if not path.startswith("/api/predict/"):
            return self.json_reply(404, {"error": "Not found"})
        case_id = path.removeprefix("/api/predict/")
        if case_id not in self.state.by_id:
            return self.json_reply(404, {"error": "Unknown case"})
        if int(self.headers.get("Content-Length", "0")) != 0:
            return self.json_reply(400, {"error": "Request body is not accepted"})
        try:
            return self.json_reply(200, {"prediction": self.state.predict(case_id), "state": self.state.public_state()})
        except (OSError, RuntimeError, ValueError) as error:
            return self.json_reply(500, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--models-root", type=Path, default=PROJECT / "models")
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data" / "compressed_dataset")
    parser.add_argument("--manifest", type=Path, default=PROJECT / "metadata" / "split" / "manifest.csv")
    parser.add_argument("--cases", type=Path, default=PROJECT / "demo" / "cases.json")
    parser.add_argument("--cache", type=Path, default=PROJECT / "data" / "demo_results.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--prepare", action="store_true", help="Run all candidate images and save their real predictions")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.prepare and args.checkpoint is None:
        parser.error("--prepare requires --checkpoint")
    state = DemoState(args)
    if args.prepare:
        for index, case in enumerate(state.pool, 1):
            if case["id"] not in state.results:
                state.predict(case["id"])
            print(f"{index}/{len(state.pool)} {case['relative_path']}", flush=True)
        showcase = [(case["role"], case["relative_path"])
                    for case in select_showcase(state.pool, state.results)]
        print("Showcase:", json.dumps(showcase, ensure_ascii=True))
        return
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.demo_state = state
    url = f"http://{args.host}:{args.port}/"
    print(f"Demo ready at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
