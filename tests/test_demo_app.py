"""The presentation must describe cases according to real prediction outcomes."""
import unittest
import io
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

from PIL import Image

from geofusion.demo_app import DemoState, Handler, decode_uploaded_image, select_showcase


class ShowcaseTests(unittest.TestCase):
    def test_selects_correct_rerank_gain_and_error_without_reusing_images(self):
        cases = [
            {"id": "v", "label": "Vietnam"},
            {"id": "j", "label": "Japan"},
            {"id": "k", "label": "Kenya"},
            {"id": "n", "label": "Norway"},
        ]
        def result(global_country, final_country):
            return {"global_predictions": [{"country": global_country}],
                    "predictions": [{"country": final_country}]}
        results = {
            "v": result("Vietnam", "Vietnam"),
            "j": result("South Korea", "Japan"),
            "k": result("Kenya", "Tanzania"),
            "n": result("Norway", "Norway"),
        }
        selected = select_showcase(cases, results)
        self.assertEqual([case["id"] for case in selected], ["v", "j", "k"])
        self.assertEqual([case["role"] for case in selected],
                         ["Khởi động", "Rerank cải thiện", "Phân tích lỗi"])

    def test_preview_keeps_three_cases_without_claiming_an_outcome(self):
        cases = [{"id": str(index), "label": "Vietnam"} for index in range(4)]
        selected = select_showcase(cases, {})
        self.assertEqual(len(selected), 3)
        self.assertTrue(all(case["role"] == "Ca mẫu" for case in selected))


class UploadTests(unittest.TestCase):
    @staticmethod
    def image_bytes(format="PNG", size=(128, 80)):
        output = io.BytesIO()
        Image.new("RGB", size, (40, 100, 170)).save(output, format=format)
        return output.getvalue()

    def test_valid_image_is_decoded_and_invalid_image_is_rejected(self):
        image = decode_uploaded_image(self.image_bytes())
        self.assertEqual(image.size, (128, 80))
        self.assertEqual(image.mode, "RGB")
        with self.assertRaisesRegex(ValueError, "Không đọc được ảnh"):
            decode_uploaded_image(b"not an image")
        with self.assertRaisesRegex(ValueError, "quá lớn"):
            decode_uploaded_image(self.image_bytes(size=(10001, 32)))

    def test_upload_endpoint_uses_unmasked_inference(self):
        class Predictor:
            seed = 406
            def __init__(self): self.mask_ui = None
            def predict_image(self, image, *, mask_ui):
                self.mask_ui = mask_ui
                return {"predictions": [{"country": "Japan", "score": 1.0}],
                        "global_predictions": [{"country": "Japan", "score": 1.0}]}

        state = DemoState.__new__(DemoState)
        state.predictor = Predictor()
        state.lock = threading.Lock()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.demo_state = state
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = HTTPConnection("127.0.0.1", server.server_address[1])
            connection.request("POST", "/api/predict/upload", body=self.image_bytes(),
                               headers={"Content-Type": "image/png"})
            response = connection.getresponse()
            payload = json.loads(response.read())
            connection.close()
            self.assertEqual(response.status, 200)
            self.assertEqual(payload["prediction"]["predictions"][0]["country"], "Japan")
            self.assertIs(state.predictor.mask_ui, False)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
