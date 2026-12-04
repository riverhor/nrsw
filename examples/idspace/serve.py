"""Serve the study demo and score a Slovak IDSpace example on this computer."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from nrsw import LayoutRegistry
from nrsw.extraction import ImageAlignmentError, InvalidImageError

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[1] / "site"
LAYOUT = "idspace-svk"
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}
MAX_BYTES = 8 * 1024 * 1024


class GalleryHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, registry, **kwargs):
        self.registry = registry
        super().__init__(*args, directory=str(SITE), **kwargs)

    def json_response(self, status, obj):
        data = json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if urlsplit(self.path).path != "/api/status":
            return super().do_GET()
        self.json_response(200, {
            "layout": LAYOUT, "training_identity": self.registry.training_identity(LAYOUT),
            "max_bytes": MAX_BYTES, "supported_types": list(FORMATS),
            "fprs": self.registry.available_fprs(LAYOUT),
        })

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/predict":
            return self.json_response(404, {"error": "not_found"})
        host = f"127.0.0.1:{self.server.server_port}"
        origin = self.headers.get("Origin")
        if self.headers.get("Host") != host or (origin and origin != "http://" + host):
            return self.json_response(403, {"error": "invalid_origin"})
        fmt = FORMATS.get(self.headers.get_content_type())
        if fmt is None:
            return self.json_response(415, {"error": "unsupported_type"})
        try:
            size = int(self.headers.get("Content-Length", ""))
            fpr = float(parse_qs(url.query).get("fpr", [""])[0])
        except ValueError:
            return self.json_response(400, {"error": "invalid_request"})
        if size <= 0 or size > MAX_BYTES:
            return self.json_response(413, {"error": "too_large"})
        if fpr not in self.registry.available_fprs(LAYOUT):
            return self.json_response(400, {"error": "invalid_fpr"})
        try:
            result = self.registry.explain_upload(
                LAYOUT, self.rfile.read(size), image_format=fmt, fpr=fpr)
        except InvalidImageError:
            return self.json_response(400, {"error": "invalid_image"})
        except ImageAlignmentError:
            return self.json_response(422, {"error": "alignment_failed"})
        self.json_response(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--sd-snapshot", type=Path)
    parser.add_argument("--mobile-weights", type=Path)
    parser.add_argument("--allow-download", action="store_true", help="Download the pinned encoder weights if needed")
    args = parser.parse_args()
    with LayoutRegistry.from_file(HERE / "detector/layouts.json", device="cuda", precision="fp16",
                                  sd_snapshot=args.sd_snapshot, mobile_weights=args.mobile_weights,
                                  allow_download=args.allow_download) as registry:
        registry.prepare(LAYOUT)
        handler = partial(GalleryHandler, registry=registry)
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Open http://127.0.0.1:{server.server_port}/?inference=local", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
