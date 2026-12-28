import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rrg09


class TestHTTPTransport(unittest.TestCase):
    def test_loopback_get_and_post(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.reply({"path": self.path})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                self.reply({"path": self.path, "body": json.loads(body)})

            def reply(self, payload):
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(rrg09, "PORT", server.server_port):
                    status, body = rrg09.http("GET", "/v1/models", timeout=2)
                    self.assertEqual((status, json.loads(body)), (200, {"path": "/v1/models"}))
                    payload = {"synthetic_test": True}
                    status, body = rrg09.http("POST", "/v1/chat/completions", payload, timeout=2)
                    self.assertEqual((status, json.loads(body)), (200, {
                        "path": "/v1/chat/completions", "body": payload,
                    }))
            finally:
                server.shutdown()
                thread.join(timeout=2)
