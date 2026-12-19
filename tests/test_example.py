"""Exercise request construction and response checks without a network connection."""

import base64
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import example


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png(side=4096):
    # One bit per pixel, grayscale, all pixels zero. Created for testing, never a model result.
    row = b"\0" * (1 + (side + 7) // 8)
    header = struct.pack(">IIBBBBB", side, side, 1, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * side))
        + chunk(b"IEND", b"")
    )


class PublicRequest(unittest.TestCase):
    def test_requests(self):
        for name, seed in zip(example.SAMPLES, (20269031, 20276950)):
            data = example.payload(name)
            self.assertEqual(data["seed"], seed)
            self.assertEqual(data["size"], "4096x4096")
            self.assertEqual(data["num_inference_steps"], 6)
            self.assertEqual(data["generator_device"], "cpu")
            self.assertEqual(data["guidance_scale"], 1)
            self.assertEqual(data["n"], 1)
            self.assertEqual(data["output_format"], "png")
            self.assertTrue(data["prompt"])

    @patch("example.HTTPConnection")
    def test_local(self, connection):
        raw = png()
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            {"data": [{"b64_json": base64.b64encode(raw).decode("ascii")}]}
        ).encode()
        self.assertEqual(example.generate_local(b"{}", 18089), raw)
        connection.assert_called_once_with("127.0.0.1", 18089, timeout=600)
        connection.return_value.request.assert_called_once_with(
            "POST", "/v1/images/generations", b"{}", {"Content-Type": "application/json"}
        )
        connection.return_value.close.assert_called_once()

    @patch("example.HTTPConnection")
    def test_no_redirect(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 302
        with self.assertRaisesRegex(ValueError, "HTTP 302"):
            example.generate_local(b"{}", 18089)
        connection.return_value.request.assert_called_once()
        connection.return_value.close.assert_called_once()

    def test_bad_png(self):
        valid = png()
        example.check_png(valid)
        for value in (b"", png(128), valid[:-5], valid + b"x", valid[:-1] + b"x"):
            with self.assertRaises(ValueError):
                example.check_png(value)
