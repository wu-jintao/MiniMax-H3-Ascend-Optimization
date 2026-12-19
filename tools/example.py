#!/usr/bin/env python3
"""Print one recorded public request or send it once to a local A3 server."""

from __future__ import annotations

import argparse
import base64
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import struct
import zlib

from verify import DATA, check_files, require

SAMPLES = ("zh4k-001", "zh4k-002")
MAX_RESPONSE = 90 * 1024**2


def payload(name):
    records = json.loads((DATA / "samples.json").read_text(encoding="utf-8"))
    sample = next(row for row in records if row["id"] == name)
    return {
        "model": "MiniMaxAI/MiniMax-H3-Image",
        "prompt": sample["prompt"],
        **sample["settings"],
    }


def check_png(data):
    """Check PNG framing, dimensions and CRCs without decompressing a 4K image."""
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), "Expected a PNG")
    offset = 8
    saw_pixels = False
    while offset + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 8 + length
        require(end + 4 <= len(data), "Truncated PNG")
        expected = struct.unpack_from(">I", data, end)[0]
        require(expected == zlib.crc32(memoryview(data)[offset + 4 : end]), "Bad PNG CRC")
        if offset == 8:
            require(kind == b"IHDR" and length == 13, "Missing PNG header")
            require(struct.unpack_from(">II", data, 16) == (4096, 4096), "Wrong image size")
        if kind == b"IDAT" and length:
            saw_pixels = True
        if kind == b"IEND":
            require(saw_pixels and length == 0 and end + 4 == len(data), "Invalid PNG end")
            return
        offset = end + 4
    raise ValueError("No PNG end marker")


def generate_local(body, port):
    # A fixed loopback host avoids environment proxies and HTTP redirects.
    conn = HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/v1/images/generations", body, {"Content-Type": "application/json"})
        reply = conn.getresponse()
        require(reply.status == 200, f"HTTP {reply.status}, see local server logs")
        raw = reply.read(MAX_RESPONSE + 1)
        require(len(raw) <= MAX_RESPONSE, "Response exceeded 90 MiB")
    finally:
        conn.close()
    images = json.loads(raw)["data"]
    require(len(images) == 1, "Expected one image")
    data = base64.b64decode(images[0]["b64_json"], validate=True)
    check_png(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=SAMPLES, default=SAMPLES[0])
    parser.add_argument("--local-port", type=int, help="Send one request to this port on 127.0.0.1")
    parser.add_argument("--output", type=Path, help="New .png file for a local response")
    args = parser.parse_args()
    if (args.local_port is None) != (args.output is None):
        parser.error("--local-port and --output must be used together")
    check_files()
    body = json.dumps(payload(args.sample), ensure_ascii=False, separators=(",", ":"))
    if args.local_port is None:
        print(body)
        return
    if not 1 <= args.local_port <= 65535:
        parser.error("Port must be in the range 1–65535")
    path = args.output
    if path.suffix.lower() != ".png" or not path.parent.is_dir() or path.exists() or path.is_symlink():
        parser.error("Choose a new .png file in an existing directory")
    image = generate_local(body.encode("utf-8"), args.local_port)
    with path.open("xb") as f:
        f.write(image)
    print(f"{path}  {len(image)} bytes  SHA256 {hashlib.sha256(image).hexdigest()}")


if __name__ == "__main__":
    main()
