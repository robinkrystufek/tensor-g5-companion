#!/usr/bin/env python3
"""Loopback HTTP adapter for the Android companion's resident JSONL session."""
import argparse
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import re
import shlex
import signal
import subprocess
import threading


FLAGS = {
    "FORGE_CHAT_ROLLING": (0, 1),
    "FORGE_CHAT_PREFIX_REUSE": (0, 1),
    "FORGE_CHAT_ROLL_HEADROOM": (0, 4096),
    "FORGE_RING_INCREMENTAL_SEED": (0, 1),
    "FORGE_RING_RARE_LOCAL": (0, 1),
    "FORGE_PREFILL_DELTA_MASK": (0, 1),
    "FORGE_PREFILL_LOOKAHEAD": (0, 1),
    "FORGE_RING_LOOKUP_TAIL": (0, 1),
}
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
TERMINAL = {"response", "error", "cancelled", "prepared", "reset"}
MAX_BODY = 2 * 1024 * 1024


class Companion:
    def __init__(self, args):
        self.args = args
        self.process = None
        self.flags = None
        self.tab = None
        self.lock = threading.Lock()

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        try:
            process.stdin.write('{"close":true}\n')
            process.stdin.flush()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()
        finally:
            # ADB may have exited before the final buffered flush.
            with suppress(OSError):
                process.stdin.close()

    def read(self):
        try:
            line = self.events.get(timeout=self.args.timeout)
        except queue.Empty:
            raise RuntimeError("Companion stopped responding. See the terminal for ADB diagnostics.") from None
        if line is None:
            raise RuntimeError("Companion exited. See the terminal for ADB diagnostics.")
        return json.loads(line)

    def exchange(self, tab, flags, request):
        if self.tab != tab and "messages" not in request:
            raise ValueError("Another tab owns the session. Send your message again to restore history.")
        if self.process is None or self.flags != flags:
            self.close()
            if not {"messages", "reset"} & request.keys():
                raise ValueError("Session needs history. Send your message again to restore it.")
            settings = " ".join(f"{key}={value}" for key, value in flags.items())
            sidecar = "FORGE_RING_W8_GRAPH=./ring FORGE_RING_W8_ONLY=1" if self.args.sidecar else ""
            command = (f"cd {shlex.quote(self.args.device_dir)} && exec env LD_LIBRARY_PATH=. "
                       f"{sidecar} {settings} ./gemma-g5 model.litertlm --chat")
            self.process = subprocess.Popen(
                [self.args.adb, "-s", self.args.serial, "shell", "-T", command],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", errors="replace",
            )
            self.events = events = queue.Queue()
            stdout = self.process.stdout

            def receive():
                with stdout:
                    for line in stdout:
                        events.put(line)
                events.put(None)

            threading.Thread(target=receive, daemon=True).start()
            if self.read()["event"] != "ready":
                raise RuntimeError("Expected ready from the companion")
            self.flags = flags
        self.tab = tab
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        while True:
            event = self.read()
            yield event
            if event["event"] in TERMINAL:
                break


class Handler(BaseHTTPRequestHandler):
    def trusted_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.trusted_host() or self.path not in ASSETS:
            self.send_error(404)
            return
        name, media = ASSETS[self.path]
        data = (Path(__file__).resolve().parent / "web" / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{media}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if (not self.trusted_host() or self.path != "/chat" or
                self.headers.get("Origin") != origin or
                self.headers.get("X-Companion") != "1" or
                self.headers.get_content_type() != "application/json"):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                raise ValueError("Invalid request size")
            envelope = json.loads(self.rfile.read(size))
            tab = envelope["tab"]
            if not re.fullmatch(r"[0-9a-f-]{36}", tab):
                raise ValueError("Invalid browser session")
            flags, request = envelope["flags"], envelope["request"]
            if not isinstance(flags, dict) or not isinstance(request, dict):
                raise ValueError("Expected flags and a chat request")
            for key, value in flags.items():
                if key not in FLAGS or type(value) is not int or not FLAGS[key][0] <= value <= FLAGS[key][1]:
                    raise ValueError("Invalid runtime flag")
            if len({"text", "messages", "prepare", "reset"} & request.keys()) != 1:
                raise ValueError("Expected a chat, prepare or reset request")
        except (ValueError, TypeError, KeyError):
            self.send_error(400)
            return
        companion = self.server.companion
        if not companion.lock.acquire(blocking=False):
            self.send_error(409, "Companion is busy")
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            for event in companion.exchange(tab, flags, request):
                self.emit(event)
        except (BrokenPipeError, ConnectionResetError):
            companion.close()
        except (OSError, ValueError, RuntimeError) as exc:
            companion.close()
            try:
                self.emit({"event": "transport_error", "message": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            companion.lock.release()

    def emit(self, event):
        self.wfile.write((json.dumps(event) + "\n").encode())
        self.wfile.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device_dir", help="directory printed by install_android.py")
    parser.add_argument("--serial", required=True, help="explicit ADB device serial")
    parser.add_argument("--adb", default="adb", help="ADB executable")
    parser.add_argument("--port", type=int, default=8768, help="loopback port (0 picks a free port)")
    parser.add_argument("--timeout", type=float, default=120, help="seconds allowed between native events")
    parser.add_argument("--sidecar", action="store_true", help="use the installed ordered ring sidecar")
    args = parser.parse_args()
    if not re.fullmatch(r"/data/local/tmp/[A-Za-z0-9._/-]+", args.device_dir):
        parser.error("expected a companion directory under /data/local/tmp")
    if {".", ".."} & set(args.device_dir.split("/")) or args.timeout <= 0:
        parser.error("invalid device directory or timeout")
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    companion = Companion(args)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.companion = companion
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with companion.lock:
                companion.close()


if __name__ == "__main__":
    main()
