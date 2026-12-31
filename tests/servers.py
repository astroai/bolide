"""A server with the files of a folder, which can make the mistakes that real ones make."""

import collections
import http.server
import pathlib
import random
import threading
import time

BYTES = random.Random(1).randbytes(300_000)


class Server(http.server.ThreadingHTTPServer):
    """The files of a folder over HTTP."""

    daemon_threads = True
    request_queue_size = 256

    def __init__(self, folder):
        self.folder, self.delay = pathlib.Path(folder), 0
        # The path and the range of everything that somebody has asked for, and how many answers were due at most.
        self.questions, self.busy, self.most = [], 0, 0
        # What to say instead of the right answer, or None: from the path, how often it was asked for, and the bytes.
        self.change = lambda path, times, body: None
        # The status and the bytes for a file and a range, or None if this server is like others.
        self.find = lambda path, part: None
        # What else to say with an answer, or None to say less: from the question, the path and the whole file.
        self.say = lambda command, path, body: {}
        self.listen = lambda headers: None
        # The bytes of files that have gone out.
        self.sent = 0
        # The questions that take as long as `delay`.
        self.late = {"HEAD", "GET", "PUT", "DELETE"}
        self.times, self.lock = collections.Counter(), threading.Lock()
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def __truediv__(self, name):
        return f"http://127.0.0.1:{self.server_port}/{name}"

    def replace(self, name, data):
        """Put another file in the place of one while others ask for it. Nobody gets less than one of both."""
        new = self.folder / f"new {name}"
        new.write_bytes(data)
        # Windows replaces no file that somebody reads.
        with self.lock:
            new.replace(self.folder / name)

    def take(self):
        """The questions since the last time, without those that only ask for the size of a file."""
        questions, self.questions = self.questions, []
        return [(name, part) for command, name, part in questions if command == "GET"]


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        server, name, part = self.server, self.path.lstrip("/"), self.headers.get("Range")
        server.listen(self.headers)
        with server.lock:
            server.questions.append((self.command, name, part))
            server.times[name, part] += 1
            times = server.times[name, part]
            server.busy += 1
            server.most = max(server.most, server.busy)
        time.sleep(server.delay if self.command in server.late else 0)
        path = server.folder / name
        with server.lock:
            whole = path.read_bytes() if path.is_file() else b""
        status, body = server.find(path, part) or self.find(path, whole, part)
        status, body = server.change(name, times, body) or (status, body)
        more = server.say(self.command, path, whole)
        if status < 300 and "ETag" in more and self.headers.get("If-None-Match") == more["ETag"]:
            status, body = 304, b""
        with server.lock:
            server.busy -= 1
            server.sent += len(body) if self.command == "GET" else 0
        self.send_response(status)
        said = {"Content-Length": len(body)}
        if part and status == 206:
            start, end = part.removeprefix("bytes=").split("-")
            first = int(start) if start else len(whole) - int(end)
            said["Content-Range"] = f"bytes {first}-{first + len(body) - 1}/{len(whole)}"
        for head, value in {**said, **more}.items():
            if value is not None:
                self.send_header(head, str(value))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    do_HEAD = do_GET

    def do_PUT(self):
        """A whole file, or an end to one."""
        server, name = self.server, self.path.lstrip("/")
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with server.lock:
            server.questions.append((self.command, name, None))
            server.times[self.command, name] += 1
            times = server.times[self.command, name]
            server.busy += 1
            server.most = max(server.most, server.busy)
        time.sleep(server.delay if self.command in server.late else 0)
        status, answer = server.change(name, times, body) or (200, b"")
        path = server.folder / name
        if status == 200 and self.command == "PUT":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        elif status == 200:
            status = 204 if path.exists() else 404
            path.unlink(missing_ok=True)
        with server.lock:
            server.busy -= 1
        self.send_response(status)
        if status != 204:
            self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer if status != 204 else b"")

    do_DELETE = do_PUT

    def find(self, path, body, part):
        if not path.is_file():
            return 404, b""
        if part is None:
            return 200, body
        start, end = part.removeprefix("bytes=").split("-")
        body = body[-int(end) :] if not start else body[int(start) : int(end) + 1 if end else None]
        return 206, body

    def log_message(self, *text):
        pass
