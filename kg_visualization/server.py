from __future__ import annotations

"""kg_visualization/server.py — 标准库HTTP服务（本地工具，默认只绑127.0.0.1）。

路由逻辑放在纯函数 dispatch 中（不依赖套接字），单元测试可直接调用。
"""

import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import qa
from data_access import KgReader
from graph_data import MAX_OVERVIEW_NODES, build_graph

JSON_TYPE = "application/json; charset=utf-8"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
}
STATIC_FILES = ("/", "/index.html", "/app.js", "/litegraph.js", "/style.css",
                "/vendor/g6.min.js")


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def error(status: int, message: str) -> tuple[int, bytes, str]:
    return status, json_bytes({"error": message}), JSON_TYPE


def read_static(web_dir: Path, path: str) -> tuple[int, bytes, str] | None:
    if path not in STATIC_FILES:
        return None
    name = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
    file_path = web_dir / name
    if not file_path.is_file():
        return error(404, f"缺少前端文件：{name}")
    return 200, file_path.read_bytes(), CONTENT_TYPES[file_path.suffix]


def api_graph(reader: KgReader, query: dict) -> tuple[int, bytes, str]:
    mode = (query.get("mode") or ["overview"])[0]
    if mode not in ("overview", "full"):
        return error(400, "mode必须是overview或full")
    # 默认核心子图规模取自 graph_data.MAX_OVERVIEW_NODES（单一配置点）
    raw_limit = (query.get("limit") or [str(MAX_OVERVIEW_NODES)])[0]
    try:
        limit = int(raw_limit)
    except ValueError:
        return error(400, "limit必须是整数")
    if not 1 <= limit <= 20000:
        return error(400, "limit必须在1到20000之间")
    return 200, json_bytes(build_graph(reader, mode, limit)), JSON_TYPE


def api_search(reader: KgReader, query: dict) -> tuple[int, bytes, str]:
    values = query.get("q")
    if not values or not values[0].strip():
        return error(400, "缺少查询参数q")
    raw_limit = (query.get("limit") or ["100"])[0]
    try:
        limit = int(raw_limit)
    except ValueError:
        return error(400, "limit必须是整数")
    if not 1 <= limit <= 100:
        return error(400, "limit必须在1到100之间")
    return 200, json_bytes(reader.search(values[0].strip(), limit)), JSON_TYPE


def api_entity(reader: KgReader, path: str) -> tuple[int, bytes, str]:
    parts = path.strip("/").split("/")
    # /api/entity/{id}
    if len(parts) != 3 or parts[0] != "api" or parts[1] != "entity":
        return error(404, "未知路径")
    try:
        entity_id = int(parts[2])
    except ValueError:
        return error(400, "实体id必须是整数")
    detail = reader.entity_detail(entity_id)
    if detail is None:
        return error(404, f"实体#{entity_id}不存在")
    return 200, json_bytes(detail), JSON_TYPE


def api_relation_sources(reader: KgReader, query: dict) -> tuple[int, bytes, str]:
    try:
        head = int((query.get("head") or [""])[0])
        tail = int((query.get("tail") or [""])[0])
    except ValueError:
        return error(400, "head/tail必须是整数")
    values = query.get("relation")
    if not values or not values[0].strip():
        return error(400, "缺少查询参数relation")
    return 200, json_bytes(
        reader.relation_sources(head, values[0].strip(), tail)
    ), JSON_TYPE


def serve_media(reader: KgReader, path: str) -> tuple[int, bytes, str]:
    parts = path.strip("/").split("/")
    # /media/{image|video|audio}/{相对路径...}
    if len(parts) < 3 or parts[0] != "media":
        return error(404, "未知路径")
    media_type = parts[1]
    rel = unquote("/".join(parts[2:]))
    resolved = reader.resolve_media_path(media_type, rel)
    if resolved is None:
        return error(404, "媒体文件不存在")
    content_type = (
        CONTENT_TYPES[resolved.suffix.lower()]
        if resolved.suffix.lower() in CONTENT_TYPES
        else (mimetypes.guess_type(resolved.name)[0] or "application/octet-stream")
    )
    return 200, resolved.read_bytes(), content_type


def dispatch(path: str, reader: KgReader, web_dir: Path) -> tuple[int, bytes, str]:
    """按路径分发请求。返回(status, body, content_type)。"""
    parsed = urlparse(path)
    route = parsed.path
    query = parse_qs(parsed.query)
    static = read_static(web_dir, route)
    if static is not None:
        return static
    if route == "/api/stats":
        return 200, json_bytes(reader.stats()), JSON_TYPE
    if route == "/api/graph":
        return api_graph(reader, query)
    if route == "/api/search":
        return api_search(reader, query)
    if route == "/api/relation/sources":
        return api_relation_sources(reader, query)
    if route.startswith("/api/entity/"):
        return api_entity(reader, route)
    if route.startswith("/media/"):
        return serve_media(reader, route)
    return error(404, "未知路径")


def parse_qa_request(body: bytes) -> tuple[str | None, str | None]:
    """解析问答请求体。返回(question, None)或(None, 错误信息)。"""
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "请求体必须是有效JSON"
    if not isinstance(payload, dict):
        return None, "请求体必须是JSON对象"
    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        return None, "缺少问题内容"
    return question, None


class VisualizerHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        status, body, content_type = dispatch(
            self.path, self.server.reader, self.server.web_dir,
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/qa":
            self._json_response(404, {"error": "未知路径"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        question, parse_error = parse_qa_request(raw)
        if parse_error:
            self._json_response(400, {"error": parse_error})
            return
        client, setup_error = qa.build_client()
        if setup_error:
            self._json_response(503, {"error": setup_error})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            for frame in qa.handle_qa(self.server.reader, client, question):
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # 客户端断开/点击停止：静默停掉上游
        except Exception:  # noqa: BLE001 防御：流内意外错误不拖垮服务线程
            try:
                self.wfile.write(
                    qa.sse_frame("error", {"message": "服务内部错误"}).encode("utf-8")
                )
                self.wfile.flush()
            except OSError:
                pass

    def _json_response(self, status: int, payload: dict) -> None:
        body = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", JSON_TYPE)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass  # 本地工具：静默常规请求日志，错误仍由log_error输出


class VisualizerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, reader: KgReader, web_dir: Path):
        super().__init__(address, VisualizerHandler)
        self.reader = reader
        self.web_dir = Path(web_dir)


def serve(
    reader: KgReader,
    web_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = False,
) -> None:
    server = VisualizerServer((host, port), reader, web_dir)
    url = f"http://{host}:{port}/"
    print(f"MMKG 知识图谱可视化已启动：{url}（Ctrl+C 停止）")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        server.server_close()
