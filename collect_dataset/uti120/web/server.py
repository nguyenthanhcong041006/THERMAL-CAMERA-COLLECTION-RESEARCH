"""FastAPI web server for the UTi120 thermal camera.

Frames are pushed to browsers over a WebSocket as compact binary packets:

    [uint32 LE header length N][N bytes JSON header]
    [W*H uint8 normalised image][W*H int16 LE temperatures (°C * scale)]

The browser applies the colour palette, overlays and measurements itself, so
palette changes, probes, ROI, isotherm, alarm and graph are instant and
per-tab. Settings that affect acquisition (emissivity, brightness, flip...)
are sent back over the same WebSocket and shared by every open tab.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..constants import EMISSIVITY_PRESETS, MAX_PROBES, ALARM_SOURCES
from ..palettes import PALETTES, apply_palette
from .engine import CameraEngine, CAL_INTERVALS, DEFAULT_SETTINGS, TEMP_SCALE
from .recorder import (
    DEFAULT_PHOTO_CFG, PhotoService, Recorder, Storage, list_dir, probe_codecs,
)

IMAGE_KEYS = ("brightness", "contrast", "tff_std", "flip", "rotation", "lock_range")

__all__ = ["create_app", "main"]

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_PORT = 8120


def _palette_luts() -> list[dict]:
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    out = []
    for i, (name, _) in enumerate(PALETTES):
        bgr = apply_palette(ramp, i).reshape(256, 3)
        out.append({"name": name, "lut": bgr[:, ::-1].astype(int).tolist()})
    return out


class _Client:
    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.frame: bytes | None = None
        self.texts: list[str] = []
        self.wake = asyncio.Event()


class Hub:
    """Fans engine output out to connected WebSocket clients (latest-frame-wins)."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[_Client] = set()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    # called from the engine thread
    def push_frame(self, packet: bytes) -> None:
        if self.loop is not None and self.clients:
            self.loop.call_soon_threadsafe(self._deliver_frame, packet)

    def push_status(self, status: dict) -> None:
        if self.loop is not None and self.clients:
            text = json.dumps(status, ensure_ascii=False)
            self.loop.call_soon_threadsafe(self._deliver_text, text)

    # run on the event loop
    def _deliver_frame(self, packet: bytes) -> None:
        for c in self.clients:
            c.frame = packet
            c.wake.set()

    def _deliver_text(self, text: str) -> None:
        for c in self.clients:
            c.texts.append(text)
            c.wake.set()


def create_app(demo: bool = False) -> FastAPI:
    storage = Storage()
    engine = CameraEngine(demo=demo, initial_settings=storage.engine_settings)
    photos = PhotoService(engine, storage)
    recorder = Recorder(engine, storage, photos)
    hub = Hub()
    palettes = _palette_luts()
    save_timer: dict[str, asyncio.TimerHandle | None] = {"h": None}

    def persist_engine_settings() -> None:
        """Debounced save of camera settings so they survive a restart."""
        loop = hub.loop
        if loop is None:
            return

        def _save() -> None:
            storage.engine_settings = dict(engine.settings)
            storage.save()
        if save_timer["h"] is not None:
            save_timer["h"].cancel()
        save_timer["h"] = loop.call_later(1.5, _save)

    def probe() -> None:
        recorder.codecs = probe_codecs()
        if not recorder.codecs.get(recorder.cfg["codec"]):
            ok = [k for k, v in recorder.codecs.items() if v]
            if ok:
                recorder.cfg["codec"] = ok[0]
        recorder.emit()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        hub.bind(loop)
        storage.ensure()
        engine.add_frame_listener(hub.push_frame)
        engine.add_status_listener(hub.push_status)
        recorder.add_listener(hub.push_status)
        engine.start()
        threading.Thread(target=probe, name="codec-probe", daemon=True).start()
        try:
            yield
        finally:
            await loop.run_in_executor(None, lambda: recorder.stop("server dừng", wait=15))
            await loop.run_in_executor(None, engine.stop)

    app = FastAPI(title="UTi120 Thermal Web", version=__version__, lifespan=lifespan)
    app.state.engine = engine
    app.state.recorder = recorder

    def run_blocking(fn, *args):
        return asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def bad(e: Exception, code: int = 400) -> HTTPException:
        return HTTPException(status_code=code, detail=str(e))

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/config")
    async def config() -> JSONResponse:
        return JSONResponse({
            "version": __version__,
            "palettes": palettes,
            "emissivity_presets": [
                {"name": n, "value": v} for n, v in EMISSIVITY_PRESETS if v is not None
            ],
            "alarm_sources": [{"name": n, "key": k} for n, k in ALARM_SOURCES],
            "defaults": DEFAULT_SETTINGS,
            "max_probes": MAX_PROBES,
            "temp_scale": TEMP_SCALE,
            "cal_intervals": CAL_INTERVALS,
        })

    @app.get("/api/status")
    async def status() -> JSONResponse:
        return JSONResponse(engine.status())

    # ---------------------------------------------------------- storage
    @app.get("/api/storage")
    async def storage_info() -> JSONResponse:
        return JSONResponse(await run_blocking(storage.info))

    @app.post("/api/storage")
    async def storage_set(body: dict = Body(...)) -> JSONResponse:
        if recorder.active:
            raise bad(RuntimeError("Không thể đổi thư mục khi đang ghi"), 409)
        try:
            await run_blocking(storage.set_root, body.get("path"))
        except (ValueError, OSError) as e:
            raise bad(e)
        return JSONResponse(await run_blocking(storage.info))

    @app.get("/api/fs/list")
    async def fs_list(path: str | None = None) -> JSONResponse:
        try:
            return JSONResponse(await run_blocking(list_dir, path))
        except (ValueError, OSError) as e:
            raise bad(e)

    @app.post("/api/fs/mkdir")
    async def fs_mkdir(body: dict = Body(...)) -> JSONResponse:
        name = str(body.get("name", "")).strip()
        if not name or any(ch in name for ch in '<>:"/\\|?*') or name in (".", ".."):
            raise bad(ValueError("Tên thư mục không hợp lệ"))
        target = Path(str(body.get("path", ""))) / name
        try:
            target.mkdir(parents=False, exist_ok=False)
        except OSError as e:
            raise bad(e)
        return JSONResponse({"path": str(target)})

    @app.post("/api/fs/open")
    async def fs_open(body: dict = Body(...)) -> JSONResponse:
        which = body.get("target", "root")
        p = {"photos": storage.photos, "videos": storage.videos}.get(which, storage.root)
        if which == "session" and recorder.session_dir is not None:
            p = recorder.session_dir
        if body.get("path"):
            p = _inside_root(Path(str(body["path"])))
            if not p.is_dir():
                raise HTTPException(status_code=404, detail="Không tìm thấy thư mục")
        p.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(p))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(p)])
            else:
                subprocess.Popen(["xdg-open", str(p)])
        except OSError as e:
            raise bad(e)
        return JSONResponse({"opened": str(p)})

    def _inside_root(p: Path) -> Path:
        root = storage.root.resolve()
        rp = p.resolve()
        if rp != root and root not in rp.parents:
            raise HTTPException(status_code=403, detail="Ngoài thư mục lưu")
        return rp

    @app.get("/api/file")
    async def get_file(path: str) -> FileResponse:
        rp = _inside_root(Path(path))
        if not rp.is_file():
            raise HTTPException(status_code=404, detail="Không tìm thấy file")
        return FileResponse(rp, filename=rp.name)

    @app.get("/api/recent")
    async def recent(limit: int = 12) -> JSONResponse:
        def scan() -> dict:
            out_photos, out_sessions = [], []
            if storage.photos.is_dir():
                pngs = sorted(storage.photos.glob("IMG_*_color.png"), key=lambda f: f.name, reverse=True)
                for f in pngs[:limit]:
                    out_photos.append({"name": f.name[:-10], "png": str(f), "size": f.stat().st_size})
            sessions = []
            for d in (storage.videos, storage.photos):
                if d.is_dir():
                    sessions += [s for s in d.iterdir() if s.is_dir() and s.name.startswith(("REC_", "TL_"))]
            sessions.sort(key=lambda s: s.name.split("_", 1)[1], reverse=True)
            for s in sessions[:limit]:
                info = {"name": s.name, "path": str(s)}
                try:
                    j = json.loads((s / "session.json").read_text(encoding="utf-8"))
                    info.update(created=j.get("created"), ended=j.get("ended"),
                                stop_reason=j.get("stop_reason"), segments=len(j.get("segments", [])),
                                mode=j.get("record_config", {}).get("mode"))
                except (OSError, ValueError):
                    pass
                try:
                    info["bytes"] = sum(f.stat().st_size for f in s.rglob("*") if f.is_file())
                except OSError:
                    pass
                out_sessions.append(info)
            return {"photos": out_photos, "sessions": out_sessions}
        return JSONResponse(await run_blocking(scan))

    # ----------------------------------------------------------- photos
    @app.get("/api/photo/config")
    async def photo_cfg_get() -> JSONResponse:
        return JSONResponse(storage.photo_cfg)

    @app.put("/api/photo/config")
    async def photo_cfg_put(body: dict = Body(...)) -> JSONResponse:
        cfg = {**storage.photo_cfg}
        for k in DEFAULT_PHOTO_CFG:
            if k in body:
                cfg[k] = int(min(16, max(1, int(body[k])))) if k == "scale" else bool(body[k])
        storage.photo_cfg = cfg
        await run_blocking(storage.save)
        return JSONResponse(cfg)

    @app.post("/api/photo/capture")
    async def photo_capture() -> JSONResponse:
        try:
            res = await run_blocking(photos.capture)
        except RuntimeError as e:
            raise bad(e, 409)
        except OSError as e:
            raise bad(e, 500)
        logger.info("Photo saved: %s (%s)", res["name"], ", ".join(res["files"]))
        return JSONResponse(res)

    # --------------------------------------------------------- recording
    @app.get("/api/record")
    async def record_status() -> JSONResponse:
        return JSONResponse(recorder.status())

    @app.put("/api/record/config")
    async def record_config(body: dict = Body(...)) -> JSONResponse:
        try:
            return JSONResponse(await run_blocking(recorder.save_config, body))
        except (ValueError, TypeError) as e:
            raise bad(e)
        except RuntimeError as e:
            raise bad(e, 409)

    @app.post("/api/record/start")
    async def record_start(body: dict | None = Body(None)) -> JSONResponse:
        try:
            return JSONResponse(await run_blocking(recorder.start, body))
        except (ValueError, TypeError) as e:
            raise bad(e)
        except (RuntimeError, OSError) as e:
            raise bad(e, 409)

    @app.post("/api/record/stop")
    async def record_stop() -> JSONResponse:
        await run_blocking(lambda: recorder.stop("người dùng dừng", wait=15))
        return JSONResponse(recorder.status())

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        client = _Client(ws)
        hub.clients.add(client)
        client.texts.append(json.dumps(engine.status(), ensure_ascii=False))
        client.texts.append(json.dumps(recorder.status(), ensure_ascii=False))
        client.wake.set()

        async def sender() -> None:
            while True:
                await client.wake.wait()
                client.wake.clear()
                texts, client.texts = client.texts, []
                for t in texts:
                    await ws.send_text(t)
                frame, client.frame = client.frame, None
                if frame is not None:
                    await ws.send_bytes(frame)

        send_task = asyncio.create_task(sender())
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                cmd = msg.get("cmd")
                try:
                    if cmd == "set":
                        engine.set_setting(str(msg["key"]), msg["value"])
                        persist_engine_settings()
                    elif cmd == "shutter":
                        engine.request_shutter()
                    elif cmd == "nuc":
                        engine.request_nuc()
                    elif cmd == "reset":
                        for k in IMAGE_KEYS:
                            engine.set_setting(k, DEFAULT_SETTINGS[k])
                        persist_engine_settings()
                except (KeyError, ValueError, TypeError) as e:
                    await ws.send_text(json.dumps(
                        {"type": "error", "message": f"Lệnh không hợp lệ: {e}"},
                        ensure_ascii=False))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.clients.discard(client)
            send_task.cancel()

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host if host != "0.0.0.0" else "", port))
            return True
        except OSError:
            return False


def _lan_ips() -> list[str]:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    return sorted(ips)


def main() -> None:
    parser = argparse.ArgumentParser(description="UTi120 thermal camera — web interface")
    parser.add_argument("--host", default="127.0.0.1",
                        help="địa chỉ lắng nghe (mặc định 127.0.0.1; dùng 0.0.0.0 để mở cho mạng LAN)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"cổng (mặc định {DEFAULT_PORT})")
    parser.add_argument("--demo", action="store_true", help="chạy với dữ liệu giả lập, không cần camera")
    parser.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    parser.add_argument("--debug", action="store_true", help="log chi tiết")
    args = parser.parse_args()

    # Never crash on consoles that cannot encode Vietnamese text
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    port = args.port
    for candidate in range(args.port, args.port + 20):
        if _port_free(args.host, candidate):
            port = candidate
            break
    else:
        raise SystemExit(f"Không tìm được cổng trống từ {args.port} đến {args.port + 19}")
    if port != args.port:
        logger.warning("Cổng %d đang bận, dùng cổng %d", args.port, port)

    local_url = f"http://127.0.0.1:{port}/"
    print("=" * 60)
    print(f"  UTi120 Thermal Web {'(DEMO) ' if args.demo else ''}đang chạy tại: {local_url}")
    if args.host == "0.0.0.0":
        for ip in _lan_ips():
            print(f"  Truy cập từ máy khác trong mạng LAN: http://{ip}:{port}/")
    print("  Nhấn Ctrl+C để dừng.")
    print("=" * 60, flush=True)

    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(local_url)).start()

    import uvicorn
    app = create_app(demo=args.demo)
    _install_console_close_handler(app.state.recorder)
    uvicorn.run(app, host=args.host, port=port,
                log_level="debug" if args.debug else "warning")


_console_handler_ref = None


def _install_console_close_handler(recorder: Recorder) -> None:
    """Finalize recordings when the console window is closed (Windows).

    Closing the console kills the process ~5 s later without running Python
    cleanup; an unfinalized MP4 is unplayable. Stopping the recorder here
    releases the video writers so files stay valid.
    """
    global _console_handler_ref
    if sys.platform != "win32":
        return
    HandlerRoutine = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)

    def handler(ctrl_type: int) -> int:
        if ctrl_type in (2, 5, 6):  # CTRL_CLOSE, CTRL_LOGOFF, CTRL_SHUTDOWN
            try:
                recorder.stop("cửa sổ server bị đóng", wait=4.0)
            except Exception:
                pass
        return 0  # continue with default handling

    _console_handler_ref = HandlerRoutine(handler)
    try:
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_handler_ref, True)
    except Exception:
        _console_handler_ref = None
