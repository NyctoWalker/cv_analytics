import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.server.routes import stream_stats

ws_router = APIRouter()

_active_sockets: set[WebSocket] = set()


@ws_router.websocket("/ws/stream")
async def stream_ws(websocket: WebSocket):
    await websocket.accept()
    _active_sockets.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _active_sockets.discard(websocket)


async def broadcast_stats():
    while True:
        await asyncio.sleep(0.5)
        if not _active_sockets:
            continue
        for stats in stream_stats.values():
            dead: list[WebSocket] = []
            for ws in _active_sockets:
                try:
                    await ws.send_json(stats)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                _active_sockets.discard(ws)
