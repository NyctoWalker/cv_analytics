import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query

from src.server.routes import stream_stats

ws_router = APIRouter()

_active_sockets: dict[WebSocket, str] = {}  # ws -> source_url


@ws_router.websocket("/ws/stream")
async def stream_ws(websocket: WebSocket, source: str = Query(None)):
    await websocket.accept()
    _active_sockets[websocket] = source
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _active_sockets.pop(websocket, None)


async def broadcast_stats():
    while True:
        await asyncio.sleep(0.5)
        if not _active_sockets:
            continue
        for ws, source in _active_sockets.items():
            # Find stats for this source
            stats = None
            for s in stream_stats.values():
                if s.get("source") == source:
                    stats = s
                    break
            if not stats:
                continue
            try:
                await ws.send_json(stats)
            except Exception:
                _active_sockets.pop(ws, None)
