"""Laptop bridge: browser (WebSocket) <-> Antioch tunnel (TCP 127.0.0.1:56321)."""

import asyncio
import json
from pathlib import Path

from aiohttp import WSMsgType, web

SIM = ("127.0.0.1", 56321)
clients: set[web.WebSocketResponse] = set()
writer: asyncio.StreamWriter | None = None


async def broadcast(text: str) -> None:
    for ws in list(clients):
        try:
            await ws.send_str(text)
        except ConnectionError:
            clients.discard(ws)


async def sim_link() -> None:
    global writer
    while True:
        try:
            reader, writer = await asyncio.open_connection(*SIM)
            await broadcast(json.dumps({"type": "link", "up": True}))
            while line := await reader.readline():
                await broadcast(line.decode().strip())
        except OSError:
            pass
        writer = None
        await broadcast(json.dumps({"type": "link", "up": False}))
        await asyncio.sleep(1)


async def socket_handler(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    clients.add(ws)
    async for message in ws:
        if message.type == WSMsgType.TEXT and writer is not None:
            writer.write(message.data.encode() + b"\n")
            await writer.drain()
    clients.discard(ws)
    return ws


async def index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(Path(__file__).with_name("index.html"))


async def start_link(app: web.Application) -> None:
    app["link"] = asyncio.create_task(sim_link())


app = web.Application()
app.router.add_get("/", index)
app.router.add_get("/ws", socket_handler)
app.on_startup.append(start_link)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8787)
