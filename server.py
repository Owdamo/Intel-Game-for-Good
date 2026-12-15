"""Local OpenVINO inference server + static file host for the game.

Run:  uvicorn server:app --host 127.0.0.1 --port 8000
Then open http://127.0.0.1:8000 in Chrome or Edge.
"""
import time
import numpy as np
import openvino as ov
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

core = ov.Core()
core.set_property({"CACHE_DIR": "ov_cache"})
devices = core.available_devices
device = next((d for d in ("NPU", "GPU", "CPU") if d in devices), "CPU")
try:
    compiled = core.compile_model("model.xml", device)
except Exception as e:  # fall back to CPU if the chosen device fails
    print("Could not use", device, "->", e)
    device = "CPU"
    compiled = core.compile_model("model.xml", device)
print("OpenVINO devices:", devices, "| running on:", device)

app = FastAPI()

@app.websocket("/infer")
async def infer(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()
            x = np.asarray(data["input"], dtype=np.float32).reshape(8, 12)
            t0 = time.perf_counter()
            y = compiled(x)[compiled.output(0)]
            ms = (time.perf_counter() - t0) * 1000
            await ws.send_json({"device": device, "ms": ms, "output": y.ravel().tolist()})
    except Exception:
        pass

app.mount("/", StaticFiles(directory=".", html=True), name="game")
