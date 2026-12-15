"""Measures inference speed: plain NumPy vs OpenVINO on each Intel device. Run: python bench.py"""
import json, time, numpy as np, openvino as ov

W = {k: np.array(v, np.float32) for k, v in json.load(open("weights.json")).items()}
x = np.random.rand(8, 12).astype(np.float32)
def numpy_infer(x):
    h = np.maximum(0, x @ W["W1"] + W["b1"]); h = np.maximum(0, h @ W["W2"] + W["b2"])
    return 1 / (1 + np.exp(-(h @ W["W3"] + W["b3"])))
def timeit(f, n=3000):
    for _ in range(100): f()
    t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1000
core = ov.Core()
print(f"NumPy            : {timeit(lambda: numpy_infer(x)):.4f} ms per batch")
for d in core.available_devices:
    try:
        c = core.compile_model("model.xml", d)
        print(f"OpenVINO {d:<8}: {timeit(lambda: c(x)):.4f} ms per batch")
    except Exception as e:
        print(f"OpenVINO {d:<8}: not usable ({str(e)[:50]})")
