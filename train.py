"""Train the overflow-risk model (NumPy only), export it as an OpenVINO model,
and embed the same weights into index.html for the browser fallback.

Run:  python train.py
Makes: model.xml, model.bin, weights.json  (and patches index.html)
"""
import json, re, numpy as np
import openvino as ov
import openvino.opset13 as ops

rng = np.random.default_rng(7)
# Hidden spawn rate of each zone in the game (garbage + stains per second at day-rate 1.0)
ZONE_RATE = np.array([.05, .07, .05, .05, .08, .06, .04, .07])
LIM = 9           # a zone overflows at 9 jobs
HORIZON = 30      # predict the next 30 seconds
BATCH = 8         # one row per zone
NF = 12           # 4 numeric features + 8 zone one-hot

def day_rate(d):
    return np.array([.5, .5, .64, .64, .82, .82, 1.0, 1.0])[np.clip(d, 1, 8) - 1]

def make_data(n):
    z = rng.integers(0, 8, n)
    day = rng.integers(1, 9, n)
    rain = ((day >= 3) & (rng.random(n) < .3)).astype(float)
    since = rng.uniform(0, 60, n)                      # seconds since the zone was last cleaned
    lam = ZONE_RATE[z] * day_rate(day)                 # jobs per second
    count = np.minimum(10, rng.poisson(lam * since))   # jobs that built up since the last clean
    burst = rain * (rng.random(n) < 1 / 8) * (2 + (day - 3) // 2)   # rain cracks roads: extra potholes
    future = rng.poisson(lam * HORIZON) + burst        # jobs arriving in the next 30 s
    cleared = np.where(rng.random(n) < .6, 0, rng.integers(1, 5, n))  # a random player may clean some
    y = ((count + future - cleared) >= LIM).astype(float)
    X = np.zeros((n, NF))
    X[:, 0] = count / 10; X[:, 1] = since / 60; X[:, 2] = rain; X[:, 3] = day / 8
    X[np.arange(n), 4 + z] = 1
    return X.astype(np.float32), y.astype(np.float32)

def init(i, o):
    return rng.normal(0, np.sqrt(2 / i), (i, o)).astype(np.float32), np.zeros(o, np.float32)

W1, b1 = init(NF, 16); W2, b2 = init(16, 8); W3, b3 = init(8, 1)
params = [W1, b1, W2, b2, W3, b3]

def forward(X, p):
    W1, b1, W2, b2, W3, b3 = p
    h1 = np.maximum(0, X @ W1 + b1); h2 = np.maximum(0, h1 @ W2 + b2)
    return h1, h2, 1 / (1 + np.exp(-(h2 @ W3 + b3)[:, 0]))

X, y = make_data(120000)
Xv, yv = make_data(20000)
print(f"overflow rate in data: {y.mean():.1%}")
m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]; t = 0
pos_w = (1 - y.mean()) / y.mean() * .5   # mild class weighting
for epoch in range(30):
    idx = rng.permutation(len(X))
    for s in range(0, len(X), 256):
        b = idx[s:s + 256]; xb, yb = X[b], y[b]
        h1, h2, p = forward(xb, params)
        w = np.where(yb == 1, pos_w, 1.0)
        dz = (p - yb) * w / len(b)
        gW3 = h2.T @ dz[:, None]; gb3 = np.array([dz.sum()])
        d2 = (dz[:, None] @ params[4].T) * (h2 > 0)
        gW2 = h1.T @ d2; gb2 = d2.sum(0)
        d1 = (d2 @ params[2].T) * (h1 > 0)
        gW1 = xb.T @ d1; gb1 = d1.sum(0)
        grads = [gW1, gb1, gW2, gb2, gW3, gb3]
        t += 1
        for k, (pr, gr) in enumerate(zip(params, grads)):
            m[k] = .9 * m[k] + .1 * gr; v[k] = .999 * v[k] + .001 * gr * gr
            pr -= 3e-3 * (m[k] / (1 - .9 ** t)) / (np.sqrt(v[k] / (1 - .999 ** t)) + 1e-8)
    if epoch % 10 == 9:
        _, _, pv = forward(Xv, params)
        print(f"epoch {epoch+1}: val accuracy {((pv > .5) == yv).mean():.1%}")

_, _, pv = forward(Xv, params)
order = np.argsort(pv); ranks = np.empty(len(pv)); ranks[order] = np.arange(len(pv))
npos = yv.sum(); auc = (ranks[yv == 1].sum() - npos * (npos - 1) / 2) / (npos * (len(yv) - npos))
print(f"validation AUC: {auc:.3f}  (0.5 = random, 1.0 = perfect)")

# ---- export to OpenVINO (fixed batch of 8 zones) ----
W1, b1, W2, b2, W3, b3 = params
x = ops.parameter([BATCH, NF], np.float32, name="features")
h = ops.relu(ops.add(ops.matmul(x, ops.constant(W1), False, False), ops.constant(b1)))
h = ops.relu(ops.add(ops.matmul(h, ops.constant(W2), False, False), ops.constant(b2)))
out = ops.sigmoid(ops.add(ops.matmul(h, ops.constant(W3), False, False), ops.constant(b3)))
ov.save_model(ov.Model([out], [x], "overflow_risk"), "model.xml")
print("saved model.xml + model.bin")

# ---- same weights for the browser fallback ----
r = lambda a: np.round(a, 8).tolist()
W = {"W1": r(W1), "b1": r(b1), "W2": r(W2), "b2": r(b2), "W3": r(W3), "b3": r(b3)}
json.dump(W, open("weights.json", "w"))
try:
    html = open("index.html", encoding="utf-8").read()
    new = "/*MODEL_START*/const MODEL=" + json.dumps(W, separators=(",", ":")) + ";/*MODEL_END*/"
    html = re.sub(r"/\*MODEL_START\*/.*?/\*MODEL_END\*/", lambda _: new, html, flags=re.S)
    open("index.html", "w", encoding="utf-8").write(html)
    print("patched index.html with the trained weights")
except FileNotFoundError:
    print("index.html not found, skipped embedding")
