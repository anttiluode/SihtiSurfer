import json, numpy as np
from pathlib import Path

d = json.load(open("attention.json"))
a = np.array([r["trace"] for r in d["rows"]])
assert a.shape == (24, 57, 23, 4) and np.isfinite(a).all()
for j, (k, r) in enumerate(d["arms"]):
    x = a[:, j]
    if r == 5:
        assert abs(x[:, -1, :2] - a[:, 0, -1, :2]).max() < 0.01
    if r is None:
        print(
            k,
            x[:, -1, :2].mean(0),
            x[:, 1, 2].mean(),
            x[:, 1, 3].mean(),
            ((x[:, -1, 0] > 0) & (x[:, -1, 1] < 0)).astype(int),
        )
        if k == "all":
            assert (x[:, :, 2] == 0).all()
        if k == "last":
            assert (x[:, 0, 2] == 0).all()
html = (
    Path("attention.template.html")
    .read_text(encoding="utf-8-sig")
    .replace("PAYLOAD", json.dumps(d, separators=(",", ":")))
)
Path("attention.html").write_text(html, encoding="utf8")
