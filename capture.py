import sys, torch, numpy as np, json
from transformers import AutoModelForCausalLM, AutoTokenizer

p = sys.argv[1]
t = AutoTokenizer.from_pretrained(p, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(
    p,
    local_files_only=True,
    dtype=torch.float32,
    device_map={"": 0},
    attn_implementation="eager",
    use_kernels=False,
).eval()
story = "At sunset the lighthouse rose above the clouds. Its keeper carried a small lantern up the stairs. He asked two questions. When we talk about weight, the opposite of light is heavy. When we talk about brightness, the opposite of light is dark. Outside, the last clouds drifted away."
ids = t.encode(story, add_special_tokens=False)
if len(ids) % 2:
    ids = t.encode("Once " + story, add_special_tokens=False)
ids = ids[: len(ids) // 2 * 2]
states = []


def hook(_, args, out):
    states.append((out[0] if isinstance(out, tuple) else out)[0].detach().cpu())


with torch.no_grad():
    for layer in [m.model.embed_tokens, *m.model.layers]:
        layer.register_forward_hook(hook)
    m(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
    bank = [
        t.encode(" " + w, add_special_tokens=False)[0]
        for w in "heavy dark light bright weight black white".split()
    ]
    for x in states[-1].split(8):
        bank += m.lm_head(m.model.norm(x.cuda())).topk(2).indices.flatten().tolist()
    bank = list(dict.fromkeys(bank))
    W = (m.lm_head.weight[bank] * m.model.norm.weight).cpu().double().numpy()
X = torch.stack(states).double().numpy()
if len(sys.argv) > 2:
    np.savez(sys.argv[2], X=X, W=W)
d = dict(
    tokens=[t.decode([i]) for i in ids],
    words=[t.decode([i]) for i in bank],
    eps=m.config.rms_norm_eps,
    G=(X @ X.transpose(0, 2, 1) / X.shape[-1]).tolist(),
    P=(X @ W.T).tolist(),
)
f = np.fft.rfft(X, axis=1)
a = (abs(f) ** 2).sum(2)
a[:, 1:-1] *= 2
d["energy"] = a.tolist()
err = 0
for g in [np.sin, np.cos]:
    y = X
    stack = []
    for i in range(16):
        z = np.fft.irfft(
            f
            * (g(np.arange(f.shape[1]) * np.pi / X.shape[1]) ** 2).__pow__(2**i)[
                :, None
            ],
            axis=1,
        )
        stack.append(y - z)
        y = z
    for r in reversed(stack):
        y = y + r
    err = max(err, float(abs(y - X).max()))
d["err"] = err
print(d["tokens"], X.shape, err, flush=True)
open("data.js", "w").write("const D=" + json.dumps(d, separators=(",", ":")) + ";")
