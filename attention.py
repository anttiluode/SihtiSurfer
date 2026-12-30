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

# Zero-based block numbers. Interventions are applied AFTER each block.
frames = [
    "When we talk about {}, the opposite of light is",
    "In terms of {}, the opposite of light is",
    "For {}, the opposite of light is",
    "Considering {}, the opposite of light is",
    "Think about {}. The opposite of light is",
    "The subject is {}. The opposite of light is",
    "The category is {}. The opposite of light is",
    "Here we mean {}. The opposite of light is",
    "Use the sense of {}. The opposite of light is",
    "A question about {}: the opposite of light is",
    "Focus on {}. What is the opposite of light? Answer:",
    "This is about {}. What is the opposite of light? Answer:",
]


def encode(s):
    return t.encode(s, add_special_tokens=False)


def one(s):
    (i,) = encode(" " + s)
    return i


W = m.lm_head.weight[[one("heavy"), one("dark")]].detach()
arms = [("clean", None)] + [
    (k, r)
    for k in ["fast", "middle", "slow", "last", "cue", "suffix", "all"]
    for r in [None, 5, 10, 15, 19, 23, 27, "swap19"]
]


def avg(x, n):
    # left pad by replicating first state
    return torch.stack(
        [
            x[:, (torch.arange(x.size(1), device=x.device) - i).clamp_min(0)]
            for i in range(n)
        ]
    ).mean(0)


@torch.no_grad()
def run(prompt):
    ids = [encode(prompt.format(w)) for w in ["weight", "brightness"]]
    assert len(ids[0]) == len(ids[1]) and sum(a != b for a, b in zip(*ids)) == 1
    trace = []

    def change(h, o):
        x = o.view(len(arms), 2, *o.shape[1:])
        if h == 5:
            a = x[0]
            s = avg(a, 8)
            b = avg(a, 2)
            last = torch.zeros_like(a)
            last[:, -1] = a[:, -1] - a[:, -1].mean(0)
            c = next(i for i, (u, v) in enumerate(zip(*ids)) if u != v)
            mean = a.mean(0)
            cue = torch.zeros_like(a)
            cue[:, c] = a[:, c] - mean[c]
            parts = dict(
                cue=cue,
                suffix=a - mean - cue,
                clean=torch.zeros_like(a),
                fast=a - b,
                middle=b - s,
                slow=s,
                last=last,
                all=a - a.mean(0),
            )
            saved.extend(parts[k] for k, r in arms)
            x.sub_(torch.stack(saved))
            for j, (k, r) in enumerate(arms):
                if k == "all":
                    x[j].copy_(mean)
                if k == "cue":
                    x[j, :, c] = mean[c]
                if k == "suffix":
                    x[j, :, c + 1 :] = mean[c + 1 :]
                if k == "last":
                    x[j, :, -1] = mean[-1]
        if h >= 5:
            for j, (k, r) in enumerate(arms):
                if r == h:
                    x[j].add_(saved[j])
                if r == "swap19" and h == 19:
                    x[j].add_(saved[j].flip(0))
            y = x[:, :, -1]
            logits = m.model.norm(y) @ W.T
            d = y[:, 0] - y[:, 1]
            trace.append(
                torch.cat(
                    [
                        logits[:, :, 0] - logits[:, :, 1],
                        d.norm(dim=-1, keepdim=True),
                        torch.nn.functional.cosine_similarity(d, d[:1])[:, None],
                    ],
                    1,
                )
            )

    saved = []

    def hook(i):
        def fn(mod, args, out):
            change(i, out[0] if isinstance(out, tuple) else out)

        return fn

    handles = [
        layer.register_forward_hook(hook(i))
        for i, layer in enumerate(m.model.layers)
        if i >= 5
    ]
    m.model(
        input_ids=torch.tensor(ids, device="cuda").repeat(len(arms), 1), use_cache=False
    )
    for h in handles:
        h.remove()
    return dict(
        prompt=prompt,
        n=len(ids[0]),
        trace=torch.stack(trace, 1).cpu().numpy().round(6).tolist(),
    )


rows = []
for f in frames:
    for prefix in ["", "Now "]:
        rows.append(run(prefix + f))
        print(len(rows), rows[-1]["n"], rows[-1]["trace"][0][-1], flush=True)
PathName = "attention.json"
with open(PathName, "w") as file:
    json.dump(dict(arms=arms, rows=rows), file, allow_nan=False)
