"""KV-Shrink core: GPT with switchable KV heads (MHA / GQA / MQA), real KV cache, training and benchmarks."""
import json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

CFG = dict(d=128, layers=4, heads=8, block=128, batch=24, steps=1500, lr=2e-3, warmup=100, seed=42,
           threads=2, variants={"MHA": 8, "GQA-2": 2, "MQA": 1})
BIG = dict(d=512, layers=8, heads=8)          # untrained config, used only for the long-context scaling benchmark
BENCH_CTX = [256, 512, 1024, 2048, 4096]


# ---------------------------------------------------------------- data
def load_text(path):
    t = open(path, encoding="utf-8").read()
    chars = sorted(set(t))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in t], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], chars


def get_batch(data, block, batch, gen):
    ix = torch.randint(len(data) - block - 1, (batch,), generator=gen)
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])
    return x, y


# ---------------------------------------------------------------- model
class Attention(nn.Module):
    def __init__(self, d, heads, kv_heads):
        super().__init__()
        assert heads % kv_heads == 0
        self.H, self.G, self.hd = heads, kv_heads, d // heads
        self.q = nn.Linear(d, heads * self.hd, bias=False)
        self.k = nn.Linear(d, kv_heads * self.hd, bias=False)
        self.v = nn.Linear(d, kv_heads * self.hd, bias=False)
        self.o = nn.Linear(heads * self.hd, d, bias=False)

    def forward(self, x, cache=None, start=0):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.H, self.hd).transpose(1, 2)    # B,H,T,hd
        k = self.k(x).view(B, T, self.G, self.hd).transpose(1, 2)    # B,G,T,hd
        v = self.v(x).view(B, T, self.G, self.hd).transpose(1, 2)
        R = self.H // self.G
        if cache is None:                                            # training / full-sequence eval
            k, v = k.repeat_interleave(R, 1), v.repeat_interleave(R, 1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            K, V = cache
            K[:, :, start:start + T] = k
            V[:, :, start:start + T] = v
            if T == 1:                                               # decode: grouped attention reads each KV head once
                kk, vv = K[:, :, :start + 1], V[:, :, :start + 1]
                qg = q.view(B, self.G, R, self.hd)
                s = torch.einsum("bgrd,bgtd->bgrt", qg, kk) / math.sqrt(self.hd)
                y = torch.einsum("bgrt,bgtd->bgrd", s.softmax(-1), vv).reshape(B, self.H, 1, self.hd)
            else:                                                    # prefill from position 0
                kk, vv = k.repeat_interleave(R, 1), v.repeat_interleave(R, 1)
                y = F.scaled_dot_product_attention(q, kk, vv, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, self.H * self.hd))


class Block(nn.Module):
    def __init__(self, d, heads, kv_heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads, kv_heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cache=None, start=0):
        x = x + self.attn(self.ln1(x), cache, start)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d, layers, heads, kv_heads, block):
        super().__init__()
        self.d, self.L, self.H, self.G, self.block, self.hd = d, layers, heads, kv_heads, block, d // heads
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList([Block(d, heads, kv_heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, 0.02)

    def new_cache(self, B, T):
        z = lambda: torch.zeros(B, self.G, T, self.hd)
        return [(z(), z()) for _ in range(self.L)]

    def forward(self, idx, cache=None, start=0):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(start, start + T))
        for i, b in enumerate(self.blocks):
            x = b(x, None if cache is None else cache[i], start)
        return self.head(self.ln(x))

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=20):
        """Autoregressive generation with the KV cache. Returns (tokens, seconds_per_token, cache_bytes_used)."""
        self.eval()
        B, T0 = idx.shape
        n = min(n, self.block - T0)
        cache = self.new_cache(B, T0 + n)
        logits = self(idx, cache, 0)[:, -1]
        out, times = [idx], []
        for i in range(n):
            t0 = time.perf_counter()
            if top_k:
                v, _ = logits.topk(top_k)
                logits = logits.masked_fill(logits < v[:, [-1]], -1e9)
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1)
            out.append(nxt)
            if i < n - 1:
                logits = self(nxt, cache, T0 + i)[:, -1]
            times.append(time.perf_counter() - t0)
        return torch.cat(out, 1), float(np.mean(times)), kv_bytes(self, T0 + n, B)


def kv_bytes(model, T, B=1, dtype_bytes=4):
    return 2 * model.L * model.G * model.hd * T * B * dtype_bytes


def kv_bytes_formula(L, G, hd, T, B=1, dtype_bytes=2):
    return 2 * L * G * hd * T * B * dtype_bytes


def make(cfg, vocab, kv):
    return GPT(vocab, cfg["d"], cfg["layers"], cfg["heads"], kv, cfg["block"])


# ---------------------------------------------------------------- train / eval
@torch.no_grad()
def val_loss(model, data, cfg, iters=60):
    model.eval()
    g = torch.Generator().manual_seed(123)
    ls = []
    for _ in range(iters):
        x, y = get_batch(data, cfg["block"], 32, g)
        ls.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
    return float(np.mean(ls))


def train(model, tr, va, cfg, log=print):
    torch.set_num_threads(cfg["threads"])
    g = torch.Generator().manual_seed(cfg["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    S = cfg["steps"]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / cfg["warmup"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / S))))
    t0, hist = time.time(), []
    for s in range(S):
        model.train()
        x, y = get_batch(tr, cfg["block"], cfg["batch"], g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        if (s + 1) % 250 == 0 or s == S - 1:
            vl = val_loss(model, va, cfg, 20)
            hist.append(dict(step=s + 1, train=loss.item(), val=vl))
            log(f"  step {s + 1}/{S} train {loss.item():.3f} val {vl:.3f} ({time.time() - t0:.0f}s)")
    return hist, time.time() - t0


# ---------------------------------------------------------------- benchmarks
@torch.no_grad()
def decode_bench(model, ctx, B=8, n=24, reps=2):
    """ms per decoded token with a cache already holding `ctx` tokens (contents random: latency does not depend on them)."""
    model.eval()
    cache = model.new_cache(B, ctx + n + 1)
    for K, V in cache:
        K[:, :, :ctx].normal_(); V[:, :, :ctx].normal_()
    tok = torch.randint(0, 60, (B, 1))
    best = 1e9
    for _ in range(reps):
        for _ in range(3):
            model(tok, cache, ctx)
        t0 = time.perf_counter()
        for i in range(n):
            model(tok, cache, ctx + i)
        best = min(best, (time.perf_counter() - t0) / n * 1000)
    return best


def scaling_bench(vocab=65, ctxs=BENCH_CTX, B=4, variants=None, log=print):
    variants = variants or CFG["variants"]
    rows = []
    for name, kv in variants.items():
        torch.manual_seed(0)
        m = GPT(vocab, BIG["d"], BIG["layers"], BIG["heads"], kv, max(ctxs) + 40)
        for c in ctxs:
            ms = decode_bench(m, c, B=B, n=8, reps=1)
            rows.append(dict(variant=name, kv_heads=kv, ctx=c, batch=B, ms_per_token=ms,
                             tokens_per_sec=B * 1000 / ms, kv_mb=kv_bytes(m, c, B) / 2**20))
            log(f"  {name} ctx {c}: {ms:.1f} ms/token, KV {rows[-1]['kv_mb']:.1f} MB")
    return rows


def users_supported(gpu_gb, weights_gb, L=32, hd=128, ctx=4096, kv_list=(32, 8, 1)):
    """Analytic: concurrent full-context users that fit in GPU memory (fp16), Llama-2-7B-like shape."""
    out = []
    for g in kv_list:
        per = kv_bytes_formula(L, g, hd, ctx) / 2**30
        out.append(dict(kv_heads=g, gb_per_user=per, users=int((gpu_gb - weights_gb) // per)))
    return out


def run(data="data/input.txt", out="artifacts", log=print, **over):
    cfg = dict(CFG, **over)
    torch.set_num_threads(cfg["threads"])
    tr, va, chars = load_text(data)
    os.makedirs(out, exist_ok=True)
    rows = []
    for name, kv in cfg["variants"].items():
        log(f"[{name}] kv_heads={kv}")
        torch.manual_seed(cfg["seed"])
        m = make(cfg, len(chars), kv)
        hist, sec = train(m, tr, va, cfg, log)
        vl = val_loss(m, va, cfg)
        ctxs = [32, 64, 96]
        dec = {c: decode_bench(m, c) for c in ctxs}
        rows.append(dict(variant=name, kv_heads=kv, params=sum(p.numel() for p in m.parameters()), val_loss=vl,
                         ppl=math.exp(vl), bpc=vl / math.log(2), train_sec=sec, history=hist,
                         kv_bytes_per_token=kv_bytes(m, 1), kv_kb_full_ctx=kv_bytes(m, cfg["block"]) / 1024,
                         decode_ms=dec))
        torch.save(dict(state=m.state_dict(), cfg=cfg, kv=kv, chars=chars), os.path.join(out, f"{name}.pt"))
        log(f"  val loss {vl:.4f} ppl {math.exp(vl):.3f} bpc {vl / math.log(2):.3f}")
    log("scaling benchmark (untrained larger model)")
    scal = scaling_bench(len(chars), log=log)
    res = dict(config=cfg, big=BIG, variants=rows, scaling=scal,
               users=dict(a100_80gb=users_supported(80, 14), rtx_24gb=users_supported(24, 14)))
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    res = json.load(open(os.path.join(out, "results.json")))   # JSON round-trip: same keys as app.py sees
    plots(res, out)
    return res


def plots(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V, S = res["variants"], res["scaling"]
    names = [v["variant"] for v in V]
    col = {"MHA": "#c0392b", "GQA-2": "#2e86c1", "MQA": "#27ae60"}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].bar(names, [v["kv_kb_full_ctx"] for v in V], color=[col.get(n) for n in names]); ax[0].set_title("KV cache per sequence (KB, full context)")
    ax[1].bar(names, [v["ppl"] for v in V], color=[col.get(n) for n in names]); ax[1].set_title("Validation perplexity (lower is better)")
    lo = min(v["ppl"] for v in V); ax[1].set_ylim(lo * 0.97, max(v["ppl"] for v in V) * 1.02)
    ax[2].bar(names, [v["params"] / 1e6 for v in V], color=[col.get(n) for n in names]); ax[2].set_title("Parameters (M)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "quality_memory.png"), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for n in names:
        r = [s for s in S if s["variant"] == n]
        ax[0].plot([s["ctx"] for s in r], [s["ms_per_token"] for s in r], "o-", label=n, color=col.get(n))
        ax[1].plot([s["ctx"] for s in r], [s["kv_mb"] for s in r], "o-", label=n, color=col.get(n))
    ax[0].set_title("Decode latency vs context (batch 4)"); ax[0].set_xlabel("context (tokens)"); ax[0].set_ylabel("ms / token")
    ax[1].set_title("KV cache size vs context (batch 4)"); ax[1].set_xlabel("context (tokens)"); ax[1].set_ylabel("MB"); ax[1].set_yscale("log")
    for a in ax: a.grid(alpha=.3); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "scaling.png"), dpi=150); plt.close(fig)


def load_models(out="artifacts"):
    ms = {}
    for n in ["MHA", "GQA-2", "MQA"]:
        ck = torch.load(os.path.join(out, f"{n}.pt"), map_location="cpu")
        chars = ck["chars"]
        m = make(ck["cfg"], len(chars), ck["kv"]); m.load_state_dict(ck["state"]); ms[n] = m.eval()
    return ms, chars, json.load(open(os.path.join(out, "results.json")))


if __name__ == "__main__":
    import sys
    run(steps=int(sys.argv[1]) if len(sys.argv) > 1 else CFG["steps"])
