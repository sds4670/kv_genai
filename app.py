"""KV-Shrink Streamlit demo. Run: streamlit run app.py"""
import os
import pandas as pd, streamlit as st, torch
import core_kv as ck

st.set_page_config(page_title="KV-Shrink", page_icon="🧠", layout="wide")
ART = os.environ.get("KVSHRINK_ARTIFACTS", "artifacts")
st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#0f2027,#203a43,#2c5364);padding:26px 30px;border-radius:14px;color:#fff;margin-bottom:14px}
.hero h1{margin:0;font-size:2.1rem;color:#fff}.hero p{margin:6px 0 0;color:#cfe3ee;font-size:1.02rem}
.pill{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.8rem;color:#fff;margin-right:6px}
</style>
<div class="hero"><h1>🧠 KV-Shrink</h1><p>Serving more users per GPU: shrinking the Transformer KV cache with Grouped-Query Attention</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return ck.load_models(ART)


try:
    models, chars, res = load()
except Exception as e:
    st.error(f"Artifacts not found in '{ART}'. Run the notebook or `python core_kv.py` first. ({e})")
    st.stop()
stoi = {c: i for i, c in enumerate(chars)}
COL = {"MHA": "#c0392b", "GQA-2": "#2e86c1", "MQA": "#27ae60"}
V = {v["variant"]: v for v in res["variants"]}
torch.set_num_threads(2)

t1, t2, t3, t4 = st.tabs(["✍️ Live generation", "🧮 Capacity calculator", "📊 Benchmarks", "📘 How it works"])

with t1:
    st.write("Same prompt, same seed, three attention variants. The cache is used for every generated token.")
    prompt = st.text_area("Prompt", "ROMEO:\nWhat light through yonder", height=80)
    c1, c2 = st.columns(2)
    n = c1.slider("New tokens", 16, 100, 80)
    temp = c2.slider("Temperature", 0.3, 1.2, 0.8, 0.05)
    if st.button("Generate with all three", type="primary"):
        ids = torch.tensor([[stoi.get(c, 0) for c in prompt][-40:]])
        cols = st.columns(3)
        for col, (name, m) in zip(cols, models.items()):
            m.generate(ids, 8, temp)  # warm-up so timing is fair
            spt = 1e9
            for _ in range(5):  # best of 5 runs removes scheduler noise
                torch.manual_seed(7)
                out, s_, nb = m.generate(ids, n, temp)
                spt = min(spt, s_)
            txt = "".join(chars[i] for i in out[0].tolist())
            col.markdown(f"<span class='pill' style='background:{COL[name]}'>{name}</span> **{m.G} KV heads**", unsafe_allow_html=True)
            col.metric("KV cache used", f"{nb / 1024:.1f} KB", f"-{100 * (1 - nb / (V['MHA']['kv_bytes_per_token'] * out.size(1))):.0f}% vs MHA" if name != "MHA" else None, delta_color="inverse")
            col.metric("Decode speed (tiny model, overhead-dominated)", f"{spt * 1000:.2f} ms/token")
            col.code(txt, language=None)

with t2:
    st.write("How many full-context users fit on one GPU? (fp16, analytic, Llama-2-7B-shaped model: 32 layers, head dim 128)")
    c1, c2, c3 = st.columns(3)
    gpu = c1.select_slider("GPU memory (GB)", [16, 24, 40, 48, 80, 141], 80)
    wts = c2.slider("Model weights (GB)", 4, 40, 14)
    ctx = c3.select_slider("Context per user (tokens)", [1024, 2048, 4096, 8192, 16384, 32768], 4096)
    rows = []
    for name, g in [("MHA (32 KV heads)", 32), ("GQA (8 KV heads)", 8), ("MQA (1 KV head)", 1)]:
        per = ck.kv_bytes_formula(32, g, 128, ctx) / 2**30
        rows.append(dict(Variant=name, **{"KV cache / user (GB)": round(per, 3)}, **{"Users that fit": max(0, int((gpu - wts) // per))}))
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.barh(["MHA", "GQA-8", "MQA"][::-1], df["Users that fit"][::-1], color=["#27ae60", "#2e86c1", "#c0392b"])
    for i, v in enumerate(df["Users that fit"][::-1]): ax.text(v, i, f" {v}", va="center")
    ax.set_xlabel("concurrent users"); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); st.pyplot(fig)
    base = df.iloc[0, 2]
    st.success(f"GQA-8 serves {df.iloc[1, 2] / max(base, 1):.1f}x as many users as MHA on the same GPU." if base else "MHA does not fit at this setting; GQA/MQA may.")

with t3:
    st.subheader("Trained models (character-level GPT, TinyShakespeare)")
    st.dataframe(pd.DataFrame([dict(Variant=v["variant"], **{"KV heads": v["kv_heads"], "Params (M)": round(v["params"] / 1e6, 3),
                 "Val perplexity": round(v["ppl"], 3), "Val bits/char": round(v["bpc"], 3),
                 "KV KB / seq (full ctx)": round(v["kv_kb_full_ctx"], 1), "Decode ms/token @ctx96 (B=8)": round(v["decode_ms"]["96"], 2)})
                 for v in res["variants"]]), hide_index=True, use_container_width=True)
    st.image(os.path.join(ART, "quality_memory.png"))
    st.subheader("Long-context scaling (larger untrained model, CPU, batch 4)")
    st.image(os.path.join(ART, "scaling.png"))
    sc = pd.DataFrame(res["scaling"])
    st.dataframe(sc.pivot(index="ctx", columns="variant", values="ms_per_token").round(2), use_container_width=True)

with t4:
    st.markdown("""
**Problem.** During generation each new token attends to the keys and values of all previous tokens, so they are cached.
Cache size = `2 × layers × KV-heads × head_dim × context × bytes` per user. It grows with context and with the number of users,
and every decode step must read it from memory, so decoding is memory-bound.

**Fix: Grouped-Query Attention.** Keep all query heads, but let groups of query heads share one key/value head.
MHA = one KV head per query head; MQA = a single KV head; GQA is in between. Cache shrinks by `heads / kv_heads`.

**Result in this project.** See the Benchmarks tab: large cache reduction, small perplexity cost, lower decode latency at long context.
""")
