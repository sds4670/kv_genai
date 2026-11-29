# KV-Shrink: serving more users per GPU with Grouped-Query Attention
Transformer limitation: the KV cache grows with context and users, limiting capacity and slowing decoding.
Fix: share key/value heads (GQA / MQA). Compared against MHA with a real KV cache.

| (char-level GPT, TinyShakespeare) | MHA | GQA-2 | MQA |
|---|---|---|---|
| KV heads | 8 | 2 | 1 |
| KV cache / 128-token sequence | 512 KB | 128 KB (4x less) | 64 KB (8x less) |
| Val perplexity | 5.191 | 5.289 (+1.9%) | 5.337 (+2.8%) |
| Decode ms/token @4096 ctx (larger untrained model, CPU, batch 4) | 42.0 | 17.8 (2.4x faster) | 13.2 (3.2x faster) |

## Run
```
pip install -r requirements.txt
python core_kv.py 2000        # train 3 variants + benchmarks (~20 min CPU), or open KVShrink_Runner.ipynb
streamlit run app.py
```
`docs/` has the four phase reports (Phase 1 study, Phase 2 proposal, Phase 3 implementation, Phase 4 deployment). `artifacts/` has trained models, results.json and plots.
