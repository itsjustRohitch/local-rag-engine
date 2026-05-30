# 📓 RAG Retrieval Engineering Experiment Log

| Run ID | Chunk Size | Overlap | Depth (K) | Avg Latency | Avg Keyword Score | Engineering Notes / Observations |
|---|---|---|---|---|---|---|
| Exp 1 | 128 words | 30 words | 3 chunks | 55.0s | 2.15 / 4 | Low keyword precision; conversational prompt drift. |
| Exp 2 | 256 words | 50 words | 5 chunks | 72.0s | 3.27 / 4 | High context volume chokes hardware; low attention visibility. |