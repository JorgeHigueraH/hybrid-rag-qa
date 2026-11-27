hybrid-rag-qa/
├── data/
│   ├── contexts.json
│   ├── questions_train.json
│   ├── dev.json                 (se genera ahora)
│   └── test.json                (se genera ahora)
├── src/
│   ├── __init__.py
│   ├── base.py                  (clase abstracta y estructura de salida única)
│   ├── evaluate.py              (cálculo de todas las métricas)
│   ├── retrieval.py             (clases BM25Retriever, DenseRetriever, HybridRetriever)
│   ├── web_search.py            (clase CachedWebSearch)
│   └── pipelines/
│       ├── __init__.py
│       ├── p1_no_rag.py         (Enfoque 1)
│       ├── p2_mono_rag.py       (Enfoque 2)
│       ├── p3_hybrid_rag.py     (Enfoque 3)
│       └── p4_agentic_rag.py    (Enfoque 4)
├── results/
├── prepare_data.py
└── run_eval.py

