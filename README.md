# RAG Evaluation

A two-notebook walkthrough for evaluating a Retrieval-Augmented Generation (RAG) pipeline **end to end**:

- **Retrieval quality** — vector search, BM25 and hybrid retrieval compared across chunking configurations.
- **Answer quality** — generated answers scored with LLM-as-a-judge and ROUGE.

The project uses the [Single-Topic RAG Evaluation Dataset](https://www.kaggle.com/datasets/samuelmatsuoharris/single-topic-rag-evaluation-dataset): 20 source documents and 80 answerable questions, plus a separate set of no-answer questions.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![FAISS](https://img.shields.io/badge/Vector%20search-FAISS-blueviolet)
![Hugging Face](https://img.shields.io/badge/Models-Hugging%20Face-yellow)

---

## Notebooks

| Notebook                                                         | Focus                             | Metrics                                | Hardware                    |
| ---------------------------------------------------------------- | --------------------------------- | -------------------------------------- | --------------------------- |
| [`01_retrieval_evaluation.ipynb`](01_retrieval_evaluation.ipynb) | Chunking, indexing and retrieval  | Recall@k, Precision@k, MRR, MAP        | GPU recommended             |
| [`02_answer_evaluation.ipynb`](02_answer_evaluation.ipynb)       | RAG generation and answer scoring | Faithfulness, correctness, ROUGE-1/2/L | GPU required (~16 GB model) |

Both notebooks are standalone. Shared setup (dataset, embeddings, chunking, vector RAG) is intentionally duplicated so either notebook can be run on its own.

---

## How the evaluation works

### 1. Pseudo relevance labels

The dataset does not ship chunk-level ground truth, so relevance labels are generated:

1. Embed every reference answer with [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3).
2. Chunk each document.
3. Mark a chunk as **relevant** when `cosine(answer embedding, chunk embedding) > 0.7`.

These are **pseudo-labels**, not human annotations. They are regenerated for each chunking configuration, so the evaluation subset can change slightly between configurations.

### 2. Retrieval

| Retriever     | Implementation                                                    |
| ------------- | ----------------------------------------------------------------- |
| **VectorRAG** | BGE-M3 embeddings + FAISS `IndexFlatIP`                           |
| **BM25RAG**   | Lexical retrieval with [`bm25s`](https://github.com/xhluca/bm25s) |
| **HybridRAG** | Reciprocal Rank Fusion (RRF) of the vector and BM25 rankings      |

The notebook sweeps chunking strategy, chunk size, chunk overlap, retriever and `top_k`, then ranks every configuration by Mean Average Precision.

### 3. Generation

The answer notebook retrieves the top 10 chunks per question and prompts an instruction-tuned model (`google/gemma-4-E4B-it`) with a strict context-only system prompt. Answers are constrained to the retrieved context and must abstain when the context is insufficient.

### 4. Answer scoring

- **Faithfulness** — an LLM judge checks whether every factual claim is supported by the retrieved context.
- **Correctness** — an LLM judge compares the generated answer with the reference answer.
- **ROUGE-1 / ROUGE-2 / ROUGE-L** — lexical overlap with the reference answer.

Both judges return strict JSON with a score of `0`, `0.5`, or `1`, plus a label and a short reason.

---

## Example results

**Naive chunking, size 256, overlap 32, `top_k=5`**

| Metric      | VectorRAG | BM25RAG | HybridRAG |
| ----------- | --------: | ------: | --------: |
| Recall@1    |     0.268 |   0.233 |     0.299 |
| Recall@3    |     0.523 |   0.352 |     0.511 |
| Recall@5    |     0.602 |   0.422 |     0.641 |
| Precision@1 |     0.551 |   0.408 |     0.571 |
| Precision@3 |     0.395 |   0.238 |     0.361 |
| Precision@5 |     0.282 |   0.176 |     0.286 |
| MRR         |     0.551 |   0.408 |     0.571 |
| MAP         |     0.602 |   0.422 |     0.641 |

**Hyperparameter sweep — top configurations ranked by Mean Average Precision (36 configurations)**

| Rank | Configuration (`strategy_size_overlap_retriever_topK`) | Mean AP |
| ---: | --- | ---: |
| 1 | `naive_256_32_vector_10` | 0.743 |
| 2 | `naive_256_32_hybrid_10` | 0.735 |
| 3 | `naive_256_32_hybrid_5` | 0.641 |
| 4 | `naive_256_32_vector_5` | 0.602 |
| 5 | `naive_256_32_bm25_10` | 0.554 |
| 6 | `naive_256_32_hybrid_3` | 0.533 |
| 7 | `naive_256_32_vector_3` | 0.523 |
| 8 | `naive_256_32_bm25_5` | 0.422 |
| 9 | `naive_256_32_bm25_3` | 0.352 |
| 10 | `naive_256_64_vector_10` | 0.100 |


**Answer quality (49 generated answers, `google/gemma-4-E4B-it`, `top_k=10`)**

| Metric     |  Mean | Median |
| ---------- | ----: | -----: |
| ROUGE-1 F1 | 0.511 |  0.488 |
| ROUGE-2 F1 | 0.372 |  0.317 |
| ROUGE-L F1 | 0.456 |  0.400 |

**Correctness judge breakdown (49 answers, 0 parse errors)**

| Label               | Count | Share |
| ------------------- | ----: | ----: |
| `correct`           |    20 | 40.8% |
| `partially_correct` |    21 | 42.9% |
| `incorrect`         |     8 | 16.3% |

Switching from `imar6teen/gemma_4_e4b_model_quantized` (which frequently failed to output valid JSON) to the full-precision `google/gemma-4-E4B-it` model eliminated JSON parse failures across all 49 answers. Using a separate judge model is still recommended to avoid self-judging bias.

---

## Getting started

### Google Colab (recommended)

1. Open the notebook in Colab (upload it, or use **File → Open notebook → GitHub** after publishing this repo).
2. Select **Runtime → Change runtime type → GPU**.
3. Run all cells.

`kagglehub` downloads the public dataset automatically — no Kaggle account or API key is required.

### Local environment

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

Requirements:

- Python 3.10+
- A CUDA GPU for the answer notebook (24 GB+ VRAM recommended for `google/gemma-4-E4B-it`; 16 GB VRAM is sufficient with the quantized checkpoint)
- ~20 GB of free disk for the embedding model and `google/gemma-4-E4B-it`

The notebooks install `faiss-gpu`; `requirements.txt` uses `faiss-cpu` so it also installs on machines without CUDA. If you install locally without a GPU, replace `faiss-gpu` with `faiss-cpu` in the first cell of each notebook.

### Generation model

The answer notebook defaults to:

```text
google/gemma-4-E4B-it
```

This is a ~16 GB instruction-tuned Gemma 4 checkpoint. A lighter quantized alternative (`imar6teen/gemma_4_e4b_model_quantized`, ~9.3 GB) is available if you have less VRAM, though it has weaker JSON adherence for LLM-as-a-judge scoring. To use a different model, edit `GENERATION_MODEL_NAME` in the configuration cell or set the environment variable before starting Jupyter:

```bash
GENERATION_MODEL_NAME=your-org/your-model jupyter lab
```

The model must support `transformers.AutoModelForCausalLM` and expose a chat template. If the import fails, upgrade Transformers:

```bash
pip install -U transformers
```

---

## Repository structure

```text
.
├── 01_retrieval_evaluation.ipynb   # Retrieval evaluation
├── 02_answer_evaluation.ipynb      # Generation, judging and ROUGE
├── original_RAG_Evaluation.ipynb   # Original combined notebook (reference)
├── requirements.txt
└── README.md
```

Generated files:

| File                               | Produced by                     | Contents                                                    |
| ---------------------------------- | ------------------------------- | ----------------------------------------------------------- |
| `results/retrieval_comparison.csv` | `01_retrieval_evaluation.ipynb` | Per-question retrieval metrics for every configuration      |
| `results/generated_answers.csv`    | `02_answer_evaluation.ipynb`    | Questions, retrieved chunks, contexts and generated answers |
| `results/answer_evaluation.csv`    | `02_answer_evaluation.ipynb`    | Generated answers, judge scores and ROUGE scores            |

---

## Metrics glossary

| Metric                | Definition                                                                                                 |
| --------------------- | ---------------------------------------------------------------------------------------------------------- |
| **Recall@k**          | Share of the pseudo-relevant chunks that appear in the top `k` results.                                    |
| **Precision@k**       | Share of the top `k` results that are pseudo-relevant.                                                     |
| **MRR**               | Mean of `1 / rank of the first relevant chunk` across questions.                                           |
| **MAP**               | Mean of average precision across questions, where average precision rewards ranking relevant chunks early. |
| **Faithfulness**      | Whether the answer is supported by the retrieved context (LLM judge).                                      |
| **Correctness**       | Whether the answer agrees with the reference answer (LLM judge).                                           |
| **ROUGE-N / ROUGE-L** | N-gram and longest-common-subsequence overlap with the reference answer.                                   |

---

## Configuration tips

- **Make the sweep cheaper** — reduce `CHUNK_SIZES`, `CHUNK_OVERLAPS`, `RAG_STRATEGIES` or `TOP_KS` in the comparison cell. Every configuration re-chunks and re-embeds the corpus.
- **Change retrieval depth for generation** — `ANSWER_TOP_K` in the answer notebook (defaults to `10`; lower to `5`–`7` if too many noisy chunks are retrieved).
- **Use a separate judge** — replace the judge calls with a separate larger instruction model or a hosted API model to avoid self-judging bias. Judge quality drives faithfulness and correctness scores.
- **Offload metric boilerplate with Ragas** — these notebooks implement retrieval metrics, judge prompts and JSON parsing from scratch for transparency; for production or larger evaluation suites, consider using a dedicated framework such as [Ragas](https://docs.ragas.io/) to handle faithfulness, answer correctness, context recall/precision and related metrics out of the box.

---

## Caveats

- Relevance labels are generated with an embedding threshold (`0.7`), not human annotation. Treat retrieval metrics as a relative comparison between configurations, not absolute truth.
- The evaluation subset depends on the chunking configuration. When comparing configurations, check the `Num Questions` column.
- ROUGE is lexical: valid paraphrases can score poorly.
- LLM-as-a-judge scores are model assessments. Manually review a sample before drawing conclusions.
- The `no_answer_questions.csv` subset is loaded but not evaluated. Measuring abstention is a natural next step.

---

## Acknowledgements

- Dataset: [Single-Topic RAG Evaluation Dataset](https://www.kaggle.com/datasets/samuelmatsuoharris/single-topic-rag-evaluation-dataset) by Samuel Matsuo Harris.
- Embeddings: [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3).
- Generation model: [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (lighter quantized alternative: [`imar6teen/gemma_4_e4b_model_quantized`](https://huggingface.co/imar6teen/gemma_4_e4b_model_quantized)).
- Libraries: FAISS, `bm25s`, sentence-transformers, Transformers, LangChain text splitters, rouge-score, scikit-learn, pandas, kagglehub.
