# Multi-Document Semantic Search with Hybrid Retrieval and Reranking

A search pipeline that finds the most relevant passages across multiple PDFs and shows the source file and page for every result. It combines embedding-based search with keyword search (BM25), merges the two rankings, and re-orders the best candidates with a cross-encoder reranker.

> This project returns passages. It does not generate answers with an LLM.

## Documents used
| Document | Pages | Chunks |
|---|---|---|
| NCC Cadet Handbook | 364 | 1,112 |
| The Constitution of India | 402 | 1,422 |

The PDFs are not included in this repository. Download them from their official sources and upload them when the notebook asks.

## Pipeline
PDF → clean text → chunk (800 characters, 150 overlap) → embeddings in ChromaDB + BM25 keyword index → hybrid fusion (Reciprocal Rank Fusion) → cross-encoder reranker → results with source and page

## Search methods compared
1. **Vector only:** finds passages by meaning.
2. **Hybrid (vector + BM25):** adds exact-term matching, merged with Reciprocal Rank Fusion.
3. **Hybrid + reranker:** a cross-encoder re-orders the top 15 hybrid candidates.

Every method can also search inside a single document using a source filter.

## Results
Metrics: **hit rate @4** (a correct passage is in the top 4) and **top-1 accuracy** (a correct passage is ranked first). A passage counts as correct if it contains a chosen keyword from the answer.

| Test set | Documents in database | Method | Hit rate @4 | Top-1 |
|---|---|---|---|---|
| NCC (11 questions) | NCC only | Vector only | 64% | 55% |
| NCC (11 questions) | NCC only | Hybrid | 100% | 55% |
| NCC (11 questions) | NCC only | Hybrid + reranker | 100% | 91% |
| NCC (11 questions) | NCC + Constitution | Vector only | 64% | 55% |
| NCC (11 questions) | NCC + Constitution | Hybrid | 100% | 55% |
| NCC (11 questions) | NCC + Constitution | Hybrid + reranker | 100% | 91% |
| Constitution (7 questions) | NCC + Constitution | Vector only | 100% | 86% |
| Constitution (7 questions) | NCC + Constitution | Hybrid | 100% | 86% |
| Constitution (7 questions) | NCC + Constitution | Hybrid + reranker | 100% | 100% |

Full numbers are in [`evaluation_results.csv`](evaluation_results.csv).

**What the results show**
- Hybrid search raised hit rate @4 on the NCC questions from 64% to 100%. BM25 recovered questions that depend on exact terms such as "25 yds".
- The reranker raised top-1 accuracy from 55% to 91%.
- Adding a second 402-page document did not change the NCC results.
- On the Constitution questions, vector search alone already did well, and the reranker gave the best top-1.

## Screenshots
| NCC question | Constitution question |
|---|---|
| ![NCC query](screenshots/ncc-query.png) | ![Constitution query](screenshots/constitution-query.png) |

## Limitations
- **Small test sets** (11 and 7 questions). One miss moves a score by 9 to 14 points, so treat the numbers as indicative.
- **The questions are hand-written** and each has a distinctive keyword, so the test is easier than real user questions. One candidate Constitution question was dropped because its keyword also appeared in the NCC handbook.
- **Vague questions can fail.** For "What are the aims of NCC?", the reranker ranked the Cadets Welfare Society's aims (page 22) above the actual NCC aims (page 10). The more specific question "What are the aims of NCC approved by the Ministry of Defence?" ranked the correct page first.
- **Keyword matching changed between runs.** The first run matched keywords exactly. Later runs ignore line breaks and extra spaces. For these keywords the effect is negligible.
- **No answer generation.** The system retrieves passages only.

## Tech stack
Python, LangChain, PyPDF, ChromaDB, Sentence-Transformers (`BAAI/bge-small-en-v1.5`), `rank_bm25`, cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), Gradio, Pandas, Google Colab

## How to run
1. Open `Multi_Document_Hybrid_Search.ipynb` in Google Colab.
2. Run the cells from top to bottom in one session. Use a GPU runtime if available.
3. Upload the NCC handbook when asked, then the Constitution of India PDF.
4. The last cells show the results table and launch a Gradio app with a question box, a document dropdown and a method selector.

## Possible next step
Add an LLM answer step that writes an answer only from the retrieved passages, cites the source and page, and checks that every citation was actually retrieved.
