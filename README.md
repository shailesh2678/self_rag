# Self-RAG (Self-Reflective RAG)

A single-file **Self-Reflective RAG** pipeline built with **LangGraph**, **LangChain**, **FAISS**, and **Google Gemini** (`self_rag.py`). Instead of a single retrieve-and-generate pass, the workflow adaptively decides whether to retrieve, filters documents for relevance, verifies grounding (`IsSUP`) with evidence quotes, checks usefulness (`IsUSE`), and retries under explicit caps.

## Repository Structure

```text
project-1/
├── documents/
│   ├── Company_Policies.pdf
│   ├── Company_Profile.pdf
│   └── Product_and_Pricing.pdf
├── .env                  # Local secrets (GOOGLE_API_KEY) — ignored by Git
├── .gitignore
├── README.md
└── self_rag.py
```

## Graph Flow

- **Ingestion & Indexing:** Loads PDFs from `./documents/` via `PyPDFLoader`, splits them with `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)`, embeds with `gemini-embedding-001`, and retrieves top-`k=4` chunks from FAISS.
- **Adaptive Routing (`decide_retrieval`):** Uses `RetrieveDecision` structured output to route to `generate_direct` or `retrieve`.
- **Relevance Filtering (`is_relevant`):** Filters chunks using `RelevanceDecision`; routes to `no_answer_found` if none match.
- **Generation (`generate_from_context`):** Produces an answer from the relevant chunks.
- **Grounding & Revision (`is_sup` / `revise_answer`):** Grades support (`fully_supported`, `partially_supported`, `no_support`) via `IsSUPDecision` and revises up to `MAX_RETRIES = 10`.
- **Usefulness & Rewrite (`is_use` / `rewrite_question`):** Evaluates usefulness via `IsUSEDecision` and rewrites `retrieval_query` up to `MAX_REWRITE_TRIES = 3` before falling back to `no_answer_found`.

## Setup & Run

```bash
source "/Users/shaileshdhama/Desktop/self-rag /.venv/bin/activate"
cd ~/Desktop/project-1
python self_rag.py
```

Ensure `.env` exists locally (never committed to Git):

```env
GOOGLE_API_KEY=your_google_api_key_here
```

## Notes

- The bundled PDFs under `documents/` are dummy reference files for **Acme Cloud Systems**, while the sample `initial_state` and rewrite examples in `self_rag.py` reference **NexaAI**.
