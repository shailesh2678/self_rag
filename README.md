# Self-RAG (Self-Reflective RAG)

A single-file **Self-Reflective RAG** pipeline built with **LangGraph**, **LangChain**, **FAISS**, and **Google Gemini** (`self_rag.py`). Instead of a single retrieve-and-generate pass, the workflow adaptively decides whether to retrieve, filters documents for relevance, verifies grounding (`IsSUP`) with evidence quotes, checks usefulness (`IsUSE`), and retries under explicit caps.

## Graph

```mermaid
flowchart TD
    START([START]) --> decide[decide_retrieval]
    decide -->|need_retrieval = False| direct[generate_direct]
    decide -->|need_retrieval = True| retrieve[retrieve]
    direct --> END([END])

    retrieve --> rel[is_relevant]
    rel -->|relevant_docs > 0| gen[generate_from_context]
    rel -->|relevant_docs == 0| noans[no_answer_found]
    noans --> END

    gen --> issup[is_sup]
    issup -->|fully_supported| isuse[is_use]
    issup -->|partially_supported / no_support & retries < MAX_RETRIES| revise[revise_answer]
    issup -->|retries exhausted| isuse
    revise --> issup

    isuse -->|useful| END
    isuse -->|not_useful & rewrite_tries < MAX_REWRITE_TRIES| rewrite[rewrite_question]
    isuse -->|not_useful & retries exhausted| noans
    rewrite --> retrieve
```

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

- **Ingestion & Indexing:** Loads PDFs from `./documents/` via `PyPDFLoader`, splits with `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)`, embeds with `gemini-embedding-001`, and retrieves top-`k=4` chunks from FAISS.
- **Defaults:** The bundled PDFs under `documents/` are dummy reference files for **Acme Cloud Systems**, while the sample `initial_state` and rewrite examples in `self_rag.py` reference **NexaAI**.
