# Self-RAG (Self-Reflective RAG)

A single-file **Self-Reflective RAG** pipeline built with **LangGraph**, **LangChain**, **FAISS**, and **Google Gemini** (`self_rag.py`). It adaptively decides whether to retrieve, filters documents for relevance, checks grounding (`IsSUP`), evaluates usefulness (`IsUSE`), and retries under explicit caps.

## Graph

```mermaid
flowchart TD
    S([START]) --> D{decide_retrieval}
    D -->|no| GD[generate_direct]
    D -->|yes| R[retrieve]
    GD --> E([END])

    R --> RL{is_relevant}
    RL -->|yes| GC[generate_from_context]
    RL -->|no| NA[no_answer_found]
    NA --> E

    GC --> SUP{is_sup}
    SUP -->|fully| USE{is_use}
    SUP -->|retry| REV[revise_answer]
    REV --> SUP

    USE -->|useful| E
    USE -->|rewrite| RW[rewrite_question]
    USE -->|give up| NA
    RW --> R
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

- **Ingestion:** `PyPDFLoader` → `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)` → `gemini-embedding-001` → FAISS (`k=4`).
- **Defaults:** Bundled PDFs are dummy reference files for **Acme Cloud Systems**, while sample `initial_state` and rewrite examples in `self_rag.py` reference **NexaAI**.
