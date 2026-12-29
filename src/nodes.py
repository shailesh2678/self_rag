from langchain_core.messages import HumanMessage

MAX_RETRIES = 10
MAX_REWRITE_TRIES = 3

router_llm = llm.with_structured_output(RetrieveDecision)
relevance_llm = llm.with_structured_output(RelevanceDecision)
issup_llm = llm.with_structured_output(IsSUPDecision)
isuse_llm = llm.with_structured_output(IsUSEDecision)
rewrite_llm = llm.with_structured_output(RewriteDecision)


def _text(resp) -> str:
    content = getattr(resp, "content", resp)
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content).strip()


def decide_retrieval(state: State) -> dict:
    decision = router_llm.invoke(
        f"Does answering this question require company policy PDFs?\nQuestion: {state['question']}"
    )
    return {
        "need_retrieval": decision.need_retrieval,
        "retrieval_query": state.get("retrieval_query") or state["question"],
        "rewrite_tries": state.get("rewrite_tries", 0),
        "retries": state.get("retries", 0),
    }


def generate_direct(state: State) -> dict:
    resp = llm.invoke([HumanMessage(content=state["question"])])
    return {"answer": _text(resp)}


def retrieve(state: State) -> dict:
    query = state.get("retrieval_query") or state["question"]
    return {"docs": retriever.invoke(query)}


def grade_relevance(state: State) -> dict:
    relevant = [
        doc
        for doc in state.get("docs", [])
        if relevance_llm.invoke(
            f"Question: {state['question']}\n\nDoc:\n{doc.page_content}"
        ).is_relevant
    ]
    context = "\n\n---\n\n".join(d.page_content for d in relevant)
    return {"relevant_docs": relevant, "context": context}


def generate_from_context(state: State) -> dict:
    prompt = (
        f"Answer concisely using the context.\n"
        f"Context:\n{state.get('context', '')}\n\nQuestion: {state['question']}"
    )
    return {"answer": _text(llm.invoke([HumanMessage(content=prompt)]))}


def no_answer_found(state: State) -> dict:
    return {"answer": "No relevant answer found in the documents."}


def check_support(state: State) -> dict:
    verdict = issup_llm.invoke(
        f"Context:\n{state.get('context', '')}\n\nAnswer:\n{state.get('answer', '')}"
    )
    return {"issup": verdict.issup, "evidence": verdict.evidence}


def revise_answer(state: State) -> dict:
    retries = state.get("retries", 0) + 1
    prompt = (
        f"Revise using only context.\nContext:\n{state.get('context', '')}\n"
        f"Question: {state['question']}\nDraft: {state.get('answer', '')}"
    )
    return {"answer": _text(llm.invoke([HumanMessage(content=prompt)])), "retries": retries}


def check_usefulness(state: State) -> dict:
    verdict = isuse_llm.invoke(
        f"Question: {state['question']}\nAnswer: {state.get('answer', '')}"
    )
    return {"isuse": verdict.isuse, "use_reason": verdict.reason}


def rewrite_question(state: State) -> dict:
    tries = state.get("rewrite_tries", 0) + 1
    verdict = rewrite_llm.invoke(state["question"])
    return {"retrieval_query": verdict.retrieval_query, "rewrite_tries": tries}