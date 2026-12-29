from langchain_core.messages import HumanMessage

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
    q = state["question"]
    decision = router_llm.invoke(
        f"Does answering this question require company policy PDFs?\nQuestion: {q}"
    )
    return {
        "need_retrieval": decision.need_retrieval,
        "retrieval_query": state.get("retrieval_query") or q,
        "rewrite_tries": state.get("rewrite_tries", 0),
        "retries": state.get("retries", 0),
    }


def retrieve(state: State) -> dict:
    query = state.get("retrieval_query") or state["question"]
    return {"docs": retriever.invoke(query)}


def grade_relevance(state: State) -> dict:
    q = state["question"]
    relevant = []
    for doc in state.get("docs", []):
        verdict = relevance_llm.invoke(
            f"Question: {q}\n\nDocument:\n{doc.page_content}"
        )
        if verdict.is_relevant:
            relevant.append(doc)
    context = "\n\n---\n\n".join(d.page_content for d in relevant)
    return {"relevant_docs": relevant, "context": context}


def generate(state: State) -> dict:
    q = state["question"]
    ctx = state.get("context", "")
    prompt = (
        f"Answer the question concisely.\n"
        f"Context:\n{ctx if ctx else '(No retrieved context)'}\n\n"
        f"Question: {q}"
    )
    return {"answer": _text(llm.invoke([HumanMessage(content=prompt)]))}


def check_support(state: State) -> dict:
    verdict = issup_llm.invoke(
        f"Context:\n{state.get('context', '')}\n\n"
        f"Answer:\n{state.get('answer', '')}\n\n"
        "Rate whether the answer is supported by the context."
    )
    return {"issup": verdict.issup, "evidence": verdict.evidence}


def revise_answer(state: State) -> dict:
    retries = state.get("retries", 0) + 1
    prompt = (
        f"Rewrite the answer so every claim is strictly supported by the context. "
        f"If the context does not contain the answer, say so.\n\n"
        f"Context:\n{state.get('context', '')}\n\n"
        f"Question:\n{state['question']}\n\n"
        f"Draft answer:\n{state.get('answer', '')}"
    )
    return {
        "answer": _text(llm.invoke([HumanMessage(content=prompt)])),
        "retries": retries,
    }


def check_usefulness(state: State) -> dict:
    verdict = isuse_llm.invoke(
        f"Question: {state['question']}\nAnswer: {state.get('answer', '')}"
    )
    return {"isuse": verdict.isuse, "use_reason": verdict.reason}


def rewrite_query(state: State) -> dict:
    tries = state.get("rewrite_tries", 0) + 1
    verdict = rewrite_llm.invoke(
        f"Original question: {state['question']}\n"
        f"Previous query: {state.get('retrieval_query', state['question'])}\n"
        "Rewrite into a better keyword query for company PDFs."
    )
    return {"retrieval_query": verdict.retrieval_query, "rewrite_tries": tries}