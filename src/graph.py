from langgraph.graph import END, START, StateGraph


def route_after_decide(state: State):
    return "retrieve" if state["need_retrieval"] else "generate_direct"


def route_after_relevance(state: State):
    if state.get("relevant_docs"):
        return "generate_from_context"
    if state.get("rewrite_tries", 0) < MAX_REWRITE_TRIES:
        return "rewrite_question"
    return "no_answer_found"


def route_after_issup(state: State):
    if state.get("issup") == "FULLY":
        return "check_usefulness"
    if state.get("retries", 0) < MAX_RETRIES:
        return "revise_answer"
    return "check_usefulness"


def route_after_isuse(state: State):
    if state.get("isuse") == "USEFUL":
        return END
    if state.get("rewrite_tries", 0) < MAX_REWRITE_TRIES:
        return "rewrite_question"
    return END


builder = StateGraph(State)
builder.add_node("decide_retrieval", decide_retrieval)
builder.add_node("generate_direct", generate_direct)
builder.add_node("retrieve", retrieve)
builder.add_node("grade_relevance", grade_relevance)
builder.add_node("generate_from_context", generate_from_context)
builder.add_node("no_answer_found", no_answer_found)
builder.add_node("check_support", check_support)
builder.add_node("revise_answer", revise_answer)
builder.add_node("check_usefulness", check_usefulness)
builder.add_node("rewrite_question", rewrite_question)

builder.add_edge(START, "decide_retrieval")
builder.add_conditional_edges("decide_retrieval", route_after_decide)
builder.add_edge("generate_direct", END)
builder.add_edge("retrieve", "grade_relevance")
builder.add_conditional_edges("grade_relevance", route_after_relevance)
builder.add_edge("generate_from_context", "check_support")
builder.add_edge("no_answer_found", END)
builder.add_conditional_edges("check_support", route_after_issup)
builder.add_edge("revise_answer", "check_support")
builder.add_conditional_edges("check_usefulness", route_after_isuse)
builder.add_edge("rewrite_question", "retrieve")

app = builder.compile()