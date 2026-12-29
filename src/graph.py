from langgraph.graph import END, START, StateGraph


def route_after_decide(state: State):
    return "retrieve" if state["need_retrieval"] else "generate"


def route_after_relevance(state: State):
    if state.get("relevant_docs"):
        return "generate"
    if state.get("rewrite_tries", 0) < 1:
        return "rewrite_query"
    return "generate"


def route_after_support(state: State):
    if not state.get("need_retrieval"):
        return "check_usefulness"
    if state.get("issup") == "FULLY":
        return "check_usefulness"
    if state.get("retries", 0) < 1:
        return "revise_answer"
    return "check_usefulness"


def route_after_usefulness(state: State):
    if state.get("isuse") == "USEFUL":
        return END
    if state.get("rewrite_tries", 0) < 1:
        return "rewrite_query"
    return END


builder = StateGraph(State)
builder.add_node("decide_retrieval", decide_retrieval)
builder.add_node("retrieve", retrieve)
builder.add_node("grade_relevance", grade_relevance)
builder.add_node("generate", generate)
builder.add_node("check_support", check_support)
builder.add_node("revise_answer", revise_answer)
builder.add_node("check_usefulness", check_usefulness)
builder.add_node("rewrite_query", rewrite_query)

builder.add_edge(START, "decide_retrieval")
builder.add_conditional_edges("decide_retrieval", route_after_decide)
builder.add_edge("retrieve", "grade_relevance")
builder.add_conditional_edges("grade_relevance", route_after_relevance)
builder.add_edge("generate", "check_support")
builder.add_conditional_edges("check_support", route_after_support)
builder.add_edge("revise_answer", "check_support")
builder.add_conditional_edges("check_usefulness", route_after_usefulness)
builder.add_edge("rewrite_query", "retrieve")

app = builder.compile()