from typing import List, Literal, TypedDict
from pydantic import BaseModel, Field


class RetrieveDecision(BaseModel):
    need_retrieval: bool = Field(
        ...,
        description="True if answering requires company PDFs; False if general knowledge.",
    )
    reason: str = Field(..., description="Short explanation")


class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True if the document helps answer the question.",
    )
    reason: str = Field(..., description="Short explanation")


class IsSUPDecision(BaseModel):
    issup: Literal["FULLY", "PARTIALLY", "NO"]
    evidence: List[str] = Field(
        default_factory=list,
        description="Quoted snippets from context supporting the answer",
    )
    reason: str = Field(..., description="Short explanation")


class IsUSEDecision(BaseModel):
    isuse: Literal["USEFUL", "NOT_USEFUL"]
    reason: str = Field(..., description="Short explanation")


class RewriteDecision(BaseModel):
    retrieval_query: str = Field(
        ...,
        description="Improved search query for retrieving company PDFs",
    )
    reason: str = Field(..., description="Short explanation")


class State(TypedDict):
    question: str
    retrieval_query: str
    rewrite_tries: int
    need_retrieval: bool
    docs: List[object]
    relevant_docs: List[object]
    context: str
    answer: str
    issup: str
    evidence: List[str]
    retries: int
    isuse: str
    use_reason: str