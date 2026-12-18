"""Request bodies. (The approve body is app.graph.state.ReviewDecision.)"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="The user's request in plain language.")
