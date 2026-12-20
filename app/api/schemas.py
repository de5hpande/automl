"""Request bodies. (The approve body is app.graph.state.ReviewDecision.)"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="The user's request in plain language.")


class UrlUploadRequest(BaseModel):
    """The gateway put the CSV in S3 and sends a short-lived download link."""

    url: str = Field(min_length=1, max_length=4096, description="Presigned HTTPS download link.")
    file_name: str = Field(min_length=1, max_length=255, description="Name to show in the UI, e.g. customers.csv.")
