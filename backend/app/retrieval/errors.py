"""Typed errors shared by retrieval modules and endpoints."""


class RetrievalServiceError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
