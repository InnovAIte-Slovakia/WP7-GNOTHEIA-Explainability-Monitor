"""
Custom exception hierarchy for API errors.
"""


class APIError(Exception):
    """Base exception for all API errors."""
    http_status: int = 500
    detail: str = ""

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail or message


class ValidationError(APIError):
    """Input validation failed."""
    http_status = 400


class PolycontextValidationError(ValidationError):
    """Polycontext input validation failed."""
    http_status = 400


class PolycontextNotFoundError(APIError):
    """Polycontext result not found."""
    http_status = 404


class ProcessingError(APIError):
    """Processing failed during SHAP analysis."""
    http_status = 500


class ProcessingTimeoutError(ProcessingError):
    """Processing timed out."""
    http_status = 504


class DatabaseError(APIError):
    """Database operation failed."""
    http_status = 500
