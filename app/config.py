import os

from dotenv import load_dotenv

load_dotenv()

CEREBRAS_API_KEY = os.environ.get("CEREBRAS_API_KEY")
CEREBRAS_BASE_URL = os.environ.get("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1")


def require_api_key() -> str:
    """Return the API key or raise a clear error if it is missing."""
    if not CEREBRAS_API_KEY:
        raise RuntimeError(
            "CEREBRAS_API_KEY is not set. Export it (csk-...) or put it in a .env file."
        )
    return CEREBRAS_API_KEY
