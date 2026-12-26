"""Test settings, applied before any test module imports the app.

`config.get_settings()` is cached on first use, so the environment has to
be set here rather than in an individual test module.
"""

import os
import tempfile
from pathlib import Path

# A throwaway SQLite *file*: with "sqlite:///:memory:" every pooled
# connection opens its own empty database, so the tables created at
# startup are missing in the thread that serves the request.
_TMP_DIR = Path(tempfile.mkdtemp(prefix="pdf-chat-tests-"))
os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder-key")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(_TMP_DIR / 'test.db').as_posix()}")
os.environ.setdefault("UPLOAD_DIR", str(_TMP_DIR / "uploads"))
os.environ.setdefault("VECTOR_STORE_DIR", str(_TMP_DIR / "vector_store"))
