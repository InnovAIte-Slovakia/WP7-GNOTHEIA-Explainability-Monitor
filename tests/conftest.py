import os
import sys
from pathlib import Path

# Tests run without a PostgreSQL service; opt into the local SQLite fallback.
os.environ.setdefault("ALLOW_SQLITE_FALLBACK", "true")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
