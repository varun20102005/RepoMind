"""Single-worker container entrypoint for local and hosted runs."""
import os

import uvicorn


def port():
    value = int(os.getenv("PORT", "8001"))
    if not 1 <= value <= 65535:
        raise ValueError("Invalid PORT")
    return value


if __name__ == "__main__":
    uvicorn.run("backend.studio:serve_ui", factory=True, host="0.0.0.0", port=port(), workers=1)
