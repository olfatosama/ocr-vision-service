"""
Hugging Face Spaces entry point.
This file is used by Hugging Face Spaces to run the application.
"""

import os
import uvicorn
from main import app

if __name__ == "__main__":
    # Hugging Face Spaces provides PORT environment variable
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        timeout_keep_alive=120
    )

