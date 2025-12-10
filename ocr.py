"""
Legacy entry point for backward compatibility.

This file is kept for backward compatibility. New code should use main.py instead.

Usage:
    python ocr.py  # Still works, but use main.py for new deployments
"""

# Import and run the main application
from main import main

if __name__ == "__main__":
    main()
