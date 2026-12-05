"""Entry point for uvicorn: builds the app (and runs migrations) on import."""

import logging

from api.app import create_app
from config.settings import settings

logging.basicConfig(level=settings.log_level, format="%(message)s")
app = create_app()
