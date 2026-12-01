import sys
import traceback


class CustomException(Exception):
    def __init__(self, message: str, error: Exception | None = None):
        detail = traceback.format_exc() if error is not None else ""
        super().__init__(f"{message}\nDetails: {detail or str(error) if error else ''}")
