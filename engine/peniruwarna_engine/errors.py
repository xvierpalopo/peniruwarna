"""Engine error type. `code` values are part of the contract (docs/CONTRACTS.md)."""

CODES = {
    "BAD_REQUEST", "FILE_NOT_FOUND", "UNSUPPORTED_IMAGE", "UNSUPPORTED_COLOR_SPACE",
    "DEPENDENCY_MISSING", "ENGINE_FAILURE",
}


class EngineError(Exception):
    def __init__(self, code: str, message: str, hint: str | None = None):
        assert code in CODES, code
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def to_dict(self):
        return {"code": self.code, "message": self.message, "hint": self.hint}
