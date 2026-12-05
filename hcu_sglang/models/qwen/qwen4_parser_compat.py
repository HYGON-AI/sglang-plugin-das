import math

class ToolCallParseError(ValueError):
    """Model output that opens a tool call and cannot be parsed into one.

    ``error_type`` is the error type the client receives: ``incomplete_tool_call``
    for a call the output ends inside, ``malformed_tool_call`` for a closed call
    whose body is not valid.
    """

    def __init__(self, message: str, *, error_type: str):
        super().__init__(message)
        self.error_type = error_type




def _parse_finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(value)
    return result
