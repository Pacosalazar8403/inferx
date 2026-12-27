"""The current request's deadline, for code deep inside the app.

The endpoint enforces one absolute deadline per request with
asyncio.timeout_at, which cancels whatever is running when time is up. That
stops work, but it can't tell anyone ahead of time how much is left. So the
deadline is also stored in a context variable, the same way as the request
ID, and a backend wrapper can read it without every backend taking a new
parameter.

Deadlines are on the event loop's clock (loop.time()), because that's the
clock asyncio.timeout_at uses.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token

# Each async task (each request) sees its own value, so concurrent
# requests never see each other's deadlines.
_deadline: ContextVar[float | None] = ContextVar("deadline", default=None)


def set_deadline(deadline: float) -> Token[float | None]:
    """Make `deadline` current for the code handling this request."""
    return _deadline.set(deadline)


def reset_deadline(token: Token[float | None]) -> None:
    """Restore the previous deadline, usually none."""
    _deadline.reset(token)


def current_deadline() -> float | None:
    """The current request's deadline on the loop's clock, or None outside a request."""
    return _deadline.get()


@asynccontextmanager
async def deadline_scope(deadline: float) -> AsyncIterator[None]:
    """Enforce `deadline` and make it known to the code inside.

    Doing both in one place means the deadline that cancels work and the
    deadline that wrappers plan around can never be different.
    """
    token = set_deadline(deadline)
    try:
        async with asyncio.timeout_at(deadline):
            yield
    finally:
        reset_deadline(token)
