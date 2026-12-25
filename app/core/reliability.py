import logging
import time
from typing import Callable, TypeVar
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

logger = logging.getLogger("triad.reliability")
T = TypeVar("T")


class SimpleCircuitBreaker:
    """Prevents hammering a dead LLM server repeatedly."""
    def __init__(self, failure_threshold: int = 3, reset_seconds: int = 60):
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.failures = 0
        self.opened_at: float | None = None

    def allow_request(self) -> bool:
        if self.opened_at is None:
            return True
        if time.time() - self.opened_at >= self.reset_seconds:
            logger.info("Circuit breaker entering half-open state (testing recovery).")
            self.opened_at = None
            self.failures = 0
            return True
        return False

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.time()
            logger.warning("Circuit breaker TRIPPED OPEN after %s failures!", self.failures)


primary_breaker = SimpleCircuitBreaker(failure_threshold=3, reset_seconds=60)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=8),
    reraise=True,
)
def _call_with_retry(fn: Callable[[], T]) -> T:
    return fn()


def invoke_with_resilience(primary_fn: Callable[[], T], fallback_fn: Callable[[], T] | None = None) -> T:
    """Runs primary LLM call with retries + circuit breaker, then optional fallback."""
    if primary_breaker.allow_request():
        try:
            result = _call_with_retry(primary_fn)
            primary_breaker.record_success()
            return result
        except Exception as exc:
            primary_breaker.record_failure()
            logger.error("Primary call failed after retries: %s", exc)
            if fallback_fn is None:
                raise
    else:
        logger.warning("Primary circuit OPEN — skipping straight to fallback!")
        if fallback_fn is None:
            raise RuntimeError("Primary LLM circuit breaker is open and no fallback configured.")

    logger.info("Executing fallback LLM call...")
    return _call_with_retry(fallback_fn)