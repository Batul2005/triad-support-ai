from celery import Celery
from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "triad_support",
    broker=settings.redis_url,      # Where new task messages wait
    backend=settings.redis_url,     # Where task status/results are stored
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    task_acks_late=True,            # Only mark job done AFTER it succeeds (no lost jobs!)
    worker_prefetch_multiplier=1,   # Grab 1 slow AI job at a time
    task_time_limit=300,            # Hard kill after 5 min (prevents hung worker)
    task_soft_time_limit=240,       # Warning after 4 min
)