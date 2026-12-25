"""Concurrency limits shared by asynchronous file batches."""

import asyncio


def batch_semaphore(max_concurrency: int) -> asyncio.Semaphore:
    """Reject an empty permit pool before scheduling work that would never start."""
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    return asyncio.Semaphore(max_concurrency)
