"""Compatibility wrapper for optional Weights & Biases usage."""

from contextlib import contextmanager


class _DummySettings(object):
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _DummyRun(object):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _DummyWandb(object):
    Settings = _DummySettings

    @staticmethod
    @contextmanager
    def init(**kwargs):
        yield _DummyRun()

    @staticmethod
    def log(*args, **kwargs):
        return None

    @staticmethod
    def finish(*args, **kwargs):
        return None


try:
    import wandb as _wandb
except ImportError:
    wandb = _DummyWandb()
else:
    wandb = _wandb
