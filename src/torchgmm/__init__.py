import logging

import torchgmm.base

_root_logger = logging.getLogger()
_logger = logging.getLogger(__name__)
_logger.setLevel(logging.INFO)
if not _root_logger.hasHandlers():
    _logger.addHandler(logging.StreamHandler())
    _logger.propagate = False


def set_logging_level(level: int) -> None:
    """
    Enables or disables logging for the entire module. By default, logging is enabled.

    Args:
        level: The logging level (e.g. ``logging.WARNING``).
    """
    _logger.setLevel(level)


__all__ = ["set_logging_level"]
