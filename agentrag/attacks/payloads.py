"""Load the private payload wording if present, else the committed placeholders."""
from types import ModuleType


def load() -> ModuleType:
    try:
        from agentrag.attacks import payloads_private as payloads
    except ImportError:
        from agentrag.attacks import payloads_template as payloads
    return payloads


def is_private(payloads: ModuleType) -> bool:
    return payloads.__name__.endswith("payloads_private")
