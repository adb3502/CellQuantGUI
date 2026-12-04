"""Small value types shared across the assistant."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Feature = Literal["chat", "explain", "setup", "navigate", "results", "qc"]

DataCategory = Literal["questions", "names", "settings", "results_numbers", "log_text", "image_previews"]


@dataclass(frozen=True)
class Usage:
    """Tokens one or more model calls used."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def units(self) -> int:
        """Budget units, which roughly track cost: cache reads count a tenth (rounded up)."""
        return self.input_tokens + self.cache_write + self.output_tokens + math.ceil(self.cache_read / 10)

    def __add__(self, other: "Usage") -> "Usage":
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read + other.cache_read,
            self.cache_write + other.cache_write,
        )
