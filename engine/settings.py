"""User-adjustable inputs shared by the fit and speed calculations."""

from dataclasses import dataclass

from .formats import get_format
from .memory import KV_BITS

GIB = 2**30
DEFAULT_OVERHEAD_GIB = 1.0  # approximate


@dataclass(frozen=True)
class Settings:
    format_id: str = "BF16"
    context_tokens: int = 4096
    batch: int = 1
    kv_bits: int = 16
    overhead_gib_per_gpu: float = DEFAULT_OVERHEAD_GIB
    # None means "use the GPU entry's default".
    usable_fraction: float | None = None
    include_mtp: bool = True

    def __post_init__(self):
        get_format(self.format_id)
        if self.context_tokens < 0:
            raise ValueError("context_tokens must not be negative")
        if self.batch < 1:
            raise ValueError("batch must be at least 1")
        if self.kv_bits not in KV_BITS:
            raise ValueError(f"kv_bits must be one of {KV_BITS}")
        if self.overhead_gib_per_gpu < 0:
            raise ValueError("overhead must not be negative")
        if self.usable_fraction is not None and not 0 < self.usable_fraction <= 1:
            raise ValueError("usable_fraction must be in (0, 1]")

    @property
    def fmt(self):
        return get_format(self.format_id)
