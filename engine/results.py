"""The value objects every engine function returns."""

from dataclasses import dataclass

EXACT = "exact"
APPROXIMATE = "approximate"
UPPER_BOUND = "upper_bound"


@dataclass(frozen=True)
class Result:
    """A number with its exactness and caveats.

    value is None when the figure is unavailable; `reason` then says why.
    """

    value: float | int | None
    exactness: str | None = None
    warnings: tuple[str, ...] = ()
    reason: str | None = None

    @property
    def available(self) -> bool:
        return self.value is not None


def unavailable(reason: str, warnings: tuple[str, ...] = ()) -> Result:
    return Result(None, None, tuple(warnings), reason)


def combine(*exactness: str) -> str:
    """A figure built from several is only exact if all of them are.

    Approximate wins over upper_bound, which wins over exact.
    """
    for label in (APPROXIMATE, UPPER_BOUND):
        if label in exactness:
            return label
    return EXACT


def merge(*groups) -> tuple[str, ...]:
    """Concatenate warning groups, dropping repeats and keeping order."""
    return tuple(dict.fromkeys(w for group in groups for w in group))
