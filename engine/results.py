"""The value objects every engine function returns."""

from dataclasses import dataclass

EXACT = "exact"
APPROXIMATE = "approximate"
UPPER_BOUND = "upper_bound"
# A table-based GGUF weight size when no real file is known. The measured files were all larger
# than the table figure, but five samples do not make it a guaranteed bound.
LOWER_ESTIMATE = "lower_estimate"


# What a message is for. A warning says a figure may be off or needs action; an assumption
# says how the figure was worked out. The engine tags every message it writes; a plain string
# (such as a note stored in a model record) is a warning.
WARNING = "warning"
ASSUMPTION = "assumption"


class Message(str):
    """Message text with its kind. It is a str, so it compares and merges like one."""

    kind: str

    def __new__(cls, text: str, kind: str = WARNING):
        message = super().__new__(cls, text)
        message.kind = kind
        return message


def assumption(text: str) -> Message:
    return Message(text, ASSUMPTION)


def kind_of(text: str) -> str:
    return getattr(text, "kind", WARNING)


@dataclass(frozen=True)
class Result:
    """A number with its exactness and caveats.

    value is None when the figure is unavailable; `reason` then says why.
    """

    value: float | int | None
    exactness: str | None = None
    warnings: tuple[str, ...] = ()
    reason: str | None = None
    source: dict | None = None   # where a figure comes from, when it is a cited file

    @property
    def available(self) -> bool:
        return self.value is not None


def unavailable(reason: str, warnings: tuple[str, ...] = ()) -> Result:
    return Result(None, None, tuple(warnings), reason)


def combine(*exactness: str) -> str:
    """A figure built from several is only exact if all of them are.

    Approximate wins. A lower estimate and an upper bound together say nothing about the
    direction, so they are approximate; either alone stays, and both beat exact.
    """
    if APPROXIMATE in exactness or (LOWER_ESTIMATE in exactness and UPPER_BOUND in exactness):
        return APPROXIMATE
    for label in (LOWER_ESTIMATE, UPPER_BOUND):
        if label in exactness:
            return label
    return EXACT


def merge(*groups) -> tuple[str, ...]:
    """Concatenate warning groups, dropping repeats and keeping order."""
    return tuple(dict.fromkeys(w for group in groups for w in group))
