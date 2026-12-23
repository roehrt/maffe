from collections.abc import Sequence
from typing import ClassVar

from typing_extensions import deprecated

__version__: str

class LogLevel:
    QUIET: ClassVar[LogLevel]
    NORMAL: ClassVar[LogLevel]
    VERBOSE: ClassVar[LogLevel]
    __members__: ClassVar[dict[str, LogLevel]]
    def __init__(self, value: int) -> None: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

def solve(
    trees: Sequence[str],
    *,
    rooted: bool = True,
    approx_factor: float = 1.0,
    approx_offset: int = 0,
    log_level: LogLevel | int | str = 0,
) -> list[list[str]]: ...
def rspr_dist(
    first: str,
    second: str,
    *,
    approx_factor: float = 1.0,
    approx_offset: int = 0,
    log_level: LogLevel | int | str = 0,
) -> int: ...
def tbr_dist(first: str, second: str, *, log_level: LogLevel | int | str = 0) -> int: ...
def induced_subtree(tree: str, leaves: Sequence[str], *, rooted: bool = True) -> str: ...
def induced_forest(tree: str, partition: Sequence[Sequence[str]], *, rooted: bool = True) -> list[str]: ...
@deprecated("use solve(..., rooted=False)")
def solve_unrooted(trees: Sequence[str], *, log_level: LogLevel | int | str = 0) -> list[list[str]]: ...
@deprecated("use induced_subtree(tree, leaves)")
def restrict_tree(trees: Sequence[str], leaves: Sequence[str]) -> str: ...
@deprecated("use induced_forest(tree, partition)")
def restrict_solution(trees: Sequence[str], partition: Sequence[Sequence[str]]) -> list[str]: ...
