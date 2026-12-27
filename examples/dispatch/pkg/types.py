from dataclasses import dataclass


@dataclass(frozen=True)
class Quota:
    remaining: int
    enabled: bool = True
