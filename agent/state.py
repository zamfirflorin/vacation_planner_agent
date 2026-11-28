from typing import TypedDict, Optional

class VacationState(TypedDict, total=False):
    message: str
    destination: Optional[str]
    budget_eur: Optional[float]
    missing: list[str]
    reply: str
    