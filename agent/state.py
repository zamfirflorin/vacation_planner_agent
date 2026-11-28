from typing import TypedDict, Optional

class VacationState(TypedDict, total=False):
    message: str
    destination: Optional[str]
    budget_eur: Optional[float]
    days: Optional[float]
    adults: Optional[float]
    children: Optional[float]
    period: list[str]
    missing: list[str]
    reply: str
    