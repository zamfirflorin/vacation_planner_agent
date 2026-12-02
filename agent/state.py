from typing import Any, Optional, TypedDict


class VacationState(TypedDict, total=False):
    message: str
    # Istoric scurt: [{"role": "user"|"assistant", "content": "..."}, ...]
    history: list[dict[str, str]]
    # trip | guide | hybrid | out_of_corpus
    intent_kind: str
    guide_query: Optional[str]
    needs_flight_price: bool
    flight_origin: Optional[str]
    flight_date: Optional[str]
    destination: Optional[str]
    budget_eur: Optional[float]
    days: Optional[int]
    adults: Optional[int]
    children: Optional[int]
    period: Optional[str]
    missing: list[str]
    reply: str
    city_code: Optional[str]
    check_in_date: Optional[str]
    check_out_date: Optional[str]
    flight_options: list[dict[str, Any]]
    hotel_options: list[dict[str, Any]]
    search_error: Optional[str]
    stage: str  # "collecting" | "awaiting_choice" | "chosen"
    status: str  # "completed" | "awaiting_approval"
    pending_question: str | None
    pending_options: list[str] | None
    selected_flight_idx: int | None
    selected_hotel_idx: int | None
