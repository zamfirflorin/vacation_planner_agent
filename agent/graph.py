import os
from datetime import date, timedelta
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent.state import VacationState
from tools.tools import (
    search_flights,
    search_hotel_offers,
    search_hotels_by_city,
    search_locations,
)

load_dotenv()


class ExtractedInfo(BaseModel):
    destination: Optional[str] = Field(None, description="Țară sau oraș, dacă e menționat")
    budget_eur: Optional[float] = Field(None, description="Buget în EUR, dacă e menționat")
    days: Optional[int] = Field(None, description="Numărul de zile de vacanță")
    period: Optional[str] = Field(
        None, description="Perioada vacanței (ex. septembrie 2026, 10-17 sept)"
    )
    adults: Optional[int] = Field(None, description="Numărul de adulți")
    children: Optional[int] = Field(
        None, description="Numărul de copii; 0 dacă utilizatorul spune fără copii"
    )


class LocationResolve(BaseModel):
    city_keyword: str = Field(
        ...,
        description=(
            "English city name for exact Amadeus mock lookup "
            "(e.g. Rome, Paris, Barcelona, London, New York City, Tokyo, "
            "Bangkok, Dubai, Sydney, Cairo). If user said a country, pick a "
            "sensible main city."
        ),
    )


class DateResolve(BaseModel):
    check_in_date: str = Field(..., description="Check-in date YYYY-MM-DD")
    check_out_date: str = Field(..., description="Check-out date YYYY-MM-DD")


model = ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"])
extractor = model.with_structured_output(ExtractedInfo)
location_resolver = model.with_structured_output(LocationResolve)
date_resolver = model.with_structured_output(DateResolve)


def _as_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _resolve_location_keyword(destination: str) -> str:
    """LLM: țară/oraș liber → keyword exact pentru mock locations API."""
    resolved = location_resolver.invoke(
        "Mock location search needs an EXACT English city name keyword "
        "(case-insensitive exact match on city name or IATA).\n"
        "Known examples that work well: Paris, Rome, Barcelona, London, "
        "New York City, Tokyo, Bangkok, Dubai, Sydney, Cairo.\n"
        "If the user gave a country, choose a major city in that country "
        "from the list above when possible.\n"
        f"User destination text: {destination}"
    )
    return resolved.city_keyword.strip()


def _pick_city_code(location_payload: dict) -> Optional[str]:
    if not location_payload or location_payload.get("error"):
        return None
    data = location_payload.get("data") or []
    for item in data:
        if str(item.get("subType", "")).upper() == "CITY" and item.get("iataCode"):
            return item["iataCode"]
    for item in data:
        if item.get("iataCode"):
            return item["iataCode"]
        addr = item.get("address") or {}
        if addr.get("cityCode"):
            return addr["cityCode"]
    return None


def _resolve_dates(period: Optional[str], days: Optional[int]) -> tuple[str, str]:
    """LLM: perioadă liberă + zile → check-in / check-out YYYY-MM-DD."""
    n_days = days if days and days > 0 else 7
    today = date.today().isoformat()
    try:
        resolved = date_resolver.invoke(
            "Convert the vacation period into concrete check-in and check-out dates.\n"
            f"Today's date (UTC context): {today}\n"
            f"Period text from user: {period or 'not specified'}\n"
            f"Trip length in days: {n_days}\n"
            "Rules:\n"
            "- Output dates as YYYY-MM-DD only.\n"
            "- check_out_date must be check_in_date + trip length days.\n"
            "- If only a month/year is given, pick a reasonable start day in that month.\n"
            "- If period is missing/ambiguous, pick a sensible future date.\n"
        )
        check_in = date.fromisoformat(resolved.check_in_date)
        check_out = date.fromisoformat(resolved.check_out_date)
        if check_out <= check_in:
            check_out = check_in + timedelta(days=n_days)
        return check_in.isoformat(), check_out.isoformat()
    except Exception:
        # fallback minimal dacă LLM eșuează
        start = date.today() + timedelta(days=30)
        return start.isoformat(), (start + timedelta(days=n_days)).isoformat()



def _summarize_flights(payload: dict, limit: int = 3) -> list[dict[str, Any]]:
    if not payload or payload.get("error"):
        return []
    options: list[dict[str, Any]] = []
    for offer in (payload.get("data") or [])[:limit]:
        price = offer.get("price") or {}
        options.append(
            {
                "id": offer.get("id"),
                "price": price.get("total") or price.get("grandTotal"),
                "currency": price.get("currency", "EUR"),
            }
        )
    return options


def _summarize_hotels(payload: dict, limit: int = 3) -> list[dict[str, Any]]:
    if not payload or payload.get("error"):
        return []
    options: list[dict[str, Any]] = []
    for offer in (payload.get("data") or [])[:limit]:
        hotel = offer.get("hotel") or {}
        offers = offer.get("offers") or []
        price = None
        currency = "EUR"
        if offers:
            p = (offers[0].get("price") or {})
            price = p.get("total") or p.get("base")
            currency = p.get("currency", currency)
        options.append(
            {
                "hotel_id": hotel.get("hotelId"),
                "name": hotel.get("name"),
                "price": price,
                "currency": currency,
            }
        )
    return options


def extract_node(state: VacationState) -> dict:
    info = extractor.invoke(
        "Extrage din mesaj: destinație (oraș/țară), buget EUR, număr zile, "
        "perioadă (lună/an sau interval), număr adulți, număr copii. "
        "Dacă un câmp nu e în mesaj, lasă-l null. "
        "Dacă userul spune că nu sunt copii, pune children=0.\n\n"
        f"Mesaj: {state['message']}"
    )

    destination = info.destination or state.get("destination")
    budget_eur = info.budget_eur if info.budget_eur is not None else state.get("budget_eur")
    days = _as_int(info.days) if info.days is not None else state.get("days")
    period = info.period if info.period is not None else state.get("period")
    adults = _as_int(info.adults) if info.adults is not None else state.get("adults")
    if info.children is not None:
        children = _as_int(info.children)
    else:
        children = state.get("children")

    missing: list[str] = []
    if not destination:
        missing.append("destination")
    if budget_eur is None:
        missing.append("budget_eur")
    if days is None:
        missing.append("days")
    if not period:
        missing.append("period")
    if adults is None:
        missing.append("adults")
    # children: None = necunoscut; 0 = explicit fără copii
    if children is None:
        missing.append("children")

    return {
        "destination": destination,
        "budget_eur": budget_eur,
        "days": days,
        "period": period,
        "adults": adults,
        "children": children,
        "missing": missing,
    }


def search_node(state: VacationState) -> dict:
    destination = state.get("destination") or ""
    adults = int(state.get("adults") or 1)
    children = int(state.get("children") or 0)
    days = _as_int(state.get("days"))
    period = state.get("period")

    check_in, check_out = _resolve_dates(period if isinstance(period, str) else None, days)

    keyword = _resolve_location_keyword(destination)
    locations = search_locations.invoke({"keyword": keyword})
    city_code = _pick_city_code(locations if isinstance(locations, dict) else {})

    if not city_code:
        return {
            "city_code": None,
            "check_in_date": check_in,
            "check_out_date": check_out,
            "flight_options": [],
            "hotel_options": [],
            "search_error": (
                f"Nu am găsit cod IATA pentru '{destination}' "
                f"(LLM a propus keyword='{keyword}' pentru mock locations)."
            ),
        }

    origin = os.environ.get("DEFAULT_ORIGIN_IATA", "OTP")

    flights_raw = search_flights.invoke(
        {
            "origin_location_code": origin,
            "destination_location_code": city_code,
            "departure_date": check_in,
            "adults": adults,
            "children": children,
        }
    )

    hotels_list = search_hotels_by_city.invoke({"city_code": city_code})
    hotel_ids: list[str] = []
    if isinstance(hotels_list, dict) and not hotels_list.get("error"):
        for h in (hotels_list.get("data") or [])[:3]:
            hid = h.get("hotelId")
            if hid:
                hotel_ids.append(str(hid))

    hotel_offers_raw: dict = {}
    if hotel_ids:
        hotel_offers_raw = search_hotel_offers.invoke(
            {
                "hotel_ids": ",".join(hotel_ids),
                "check_in_date": check_in,
                "check_out_date": check_out,
                "adults": adults,
            }
        )

    flight_options = _summarize_flights(
        flights_raw if isinstance(flights_raw, dict) else {"error": "invalid"}
    )
    hotel_options = _summarize_hotels(
        hotel_offers_raw if isinstance(hotel_offers_raw, dict) else {"error": "invalid"}
    )

    errors = []
    if isinstance(flights_raw, dict) and flights_raw.get("error"):
        errors.append(f"zboruri: {flights_raw['error']}")
    if isinstance(hotels_list, dict) and hotels_list.get("error"):
        errors.append(f"hoteluri: {hotels_list['error']}")
    if isinstance(hotel_offers_raw, dict) and hotel_offers_raw.get("error"):
        errors.append(f"oferte hotel: {hotel_offers_raw['error']}")

    return {
        "city_code": city_code,
        "check_in_date": check_in,
        "check_out_date": check_out,
        "flight_options": flight_options,
        "hotel_options": hotel_options,
        "search_error": "; ".join(errors) if errors else None,
    }


def reply_node(state: VacationState) -> dict:
    missing = state.get("missing") or []
    if missing:
        asks = []
        if "destination" in missing:
            asks.append("unde vrei sa mergi")
        if "budget_eur" in missing:
            asks.append("care e bugetul tau in EUR")
        if "period" in missing:
            asks.append("in ce perioada ai dori sa mergi")
        if "days" in missing:
            asks.append("cate zile ai dori sa aiba vacanta")
        if "adults" in missing:
            asks.append("cati adulti merg in vacanta")
        if "children" in missing:
            asks.append("cati copii merg in vacanta (0 daca nu sunt)")
        return {"reply": "Ca sa te ajut, spune-mi: " + " si ".join(asks) + "."}

    if state.get("search_error") and not (
        state.get("flight_options") or state.get("hotel_options")
    ):
        return {"reply": f"Am încercat să caut opțiuni, dar: {state['search_error']}"}

    flights = state.get("flight_options") or []
    hotels = state.get("hotel_options") or []
    if flights or hotels:
        lines = [
            f"Am găsit opțiuni pentru {state.get('destination')} "
            f"({state.get('city_code')}), "
            f"{state.get('check_in_date')} → {state.get('check_out_date')}, "
            f"buget {state.get('budget_eur')} EUR, "
            f"{state.get('adults')} adulți / {state.get('children')} copii.",
            "",
            "Zboruri (origine OTP):",
        ]
        if flights:
            for i, f in enumerate(flights, 1):
                lines.append(
                    f"  {i}. preț ~{f.get('price')} {f.get('currency')} (id={f.get('id')})"
                )
        else:
            lines.append("  (nicio ofertă de zbor)")

        lines.append("Hoteluri:")
        if hotels:
            for i, h in enumerate(hotels, 1):
                lines.append(
                    f"  {i}. {h.get('name')} — ~{h.get('price')} {h.get('currency')}"
                )
        else:
            lines.append("  (nicio ofertă de hotel)")

        if state.get("search_error"):
            lines.append(f"\nNotă: {state['search_error']}")

        lines.append("\nSpune-mi care variantă îți place (ex. zbor 1 + hotel 2).")
        return {"reply": "\n".join(lines)}

    return {
        "reply": (
            f"Am înțeles: destinație={state.get('destination')}, "
            f"buget={state.get('budget_eur')} EUR, zile={state.get('days')}, "
            f"perioadă={state.get('period')}, "
            f"adulți={state.get('adults')}, copii={state.get('children')}. "
            "Urmează căutarea opțiunilor."
        )
    }


def route_after_extract(state: VacationState) -> str:
    if state.get("missing"):
        return "reply"
    return "search"


def build_graph():
    graph = StateGraph(VacationState)
    graph.add_node("extract", extract_node)
    graph.add_node("search", search_node)
    graph.add_node("reply", reply_node)
    graph.add_edge(START, "extract")
    graph.add_conditional_edges(
        "extract",
        route_after_extract,
        {"reply": "reply", "search": "search"},
    )
    graph.add_edge("search", "reply")
    graph.add_edge("reply", END)
    return graph.compile()


vacation_graph = build_graph()
