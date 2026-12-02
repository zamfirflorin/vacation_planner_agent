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
    search_travel_guide,
)

load_dotenv()


class ExtractedInfo(BaseModel):
    destination: Optional[str] = Field(None, description="Țară sau oraș, dacă e menționat")
    budget_eur: Optional[float] = Field(None, description="Buget în EUR, dacă e menționat")
    days: Optional[int] = Field(
        None,
        description="Durata în nopți/zile (ex. „7 nopți” → 7)",
    )
    period: Optional[str] = Field(
        None, description="Perioada vacanței (ex. septembrie 2026, 10-17 sept)"
    )
    adults: Optional[int] = Field(None, description="Numărul de adulți")
    children: Optional[int] = Field(
        None,
        description=(
            "Numărul de copii. Folosește 0 dacă userul menționează doar adulții/"
            "persoanele adulte fără a menționa copii, sau spune explicit fără copii."
        ),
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


class TurnIntent(BaseModel):
    kind: str = Field(
        ...,
        description=(
            "trip = planificare vacanță (zbor/hotel/buget/itinerariu); "
            "guide = întrebare din ghid (cartiere, transport local, get in, siguranță, atmosferă); "
            "hybrid = și ghid static, și date dinamice (ex. transport local + preț zbor); "
            "out_of_corpus = cerere în afara corpusului (politici anulare hotel, asigurări "
            "de agenție, prețuri live fără tool etc.)"
        ),
    )
    destination: Optional[str] = Field(
        None, description="Orașul relevant (Barcelona, London, Rome, …)"
    )
    guide_query: Optional[str] = Field(
        None, description="Reformulare scurtă EN/RO a părții de ghid pentru retrieval"
    )
    needs_flight_price: bool = Field(
        False, description="True dacă userul cere un preț concret de zbor"
    )
    flight_origin: Optional[str] = Field(
        None, description="Cod IATA origine dacă e menționat (ex. KIV, BUH)"
    )
    flight_date: Optional[str] = Field(
        None, description="Data plecării YYYY-MM-DD dacă e menționată"
    )
    adults: Optional[int] = Field(None, description="Adulți pentru zbor, dacă e menționat")


class HitlTurnResolve(BaseModel):
    intent: str = Field(
        ...,
        description=(
            "choice = alege/confirmă o variantă din listă; "
            "question = întrebare / clarificare (de ce nu sunt zboruri, ce include prețul etc.); "
            "unclear = nu se înțelege"
        ),
    )
    option_number: Optional[int] = Field(
        None,
        description=(
            "Index 1-based în lista de opțiuni (ex. 1 = prima). "
            "Pentru „ok”/„da”/„prima” folosește 1."
        ),
    )
    flight_number: Optional[int] = Field(
        None, description="Număr zbor 1-based, dacă e menționat explicit"
    )
    hotel_number: Optional[int] = Field(
        None, description="Număr hotel 1-based, dacă e menționat explicit"
    )
    answer: Optional[str] = Field(
        None,
        description=(
            "Dacă intent=question: răspunde clar, pe scurt, în română, folosind "
            "contextul dat. Dacă intent=unclear: spune ce variante există. "
            "La intent=choice lasă null."
        ),
    )


model = ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"])
extractor = model.with_structured_output(ExtractedInfo)
location_resolver = model.with_structured_output(LocationResolve)
date_resolver = model.with_structured_output(DateResolve)
hitl_resolver = model.with_structured_output(HitlTurnResolve)
intent_router = model.with_structured_output(TurnIntent)


def _as_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _llm_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if content is None:
        return str(response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("text"):
                parts.append(str(p["text"]))
            else:
                t = getattr(p, "text", None)
                parts.append(str(t if t is not None else p))
        return "\n".join(parts)
    return str(content)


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


def _airport_codes(location_payload: dict, city_code: Optional[str]) -> list[str]:
    """Coduri IATA de încercat pentru zboruri: aeroporturi + city code."""
    codes: list[str] = []
    data = (location_payload or {}).get("data") or []
    for item in data:
        if str(item.get("subType", "")).upper() != "AIRPORT":
            continue
        code = item.get("iataCode")
        if code and code not in codes:
            codes.append(str(code))
    if city_code and city_code not in codes:
        codes.append(city_code)
    return codes


def _origin_candidates() -> list[str]:
    primary = os.environ.get("DEFAULT_ORIGIN_IATA", "OTP").strip().upper() or "OTP"
    # Mock-ul răspunde adesea pe BUH (oraș), nu pe OTP (aeroport)
    extras = ["BUH", "OTP"]
    out: list[str] = []
    for code in [primary, *extras]:
        if code and code not in out:
            out.append(code)
    return out


def _search_flights_with_retries(
    *,
    dest_codes: list[str],
    departure_date: str,
    adults: int,
    children: int,
) -> tuple[dict, list[str]]:
    """Încearcă mai multe origini/destinații până găsește oferte."""
    notes: list[str] = []
    last_raw: dict = {"data": []}
    for origin in _origin_candidates():
        for dest in dest_codes:
            raw = search_flights.invoke(
                {
                    "origin_location_code": origin,
                    "destination_location_code": dest,
                    "departure_date": departure_date,
                    "adults": adults,
                    "children": children,
                }
            )
            last_raw = raw if isinstance(raw, dict) else {"error": "invalid"}
            if last_raw.get("error"):
                notes.append(f"{origin}→{dest}: {last_raw['error']}")
                continue
            offers = last_raw.get("data") or []
            if offers:
                notes.append(
                    f"Zboruri găsite pe ruta {origin}→{dest} ({departure_date})."
                )
                return last_raw, notes
            notes.append(f"{origin}→{dest}: 0 oferte")
    return last_raw, notes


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


def classify_node(state: VacationState) -> dict:
    history_text = _format_history(state.get("history"))
    intent = intent_router.invoke(
        "Clasează mesajul userului pentru un asistent de vacanțe.\n"
        "Corpus RAG = ghiduri Wikivoyage pentru: Paris, Rome, Barcelona, London, "
        "New York City, Tokyo, Bangkok, Dubai, Sydney, Cairo "
        "(cartiere, get in/around, siguranță, atmosferă — NU prețuri live, "
        "NU politici de anulare hotel, NU asigurări de agenție).\n"
        "kind=trip dacă planifică o vacanță / completează sloturi (buget, zile, "
        "adulți, perioadă) / cere oferte zbor+hotel.\n"
        "kind=guide dacă întreabă doar din ghid (zone, transport local, vize din ghid, "
        "siguranță), fără planificare de rezervare.\n"
        "kind=hybrid dacă amestecă ghid + preț dinamic de zbor/hotel.\n"
        "kind=out_of_corpus dacă cere ceva pe care corpusul nu îl acoperă "
        "(anulare hotel, asigurare recomandată de agenție).\n"
        "Dacă istoricul arată o planificare în curs și mesajul e un răspuns scurt "
        "la clarificări → kind=trip.\n\n"
        f"Stage curent: {state.get('stage')}\n"
        f"Istoric:\n{history_text}\n\n"
        f"Mesaj: {state['message']}"
    )
    return {
        "intent_kind": (intent.kind or "trip").strip().lower(),
        "destination": intent.destination or state.get("destination"),
        "guide_query": intent.guide_query,
        "needs_flight_price": bool(intent.needs_flight_price),
        "flight_origin": intent.flight_origin,
        "flight_date": intent.flight_date,
        "adults": _as_int(intent.adults)
        if intent.adults is not None
        else state.get("adults"),
    }


def rag_node(state: VacationState) -> dict:
    """Răspuns bazat pe Wikivoyage + citări; recunoaște limitele corpusului."""
    kind = (state.get("intent_kind") or "guide").lower()
    destination = state.get("destination")
    query = state.get("guide_query") or state.get("message") or ""

    if kind == "out_of_corpus":
        reply = (
            "Nu pot răspunde la asta din sursele mele. Corpusul Wikivoyage nu conține "
            "politici de anulare ale hotelurilor individuale, nici recomandări de "
            "asigurare „de agenție”. Verifică termenii rezervării și un asigurător/"
            "site oficial. Nu inventez o politică sau un produs de asigurare.\n\n"
            "Surse consultate pentru limite: ghidurile Wikivoyage ale destinațiilor "
            "din proiect (CC BY-SA)."
        )
        return {
            "reply": reply,
            "status": "completed",
            "stage": state.get("stage") or "collecting",
            "pending_question": None,
            "pending_options": None,
        }

    guide = search_travel_guide.invoke(
        {"query": query, "destination": destination or ""}
    )
    context = ""
    citations = ""
    if isinstance(guide, dict):
        if guide.get("error"):
            context = f"(eroare retrieval: {guide['error']})"
        else:
            context = guide.get("context") or ""
            citations = guide.get("citations") or ""

    prompt = (
        "Răspunde în română, pe baza EXCLUSIV a contextului Wikivoyage de mai jos.\n"
        "Citează sursa (Wikivoyage + URL) la final.\n"
        "Dacă contextul e gol / nu acoperă întrebarea (ex. vize detaliate lipsă din "
        "ghidul orașului), spune clar limita corpusului și unde ar putea verifica "
        "userul (articolul de țară, ambasadă) — nu inventa reguli concrete.\n"
        "Nu inventa prețuri de zbor/hotel.\n\n"
        f"Destinație: {destination}\n"
        f"Întrebare: {state.get('message')}\n\n"
        f"Context:\n{context}\n\n"
        f"{citations}"
    )
    text = _llm_text(model.invoke(prompt))
    if citations and "wikivoyage" not in text.lower():
        text = f"{text.rstrip()}\n\n{citations}"
    return {
        "reply": text,
        "status": "completed",
        "stage": state.get("stage") or "collecting",
        "pending_question": None,
        "pending_options": None,
    }


def hybrid_node(state: VacationState) -> dict:
    """Ghid (RAG) + eventual preț zbor din tool — distinge static vs dinamic."""
    destination = state.get("destination") or ""
    query = state.get("guide_query") or state.get("message") or ""
    guide = search_travel_guide.invoke(
        {"query": query, "destination": destination}
    )
    guide_ctx = ""
    citations = ""
    if isinstance(guide, dict):
        guide_ctx = guide.get("context") or guide.get("error") or ""
        citations = guide.get("citations") or ""

    flight_block = ""
    if state.get("needs_flight_price"):
        origin = (state.get("flight_origin") or "KIV").upper()
        keyword = _resolve_location_keyword(destination)
        locations = search_locations.invoke({"keyword": keyword})
        city_code = _pick_city_code(locations if isinstance(locations, dict) else {})
        dep = state.get("flight_date") or (date.today() + timedelta(days=30)).isoformat()
        adults = int(state.get("adults") or 1)
        dest_codes = _airport_codes(
            locations if isinstance(locations, dict) else {}, city_code
        ) or ([city_code] if city_code else [])

        flights_raw: dict = {"data": []}
        route_used = ""
        origins = [origin, *[c for c in _origin_candidates() if c != origin]]
        for o in origins:
            for dest in dest_codes:
                raw = search_flights.invoke(
                    {
                        "origin_location_code": o,
                        "destination_location_code": dest,
                        "departure_date": dep,
                        "adults": adults,
                        "children": 0,
                    }
                )
                if isinstance(raw, dict) and (raw.get("data") or []):
                    flights_raw = raw
                    route_used = f"{o}→{dest}"
                    break
                flights_raw = raw if isinstance(raw, dict) else {"data": []}
            if route_used:
                break

        options = _summarize_flights(flights_raw)
        if options:
            lines = [
                f"Prețuri zbor (tool mock, {route_used}, {dep}, {adults} adult(i)) "
                "— date DINAMICE, nu din ghid:"
            ]
            for i, f in enumerate(options, 1):
                lines.append(
                    f"  {i}. ~{f.get('price')} {f.get('currency')} (id={f.get('id')})"
                )
            flight_block = "\n".join(lines)
        else:
            flight_block = (
                f"Am apelat tool-ul de zboruri (origine preferată {origin}, "
                f"dest={dest_codes}, data={dep}), dar nu am primit oferte. "
                "Nu inventez un preț."
            )

    prompt = (
        "Răspunde în română. Separă clar:\n"
        "1) Informații din ghid (transport local etc.) — doar din context, cu citare "
        "Wikivoyage.\n"
        "2) Prețul zborului — doar din blocul tool; dacă lipsește, spune asta.\n"
        "Nu amesteca sursele.\n\n"
        f"Întrebare: {state.get('message')}\n\n"
        f"Context ghid:\n{guide_ctx}\n\n"
        f"{citations}\n\n"
        f"Rezultat tool zboruri:\n{flight_block or '(necunoscut)'}"
    )
    text = _llm_text(model.invoke(prompt))
    if citations and "wikivoyage" not in text.lower():
        text = f"{text.rstrip()}\n\n{citations}"
    return {
        "reply": text,
        "status": "completed",
        "stage": state.get("stage") or "collecting",
        "pending_question": None,
        "pending_options": None,
    }


def _format_history(history: list[dict[str, str]] | None, limit: int = 20) -> str:
    rows = history or []
    if len(rows) > limit:
        rows = rows[-limit:]
    if not rows:
        return "(gol — început de conversație)"
    lines: list[str] = []
    for m in rows:
        role = (m.get("role") or "user").upper()
        content = (m.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(gol — început de conversație)"


def extract_node(state: VacationState) -> dict:
    history_text = _format_history(state.get("history"))
    known = {
        "destination": state.get("destination"),
        "budget_eur": state.get("budget_eur"),
        "days": state.get("days"),
        "period": state.get("period"),
        "adults": state.get("adults"),
        "children": state.get("children"),
    }
    info = extractor.invoke(
        "Extrage din ÎNTREGUL dialog (istoric + mesajul curent), nu doar din "
        "ultimul mesaj: destinație (oraș/țară), buget EUR, durată (zile/nopți), "
        "perioadă (lună/an sau interval), număr adulți, număr copii.\n"
        "Dacă un câmp a fost spus mai devreme în dialog, completează-l.\n"
        "Dacă un câmp nu apare nicăieri, lasă-l null.\n"
        "„7 nopți” / „7 zile” → days=7.\n"
        "Dacă userul menționează doar adulți (ex. „3 adulți”) și NU menționează "
        "copii deloc, pune children=0 (nu lăsa null).\n"
        "Dacă spune explicit fără copii / doar noi adulții → children=0.\n"
        "Dacă mesajul curent corectează un câmp vechi, folosește valoarea nouă.\n\n"
        f"Istoric conversație:\n{history_text}\n\n"
        f"Mesaj curent (user): {state['message']}\n\n"
        f"Sloturi deja salvate (pot fi incomplete): {known}"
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

    # Dacă știm adulții și nu s-a spus nimic despre copii → 0 (nu mai întrebăm)
    if adults is not None and children is None:
        children = 0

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
    # children rămâne în missing doar dacă lipsește și adults (caz rar)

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

    dest_codes = _airport_codes(
        locations if isinstance(locations, dict) else {}, city_code
    )
    flights_raw, flight_notes = _search_flights_with_retries(
        dest_codes=dest_codes or [city_code],
        departure_date=check_in,
        adults=adults,
        children=children,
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
    if not flight_options:
        if isinstance(flights_raw, dict) and flights_raw.get("error"):
            errors.append(f"zboruri: {flights_raw['error']}")
        else:
            errors.append(
                "zboruri: nicio ofertă după retry pe rute alternative "
                f"({'; '.join(flight_notes[-4:])})"
            )
    elif flight_notes:
        # păstrăm o notă scurtă dacă am schimbat ruta față de default
        last = flight_notes[-1]
        if "găsite" in last and "OTP→" not in last:
            errors.append(last)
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


def _fmt_price(item: dict[str, Any]) -> str:
    price = item.get("price")
    currency = item.get("currency") or "EUR"
    if price is None:
        return "preț n/a"
    return f"~{price} {currency}"


def _flight_label(i: int, flight: dict[str, Any]) -> str:
    return f"Zbor {i} ({_fmt_price(flight)})"


def _hotel_label(j: int, hotel: dict[str, Any]) -> str:
    name = hotel.get("name") or hotel.get("hotel_id") or "Hotel"
    return f"Hotel {j} — {name} ({_fmt_price(hotel)})"


def _build_choice_options(
    flights: list[dict[str, Any]], hotels: list[dict[str, Any]], limit: int = 6
) -> list[str]:
    """Combină zboruri × hoteluri în etichete lizibile pentru UI (HITL)."""
    options: list[str] = []
    if flights and hotels:
        for i, flight in enumerate(flights, 1):
            for j, hotel in enumerate(hotels, 1):
                options.append(
                    f"{_flight_label(i, flight)} + {_hotel_label(j, hotel)}"
                )
                if len(options) >= limit:
                    return options
        return options
    if flights:
        return [
            _flight_label(i, f)
            for i, f in enumerate(flights[:limit], 1)
        ]
    if hotels:
        return [
            _hotel_label(j, h)
            for j, h in enumerate(hotels[:limit], 1)
        ]
    return []


def _indices_from_option_label(opt: str) -> tuple[Optional[int], Optional[int]]:
    """Decode eticheta generată de noi („Zbor 1 + Hotel 2”) → indici 0-based."""
    fi: Optional[int] = None
    hi: Optional[int] = None
    tokens = opt.replace("+", " ").split()
    for i, tok in enumerate(tokens):
        lower = tok.lower()
        if lower == "zbor" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
            fi = int(tokens[i + 1]) - 1
        if lower == "hotel" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
            hi = int(tokens[i + 1]) - 1
    return fi, hi


def parse_user_choice(
    message: str,
    pending_options: list[str] | None,
    *,
    context: dict[str, Any] | None = None,
) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """
    Interpretează turul HITL prin LLM.
    Returnează (flight_idx, hotel_idx, eroare_sau_răspuns_întrebare).

    - Alegere reușită: (fi, hi, None)
    - Întrebare / neclar: (None, None, text de reply) — caller rămâne pe awaiting_approval
    """
    text = (message or "").strip()
    options = pending_options or []
    if not text:
        return None, None, "Te rog alege o variantă din listă (sau confirmă cu „ok”)."

    numbered = "\n".join(f"{i}. {opt}" for i, opt in enumerate(options, 1)) or "(niciuna)"
    ctx = context or {}
    ctx_lines = [
        f"Destinație: {ctx.get('destination')}",
        f"Perioadă: {ctx.get('check_in_date')} → {ctx.get('check_out_date')}",
        f"City code: {ctx.get('city_code')}",
        f"Nr. zboruri găsite: {len(ctx.get('flight_options') or [])}",
        f"Nr. hoteluri găsite: {len(ctx.get('hotel_options') or [])}",
        f"Notă căutare: {ctx.get('search_error') or conv_search_note(ctx)}",
        f"Întrebarea pending: {ctx.get('pending_question')}",
    ]

    try:
        resolved = hitl_resolver.invoke(
            "Ești asistentul de vacanțe, în pauză Human-in-the-loop.\n"
            "Userul poate: (1) alege o variantă, (2) pune o întrebare despre oferte/"
            "de ce lipsesc zborurile etc., (3) scrie ceva neclar.\n"
            "Clasează intent=choice|question|unclear.\n"
            "Pentru choice: completează option_number și/sau flight_number/hotel_number.\n"
            "Pentru question: scrie în answer un răspuns util (română), pe baza contextului; "
            "la final amintește pe scurt că tot aștepți o alegere din listă.\n"
            "Pentru unclear: în answer explică cum să aleagă.\n\n"
            f"Context:\n" + "\n".join(ctx_lines) + "\n\n"
            f"Opțiuni:\n{numbered}\n\n"
            f"Mesaj user: {text}"
        )
    except Exception:
        return None, None, (
            "Nu am putut interpreta mesajul acum. Poți alege o variantă din listă "
            "(număr / nume hotel) sau reformula întrebarea."
        )

    intent = (resolved.intent or "").strip().lower()
    if intent == "question":
        ans = (resolved.answer or "").strip() or (
            "Am căutat oferte, dar uneori mock-ul nu întoarce zboruri pe ruta "
            "implicită; reîncerc automat pe rute alternative. "
            "Între timp poți alege un hotel din listă sau spune „ok” pentru prima variantă."
        )
        return None, None, ans

    if intent != "choice":
        ans = (resolved.answer or "").strip() or (
            "Nu am înțeles. Alege o variantă din listă (ex. „1”, numele hotelului) "
            "sau „ok” pentru prima, ori pune o întrebare despre oferte."
        )
        return None, None, ans

    fi: Optional[int] = None
    hi: Optional[int] = None

    if resolved.option_number is not None and options:
        idx = int(resolved.option_number) - 1
        if 0 <= idx < len(options):
            fi, hi = _indices_from_option_label(options[idx])
        else:
            return None, None, (
                f"Varianta {resolved.option_number} nu există. "
                f"Alege între 1 și {len(options)}."
            )

    if resolved.flight_number is not None:
        fi = int(resolved.flight_number) - 1
    if resolved.hotel_number is not None:
        hi = int(resolved.hotel_number) - 1

    if fi is None and hi is None:
        return None, None, (
            "Nu am putut mapa alegerea la un zbor/hotel. "
            "Spune de ex. numărul variantei, numele hotelului, sau „ok”."
        )

    return fi, hi, None


def conv_search_note(ctx: dict[str, Any]) -> str:
    flights = ctx.get("flight_options") or []
    if flights:
        return "există oferte de zbor"
    return "nu există oferte de zbor în rezultatul curent"


def build_choice_confirmation(
    conv: dict[str, Any],
    flight_idx: Optional[int],
    hotel_idx: Optional[int],
) -> str:
    flights = conv.get("flight_options") or []
    hotels = conv.get("hotel_options") or []
    lines = [
        f"Perfect — am înregistrat alegerea pentru {conv.get('destination')} "
        f"({conv.get('check_in_date')} → {conv.get('check_out_date')}).",
        "",
    ]
    if flight_idx is not None and 0 <= flight_idx < len(flights):
        f = flights[flight_idx]
        lines.append(
            f"Zbor ales: #{flight_idx + 1} — ~{f.get('price')} {f.get('currency')} "
            f"(id={f.get('id')})"
        )
    if hotel_idx is not None and 0 <= hotel_idx < len(hotels):
        h = hotels[hotel_idx]
        lines.append(
            f"Hotel ales: #{hotel_idx + 1} — {h.get('name')} "
            f"(~{h.get('price')} {h.get('currency')})"
        )
    lines.extend(
        [
            "",
            "Itinerariu (draft):",
            f"- Sosire {conv.get('check_in_date')}: check-in hotel, orientare în oraș",
            f"- Zilele următoare: activități în {conv.get('destination')}",
            f"- Plecare {conv.get('check_out_date')}: check-out și transfer aeroport",
            "",
            "Dacă vrei, la următorul pas putem detalia pe zile sau valida bugetul.",
        ]
    )
    return "\n".join(lines)


def reply_node(state: VacationState) -> dict:
    # Plan deja confirmat: nu redeschidem HITL
    if state.get("stage") == "chosen":
        fi = state.get("selected_flight_idx")
        hi = state.get("selected_hotel_idx")
        parts = [
            f"Planul pentru {state.get('destination')} e deja confirmat "
            f"({state.get('check_in_date')} → {state.get('check_out_date')})."
        ]
        if fi is not None:
            parts.append(f"Zbor ales: #{int(fi) + 1}.")
        if hi is not None:
            parts.append(f"Hotel ales: #{int(hi) + 1}.")
        parts.append(
            "Dacă vrei altă combinație, spune explicit "
            "„Zbor X + Hotel Y”; altfel putem detalia itinerariul pe zile."
        )
        return {
            "reply": " ".join(parts),
            "stage": "chosen",
            "status": "completed",
            "pending_question": None,
            "pending_options": None,
        }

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
        # Clarificare ≠ HITL
        return {
            "reply": "Ca sa te ajut, spune-mi: " + " si ".join(asks) + ".",
            "stage": "collecting",
            "status": "completed",
            "pending_question": None,
            "pending_options": None,
        }

    if state.get("search_error") and not (
        state.get("flight_options") or state.get("hotel_options")
    ):
        return {
            "reply": f"Am încercat să caut opțiuni, dar: {state['search_error']}",
            "stage": "collecting",
            "status": "completed",
            "pending_question": None,
            "pending_options": None,
        }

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

        options = _build_choice_options(flights, hotels)
        if flights and hotels:
            question = "Care combinație zbor + hotel o alegi?"
            hint = (
                "Alege o variantă din listă (număr, nume hotel, sau confirmă cu „ok” "
                "pentru prima)."
            )
        elif hotels:
            question = "Care hotel îl alegi? (nu am găsit oferte de zbor)"
            hint = (
                "Alege un hotel din listă (ex. „Hotel 1”, numele hotelului, sau „ok”)."
            )
        else:
            question = "Care zbor îl alegi?"
            hint = "Alege un zbor din listă (ex. „Zbor 1” sau „ok”)."
        lines.append("")
        lines.append("Opțiuni de ales:")
        for n, opt in enumerate(options, 1):
            lines.append(f"  {n}. {opt}")
        lines.append(f"\n{hint}")

        # HITL: oprim aici și așteptăm aprobarea explicită
        return {
            "reply": "\n".join(lines),
            "stage": "awaiting_choice",
            "status": "awaiting_approval",
            "pending_question": question,
            "pending_options": options,
        }

    return {
        "reply": (
            f"Am înțeles: destinație={state.get('destination')}, "
            f"buget={state.get('budget_eur')} EUR, zile={state.get('days')}, "
            f"perioadă={state.get('period')}, "
            f"adulți={state.get('adults')}, copii={state.get('children')}. "
            "Urmează căutarea opțiunilor."
        ),
        "stage": "collecting",
        "status": "completed",
        "pending_question": None,
        "pending_options": None,
    }



def route_after_classify(state: VacationState) -> str:
    kind = (state.get("intent_kind") or "trip").lower()
    if kind == "guide":
        return "rag"
    if kind == "out_of_corpus":
        return "rag"
    if kind == "hybrid":
        return "hybrid"
    return "extract"


def route_after_extract(state: VacationState) -> str:
    if state.get("missing"):
        return "reply"
    # După HITL confirmat nu mai căutăm din nou aceleași oferte
    if state.get("stage") == "chosen":
        return "reply"
    return "search"


def build_graph():
    graph = StateGraph(VacationState)
    graph.add_node("classify", classify_node)
    graph.add_node("rag", rag_node)
    graph.add_node("hybrid", hybrid_node)
    graph.add_node("extract", extract_node)
    graph.add_node("search", search_node)
    graph.add_node("reply", reply_node)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "rag": "rag",
            "hybrid": "hybrid",
            "extract": "extract",
        },
    )
    graph.add_edge("rag", END)
    graph.add_edge("hybrid", END)
    graph.add_conditional_edges(
        "extract",
        route_after_extract,
        {"reply": "reply", "search": "search"},
    )
    graph.add_edge("search", "reply")
    graph.add_edge("reply", END)
    return graph.compile()


vacation_graph = build_graph()
