import os
import httpx
from langchain_core.tools import tool
from dotenv import load_dotenv
load_dotenv()

BASE_URL = os.environ["MOCK_API_BASE_URL"].rstrip("/")

@tool
def search_locations(keyword: str) -> dict:
    """Caută un oraș sau aeroport după nume sau cod IATA (ex. Rome, PAR, FCO).
    Întoarce locațiile găsite cu iataCode / city name — folositor înainte de zboruri/hoteluri.
    Keyword-ul trebuie să fie match exact (ex. 'Rome/Roma', nu 'Italia').
    """
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.get(
                f"{BASE_URL}/reference-data/locations",
                params={"keyword": keyword, "subType": "CITY,AIRPORT"},
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError as e:
        return {"error": str(e)}


@tool
def search_flights(
    origin_location_code: str,
    destination_location_code: str,
    departure_date: str,
    adults: int = 1,
    children: int = 0,
) -> dict:
    """Caută oferte de zbor pe mock API (Amadeus-like).

    Parametri:
    - origin_location_code: cod IATA origine (ex. OTP, PAR)
    - destination_location_code: cod IATA destinație (ex. ROM, NYC)
    - departure_date: data plecării YYYY-MM-DD (ex. 2026-09-10)
    - adults: număr de adulți (default 1)
    - children: număr de copii (default 0)

    Folosește search_locations înainte ca să afli codurile IATA din numele orașului.
    Folosește POST cu lista travelers ca să includă și copiii (GET acceptă doar adults).
    """
    travelers: list[dict] = []
    for i in range(max(adults, 0)):
        travelers.append({"id": str(len(travelers) + 1), "travelerType": "ADULT"})
    for _ in range(max(children, 0)):
        travelers.append({"id": str(len(travelers) + 1), "travelerType": "CHILD"})

    if not travelers:
        return {"error": "Trebuie cel puțin un adult sau un copil."}

    body = {
        "originDestinations": [
            {
                "id": "1",
                "originLocationCode": origin_location_code,
                "destinationLocationCode": destination_location_code,
                "departureDateTimeRange": {"date": departure_date},
            }
        ],
        "travelers": travelers,
    }

    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{BASE_URL}/shopping/flight-offers",
                json=body,
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError as e:
        return {"error": str(e)}


@tool
def search_hotels_by_city(city_code: str) -> dict:
    """Listează hoteluri dintr-un oraș după cod IATA (ex. ROM, PAR, NYC).

    Folosește search_locations înainte ca să afli city_code din numele orașului.
    Din răspuns ia hotelId-urile pentru search_hotel_offers.
    """
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.get(
                f"{BASE_URL}/reference-data/locations/hotels/by-city",
                params={"cityCode": city_code},
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError as e:
        return {"error": str(e)}


@tool
def search_hotel_offers(
    hotel_ids: str,
    check_in_date: str,
    check_out_date: str,
    adults: int = 1,
) -> dict:
    """Caută oferte de preț pentru hoteluri date.

    Parametri:
    - hotel_ids: ID-uri separate prin virgulă (ex. 'MCPAR00X,HIPAR01X') din search_hotels_by_city
    - check_in_date: YYYY-MM-DD
    - check_out_date: YYYY-MM-DD
    - adults: număr de adulți (default 1)

    Mock-ul nu are parametru separat pentru copii la hotel-offers.
    """
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.get(
                f"{BASE_URL}/shopping/hotel-offers",
                params={
                    "hotelIds": hotel_ids,
                    "checkInDate": check_in_date,
                    "checkOutDate": check_out_date,
                    "adults": adults,
                },
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError as e:
        return {"error": str(e)}


@tool
def search_travel_guide(query: str, destination: str = "") -> dict:
    """Caută în ghidurile turistice Wikivoyage (RAG) informații STABLE despre o destinație:
    cartiere, transport local, get in/get around, sfaturi de siguranță, atmosferă.

    NU folosi pentru prețuri de zbor/hotel, disponibilitate, meteo sau politici de
    anulare / asigurări de agenție — acelea nu sunt în corpus.

    Parametri:
    - query: întrebarea sau tema (ex. 'neighbourhoods to stay', 'Heathrow to centre')
    - destination: orașul (ex. Barcelona, London, Bangkok) — filtrează metadata
    """
    try:
        from rag.retriever import citation_footer, format_context, retrieve

        hits = retrieve(query, destination=destination or None, top_k=4)
        return {
            "destination": destination or None,
            "hits": [
                {
                    "section": h.get("section"),
                    "destination": h.get("destination_title"),
                    "text": h.get("text"),
                    "source_url": h.get("source_url"),
                    "score": h.get("score"),
                }
                for h in hits
            ],
            "context": format_context(hits),
            "citations": citation_footer(hits),
            "in_corpus": bool(hits),
        }
    except FileNotFoundError as e:
        return {"error": str(e), "in_corpus": False}
    except Exception as e:
        return {"error": str(e), "in_corpus": False}


TOOLS = [
    search_locations,
    search_flights,
    search_hotels_by_city,
    search_hotel_offers,
    search_travel_guide,
]


