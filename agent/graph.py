import os
from typing import Optional
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

from agent.state import VacationState

load_dotenv()

class ExtractedInfo(BaseModel):
    destination: Optional[str] = Field(None, description="Țară sau oraș, dacă e menționat")
    budget_eur: Optional[float] = Field(None, description="Buget în EUR, dacă e menționat")


model = ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"])
extractor = model.with_structured_output(ExtractedInfo)

def extract_node(state: VacationState) -> dict:
    info = extractor.invoke(
        "Extrage destinația și bugetul în EUR din mesaj. "
        "Dacă un câmp nu e în mesaj, lasă-l null.\n\n"
        f"Mesaj: {state['message']}"
    )

    destination = info.destination or state.get("destination")
    budget_eur = info.budget_eur if info.budget_eur is not None else state.get("budget_eur")
    missing = []
    if not destination:
        missing.append("destination")
    if budget_eur is None:
        missing.append("budget_eur")
    return {
        "destination": destination,
        "budget_eur": budget_eur,
        "missing": missing,
    }

def reply_node(state: VacationState) -> dict:
    missing = state.get("missing") or []
    if missing:
        asks = []
        if "destination" in missing:
            asks.append("unde vrei sa mergi")
        if "budget_eur" in missing:
            asks.append("care e bugetul tau in EUR")
        return {"reply": "Ca sa te ajut, spune-mi: " + " si ".join(asks) + "."}

    return {
        "reply": (
            f"Am inteles: destinatie={state.get("destination")},"
            f"buget={state.get("budget_eur")} EUR."
            "Urmeaza sa cautam optiuni"
        )
    }

def build_graph():
    graph = StateGraph(VacationState)
    graph.add_node("extract", extract_node)
    graph.add_node("reply", reply_node)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "reply")
    graph.add_edge("reply", END)
    return graph.compile()

vacation_graph = build_graph()


