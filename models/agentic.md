Interacțiunea Structurată cu LLM
Când un LLM face parte dintr-un sistem software — extragere de date, pipeline de procesare, API, aplicație cu interfață — interactiunea cu acesta se face prin date structurate.

  User: „Extrage numele și emailul din: 'Bună ziua, sunt Ion Popescu,
         puteți să mă contactați la ion.popescu@example.com'"
  Model: „Sigur! Numele persoanei este Ion Popescu, iar adresa de email
          este ion.popescu@example.com."
Problema:

Pentru a extrage emailul, textul generat trebuie parsat, ceea ce este error-prone
Formatul poate varia la fiecare rulare, LLM fiind nedeterminist
Soluție — output structurat:

Model: {„nume“: „Ion Popescu“, „email“: „ion.popescu@example.com“}
apoi json.loads() direct, fără parsing
Situații care necesită output structurat:

Extragere de entități și relații din text
Clasificare cu etichete predefinite
Generare de date pentru baze de date sau API-uri
Pipeline-uri multi-model (outputul unui model este inputul altuia)
Validare automată a răspunsurilor
Structured outputs sunt fundația tool calling și a agenților LLM. Când un agent „apelează un tool„ — caută pe web, execută cod, interoghează o bază de date — mecanismul concret este că modelul generează un obiect JSON structurat care descrie apelul: ce tool, cu ce argumente. Orchestratorul parsează acel JSON, execută acțiunea reală, și returnează rezultatul înapoi modelului. Fără output structurat garantat, un agent nu poate funcționa în mod fiabil — o singură eroare de parsing într-un lanț de 10 pași înseamnă că tot pipeline-ul eșuează. Toată infrastructura de agenți (LangChain, LlamaIndex, AutoGen, Claude tool use) se bazează pe exact mecanismele din această secțiune: constrained decoding sau tool use forțat pentru a garanta că modelul produce apeluri parsabile. Înțelegerea structured outputs nu este un subiect separat de agenți — este prerequisitul lor.
1. Prompting pentru Output Structurat
Instrucțiune directă
Cea mai simplă abordare: instruiești modelul explicit să răspundă în JSON.

System: „Răspunzi întotdeauna cu un obiect JSON valid, fără text înainte
         sau după. Nu include markdown, nu include ```json```."

User: „Extrage datele de contact din: 'Andreea Munteanu, 0722 123 456,
       andreea@firma.ro, Director Vânzări'"
Limitare: modelul poate adăuga explicații înainte sau după JSON, poate genera JSON invalid sau poate omite câmpuri.

Definirea schemei în prompt
O abordare mai robustă: specifici exact schema JSON cerută.

System: „Extrage informațiile din text și returnează EXCLUSIV un JSON valid
         cu această schemă exactă:
         {
           \"nume\": string,
           \"prenume\": string,
           \"telefon\": string | null,
           \"email\": string | null,
           \"rol\": string | null
         }
         Dacă un câmp nu există în text, setează valoarea null.
         Nu adăuga câmpuri extra. Nu adăuga text în afara JSON-ului."
Few-shot pentru format JSON
Exemplele demonstrative sunt deosebit de eficiente pentru formatul JSON complex:

Extrage evenimentele din text în format JSON.

Text: „Conferința de AI va avea loc pe 15 mai 2026 la București, Sala Palatului."
JSON: {"titlu": "Conferința de AI", "data": "2026-05-15", "oras": "București", "locatie": "Sala Palatului"}

Text: „Workshop de Python pe 3 iunie, ora 10:00, online via Zoom."
JSON: {"titlu": "Workshop de Python", "data": "2026-06-03", "ora": "10:00", "oras": null, "locatie": "online via Zoom"}

Text: „{input-ul real}"
JSON:
O tehnică utilă: pune `JSON:` sau `{` la finalul prompt-ului pentru a „prefillul“ răspunsul modelului. Unele API-uri permit prefillul explicit al răspunsului, ceea ce forțează modelul să continue de la acel punct și reduce șansele de a adăuga text în afara JSON-ului.
Liste și Arrays
Un caz frecvent: vrei o listă de obiecte extrase dintr-un text.

from pydantic import BaseModel
from typing import List

class Eveniment(BaseModel):
    titlu: str
    data: str
    locatie: str

class ListaEvenimente(BaseModel):
    evenimente: List[Eveniment]

# Promptul instruiește să extragă TOATE evenimentele, nu doar unul
System: „Extrage toate evenimentele menționate în text.
         Dacă nu există niciun eveniment, returnează o listă goală."
Problemă frecventă: modelul poate refuza să returneze o listă goală și încearcă să inventeze evenimente. Soluția: exemplifică explicit lista goală în few-shot:

Text: „Astăzi nu am planuri deosebite."
Evenimente: {"evenimente": []}

Text: „Conferința de AI pe 15 mai și workshop-ul de Python pe 3 iunie."
Evenimente: {"evenimente": [...]}
2. Constrained Decoding
Abordările bazate pe prompting sunt fragile — modelul poate devia. API-urile moderne oferă mecanisme care garantează outputul structurat la nivel de infrastructură prin constrained decoding: procesul prin care, la generare, token-urile invalide conform schemei dorite sunt excluse din distribuția de probabilitate înainte de sampling. Modelul nu poate produce niciodată un token care ar viola schema — nu este o instrucțiune pe care o poate ignora, ci o constrângere la nivel de decoding.

JSON prompting ≠ constrained decoding. JSON prompting este o convenție probabilistică: îi ceri modelului să răspundă în JSON, iar modelul respectă această cerere în marea majoritate a cazurilor — dar nu întotdeauna. Constrained decoding este o garanție infrastructurală: motorul de inferență modifică distribuția de probabilitate la fiecare pas de generare, eliminând fizic token-urile care ar produce output invalid conform schemei. Primul poate eșua silențios (JSON malformat, câmpuri lipsă, text în afara JSON-ului); al doilea nu poate eșua structural. Confundarea lor este o sursă frecventă de bug-uri în producție — sisteme care funcționează 99% din timp și eșuează pe 1% din inputuri.
JSON Mode (OpenAI, Anthropic)
Forțează modelul să returneze JSON valid, dar nu impune o schemă specifică:

# OpenAI
response = client.chat.completions.create(
    model="gpt-4o",
    response_format={"type": "json_object"},
    messages=[
        {"role": "system", "content": "Răspunde în JSON."},
        {"role": "user", "content": "Extrage numele și emailul din: ..."}
    ]
)

# Garantează JSON valid, dar nu garantează structura
# Modelul decide ce câmpuri include
JSON Schema (OpenAI)
Cel mai robust mecanism: definești o schemă JSON Schema completă, iar API-ul garantează că outputul respectă schema.

from openai import OpenAI
from pydantic import BaseModel
from typing import Optional

class ContactInfo(BaseModel):
    nume: str
    prenume: str
    email: Optional[str] = None
    telefon: Optional[str] = None
    rol: Optional[str] = None

client = OpenAI()

response = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": "Extrage: 'Andrei Stan, andrei@test.ro, CTO'"}
    ],
    response_format=ContactInfo,
)

contact = response.choices[0].message.parsed
print(contact.email)  # "andrei@test.ro" — tipizat, nu string raw
Avantaje față de JSON prompting:

Garantat valid conform schemei — fără erori de parsing
Tipizat Python — `contact.email` în loc de `json.loads(text)[„email“]`
Câmpuri obligatorii sunt garantate prezente
Schema complexity collapse. Cu cât schema este mai complexă — mai multe câmpuri, tipuri imbricate, constrângeri fine — cu atât modelul are mai multe șanse să facă erori semantice, chiar dacă outputul rămâne sintactic valid. Constrained decoding garantează că structura JSON este corectă, nu că valorile din câmpuri sunt corecte sau relevante. Un model forțat să completeze 30 de câmpuri dintr-un text care conține informații pentru 5 va umple restul cu valori plauzibile dar inventate. Regula practică: definește scheme minimaliste, cu câmpuri strict necesare; fiecare câmp opțional în plus este o oportunitate suplimentară de halucinație.
Tool Use (Anthropic)
O tehnică frecventă cu Anthropic Claude: definești un tool fictiv cu schema dorită și modelul „apelează„ tool-ul cu datele extrase. Răspunsul tool_use este garantat să respecte schema definită.

import anthropic

client = anthropic.Anthropic()

tools = [{
    "name": "extrage_contact",
    "description": "Extrage informațiile de contact din text",
    "input_schema": {
        "type": "object",
        "properties": {
            "nume": {"type": "string"},
            "prenume": {"type": "string"},
            "email": {"type": ["string", "null"]},
            "telefon": {"type": ["string", "null"]},
            "rol": {"type": ["string", "null"]}
        },
        "required": ["nume", "prenume"]
    }
}]

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    tools=tools,
    tool_choice={"type": "tool", "name": "extrage_contact"},
    messages=[{
        "role": "user",
        "content": "Extrage: 'Andrei Stan, andrei@test.ro, CTO la TechRom'"
    }]
)

# Obții direct datele structurate, nu text de parsat
for block in response.content:
    if block.type == "tool_use":
        print(block.input)  # {"nume": "Andrei", "prenume": "Stan", ...}
`tool_choice={„type“: „tool“, „name“: „extrage_contact“}` forțează modelul să apeleze exact acel tool — nu poate alege să răspundă în text liber.

3. Validarea Outputului
Chiar și cu structured outputs garantate la nivel de API, validarea suplimentară este o idee buna.

Validare cu Pydantic
from pydantic import BaseModel, EmailStr, field_validator
from typing import Optional

class ContactInfo(BaseModel):
    nume: str
    prenume: str
    email: Optional[EmailStr] = None
    telefon: Optional[str] = None
    rol: Optional[str] = None

    @field_validator("telefon")
    @classmethod
    def valideaza_telefon(cls, v):
        if v and not v.replace(" ", "").replace("+", "").isdigit():
            raise ValueError("Telefon invalid")
        return v

# Parsarea va ridica ValidationError dacă emailul nu e valid
try:
    contact = ContactInfo(**raw_json)
except ValidationError as e:
    # Tratează eroarea: retry cu instrucțiuni suplimentare sau fallback
    pass
Streaming și structured outputs nu se combină trivial. Streaming returnează token-uri pe măsură ce sunt generate, înainte ca JSON-ul să fie complet. Un JSON parțial este invalid prin definiție — nu poți apela `json.loads()` pe el. Soluțiile sunt: (1) dezactivezi streaming și aștepți răspunsul complet, (2) folosești un parser de streaming JSON (ex. `ijson`, sau parserii de streaming din SDK-urile OpenAI/Anthropic) care reconstruiesc obiectul incremental, sau (3) streaming-ul îl faci doar pentru câmpuri de tip string lung (ex. un câmp `descriere`), nu pentru întreaga schemă. Dacă UI-ul tău are nevoie de răspuns progresiv și de date structurate în același timp, separă: transmite progresiv textul brut, parsează structurat după finalizare.
Retry cu feedback
Dacă validarea eșuează, poți trimite înapoi eroarea modelului și cere corecția:

def extrage_cu_retry(text: str, max_retries: int = 3):
    for attempt in range(max_retries):
        response = qwen_ask(text)
        try:
            return ContactInfo.model_validate_json(response)
        except ValidationError as e:
            if attempt < max_retries - 1:
                # Adaugă eroarea ca context pentru următoarea încercare
                text = f"{text}\n\nRăspunsul anterior era invalid: {e}\nCorectează și returnează JSON valid."
    raise ValueError("Nu s-a putut obține output valid după {max_retries} încercări")
Hallucinated structured data. Schema poate fi perfect validă sintactic — trece de `json.loads()`, trece de Pydantic, toate câmpurile sunt prezente și de tipul corect — și totuși să conțină informații inventate. Un model care extrage contacte dintr-un text fără adresă de email va produce adesea un email plauzibil (`ion.popescu@firma.ro`) în loc de `null`. Validarea structurală nu detectează asta. Singurele remedii sunt: (1) instrucțiuni explicite în prompt că absența datelor trebuie returnată ca `null`, nu inventată; (2) exemplificarea explicită în few-shot a cazurilor cu câmpuri lipsă; (3) validare semantică suplimentară acolo unde e posibil (verifici că emailul există, că numărul de telefon are format corect pentru țara menționată etc.). Halucinația structurată este mai periculoasă decât halucinația în text liber, pentru că trece de toate filtrele tehnice și ajunge direct în baza de date.
4. Named Entity Recognition and Disambiguation (NERD)
Named Entity Recognition (NER) este sarcina de a identifica și clasifica fragmentele de text care denumesc entități din lumea reală: persoane, organizații, locații, date, sume de bani, produse etc. Disambiguation (NED — Named Entity Disambiguation) rezolvă ambiguitatea când același șir de caractere poate referi entități diferite.

Text: „Mihai Eminescu a studiat la Viena înainte de a publica în Convorbiri Literare."

NER:
  „Mihai Eminescu"      → PERSON
  „Viena"               → LOCATION
  „Convorbiri Literare" → ORGANIZATION

NED (disambiguation):
  „Mihai Eminescu" → wikidata:Q184935   (poetul, nu alte persoane cu același nume)
  „Viena"          → wikidata:Q1741     (capitala Austriei, nu orașul din Virginia, SUA)
Tipuri de entități
Schemele standard variază, dar cel mai frecvent întâlnite:

PERSON — persoane reale sau fictive
ORG — companii, instituții, organizații
LOC / GPE — locații geografice (LOC = munte, râu; GPE = entitate politică — țară, oraș)
DATE / TIME — expresii temporale absolute sau relative
MONEY — sume și valute
PRODUCT — produse, servicii
EVENT — evenimente cu nume propriu
Entitățile pot fi imbricate: „Banca Națională a României“ este ORG, dar conține GPE („României„).

Abordarea clasică vs. LLM
Înainte de LLM-uri, NER se rezolva cu modele specializate (CRF, BiLSTM-CRF, spaCy). Acestea sunt rapide și eficiente pentru entități standard, dar rigide: schema de entități este fixă și necesită reantrenare pentru domenii noi.

LLM-urile schimbă ecuația:

Schema de entități se definește în prompt — zero reantrenare
Recunosc entități ambigue din context, nu doar din forma lexicală
Pot returna confidence score, relații între entități, și metadate în același apel
Dezavantaj: latență și cost mai mare față de un model dedicat
from pydantic import BaseModel
from typing import List, Optional

class Entitate(BaseModel):
    text: str                    # fragmentul exact din textul original
    tip: str                     # PERSON, ORG, LOC, GPE, DATE, MONEY, etc.
    start: int                   # poziția de start în text (offset caracter)
    end: int                     # poziția de end
    wikidata_id: Optional[str]   # ex. "Q184" — None dacă nu poate fi dezambiguizat
    incredere: float             # 0.0 – 1.0

class ResultatNER(BaseModel):
    entitati: List[Entitate]
System: „Ești un sistem NER. Identifică toate entitățile numite din text și
         returnează-le cu tipul, poziția exactă în text (offset de caracter),
         și, unde e posibil, ID-ul Wikidata corespunzător.
         Tipuri valide: PERSON, ORG, LOC, GPE, DATE, TIME, MONEY, PRODUCT, EVENT.
         Pentru incredere: 1.0 = cert, 0.5 = ambiguu, sub 0.4 = incert."

User: „Ion Iliescu a semnat acordul la București pe 12 noiembrie 1990."
Output așteptat:

{
  "entitati": [
    {"text": "Ion Iliescu", "tip": "PERSON", "start": 0, "end": 11,
     "wikidata_id": "Q189575", "incredere": 0.97},
    {"text": "București", "tip": "GPE", "start": 32, "end": 41,
     "wikidata_id": "Q19660", "incredere": 0.99},
    {"text": "12 noiembrie 1990", "tip": "DATE", "start": 44, "end": 61,
     "wikidata_id": null, "incredere": 1.0}
  ]
}
Problema offset-urilor în NER. LLM-urile generează adesea valori incorecte pentru `start` și `end`. Motivele sunt multiple: tokenizarea internă a modelului nu corespunde cu offset-urile de caractere din textul original, modelul numără uneori cuvinte în loc de caractere, sau pur și simplu halucinează poziții plauzibile. Validarea offset-urilor este obligatorie: verifici că `text[start:end] == entitate.text` — dacă nu, fie corectezi prin căutarea șirului în text (`text.find(entitate.text)`), fie marchezi entitatea ca invalidă. O alternativă mai robustă: nu ceri offset-uri deloc în prompt și le calculezi tu post-hoc cu `str.find()` sau expresii regulate, acceptând că o entitate apare de mai multe ori în text.
Problema disambiguizării
Disambiguation este dificilă când același text poate referi entități distincte:

„Apple a lansat un nou iPhone."   → Apple = Q312 (compania)
„Am mâncat un măr (apple) azi."   → nu e entitate numită

„Iliescu a câștigat alegerile."
  → Ion Iliescu (Q189575, președinte) sau
  → alt Iliescu? → contextul hotărăște
Strategii pentru disambiguation cu LLM:

Context larg — oferi modelului mai mult text din jur, nu doar propoziția
Knowledge base în prompt — listezi candidații posibili cu descrieri scurte și ceri modelului să aleagă
Confidence threshold — dacă `incredere < 0.6`, tratezi entitatea ca nerezolvată și escaladezi manual
# Disambiguation cu candidați expliciți
System: „Dezambiguizează entitatea din text alegând dintre candidații de mai jos.
         Returnează wikidata_id-ul celui mai probabil sau null dacă niciunul nu se potrivește."

User: „Text: 'Mihai a primit Premiul Nobel.'
       Entitate: 'Mihai'
       Candidați:
         Q184289 — Ion Iliescu, politician român
         Q216048 — Mihai I al României, rege
         Q876435 — Mihai Eminescu, poet
       Context adițional: textul provine dintr-un articol despre literatura română."
Pipeline NER complet
Un pipeline robust separă NER de disambiguation în două apeluri:

def pipeline_nerd(text: str) -> ResultatNER:
    # Pasul 1: NER — identifică entitățile și tipurile
    entitati_brute = apel_ner(text)

    # Pasul 2: NED — dezambiguizează doar entitățile cu incredere scăzută
    for entitate in entitati_brute:
        if entitate.incredere < 0.8 and entitate.wikidata_id is None:
            candidati = cauta_in_wikidata(entitate.text, entitate.tip)
            if candidati:
                entitate.wikidata_id = apel_disambiguation(
                    text, entitate.text, candidati
                )

    return ResultatNER(entitati=entitati_brute)
Separarea are două avantaje: Pasul 1 rulează pe tot textul o singură dată, iar Pasul 2 face apeluri suplimentare doar unde e necesar — minimizând costul.

NERD cu LLM-uri nu înlocuiește neapărat modelele specializate în producție la scară mare. La volume de milioane de documente, un model dedicat (spaCy + fine-tuning) + LLM doar pentru disambiguation este mai eficient decât LLM pentru tot. Alege în funcție de volumul, domeniu, și bugetul de latență/cost.
5. XML și Alte Formate
JSON nu este singurul format structurat util. XML este preferat în unele contexte, mai ales când datele conțin text lung cu caractere speciale sau când structura este ierarhică și adânc imbricată.

System: „Răspunde în format XML cu schema:
         <raspuns>
           <decizie>DA sau NU</decizie>
           <motivatie>explicație scurtă</motivatie>
           <incredere>un număr între 0 și 1</incredere>
         </raspuns>"
Anthropic Claude are tendința naturală să folosească XML pentru structurare — modelul este antrenat să recunoască și să producă tag-uri XML ca delimitatori. Aceasta se poate exploata pentru parsarea sigură a outputurilor mixte (raționament + rezultat structurat).
Formate structurate mai simple:

Markdown cu secțiuni fixe — `## Concluzie\n`, `## Argumente\n` — ușor de parsat cu split
CSV — pentru date tabulare simple
YAML — mai lizibil decât JSON pentru configurații
6. Bune Practici
Preferă API structured outputs față de JSON prompting — garantează validitate, elimină parsing fragil
Definește scheme minimaliste — câmpuri în plus cresc riscul de erori și halucinații
Folosește `null` explicit pentru câmpuri absente — mai bine decât câmpuri lipsă sau string-uri goale
Validează întotdeauna — chiar și API-urile cu structured outputs pot produce date semantice invalide (email tehnic valid dar inventat)
Loghează outputul raw — util pentru debugging când parsarea eșuează
Testează cu inputuri edge-case — text în altă limbă, câmpuri ambigue, date lipsă, date contradictorii


