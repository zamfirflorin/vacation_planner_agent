Asistent AI pentru planificarea vacanțelor
Proiectul constă în implementarea unui Asistent Inteligent pentru planificarea vacanțelor. În implementarea standard, asistentul este implementat printr-un singur agent conversațional, dar poate fi realizat, la alegere, și ca un sistem multi-agent, în care mai mulți agenți specializați colaborează pentru a îndeplini aceleași funcționalități. Asistentul AI va funcționa ca un chatbot, sarcinile acestuia fiind să colecteze cerințele utilizatorului, să consulte surse externe, să construiască variante de vacanță, să solicite aprobări și să replanifice itinerarul atunci când apar constrângeri sau informații noi.

Scenariu general
Utilizatorul formulează o cerere precum:

Vreau o vacanță de 7 zile în Italia, în septembrie, pentru doi adulți și un copil, cu un buget de 2.500 EUR.
În funcție de componentele alese (vezi secțiunea 2), agentul poate parcurge pași precum:

verifică dacă are toate informațiile necesare;
identifică destinații potrivite;
caută opțiuni de transport, cazare și activități;
construiește două sau trei variante de vacanță;
solicită utilizatorului să aleagă una dintre variante;
generează itinerarul detaliat;
validează bugetul și celelalte constrângeri;
solicită aprobarea finală;
salvează, cu acordul utilizatorului, preferințele relevante pentru conversațiile viitoare.
1. API
Asistentul virtual trebuie expus printr-un API conversațional: primește un mesaj din partea utilizatorului și întoarce un răspuns generat de acesta (comportament tip chatbot).

Cerințe generale pentru API:

vă oferim noi un UI simplu compatibil cu acest API;
API-ul trebuie să poată fi apelat atât dintr-un UI, cât și direct, de teste automate, de evaluarea de tip LLM-as-a-Judge și de arenă (vezi secțiunea 3) — deci nu trebuie să depindă de niciun element specific unui anumit front-end.
API-ul trebuie să poată susține o conversație cu mai multe ture, nu doar un singur schimb de mesaje — este necesar pentru HITL (suspendare și reluare a workflow-ului) și pentru memoria pe termen scurt;
trebuie să existe o formă de identificare a conversației/sesiunii curente, astfel încât starea acesteia să poată fi păstrată între mesaje succesive;
trebuie să existe o formă de identificare a utilizatorului, astfel încât preferințele memorate pe termen lung să poată fi asociate corect și reutilizate în conversații viitoare;
Formatul exact al cererilor și răspunsurilor (structura JSON, denumirea câmpurilor, autentificare etc.) nu este stabilit în acest enunț — va fi oferit printr-o specificație de API separată (vezi secțiunea 4), astfel încât toate implementările să fie compatibile între ele și testabile în același mod.

2. Componente
Pentru nota maximă, fiecare sistem agentic conversațional trebuie să implementeze 4 din următoarele 5 componente la alegere. Primele patru descriu capabilități ale agentului conversațional, iar ultima reprezintă o implementare alternativă bazată pe un sistem multi-agent.

2.1 Tools
Tools sunt funcții externe pe care agentul le poate apela pentru a obține informații sau pentru a executa acțiuni, de exemplu:

căutarea zborurilor;
căutarea cazării;
calculul bugetului;
consultarea prognozei meteo; (opțional)
verificarea calendarului utilizatorului; (opțional)
Pentru a asigura reproductibilitatea evaluării, vă vom pune la dispoziție API-uri simulate, cu date predefinite privind zborurile, cazarea, prognoza meteo și calendarul utilizatorului. Aceste API-uri vor putea fi utilizate atât în dezvoltarea proiectului, cât și în testele automate și în evaluarea de tip LLM-as-a-Judge.

Concepte urmărite:

definirea schemelor de intrare și ieșire ale unui tool;
alegerea tool-ului potrivit pentru o cerere dată;
apeluri secvențiale și paralele;
tratarea erorilor;
mecanisme de retry și fallback;
separarea dintre selectarea tool-ului și executarea acestuia.
2.2 Human-in-the-Loop
Human-in-the-Loop apare în situațiile în care agentul nu ar trebui să decidă sau să execute singur o acțiune importantă.

Nu orice întrebare adresată utilizatorului reprezintă HITL. De exemplu, solicitarea bugetului atunci când lipsește este doar un pas de clarificare. HITL devine relevant atunci când utilizatorul trebuie să aprobe o decizie sau o acțiune cu impact, de exemplu:

alegerea între mai multe variante de vacanță propuse de agent;
aprobarea depășirii bugetului stabilit inițial;
confirmarea unei schimbări majore față de cererea inițială (ex. zborul direct dorit nu mai este disponibil);
aprobarea oricărei acțiuni externe cu efect real: rezervarea unui hotel, cumpărarea biletelor, trimiterea unui email, adăugarea itinerarului în calendar, anularea sau modificarea unei rezervări.
Workflow-ul trebuie să poată intra într-o stare explicită de așteptare a răspunsului utilizatorului și, după primirea acestuia, execuția trebuie reluată din punctul în care a fost suspendată, nu reluată de la început.

Concepte urmărite:

suspendarea și reluarea workflow-ului;
aprobări explicite;
gestionarea stării conversației;
delimitarea dintre recomandare și acțiune;
escaladarea către utilizator.
2.3 Retrieval-Augmented Generation
RAG este potrivit pentru informații relativ stabile, stocate într-un corpus propriu. Corpusul oferit pentru acest proiect (vezi secțiunea 4) este format din ghiduri turistice publice (Wikivoyage, licență CC BY-SA) pentru 10 destinații populare, deci informațiile potrivite pentru RAG sunt cele pe care astfel de ghiduri chiar le conțin, de exemplu:

descrieri generale ale destinației (context, atmosferă, puncte de interes);
descrieri ale cartierelor/zonelor unei destinații;
ghiduri despre transportul local (cum se ajunge în oraș, cum te deplasezi în interiorul lui);
reguli generale de călătorie/intrare în țară (vize, formalități), atunci când sunt menționate în ghid;
recomandări generale de siguranță pentru vizitatori.
RAG nu este potrivit pentru informații foarte dinamice, precum prețul actual al unui zbor, disponibilitatea unui hotel, prognoza meteo sau programul curent al unui obiectiv turistic — pentru acestea trebuie folosite tools. De asemenea, nu folosiți RAG pentru informații pe care corpusul oferit nu le conține (de exemplu politici de anulare sau condiții de asigurare specifice unei rezervări, recomandări interne de agenție) — pentru astfel de cereri, agentul trebuie să recunoască limita corpusului și să nu inventeze un răspuns.

Cerință	Mecanism recomandat
Prețul actual al unui zbor	Tool
Disponibilitatea unui hotel	Tool
Prognoza meteo	Tool
Programul actual al unei atracții	Tool
Descrierea unui cartier	RAG
Cum ajungi/te deplasezi într-un oraș	RAG
Reguli de intrare în țară (vize, formalități)	RAG
Preferințele utilizatorului	Memorie
Corpusul de test folosit pentru RAG va fi oferit ca resursă separată (vezi secțiunea 4), împreună cu metadatele asociate documentelor (cel puțin destinația/orașul căreia îi aparține fiecare document), pentru a permite filtrarea rezultatelor înainte de retrieval.

Concepte urmărite:

chunking;
embeddings;
căutare semantică;
filtrare prin metadate;
citarea surselor (obligatorie și din motive de licență — sursele sunt CC BY-SA);
diferența dintre date statice și date dinamice;
combinarea rezultatelor RAG cu rezultatele tools;
recunoașterea limitelor corpusului (ce nu poate răspunde RAG cu sursele date).
2.4 Memorie
Memoria poate fi împărțită în memorie pe termen scurt și memorie pe termen lung.

Memoria pe termen scurt păstrează informațiile necesare în cadrul planificării curente: destinația, perioada, bugetul, numărul de persoane, variantele deja respinse, opțiunea selectată, rezultatele tools-urilor și etapa curentă a workflow-ului. Acest tip de memorie reprezintă în mare măsură starea conversației curente.

Memoria pe termen lung păstrează preferințe reutilizabile între conversații diferite, de exemplu: utilizatorul preferă zborurile directe, evită plecările foarte devreme, preferă hotelurile cu mic dejun, călătorește de obicei cu un copil, este interesat de istorie, preferă un program relaxat.

Agentul nu trebuie să transforme automat orice cerință temporară într-o preferință permanentă. De exemplu, dacă utilizatorul cere un hotel ieftin pentru o singură excursie, acest lucru nu implică neapărat că preferă întotdeauna hoteluri ieftine — agentul poate solicita confirmarea explicită înainte de a reține o astfel de preferință pe termen lung.

Concepte urmărite:

diferența dintre starea conversației (session state) și memoria pe termen lung;
extragerea preferințelor din conversație;
actualizarea memoriei;
conflictele dintre preferințele vechi și cerințele curente;
controlul utilizatorului asupra memoriei;
confidențialitatea datelor.
2.5 Sistem multi-agent
În implementarea standard, asistentul inteligent poate fi realizat ca un singur agent conversațional, care integrează componentele alese și gestionează întregul workflow. Alternativ, arhitectura poate fi implementată ca un sistem multi-agent, în care responsabilitățile sunt împărțite între mai mulți agenți specializați, coordonați de un orchestrator:

Orchestrator — coordonează workflow-ul, deleagă sarcini către agenții specializați, agregă rezultatele primite de la agenții specializați, gestionează stările de tip HITL și declanșează replanificarea atunci când este nevoie;
Agent conversațional — menține dialogul cu utilizatorul (prin API-ul definit în secțiunea 1); extrage cerințele din mesajele utilizatorului, formulează întrebările de clarificare, prezintă variantele și colectează aprobările;
Agent de transport — caută și compară opțiunile de transport;
Agent de cazare — caută cazare și verifică respectarea preferințelor utilizatorului;
Agent de activități — selectează activitățile și construiește programul zilnic.
Concepte urmărite:

proiectarea rolurilor și responsabilităților agenților specializați;
protocolul de comunicare dintre orchestrator și agenți;
delegarea sarcinilor și agregarea rezultatelor;
apeluri paralele către mai mulți agenți;
ramificații condiționale și replanificare;
tratarea erorilor prin retry și fallback;
diferența dintre un agent conversațional unic și un sistem multi-agent.
3. Evaluare
Asistentul Inteligent va fi evaluat în trei etape distincte.

Nota pe proiect
teste automate de bază, care verifică respectarea contractului de API și comportamentul așteptat pentru fiecare componentă implementată (ex. suspendare/reluare pentru HITL, apel corect al tool-urilor, citarea surselor pentru RAG etc.);
evaluare de tip LLM-as-a-Judge, prin care un LLM analizează calitatea și coerența răspunsurilor și a itinerariilor generate de asistentul virtual.
pentru această etapă, vă vom oferi un checker local, care va rula testele asupra asistentului și va trimite un transcript la judge
Arena (opțional)
teste avansate, cu scenarii mai complexe decât cele din testele de bază, inclusiv adversariale;
posibilitatea existenței unui pool public de scenarii de test, la care pot contribui toți participanții.
pentru această etapă, va trebui să împachetați soluția sub formă de Docker image și trimisă pe platforma Devmind pentru a fi testată
Premiul de popularitate (opțional)
fiecare participant experimentează cu sistemele agentic ale tuturor celorlalți participanți;
fiecare participant are la dispoziție 6 puncte, pe care le poate distribui cum dorește între sistemele testate (toate 6 unui singur Asistent AI, sau împărțite între mai multe);
câștigă proiectul cu cele mai multe puncte primite în total.
pentru această etapă, va trebui să împachetați soluția sub formă de Docker image și trimisă pe platforma Devmind pentru a fi deployed și accesibilă de oricine din grup
La finalul proiectului va trebui să trimiteți și un scurt raport (word), care să precizeze: componentele alese dintre cele din secțiunea 2, o scurtă descriere a modului în care a fost implementată fiecare, principalele decizii de implementare, graful de funcționare al agentului și orice funcționalități suplimentare considerați că merită menționate.
Observați că nu este specificat un limbaj sau un framework anume pentru dezvoltarea agentului. Puteți alege orice combinație doriți:
Python cu LangGraph
TypeScript cu LangGraph.js sau Vercel AI SDK
Java cu Spring AI sau LangGraph4j
etc
4. Resurse
Următoarele resurse vor fi puse la dispoziție de noi:

specificația API pe care trebuie să o implementeze Asistentul Inteligent
mirror1: https://lab-10000-6-3036-svc49-27zuw5t5ra-lm.a.run.app/docs
mirror2: https://vacation-assistant.mhyc5y7etwse6.eu-central-1.cs.amazonlightsail.com/docs
UI simplu, compatibil cu API-ul — ui.zip;
API-uri simulate, cu informații privind zborurile, cazarea, prognoza meteo și calendarul
mirror1: https://lab-10000-6-3036-svc50-27zuw5t5ra-lm.a.run.app/docs
mirror2: https://mock-apis.mhyc5y7etwse6.eu-central-1.cs.amazonlightsail.com/docs
set de ghiduri turistice pentru RAG, din surse publice (Wikivoyage, licență CC BY-SA), pentru 10 destinații populare la nivel mondial:
Paris — https://en.wikivoyage.org/wiki/Paris
Roma — https://en.wikivoyage.org/wiki/Rome
Barcelona — https://en.wikivoyage.org/wiki/Barcelona
Londra — https://en.wikivoyage.org/wiki/London
New York City — https://en.wikivoyage.org/wiki/New_York_City
Tokyo — https://en.wikivoyage.org/wiki/Tokyo
Bangkok — https://en.wikivoyage.org/wiki/Bangkok
Dubai — https://en.wikivoyage.org/wiki/Dubai
Sydney — https://en.wikivoyage.org/wiki/Sydney
Cairo — https://en.wikivoyage.org/wiki/Cairo
judge:
judge-v2 (GCP): https://lab-10000-6-3036-svc51-27zuw5t5ra-lm.a.run.app
judge-legacy mirror1 (GCP): https://lab-10000-6-3036-svc48-27zuw5t5ra-lm.a.run.app
judge-legacy mirror2 (AWS): https://ensemble-judge.mhyc5y7etwse6.eu-central-1.cs.amazonlightsail.com
corpus de interogări și scenarii de test — expus de judge, formați path „<judge_url>/scenarios“
checker local, care rulează testele asupra asistentului vostru (pornit local) și trimite transcriptul la judge:
local-runner-v2 local-runner-v2.1.zip (instrucțiuni de rulare în README.md din arhivă);
exemplu: python runner.py --target http://localhost:8000 --judge <url judge-v2> --sets tools,memory,hitl --label "numele meu"
exemplu: python runner.py --target http://localhost:8000 --judge <url judge-v2> --scenarios hitl/budget_overrun,rag/out_of_corpus --label "test partial"
local-runner-legacy local-runner.zip (instrucțiuni de rulare în README.md din arhivă);
exemplu: python runner.py --target http://localhost:8000 --judge <url judge> --label "numele meu"
Cu judge-v2, local-runner-legacy evaluează greșit, fără să dea eroare, scenariile de memorie care se întind pe mai multe conversații și unele scenarii cu aprobări (ex. refuzul adăugării în calendar); folosiți local-runner-v2 cu judge-v2.
Pentru a evita poluarea calendarului (și situația în care utilizatorul nu mai are efectiv timp de vacanță), vă propunem următoarea convenție: calendarul primary din API-urile simulate este calendarul de serviciu al utilizatorului și se folosește doar pentru citire (verificarea disponibilității). Itinerariile se adaugă în calendarul utilizatorului: POST /calendar/v3/calendars/{user_id}/events, unde la user_id alegeți voi ce doriți; recomandăm un id bazat pe numele vostru, ca să evitați suprapunerile cu colegii. Disponibilitatea = evenimentele din primary + cele din calendarul {user_id}.
În practică există numeroase API-uri reale, inclusiv unele care oferă acces gratuit sau planuri gratuite limitate. Acestea nu vor fi utilizate în evaluarea proiectului sau în arenă, deoarece datele lor se pot modifica în timp, ceea ce ar face dificilă realizarea unor teste automate reproductibile.

Pentru premiul de popularitate puteți însă experimenta și cu API-uri reale, cu condiția să proiectați aplicația astfel încât să puteți comuta ușor între implementarea simulată și cea reală a aceluiași tool. De exemplu:

Amadeus — zboruri și cazare;
Open-Meteo — prognoză meteo;
OpenTripMap — atracții turistice.
Utilizarea API-urilor reale este opțională și nu înlocuiește compatibilitatea cu API-urile simulate furnizate pentru evaluare.