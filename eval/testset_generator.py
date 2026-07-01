import json
import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
 
QUESTIONS = [
    # Pravo na brisanje
    "Klijent trazi da mu obrisem sve podatke iz baze. Moram li?",
    "Ako korisnik trazi brisanje podataka, da li postoje situacije kada smem da ih zadrzim?",

    # Marketing i saglasnost
    "Da li smem da saljem newsletter bez izricite saglasnosti korisnika?",
    "Mogu li da koristim email adresu kupca za marketinske poruke nakon kupovine?",

    # Pravo pristupa
    "Korisnik trazi kopiju svih podataka koje imam o njemu. U kom roku moram da odgovorim?",
    "Da li smem da naplatim korisniku zahtev za pristup njegovim podacima?",

    # Povreda podataka (data breach)
    "Hakovali su nam bazu, podaci 5000 korisnika su procureli. Sta moram da uradim?",
    "U kom roku moram da prijavim povredu licnih podataka nadzornom organu?",

    # Medjunarodni transfer
    "Hocu da prebacim podatke korisnika firmi u SAD. Sme li to?",
    "Koji uslovi moraju biti ispunjeni za prenos podataka van EU?",

    # Pravni osnov obrade
    "Da li mi je uvek potrebna saglasnost korisnika za obradu podataka?",
    "Koje pravne osnove za obradu podataka prepoznaje GDPR?",

    # Minimalizacija i svrha
    "Smem li da prikupljam vise podataka nego sto mi je potrebno za uslugu?",
    "Mogu li kasnije da koristim prikupljene podatke za drugu svrhu?",

    # Cuvanje podataka
    "Koliko dugo smem da cuvam licne podatke korisnika?",
    "Da li moram da obrisem podatke kada vise nisu potrebni?",

    # Profilisanje i automatizovano odlucivanje
    "Moram li da obavestim korisnika ako koristim automatizovano donosenje odluka?",
    "Da li korisnik ima pravo da se usprotivi profilisanju?",

    # Obrada podataka zaposlenih
    "Koje podatke o zaposlenima smem da prikupljam i cuvam?",
    "Da li smem da nadgledam sluzbene email naloge zaposlenih?",

    # Procesori i trece strane
    "Da li mi je potreban ugovor o obradi podataka sa cloud provajderom?",
    "Ko je odgovoran ako moj eksterni procesor podataka napravi propust?",

    # DPO i uskladjenost
    "Da li moja kompanija mora da imenuje sluzbenika za zastitu podataka (DPO)?",
    "Kada je potrebno sprovesti procenu uticaja na zastitu podataka (DPIA)?",

    # Prava korisnika
    "Sta je pravo na prenosivost podataka i kako se ostvaruje?",
    "Kako treba da postupim kada korisnik ulozi prigovor na obradu njegovih podataka?"
]
 
SYSTEM = (
    "Ti si GDPR ekspert. Za svako laicko pitanje vrati tacan glavni GDPR clan, "
    "prihvatljive alternativne clanove, i pojmove koje bi dobar analiticar izvukao. "
    "Vrati ISKLJUCIVO JSON niz objekata oblika: "
    '{"id": "q1", "question": "...", "expected_article": "17", '
    '"acceptable_articles": ["17","6"], "expected_concepts": ["..."], '
    '"expected_keywords": ["..."]}'
)
 
 
def main():
    load_dotenv()
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0,
                   model_kwargs={"response_format": {"type": "json_object"}})
    user = "PITANJA:\n" + "\n".join(f"{i+1}. {q}" for i, q in enumerate(QUESTIONS))
    raw = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=user)]).content
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(cleaned)
 
    cases = data if isinstance(data, list) else data.get("items") or next(iter(data.values()))
 
    out_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'testset_legal.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)

    print(f"Napisano {len(cases)} u data/testset_legal.json")
 
 
if __name__ == "__main__":
    main()
 
