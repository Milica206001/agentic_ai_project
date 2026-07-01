from src.legal_advisor.agent import build_graph

def main():
    graph = build_graph()
    result = graph.invoke({
        "question": "Klijent trazi da mu obrisem sve podatke iz baze. Moram li?",
        "concepts": [],
        "keywords": [],
        "legal_sources": [],
        "case_sources": [],
        "draft_claims": [],
        "critique": "",
        "approved": False,
        "revisions": 0,
        "report": ""
    })
    print(result["report"])

if __name__ == "__main__":
    main()
