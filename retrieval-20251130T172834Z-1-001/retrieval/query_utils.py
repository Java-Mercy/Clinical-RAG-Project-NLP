import re

SYNONYMS = {
    "sob": "shortness of breath",
    "dyspnea": "shortness of breath",
    "mi": "myocardial infarction",
    "nstemi": "non-st elevation myocardial infarction",
    "stemi": "st elevation myocardial infarction",
    "htn": "hypertension",
    "bp": "blood pressure",
    "c/o": "complains of",
    "cad": "coronary artery disease"
}

def normalize_query(query: str) -> str:
    q = query.lower().strip()
    for k, v in SYNONYMS.items():
        if k in q:
            q = q.replace(k, v)
    q = re.sub(r"[^a-zA-Z0-9\s]", " ", q)
    q = re.sub(r"\s+", " ", q)
    return q.strip()
