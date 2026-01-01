import json
from datetime import datetime

LOG_FILE = "cheating_log.json"

def log_event(risk, confidence, reason):
    event = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "risk": risk,
        "confidence": round(confidence, 2),
        "reason": reason
    }

    try:
        with open(LOG_FILE, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = []

    data.append(event)

    with open(LOG_FILE, "w") as f:
        json.dump(data, f, indent=4)