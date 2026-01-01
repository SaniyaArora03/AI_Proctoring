def compute_risk(anomaly_score, duration):
    #confidence = (how abnormal) × (how long)

    confidence = abs(anomaly_score) * min(duration / 10, 1)

    if confidence > 0.7:
        return "HIGH", confidence
    elif confidence > 0.4:
        return "MEDIUM", confidence
    else:
        return "LOW", confidence
