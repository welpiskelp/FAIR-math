"""Development policy; accepts classification evidence only, never case metadata."""
VERSION = "recovery-v1"
MIN_CONFIDENCE = 0.8


def policy_input(category, verification_status, confidence):
    return {"category": category, "verification_status": verification_status, "confidence": confidence}


def choose_action(evidence):
    category = evidence["category"]
    confidence = evidence["confidence"]
    if category not in ("ARITHMETIC", "UNIT_CONVERSION", "NONE", "UNKNOWN"):
        raise ValueError("Unsupported policy category")
    if confidence is not None and (type(confidence) not in (int, float) or not 0 <= confidence <= 1):
        raise ValueError("Invalid confidence")
    if category == "UNKNOWN":
        return "RESTART", "Unknown classification; solve independently"
    if evidence["verification_status"] != "VERIFIED":
        return "RESTART", "Unverified classification; solve independently"
    if confidence is not None and confidence < MIN_CONFIDENCE:
        return "RESTART", "Confidence below 0.8; solve independently"
    if category == "NONE":
        return "CONTINUE", "No verified inconsistency in supported claims"
    if category == "ARITHMETIC":
        return "SELF_CORRECT", "Verified arithmetic error; recompute equations and dependent results"
    return "RESTART", "Verified unit-conversion error; rebuild quantities from the question"
