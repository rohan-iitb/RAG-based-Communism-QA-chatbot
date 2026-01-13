def evaluate_answer(answer, sources):
    score = 0

    if any(author in answer for author in ["Marx", "Lenin", "Piketty", "Popper"]):
        score += 1

    if "according to" in answer.lower():
        score += 1

    if len(sources) >= 2:
        score += 1

    return {
        "neutrality_score": score,
        "sources_used": len(sources)
    }
