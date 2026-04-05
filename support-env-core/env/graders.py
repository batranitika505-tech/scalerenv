from typing import List, Optional

def grade_classification(pred: Optional[str], gt: str) -> float:
    """Deterministic classification grading."""
    if not pred or not gt:
        return 0.0
    if pred.lower().strip() == gt.lower().strip():
        return 1.0
    return 0.0

def grade_response(response: Optional[str], keywords: List[str]) -> float:
    """Deterministic response grading based on keyword coverage."""
    if not response or not keywords:
        return 0.0
    
    response_lower = response.lower()
    matches = sum(1 for kw in keywords if kw.lower() in response_lower)
    return matches / len(keywords)

def grade_extraction(extracted: Optional[str], expected: str) -> float:
    """Deterministic info extraction grading."""
    if not extracted or not expected:
        return 0.0
    
    # Check if expected value is within the extracted text
    if expected.lower() in extracted.lower():
        return 1.0
    return 0.0

def grade_decision(action: str, correct_action: str) -> float:
    """Deterministic terminal decision grading (resolve vs escalate)."""
    if not action or not correct_action:
        return 0.0
    
    # Normalize 'resolve_ticket' -> 'resolve'
    base_action = action.split('_')[0].lower()
    if base_action == correct_action.lower():
        return 1.0
    return 0.0
