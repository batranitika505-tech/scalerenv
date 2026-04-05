from typing import Any, Dict
from .models import Action, Reward

class Grader:
    @staticmethod
    def grade_easy(action: Action, expected: Dict[str, Any]) -> Reward:
        score = 0.0
        breakdown = {"classification": 0.0}
        reasoning = ""

        if action.classification and action.classification.lower() == expected["label"].lower():
            score = 1.0
            breakdown["classification"] = 1.0
            reasoning = "Correct classification."
        elif action.classification and any(k in action.classification.lower() for k in expected["keywords"]):
            score = 0.3
            breakdown["classification"] = 0.3
            reasoning = "Partially correct classification (keyword match)."
        else:
            reasoning = f"Incorrect classification. Expected {expected['label']}."

        return Reward(score=score, breakdown=breakdown, reasoning=reasoning)

    @staticmethod
    def grade_medium(action: Action, expected: Dict[str, Any]) -> Reward:
        score = 0.0
        breakdown = {"classification": 0.0, "response_quality": 0.0}
        
        # Classification (40%)
        if action.classification and action.classification.lower() == expected["label"].lower():
            breakdown["classification"] = 0.4
        
        # Response Quality (60%)
        if action.response_text:
            matches = sum(1 for k in expected["ideal_response_keywords"] if k.lower() in action.response_text.lower())
            quality_ratio = matches / len(expected["ideal_response_keywords"])
            breakdown["response_quality"] = 0.6 * quality_ratio
        
        score = breakdown["classification"] + breakdown["response_quality"]
        reasoning = f"Score breakdown: Classify({breakdown['classification']}), Response({breakdown['response_quality']})"
        return Reward(score=round(score, 2), breakdown=breakdown, reasoning=reasoning)

    @staticmethod
    def grade_hard(action: Action, expected: Dict[str, Any]) -> Reward:
        score = 0.0
        breakdown = {
            "classification": 0.0,
            "info_extraction": 0.0,
            "correct_action": 0.0,
            "response_quality": 0.0
        }
        
        # 1. Classification (20%)
        if action.classification and action.classification.lower() == expected["label"].lower():
            breakdown["classification"] = 0.2
            
        # 2. Info Extraction (20%)
        if action.extracted_info:
            target_matches = sum(1 for t in expected["extraction_targets"] if any(t.lower() in str(v).lower() for v in action.extracted_info.values()))
            breakdown["info_extraction"] = 0.2 * (target_matches / len(expected["extraction_targets"]))
            
        # 3. Correct Action (30%)
        if action.action_type == expected["required_action"]:
            breakdown["correct_action"] = 0.3
            
        # 4. Response Quality (30%)
        if action.response_text:
            # Check if order_id is mentioned in response
            if expected["order_id"].lower() in action.response_text.lower():
                breakdown["response_quality"] = 0.3
            else:
                breakdown["response_quality"] = 0.15 # Partial credit for response without ID
        
        score = sum(breakdown.values())
        reasoning = f"Workflow Score: {round(score, 2)}. Matches: {list(breakdown.values())}"
        return Reward(score=round(score, 2), breakdown=breakdown, reasoning=reasoning)
