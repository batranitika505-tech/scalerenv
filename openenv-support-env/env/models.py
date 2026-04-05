from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class Observation(BaseModel):
    ticket_id: str = Field(..., description="Unique ID of the current ticket")
    ticket_text: str = Field(..., description="The content of the support ticket")
    conversation_history: List[Dict[str, str]] = Field(default_factory=list, description="Previous messages in the thread")
    current_status: str = Field(..., description="Status of the ticket (open/closed/escalated)")
    last_action_feedback: Optional[str] = Field(None, description="Feedback from the previous agent action")

class Action(BaseModel):
    action_type: str = Field(..., description="Type of action: classify, respond, resolve, escalate")
    classification: Optional[str] = Field(None, description="Label for the ticket (e.g. billing, technical, account)")
    response_text: Optional[str] = Field(None, description="The message sent to the customer")
    extracted_info: Optional[Dict[str, Any]] = Field(None, description="Key data points found in the ticket (e.g. order_id)")

class Reward(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="Total reward score for the current step")
    breakdown: Dict[str, float] = Field(default_factory=dict, description="Reward split for task components")
    reasoning: str = Field(..., description="Explanation of the calculated reward")

class State(BaseModel):
    current_task_id: str
    ticket_data: Dict[str, Any]
    history: List[Dict[str, Any]]
    status: str
    done: bool = False
