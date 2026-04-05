from pydantic import BaseModel
from typing import Optional

class Observation(BaseModel):
    ticket_text: str
    conversation_history: str
    status: str
    last_feedback: str

class Action(BaseModel):
    action_type: str
    content: Optional[str] = None
