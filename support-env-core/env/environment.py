import asyncio
import os
from typing import Dict, Any, Tuple, Set
from .models import Observation, Action
from .tasks import TaskManager
from . import graders

class SupportEnv:
    def __init__(self, data_dir: str = "env/data", max_steps: int = 5):
        self.task_manager = TaskManager(data_dir)
        self.max_steps = max_steps
        
        # State
        self.current_task: Dict[str, Any] = None
        self.conversation: str = ""
        self.status: str = "open"
        self.step_count: int = 0
        self.last_feedback: str = ""
        self.done: bool = False
        
        # Grading Tracking (for reward shaping/shaping scores)
        self.action_history: Set[str] = set()
        self.class_score = 0.0
        self.extra_score = 0.0
        self.dec_score = 0.0
        self.resp_score = 0.0

    async def reset(self, level: str = "easy") -> Observation:
        self.current_task = self.task_manager.select_task(level)
        self.conversation = ""
        self.status = "open"
        self.step_count = 0
        self.last_feedback = f"New task started. Level: {level}"
        self.done = False
        
        # Reset tracking
        self.action_history = set()
        self.class_score = 0.0
        self.extra_score = 0.0
        self.dec_score = 0.0
        self.resp_score = 0.0
        
        return self._get_obs()

    async def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        if self.done:
            raise RuntimeError("Episode is already finished. Please call reset().")
        
        self.step_count += 1
        reward = 0.0
        
        # 0. Check for repeated useless actions (-0.1 penalty)
        # We define usefulness by if the action type has been done before for single-hit actions.
        if action.action_type in ["classify_issue", "extract_info", "resolve_ticket", "escalate_ticket"]:
            if action.action_type in self.action_history:
                reward -= 0.1
                self.last_feedback = f"Repeated action: {action.action_type}. Penalty applied."
            self.action_history.add(action.action_type)

        # 1. Classification (up to 0.3)
        if action.action_type == "classify_issue":
            g_score = graders.grade_classification(action.content, self.current_task["ideal_label"])
            reward = 0.3 * g_score
            self.class_score = max(self.class_score, g_score)
            self.last_feedback = f"Classification Result: {reward:.2f} reward."

        # 2. Extraction (up to 0.2)
        elif action.action_type == "extract_info":
            expected = self.current_task.get("ideal_info", "")
            g_score = graders.grade_extraction(action.content, expected)
            reward = 0.2 * g_score
            self.extra_score = max(self.extra_score, g_score)
            self.last_feedback = f"Extraction Result: {reward:.2f} reward."

        # 3. Response (up to 0.2)
        elif action.action_type == "respond_to_user":
            if action.content:
                self.conversation += f"\nAgent: {action.content}"
                # In hard mode, we might have ideal keywords or just need a response
                keywords = self.current_task.get("ideal_info", "").split(" ") # naive for now
                if not keywords or keywords == [""]:
                    g_score = 1.0 # simple response accepted
                else:
                    g_score = graders.grade_response(action.content, keywords)
                
                reward = 0.2 * g_score
                self.resp_score = max(self.resp_score, g_score)
                self.last_feedback = "Response sent. Quality reward applied."
            else:
                reward = -0.2 # Penalty: invalid empty action
                self.last_feedback = "Invalid action: empty content for response."

        # 4. Decision (up to 0.3)
        elif action.action_type in ["resolve_ticket", "escalate_ticket"]:
            self.status = "resolved" if action.action_type == "resolve_ticket" else "escalated"
            
            correct_action = self.current_task.get("action_needed", "resolve")
            g_score = graders.grade_decision(action.action_type, correct_action)
            
            reward = 0.3 * g_score
            self.dec_score = max(self.dec_score, g_score)
            self.done = True
            self.last_feedback = f"Ticket closed as {self.status}. Resolution score applied."

        else:
            reward = -0.2 # Penalty: invalid action type
            self.last_feedback = f"Invalid action: {action.action_type}."

        # Handle max steps
        if self.step_count >= self.max_steps:
            self.done = True

        # Compute final score if done
        info = {"level": self.current_task["type"], "step": self.step_count}
        if self.done:
            # Full normalized score in [0.0, 1.0]
            # Max possible weights: 0.3 + 0.2 + 0.2 + 0.3 = 1.0
            final_score = (
                (0.3 * self.class_score) +
                (0.2 * self.extra_score) +
                (0.2 * self.resp_score) +
                (0.3 * self.dec_score)
            )
            info["score"] = round(final_score, 3)

        return self._get_obs(), reward, self.done, info

    async def state(self) -> Dict[str, Any]:
        return {
            "task_id": self.current_task.get("id"),
            "step_count": self.step_count,
            "status": self.status,
            "done": self.done,
            "last_feedback": self.last_feedback,
            "conversation": self.conversation,
            "partial_scores": {
                "class": self.class_score,
                "extra": self.extra_score,
                "resp": self.resp_score,
                "dec": self.dec_score
            }
        }

    def _get_obs(self) -> Observation:
        return Observation(
            ticket_text=self.current_task["ticket_text"],
            conversation_history=self.conversation or "No messages yet.",
            status=self.status,
            last_feedback=self.last_feedback
        )
