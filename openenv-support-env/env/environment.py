import asyncio
import os
from typing import Dict, Any, Tuple
from .models import Observation, Action, Reward, State
from .tasks import TaskManager
from .graders import Grader

class SupportEnv:
    def __init__(self, data_dir: str = "env/data"):
        self.task_manager = TaskManager(data_dir)
        self.grader = Grader()
        self.current_state: State = None

    async def reset(self, level: str = "easy", task_id: str = None) -> Observation:
        task_data = self.task_manager.get_task(level, task_id)
        self.current_state = State(
            current_task_id=task_data["id"],
            ticket_data=task_data,
            history=[],
            status="open",
            done=False
        )
        return self._get_observation()

    async def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        if not self.current_state or self.current_state.done:
            raise RuntimeError("Call reset() before step() or current task is done.")

        # Logic: update state based on action
        if action.response_text:
            self.current_state.history.append({"role": "agent", "content": action.response_text})
        
        # Determine reward based on task level
        task_id = self.current_state.current_task_id
        reward = Reward(score=0.0, reasoning="Default reward")
        
        if task_id.startswith("e_"):
            reward = self.grader.grade_easy(action, self.current_state.ticket_data)
        elif task_id.startswith("m_"):
            reward = self.grader.grade_medium(action, self.current_state.ticket_data)
        elif task_id.startswith("h_"):
            reward = self.grader.grade_hard(action, self.current_state.ticket_data)

        # Update environment status
        if action.action_type in ["resolve", "escalate"]:
            self.current_state.status = action.action_type
            self.current_state.done = True
        elif action.action_type == "classify" and task_id.startswith("e_"):
            self.current_state.done = True
            
        obs = self._get_observation()
        obs.last_action_feedback = reward.reasoning
        
        return obs, reward, self.current_state.done, {"task_id": task_id}

    async def state(self) -> Dict[str, Any]:
        if not self.current_state:
            return {"status": "uninitialized"}
        return self.current_state.dict()

    def _get_observation(self) -> Observation:
        return Observation(
            ticket_id=self.current_state.current_task_id,
            ticket_text=self.current_state.ticket_data["ticket"],
            conversation_history=self.current_state.history,
            current_status=self.current_state.status
        )
