import json
import random
import os
from typing import List, Dict, Any

class TaskManager:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.tasks = {
            "easy": self._load_json("easy.json"),
            "medium": self._load_json("medium.json"),
            "hard": self._load_json("hard.json")
        }

    def _load_json(self, filename: str) -> List[Dict[str, Any]]:
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            return []
        with open(path, "r") as f:
            return json.load(f)

    def get_task(self, level: str, task_id: str = None) -> Dict[str, Any]:
        task_list = self.tasks.get(level, [])
        if not task_list:
            raise ValueError(f"No tasks found for level: {level}")
        
        if task_id:
            for t in task_list:
                if t["id"] == task_id:
                    return t
        
        return random.choice(task_list)
