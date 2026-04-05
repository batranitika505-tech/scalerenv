import json
import random
import os
from typing import List, Dict, Any

class TaskManager:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.tasks = {
            "easy": self._load_data("easy.json"),
            "medium": self._load_data("medium.json"),
            "hard": self._load_data("hard.json")
        }

    def _load_data(self, filename: str) -> List[Dict[str, Any]]:
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            return []
        with open(path, "r") as f:
            return json.load(f)

    def select_task(self, level: str = "easy") -> Dict[str, Any]:
        task_list = self.tasks.get(level, [])
        if not task_list:
            raise ValueError(f"No task data found for {level}")
        return random.choice(task_list)
