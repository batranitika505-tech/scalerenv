import os
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
from env import SupportEnv, Action, Observation, Reward

app = FastAPI(title="OpenEnv Support Hub")
env = SupportEnv(data_dir=os.path.join(os.path.dirname(__file__), "../env/data"))

class ResetParams(BaseModel):
    level: str = "easy"
    task_id: Optional[str] = None

@app.get("/reset")
async def reset(level: str = "easy", task_id: Optional[str] = None):
    obs = await env.reset(level=level, task_id=task_id)
    return {"observation": obs.dict()}

@app.post("/step")
async def step(action: Action):
    try:
        obs, reward, done, info = await env.step(action)
        return {
            "observation": obs.dict(),
            "reward": reward.dict(),
            "done": done,
            "info": info
        }
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/state")
async def state():
    return await env.state()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
