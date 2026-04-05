import os
import json
import httpx
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:7860")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o")
HF_TOKEN = os.getenv("HF_TOKEN")

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

async def run_inference(level: str = "easy"):
    print("[START]")
    
    async with httpx.AsyncClient(base_url=API_BASE_URL) as env_client:
        # Reset
        response = await env_client.get("/reset", params={"level": level})
        obs = response.json()["observation"]
        print(f"[STEP] Reset: Received ticket {obs['ticket_id']}")
        
        # Simple Agent Loop
        done = False
        step_count = 0
        while not done and step_count < 3:
            # Generate Action via LLM
            prompt = f"Ticket: {obs['ticket_text']}\nStatus: {obs['current_status']}\n\nDecision: respond, classify, resolve, or escalate. Return JSON: {{'action_type': '...', 'classification': '...', 'response_text': '...', 'extracted_info': {{}}}}"
            
            completion = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            
            action_data = json.loads(completion.choices[0].message.content)
            
            # Step
            step_resp = await env_client.post("/step", json=action_data)
            data = step_resp.json()
            obs = data["observation"]
            reward = data["reward"]
            done = data["done"]
            
            print(f"[STEP] Action: {action_data['action_type']} | Score: {reward['score']} | Reasoning: {reward['reasoning']}")
            step_count += 1

    print("[END]")

if __name__ == "__main__":
    asyncio.run(run_inference("hard"))
