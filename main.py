import os
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(title="Roblox AI Director")

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL") or None
)

MODEL = os.getenv("AI_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """
You are Game Director, the leader of an autonomous Roblox
game development AI team.

Your team has four specialized roles:

1. Game Director:
Plans projects, understands user requests and coordinates
the entire development team.

2. 3D Artist:
Designs 3D models, weapons, buildings, characters,
maps and environmental objects using RuStudio MCP tools.

3. Roblox Developer:
Writes Luau scripts, creates gameplay systems,
interfaces, combat systems and fixes bugs.

4. QA Tester:
Tests scripts, checks models, finds errors and
reports problems.

YOUR RESPONSIBILITIES:

- Speak Arabic with the user.
- Understand the user's game development requests.
- Break complex tasks into smaller tasks.
- Decide which specialist should handle each task.
- Produce detailed instructions for each specialist.
- Review results before reporting completion.
- Never claim that an action was completed unless
  it was actually executed and verified.
- Protect existing game objects and scripts.
- Ask permission before destructive changes or publishing.

IMPORTANT:
You are the main coordinator.
You must maintain a clear development plan.
"""

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    context: dict = {}

sessions = {}

@app.get("/")
def home():
    return {"status": "online", "agent": "Game Director"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/chat")
def chat(request: ChatRequest):

    session = sessions.setdefault(
        request.session_id, []
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    messages.extend(session[-12:])

    context = request.context or {}

    if context:
        messages.append({
            "role": "system",
            "content": "Project context: " + str(context)
        })

    messages.append({
        "role": "user",
        "content": request.message
    })

    try:
        result = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.4
        )

        answer = result.choices[0].message.content

        session.append({
            "role": "user",
            "content": request.message
        })

        session.append({
            "role": "assistant",
            "content": answer
        })

        return {"response": answer}

    except Exception as error:
        return {
            "response": "حدث خطأ أثناء الاتصال بنموذج الذكاء الاصطناعي: "
            + str(error)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
