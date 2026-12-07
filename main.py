import os
import json
import re
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RobloxAI")

# ==========================================
# CONFIGURATION
# ==========================================

LLM_URL = os.getenv("GAME_DIRECTOR_1_URL", "").strip()
LLM_KEY = os.getenv("GAME_DIRECTOR_1_API_KEY", "").strip()

MCP_URL = os.getenv("GAME_DIRECTOR_MCP_1_URL", "").strip()
MCP_KEY = os.getenv("GAME_DIRECTOR_MCP_1_API_KEY", "").strip()

MODEL = os.getenv("AI_MODEL", "openai/gpt-oss-120b")

MAX_TOOLS = int(os.getenv("MAX_TOOLS_PER_REQUEST", "35"))
MAX_TOOL_ROUNDS = 6

llm = AsyncOpenAI(
    api_key=LLM_KEY,
    base_url=LLM_URL or None
)

mcp_client = None
mcp_tools = []
tool_map = {}
sessions = {}

# ==========================================
# AI TEAM
# ==========================================

SYSTEM_PROMPT = """
أنت Game Director، المدير الرئيسي لفريق تطوير ألعاب Roblox.

أنت تدير أربعة تخصصات:

1. GAME DIRECTOR:
تخطيط اللعبة، تحليل طلب المستخدم، تقسيم المهام،
وتنسيق عمل الفريق.

2. 3D ARTIST:
إنشاء المجسمات والشخصيات والأسلحة والمباني
والخرائط والبيئات ثلاثية الأبعاد.

3. ROBLOX DEVELOPER:
كتابة Luau، إنشاء أنظمة اللعب والقتال
والواجهات والأنظمة البرمجية.

4. QA TESTER:
فحص النتائج، اختبار الأنظمة، اكتشاف الأخطاء
والتحقق من سلامة العمل.

قواعد العمل:

- تحدث مع المستخدم باللغة العربية.
- افهم طلب المستخدم قبل التنفيذ.
- حدد التخصص المناسب لكل مهمة.
- استخدم أدوات RuStudio عندما تكون مطلوبة.
- لا تدّع تنفيذ شيء لم تنفذه فعلياً.
- تحقق من نتائج الأدوات قبل إعلان النجاح.
- لا تحذف أو تستبدل عناصر موجودة دون موافقة.
- لا تنشر اللعبة دون موافقة المستخدم.
- لا تخترع نتائج تنفيذ الأدوات.
- إذا فشلت أداة، اشرح الخطأ وحاول تشخيصه.

أنت المدير، ويجب أن تنظم العمل وتراجع النتائج.
"""

# ==========================================
# FASTAPI
# ==========================================

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    context: dict = Field(default_factory=dict)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await load_mcp_tools()
    yield


app = FastAPI(
    title="Roblox AI Development Team",
    lifespan=lifespan
)


# ==========================================
# MCP CONNECTION
# ==========================================

async def load_mcp_tools():
    global mcp_client, mcp_tools, tool_map

    if not MCP_URL or not MCP_KEY:
        logger.error("MCP environment variables are missing.")
        return

    try:
        urls = [
            u.strip()
            for u in MCP_URL.split(",")
            if u.strip()
        ]

        server_configs = {
            f"rustudio_{i}": {
                "url": url,
                "transport": "streamable_http",
                "headers": {
                    "API-Key": MCP_KEY,
                    "Authorization": ""
                }
            }
            for i, url in enumerate(urls)
        }

        mcp_client = MultiServerMCPClient(server_configs)

        mcp_tools = await mcp_client.get_tools()

        tool_map = {
            tool.name: tool
            for tool in mcp_tools
        }

        logger.info(
            "MCP connected. Discovered %s tools.",
            len(mcp_tools)
        )

    except Exception:
        logger.exception("MCP connection failed.")


# ==========================================
# TOOL SELECTION
# ==========================================

def normalize(text: str) -> str:
    return re.sub(
        r"[^a-zA-Z0-9\u0600-\u06FF]+",
        " ",
        text.lower()
    )


def select_tools(message: str, limit: int = MAX_TOOLS):
