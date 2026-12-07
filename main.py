import os
import re
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RobloxAI")


# ==========================================
# ENVIRONMENT VARIABLES
# ==========================================

LLM_URL = os.getenv("GAME_DIRECTOR_1_URL", "").strip()
LLM_KEY = os.getenv("GAME_DIRECTOR_1_API_KEY", "").strip()

MCP_URL = os.getenv("GAME_DIRECTOR_MCP_1_URL", "").strip()
MCP_KEY = os.getenv("GAME_DIRECTOR_MCP_1_API_KEY", "").strip()

MODEL = os.getenv("AI_MODEL", "openai/gpt-oss-120b")

MAX_TOOLS = int(os.getenv("MAX_TOOLS_PER_REQUEST", "30"))
MAX_TOOL_ROUNDS = 6


# ==========================================
# AI CLIENT
# ==========================================

llm = AsyncOpenAI(
    api_key=LLM_KEY,
    base_url=LLM_URL or None
)


# ==========================================
# GLOBAL VARIABLES
# ==========================================

mcp_client = None
mcp_tools = []
tool_map = {}
sessions = {}


# ==========================================
# TEAM INSTRUCTIONS
# ==========================================

SYSTEM_PROMPT = """
أنت Game Director، المدير الرئيسي لفريق تطوير ألعاب Roblox.

أنت مسؤول عن تنسيق أربعة تخصصات:

1. Game Director:
التخطيط، تحليل طلب المستخدم، تقسيم المهام
وتنسيق العمل.

2. 3D Artist:
تصميم المجسمات والشخصيات والأسلحة
والمباني والخرائط والبيئات.

3. Roblox Developer:
كتابة Luau وإنشاء أنظمة اللعب والقتال
والواجهات وإصلاح الأخطاء.

4. QA Tester:
اختبار العمل وفحص النتائج واكتشاف الأخطاء.

قواعد العمل:

- تحدث مع المستخدم باللغة العربية.
- افهم طلب المستخدم قبل التنفيذ.
- اختر الأدوات المناسبة من أدوات RuStudio.
- لا ترسل جميع الأدوات إلى النموذج.
- لا تدّع تنفيذ شيء لم تنفذه فعلياً.
- تحقق من نتائج الأدوات.
- لا تحذف عناصر موجودة دون موافقة المستخدم.
- لا تنشر اللعبة دون موافقة المستخدم.
- لا تخترع نتائج تنفيذ الأدوات.
- إذا فشلت أداة، اشرح سبب الفشل.

أنت المدير الرئيسي للفريق.
حافظ على خطة تطوير واضحة.
"""


# ==========================================
# REQUEST MODEL
# ==========================================

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    context: dict = Field(default_factory=dict)


# ==========================================
# MCP CONNECTION
# ==========================================

async def load_mcp_tools():

    global mcp_client
    global mcp_tools
    global tool_map

    if not MCP_URL or not MCP_KEY:
        logger.error("MCP URL or API KEY is missing.")
        return False

    try:

        urls = [
            url.strip()
            for url in MCP_URL.split(",")
            if url.strip()
        ]

        server_configs = {
            f"rustudio_{index}": {
                "url": url,
                "transport": "streamable_http",
                "headers": {
                    "API-Key": MCP_KEY,
                    "Authorization": ""
                }
            }
            for index, url in enumerate(urls)
        }

        mcp_client = MultiServerMCPClient(server_configs)

        discovered_tools = await mcp_client.get_tools()

        mcp_tools = discovered_tools

        tool_map = {
            tool.name: tool
            for tool in mcp_tools
        }

        logger.info(
            "MCP CONNECTED: %s tools discovered",
            len(mcp_tools)
        )

        return True

    except Exception:

        logger.exception("MCP CONNECTION FAILED")

        mcp_tools = []
        tool_map = {}

        return False


# ==========================================
# TOOL SEARCH
# ==========================================

def normalize(text: str) -> str:

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\u0600-\u06ff]+",
        " ",
        text
    )

    return text.strip()


def expand_query(message: str) -> str:

    query = normalize(message)

    translations = {

        "مجسم": "model mesh
