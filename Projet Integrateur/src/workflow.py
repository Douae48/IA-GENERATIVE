import asyncio
import hashlib
import json
import logging
import os
import sys
import time
from collections import defaultdict, deque
from threading import Lock
from typing import Literal, TypedDict

from fastapi import Header, HTTPException
from langgraph.graph import StateGraph, START, END
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field

from .service import change

calls = defaultdict(deque)
lock = Lock()


def identify(authorization: str = Header("")):
    keys = json.loads(os.getenv("MAINTIDOC_KEYS", "{}"))
    key = authorization.removeprefix("Bearer ")
    if not key or not authorization.startswith("Bearer ") or not keys.get(key):
        raise HTTPException(401, "Accès refusé")
    user = hashlib.sha256(key.encode()).hexdigest()
    with lock:
        now = time.monotonic()
        recent = calls[user]
        while recent and recent[0] <= now-60:
            recent.popleft()
        if len(recent) >= 20:
            raise HTTPException(429, "Limite atteinte")
        recent.append(now)
    return user, keys[key]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["history","tickets","draft","approve","cancel"]
    equipment_id: str = Field("", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    title: str = Field("", max_length=120)
    description: str = Field("", max_length=1200)
    ref: str = Field("", pattern=r"^[a-f0-9]{32}$")


class State(TypedDict, total=False):
    user: str
    req: Request
    row: dict
    result: dict


async def invoke(user, tool, args):
    params = StdioServerParameters(command=sys.executable, args=["-m","src.service"],
        env={"MAINT_ROLE":"tech","MAINT_ACTOR":user,
             "TICKET_DB":os.getenv("TICKET_DB","data/processed/tickets.db")})
    async with asyncio.timeout(90):
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader,writer) as client:
                await client.initialize()
                result = await client.call_tool(tool,args)
    if result.isError:
        raise HTTPException(409,"Opération refusée")
    return {"items":[json.loads(c.text) for c in result.content]}


def prepare(state):
    req = state["req"]
    if req.action in ("history","tickets","draft") and not req.equipment_id:
        raise HTTPException(422,"Matériel requis")
    if req.action in ("history","tickets"):
        return {"row":{}}
    if req.action == "draft" and not (req.title and req.description):
        raise HTTPException(422,"Titre et description requis")
    try:
        row = change(state["user"], **req.model_dump())
    except PermissionError:
        raise HTTPException(409,"Brouillon inaccessible ou expiré")
    row.pop("owner")
    return {"row":row,"result":row}


async def execute(state):
    req = state["req"]
    if req.action == "approve":
        row = state["row"]
        args = {k:row[k] for k in ("equipment_id","title","description")}
        args["approval_token"] = row["id"]
        tool = "create_ticket"
    else:
        args = {"equipment_id":req.equipment_id}
        tool = "get_equipment_history" if req.action == "history" else "get_open_tickets"
    return {"result":await invoke(state["user"], tool, args)}


graph = StateGraph(State)
graph.add_node("prepare",prepare)
graph.add_node("mcp",execute)
graph.add_edge(START,"prepare")
graph.add_conditional_edges("prepare",lambda s: END if s["req"].action in ("draft","cancel") else "mcp")
graph.add_edge("mcp",END)
workflow = graph.compile()


async def operation(req: Request, authorization: str = Header("")):
    user, role = identify(authorization)
    if role != "tech":
        raise HTTPException(403,"Rôle insuffisant")
    logging.getLogger("maintidoc").info("operation=%s",req.action)
    result = await workflow.ainvoke({"req":req,"user":user})
    return result["result"]
