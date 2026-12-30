"""Service MCP local. Seul le backend émet les approbations."""
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

server = FastMCP("atelier")


@contextmanager
def store():
    path = Path(os.getenv("TICKET_DB", "data/processed/tickets.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS drafts (
              id TEXT PRIMARY KEY, owner TEXT, equipment_id TEXT, title TEXT,
              description TEXT, expires REAL, status TEXT)""")
            db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def change(owner, action, ref="", **fields):
    with store() as db:
        if action == "draft":
            ref = uuid4().hex
            db.execute("INSERT INTO drafts VALUES(?,?,?,?,?,?,?)",
                       (ref, owner, fields["equipment_id"], fields["title"],
                        fields["description"], time.time()+900, "pending"))
        row = db.execute("SELECT * FROM drafts WHERE id=? AND owner=?", (ref,owner)).fetchone()
        if not row:
            raise PermissionError()
        status = row["status"]
        if action != "draft":
            target = {"approve":"approved","cancel":"cancelled"}[action]
            if action == "approve" and status == "open":
                return dict(row)
            if status not in ("pending",target) or time.time() >= row["expires"]:
                raise PermissionError()
            db.execute("UPDATE drafts SET status=? WHERE id=?", (target,ref))
            return dict(row) | {"status":target}
        return dict(row)


def actor():
    if os.getenv("MAINT_ROLE") != "tech":
        raise PermissionError()
    return os.environ["MAINT_ACTOR"]


@server.tool()
def get_equipment_history(equipment_id: str) -> list[dict]:
    actor()
    return [{"equipment_id":equipment_id, "event":"Contrôle visuel simulé", "date":"2026-01-15"}] if equipment_id in ("P-001","M-002") else []


@server.tool()
def get_open_tickets(equipment_id: str) -> list[dict]:
    owner = actor()
    with store() as db:
        return [dict(row) for row in db.execute(
            "SELECT id,title,description FROM drafts WHERE owner=? AND equipment_id=? AND status='open'",
            (owner,equipment_id))]


@server.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> dict:
    owner = actor()
    with store() as db:
        row = db.execute("""SELECT * FROM drafts WHERE owner=? AND id=? AND equipment_id=?
                        AND title=? AND description=?""",
                         (owner,approval_token,equipment_id,title,description)).fetchone()
        if not row or row["status"] not in ("approved","open"):
            raise PermissionError()
        if row["status"] == "approved":
            if time.time() >= row["expires"]:
                raise PermissionError()
            db.execute("UPDATE drafts SET status='open' WHERE id=?", (approval_token,))
        return {"id":approval_token,"status":"open"}


if __name__ == "__main__":
    server.run(transport="stdio")
