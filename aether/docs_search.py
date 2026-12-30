"""Per-user keyword search over text documents using SQLite FTS5.

Storage is a local file. On Render Free it is erased on restart or redeploy,
so this is a working first step, not durable storage.
"""
from __future__ import annotations

import os
import re
import sqlite3
import uuid
from contextlib import closing

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field


class AddDoc(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1, max_length=200_000)


class Search(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=500)
    limit: int = Field(5, ge=1, le=10)


def chunk(text: str, size: int = 1200) -> list[str]:
    """Split on blank lines, then pack paragraphs into pieces of at most `size`."""
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        for piece in (para[i:i + size] for i in range(0, len(para), size)):
            if cur and len(cur) + len(piece) + 2 > size:
                out.append(cur)
                cur = ""
            cur = f"{cur}\n\n{piece}" if cur else piece
    if cur.strip():
        out.append(cur)
    return out


def _connect() -> sqlite3.Connection:
    path = os.environ.get("AETHER_DOCS_DB", "data/docs.db")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5("
        "body, user_id UNINDEXED, doc_id UNINDEXED, title UNINDEXED, part UNINDEXED)"
    )
    return db


def build_docs_router(verify_auth) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/docs")
    def add(req: AddDoc, request: Request):
        verify_auth(request)
        parts = chunk(req.text)
        if not parts:
            raise HTTPException(status_code=400, detail="Document has no text")
        doc_id = uuid.uuid4().hex
        with closing(_connect()) as db, db:
            db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?)",
                [(p, req.user_id, doc_id, req.title, i) for i, p in enumerate(parts)],
            )
        return {"doc_id": doc_id, "chunks": len(parts)}

    @router.post("/v1/docs/search")
    def search(req: Search, request: Request):
        verify_auth(request)
        words = re.findall(r"\w+", req.query)[:20]
        if not words:
            return {"results": []}
        match = " OR ".join(f'"{w}"' for w in words)
        with closing(_connect()) as db:
            rows = db.execute(
                "SELECT doc_id, title, part, body FROM chunks "
                "WHERE chunks MATCH ? AND user_id = ? ORDER BY bm25(chunks) LIMIT ?",
                (match, req.user_id, req.limit),
            ).fetchall()
        keys = ("doc_id", "title", "part", "text")
        return {"results": [dict(zip(keys, row)) for row in rows]}

    @router.delete("/v1/docs/{doc_id}")
    def delete(doc_id: str, user_id: str, request: Request):
        verify_auth(request)
        with closing(_connect()) as db, db:
            n = db.execute(
                "DELETE FROM chunks WHERE doc_id = ? AND user_id = ?", (doc_id, user_id)
            ).rowcount
        if not n:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted": True}

    return router
