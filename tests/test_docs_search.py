from fastapi import FastAPI
from fastapi.testclient import TestClient

from aether.docs_search import build_docs_router


def test_search_is_scoped_and_delete_works(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHER_DOCS_DB", str(tmp_path / "d.db"))
    app = FastAPI()
    app.include_router(build_docs_router(lambda request: None))
    c = TestClient(app)
    doc = c.post("/v1/docs", json={"user_id": "a", "title": "Plan", "text": "The launch is on Friday."}).json()
    hit = c.post("/v1/docs/search", json={"user_id": "a", "query": "when is the launch?"}).json()
    assert hit["results"][0]["title"] == "Plan"
    assert c.post("/v1/docs/search", json={"user_id": "b", "query": "launch"}).json()["results"] == []
    assert c.delete(f"/v1/docs/{doc['doc_id']}?user_id=b").status_code == 404
    assert c.delete(f"/v1/docs/{doc['doc_id']}?user_id=a").status_code == 200
