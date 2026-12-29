"""Faults found by reading the code and using the service. Each test failed before its fix."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

from clearance import service
from clearance.agent import PASSAGE_CHARS, build_agent, check_citations
from clearance.chunking import Chunk, chunk_all
from clearance.corpus import Access, load
from clearance.pgvector import PgDense, PgVectorIndex
from clearance.retrieval import CACHED_QUERIES, Retriever
from clearance.service import State, create_app

FIXTURE = Path(__file__).parent / "fixture"
USER = "x-authenticated-user"
SHOWN = ["hr/leave.md#h0.0", "hr/leave.md#h1.0"]


@pytest.mark.parametrize(
    ("answer", "text", "kept", "removed"),
    [
        (  # the model often puts two pages in one bracket: neither used to be checked
            "Yes [hr/leave.md#h0.0, legal/secret-memo.md#h1].",
            "Yes [hr/leave.md#h0.0].",
            ["hr/leave.md#h0.0"],
            ["legal/secret-memo.md#h1"],
        ),
        (
            "Yes [hr/leave.md#h0.0, hr/leave.md#h1.0].",
            "Yes [hr/leave.md#h0.0, hr/leave.md#h1.0].",
            ["hr/leave.md#h0.0", "hr/leave.md#h1.0"],
            [],
        ),
        (  # named in the text, with no bracket at all
            "Yes (see legal/secret-memo.md#h1).",
            "Yes.",
            [],
            ["legal/secret-memo.md#h1"],
        ),
        ("No page here [Legal team].", "No page here [Legal team].", [], []),
    ],
)
def test_every_page_an_answer_names_is_checked(answer, text, kept, removed):
    assert check_citations(answer, SHOWN) == (text, kept, removed)


def test_the_agent_is_shown_whole_passages():
    # A chunk has at most 300 words. The tool used to pass on its first 1,500 characters only.
    text = " ".join(["organisation"] * 299 + ["ENDING"])
    chunk = Chunk("a.md#h0.0", "a.md", "hr", "A", "", text, "all-staff")
    retriever = Retriever([chunk], Access({"hr": "all-staff"}, {"sam": frozenset({"all-staff"})}))
    tool = build_agent("unused", retriever).tools[0]

    class Context:
        def __init__(self) -> None:
            self.state = {"user": "sam"}

    passage = tool("organisation", Context())["passages"][0]
    assert len(text) < PASSAGE_CHARS and passage["text"].endswith("ENDING")


def test_the_case_of_a_sign_in_name_does_not_matter(tmp_path):
    path = tmp_path / "access.yaml"
    path.write_text("sections: {hr: all-staff}\nusers: {Sam@Example.com: [all-staff]}\n", "utf-8")
    assert Access.load(path).groups_of("sam@example.com") == {"all-staff"}


def test_groups_written_as_a_word_instead_of_a_list_are_refused(tmp_path):
    path = tmp_path / "access.yaml"
    path.write_text("sections: {hr: all-staff}\nusers: {sam: all-staff}\n", "utf-8")
    with pytest.raises(ValueError, match="must be a list"):
        Access.load(path)


# --- the service ---------------------------------------------------------------------------


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "ACCESS_CHECK_S", 0.0)
    path = tmp_path / "access.yaml"
    path.write_bytes((FIXTURE / "access.yaml").read_bytes())
    with TestClient(create_app(State(FIXTURE, path), background=False)) as client:
        yield client, path


def _paths(client, user):
    r = client.get("/search?q=Northwind settlement cap", headers={USER: user})
    return r.status_code, {x["path"] for x in r.json().get("results", [])}


def test_a_person_removed_from_a_group_loses_its_pages_without_a_restart(live):
    client, path = live
    assert "legal/contracts.md" in _paths(client, "tom")[1]
    path.write_text(path.read_text("utf-8").replace("tom: [all-staff, legal]", "tom: []"), "utf-8")
    assert _paths(client, "tom") == (200, set())


def test_a_broken_access_file_keeps_the_last_good_one(live, capsys):
    client, path = live
    path.write_text("users: [", "utf-8")
    assert "legal/contracts.md" in _paths(client, "tom")[1]
    assert _paths(client, "sam")[1].isdisjoint({"legal/contracts.md"})
    assert "access_file_unusable" in capsys.readouterr().out


def test_a_section_moved_to_another_group_is_indexed_again_before_anyone_searches(live):
    client, path = live
    # Legal pages now belong to security: tom, in legal, must not see them even once.
    path.write_text(path.read_text("utf-8").replace("  legal: legal", "  legal: security"), "utf-8")
    assert _paths(client, "tom")[0] == 503
    deadline = time.monotonic() + 20
    while client.get("/readyz").status_code != 200 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "legal/contracts.md" not in _paths(client, "tom")[1]
    assert "legal/contracts.md" in _paths(client, "lena")[1]


def test_a_question_can_be_sent_in_the_body_where_proxies_do_not_log_it(live):
    client, _ = live
    r = client.post("/search", json={"q": "parental leave", "k": 1}, headers={USER: "sam"})
    assert r.status_code == 200 and len(r.json()["results"]) == 1
    for bad in ({"q": None}, {"q": "leave", "k": None}, ["leave"]):
        assert client.post("/search", json=bad, headers={USER: "sam"}).status_code == 400
    assert client.post("/search", content=b"{", headers={USER: "sam"}).status_code == 400
    assert client.post("/search", json={"q": "leave"}).status_code == 401


# --- the database, played by a stand-in ----------------------------------------------------


@pytest.fixture
def fixture_chunks():
    access = Access.load(FIXTURE / "access.yaml")
    return access, chunk_all(load(FIXTURE, access).docs, "headings_titled")


def test_a_database_that_is_away_gives_keyword_results_not_an_error(fixture_chunks):
    access, chunks = fixture_chunks
    tries = []

    class Away:
        def search(self, query, groups, k=5):
            tries.append(k)
            raise ConnectionError("the database restarted")

    for mode in ("semantic", "hybrid"):
        tries.clear()
        r = Retriever(chunks, access, Away(), lambda q: np.ones(768), mode=mode)
        for _ in range(3):
            hits, method = r.retrieve("parental leave", frozenset({"all-staff"}))
            assert hits and method == "keyword"
        assert len(tries) == 1  # nobody else waits for it for the next few seconds
        r._try_again_at = 0.0
        r.retrieve("parental leave", frozenset({"all-staff"}))
        assert len(tries) == 2


def test_the_store_of_question_vectors_does_not_grow_for_ever(fixture_chunks):
    access, chunks = fixture_chunks
    r = Retriever(chunks, access, None, lambda q: np.ones(768))
    for i in range(CACHED_QUERIES + 50):
        r.query_vector(f"question {i}")
    assert len(r._cache) == CACHED_QUERIES
    assert "question 0" not in r._cache


class FakeConnection:
    """Answers like psycopg, and breaks once when told to, as after a database restart."""

    def __init__(self, breaks: bool) -> None:
        self.breaks, self.broken, self.closed = breaks, False, False

    def transaction(self):
        import contextlib

        return contextlib.nullcontext()

    def execute(self, sql, params=None):
        if self.breaks:
            self.broken = self.closed = True
            raise OSError("server closed the connection unexpectedly")

        class Rows:
            def fetchall(self):
                return [("a#0", 0.25)]

            def fetchone(self):
                return ["0.8.0"]

        return Rows()


def test_the_service_connects_again_after_the_database_restarts(monkeypatch):
    made = []

    def connect(self):
        self.conn = FakeConnection(breaks=False)
        made.append(self.conn)

    monkeypatch.setattr(PgVectorIndex, "_connect", connect)
    index = PgVectorIndex("unused")
    index.conn = FakeConnection(breaks=True)
    assert [h.id for h in index.search(np.ones(768), frozenset({"g"}))] == ["a#0"]
    assert len(made) == 2


def test_the_shipped_search_is_the_exact_one():
    class Pg:
        def search(self, query, groups, k, mode):
            asked.append(mode)
            return []

    asked: list[str] = []
    PgDense(Pg(), []).search(np.ones(768), frozenset({"g"}))
    assert asked == ["exact"]
    with pytest.raises(ValueError, match="mode must be"):
        PgDense(Pg(), [], mode="hnsw")  # leaves people short of results


def test_the_load_balancer_is_told_not_to_log_questions():
    import yaml

    text = (FIXTURE.parents[1] / "k8s/overlays/gke/iap.yaml").read_text("utf-8")
    backend = next(d for d in yaml.safe_load_all(text) if d["kind"] == "BackendConfig")
    assert backend["spec"]["logging"] == {"enable": False}


def test_saved_answers_name_only_pages_their_agent_was_shown():
    """The 0 in the report used to be counted without looking at brackets with two pages."""
    path = FIXTURE.parents[1] / "runs" / "answers.jsonl"
    if not path.exists():
        pytest.skip("runs/ is not in the repository")
    for line in path.read_text("utf-8").splitlines():
        a = json.loads(line)
        assert check_citations(a["text"], a["retrieved"])[2] == []
