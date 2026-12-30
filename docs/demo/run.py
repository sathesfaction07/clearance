"""What the demo in the README shows: one search, with the access check in three places.

Uses the keyword search on the handbook pages. No AI model is called. The two answers in the
demo come from runs/answers-v2.jsonl. Run scripts/fetch_handbook.py first, then:
python docs/demo/run.py > docs/demo/run.json
"""

import json
from pathlib import Path

from clearance.chunking import chunk_all
from clearance.corpus import Access, load
from clearance.evaluate import load_questions
from clearance.index import Bm25Index

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    access = Access.load(ROOT / "config" / "access.yaml")
    corpus = load(ROOT / "data" / "raw" / "handbook" / "md", access)
    index = Bm25Index(chunk_all(corpus.docs, "headings_titled"))
    groups = access.groups_of("sam")
    out = {}
    for question in load_questions(ROOT / "data" / "questions.yaml"):
        out[question.q] = {
            where: [
                [hit.chunk.path, hit.chunk.group]
                for hit in index.search(question.q, groups, k=5, filter=where)
            ]
            for where in ("none", "after", "before")
        }
    print(json.dumps(out, indent=1))
