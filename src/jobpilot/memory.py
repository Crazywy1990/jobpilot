"""Long-term memory (Module 3).

Two stores, split by what the data is for:

  * Vector index (ChromaDB, retrieval.py) - semantic memory. Unstructured
    text where the question is "what resembles this?"
  * SQLite (this module) - structured episodic and preference memory. Facts
    where the question is "has this happened, and what did the user decide?"

Using one store for both would be a mistake in either direction: semantic
search cannot answer "have I already applied to this job" without risking a
near-miss, and a relational table cannot answer "which experience supports
this requirement". SQLite is the right size here - a single file, no server,
transactional, ships with Python, and survives the move to the web UI in
Module 5 unchanged.

Tables
  postings_seen  one row per posting ever surfaced (dedupe + history)
  decisions      one row per user decision (approve/reject + reason)
  prefs_learned  counters the agent updates from those decisions
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS postings_seen (
    key         TEXT PRIMARY KEY,          -- title::company
    posting_id  TEXT,
    title       TEXT,
    company     TEXT,
    location    TEXT,
    url         TEXT,
    source      TEXT,
    first_seen  TEXT DEFAULT CURRENT_TIMESTAMP,
    times_seen  INTEGER DEFAULT 1
);
CREATE TABLE IF NOT EXISTS decisions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    key         TEXT,
    decision    TEXT,                      -- approved | rejected
    reason      TEXT,
    score       REAL,
    flags       TEXT,
    decided_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS prefs_learned (
    attribute   TEXT PRIMARY KEY,          -- e.g. onsite, remote, senior_title
    approvals   INTEGER DEFAULT 0,
    rejections  INTEGER DEFAULT 0,
    updated_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS branches (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    posting_key TEXT,
    branch_id   TEXT,
    strategy    TEXT,
    status      TEXT,                      -- winner | ranked | pruned
    cut_reason  TEXT,
    coverage    REAL,
    words       INTEGER,
    rank        INTEGER,
    draft       TEXT,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS applications (
    key         TEXT PRIMARY KEY,
    status      TEXT,                      -- prepared | confirmed | responded
    updated_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


class Memory:
    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        with closing(self._conn()) as c:
            c.executescript(SCHEMA)
            c.commit()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    # ------------------------------------------------------------ seen keys
    def seen_keys(self) -> set[str]:
        with closing(self._conn()) as c:
            return {r[0] for r in c.execute("SELECT key FROM postings_seen")}

    @staticmethod
    def _key(title: str, company: str) -> str:
        return f"{title.strip().lower()}::{company.strip().lower()}"

    def record_seen(self, postings) -> int:
        """Insert new postings, bump the counter for ones seen before.

        Near-duplicates merged into a representative are recorded too, under
        their own keys. Without this the alternate listing (e.g. the 'PNC'
        version of a 'PNC Bank' posting) would come back as new next week,
        because only the representative was ever stored.
        """
        new = 0
        with closing(self._conn()) as c:
            for p in postings:
                for d in getattr(p, "duplicates", []):
                    dk = self._key(d["title"], d["company"])
                    c.execute(
                        "INSERT OR IGNORE INTO postings_seen"
                        "(key,posting_id,title,company,location,url,source)"
                        " VALUES (?,?,?,?,?,?,?)",
                        (dk, "", d["title"], d["company"], "", d.get("url", ""),
                         d.get("source", "")))
                k = p.dedupe_key()
                row = c.execute("SELECT times_seen FROM postings_seen WHERE key=?",
                                (k,)).fetchone()
                if row:
                    c.execute("UPDATE postings_seen SET times_seen=times_seen+1 WHERE key=?", (k,))
                else:
                    c.execute(
                        "INSERT INTO postings_seen(key,posting_id,title,company,location,url,source)"
                        " VALUES (?,?,?,?,?,?,?)",
                        (k, p.id, p.title, p.company, p.location, p.url, p.source))
                    new += 1
            c.commit()
        return new

    # ------------------------------------------------------------ decisions
    def record_decision(self, posting, decision: str, reason: str = "",
                        score: float = 0.0, flags: list | None = None) -> None:
        with closing(self._conn()) as c:
            c.execute("INSERT INTO decisions(key,decision,reason,score,flags) VALUES (?,?,?,?,?)",
                      (posting.dedupe_key(), decision, reason, score,
                       json.dumps(flags or [])))
            for attr in self._attributes(posting):
                c.execute("INSERT OR IGNORE INTO prefs_learned(attribute) VALUES (?)", (attr,))
                col = "approvals" if decision == "approved" else "rejections"
                c.execute(f"UPDATE prefs_learned SET {col}={col}+1,"
                          " updated_at=CURRENT_TIMESTAMP WHERE attribute=?", (attr,))
            c.commit()

    @staticmethod
    def _attributes(p) -> list[str]:
        """Coarse attributes a decision can teach us about."""
        attrs = []
        attrs.append("remote" if (p.remote or "remote" in p.location.lower()) else "onsite")
        t = p.title.lower()
        if any(w in t for w in ("senior", "lead", "principal")):
            attrs.append("senior_title")
        if any(w in t for w in ("manager", "director", "vice president", "vp")):
            attrs.append("management_title")
        if p.company:
            attrs.append(f"company:{p.company.lower()[:40]}")
        return attrs

    def learned_bias(self, min_events: int = 3) -> dict[str, float]:
        """Attributes with enough evidence to nudge ranking.

        Returns attribute -> value in [-1, 1]. Only attributes with at least
        min_events decisions are returned, so one bad day does not rewrite
        the profile.
        """
        out = {}
        with closing(self._conn()) as c:
            for attr, a, r in c.execute(
                    "SELECT attribute, approvals, rejections FROM prefs_learned"):
                total = a + r
                if total >= min_events:
                    out[attr] = round((a - r) / total, 2)
        return out

    # -------------------------------------------------------------- branches
    def record_branches(self, posting, branches) -> None:
        """Log every branch, including the pruned ones and why they were cut.

        Keeping rejected branches is the audit trail for the risk named in
        Checkpoint 4.1: if the user keeps preferring a branch the system threw
        away, the rubric is wrong and the record proves it.
        """
        with closing(self._conn()) as c:
            for b in branches:
                r = b.to_row()
                c.execute(
                    "INSERT INTO branches(posting_key,branch_id,strategy,status,"
                    "cut_reason,coverage,words,rank,draft) VALUES (?,?,?,?,?,?,?,?,?)",
                    (posting.dedupe_key(), r["id"], r["strategy"], r["status"],
                     r["cut_reason"], r["coverage"], r["words"], r["rank"], b.draft))
            c.commit()

    def branch_log(self, limit: int = 20) -> list[tuple]:
        with closing(self._conn()) as c:
            return c.execute(
                "SELECT posting_key,branch_id,status,cut_reason,coverage,words,rank "
                "FROM branches ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    # --------------------------------------------------------- applications
    def set_status(self, key: str, status: str) -> None:
        with closing(self._conn()) as c:
            c.execute("INSERT INTO applications(key,status) VALUES (?,?) "
                      "ON CONFLICT(key) DO UPDATE SET status=excluded.status,"
                      " updated_at=CURRENT_TIMESTAMP", (key, status))
            c.commit()

    def stats(self) -> dict:
        with closing(self._conn()) as c:
            q = lambda s: c.execute(s).fetchone()[0]
            return {
                "postings_seen": q("SELECT COUNT(*) FROM postings_seen"),
                "repeat_sightings": q("SELECT COALESCE(SUM(times_seen-1),0) FROM postings_seen"),
                "decisions": q("SELECT COUNT(*) FROM decisions"),
                "approved": q("SELECT COUNT(*) FROM decisions WHERE decision='approved'"),
                "rejected": q("SELECT COUNT(*) FROM decisions WHERE decision='rejected'"),
                "learned_attributes": q("SELECT COUNT(*) FROM prefs_learned"),
            }
