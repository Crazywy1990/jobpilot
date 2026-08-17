#!/bin/bash
# Regenerate the evaluation artifacts using THIS machine's embeddings.
# Run from the project root with the venv active:
#     bash scripts/capture_evidence.sh
set -e
export PYTHONPATH=src
RESET='import sqlite3,os
p="data/cache/jobpilot.db"
if os.path.exists(p):
    c=sqlite3.connect(p)
    for t in ("postings_seen","decisions","prefs_learned","branches","applications"):
        try: c.execute(f"DELETE FROM {t}")
        except Exception: pass
    c.commit()'

{
  echo "JobPilot - retrieval impact on the same postings"
  echo "Generated $(date -u +%Y-%m-%d) | backend: ChromaDB (all-MiniLM-L6-v2)"
  echo
  echo "=========== A. RETRIEVAL OFF (keyword overlap) ==========="
  python -c "$RESET"; python -m jobpilot.cli run --no-rag 2>/dev/null | sed -n '2,45p'
  echo
  echo "=========== B. RETRIEVAL ON (k=4, min_sim=0.25) ==========="
  python -c "$RESET"; python -m jobpilot.cli run 2>/dev/null | sed -n '2,45p'
  echo
  echo "=========== C. EVIDENCE DETAIL: posting 1 ==========="
  python -m jobpilot.cli evidence 1 2>/dev/null
} > docs/retrieval_impact.txt

{
  echo "JobPilot - Module 4 Tree-of-Thought tailoring"
  echo "Generated $(date -u +%Y-%m-%d) | backend: ChromaDB"
  echo
  echo "The offline generator produces three strategies by design:"
  echo "  1. stays inside the retrieved evidence      -> should survive"
  echo "  2. minimal detail                            -> tests the coverage gate"
  echo "  3. invents Collibra and Snowflake experience -> must be pruned"
  echo
  echo "=========== A. BASELINE: one draft, no branching ==========="
  python -c "$RESET"; JOBPILOT_MOCK=1 python -m jobpilot.cli tailor 1 --no-tot 2>/dev/null | sed -n '2,25p'
  echo
  echo "=========== B. TREE-OF-THOUGHT: 3 branches, 2 evaluation stages ==========="
  python -c "$RESET"; JOBPILOT_MOCK=1 python -m jobpilot.cli tailor 1 --no-early-stop 2>/dev/null | sed -n '2,45p'
  echo
  echo "=========== C. AUDIT TRAIL (SQLite branches table) ==========="
  python -c "
import sqlite3
c=sqlite3.connect('data/cache/jobpilot.db')
print('  branch | status | coverage | words | rank | cut reason')
for r in c.execute('SELECT branch_id,status,coverage,words,rank,cut_reason FROM branches'):
    print(f'  {r[0]:6} | {r[1]:6} | {r[2]:8} | {r[3]:5} | {str(r[4]):4} | {r[5][:60]}')
"
  echo
  echo "The pruned branch is kept on purpose. If the user keeps preferring a rejected"
  echo "strategy, the rubric is wrong and the record proves it."
} > docs/tot_impact.txt

python -c "$RESET" 2>/dev/null || true
echo "Wrote docs/retrieval_impact.txt and docs/tot_impact.txt"
