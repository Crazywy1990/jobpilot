"""Application package assembly.

The tree picks the best set of tailored bullets. This module turns that into
something the user can actually send: a complete resume document plus a review
sheet recording why the agent chose what it chose.

Two rules govern assembly:

  1. Only the experience bullets are tailored. Contact details, education, and
     skills are copied from the master resume verbatim, because there is no
     reason to let a model near them.
  2. Every tailored bullet keeps its provenance. Each one is matched back to
     the resume chunk it came from, so it is filed under the employer it
     actually belongs to. A bullet that cannot be traced is not written out.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from . import retrieval as rt


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


def _master_sections(master: str) -> dict[str, list[str]]:
    """Split the master resume into its top-level sections, in order."""
    sections: dict[str, list[str]] = {}
    current = "_header"
    sections[current] = []
    for line in master.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        elif line.startswith("# "):
            sections["_header"].append(line)
        else:
            sections.setdefault(current, []).append(line)
    return sections


def trace_bullets(bullets: list[str], index_path: str, backend: str,
                  k: int = 4) -> list[tuple[str, str, float]]:
    """Attach each tailored bullet to the resume section it came from."""
    store, _ = rt.open_store(index_path, backend)
    traced = []
    for b in bullets:
        hits = store.query(b, k=k)
        if hits:
            best = max(hits, key=lambda h: h["sim"])
            traced.append((b, best.get("section", ""), best["sim"]))
        else:
            traced.append((b, "", 0.0))
    return traced


def _experience_subsections(master: str) -> set[str]:
    """The ### role headings that sit under the Experience section."""
    subs, in_exp = set(), False
    for line in master.splitlines():
        st = line.strip()
        if st.startswith("## "):
            in_exp = st[3:].strip().lower().startswith(("experience", "relevant experience"))
        elif st.startswith("### ") and in_exp:
            subs.add(st[4:].strip())
    return subs


def _master_bullets(master: str) -> list[tuple[str, str]]:
    """Every bullet in the master resume as (section, text), in document order."""
    out, current = [], ""
    for line in master.splitlines():
        st = line.strip()
        if st.startswith("###"):
            current = st.lstrip("#").strip()
        elif st.startswith("## "):
            current = st[3:].strip()
        elif st.startswith(("-", "*")) and len(st.split()) >= 4:
            out.append((current, st.lstrip("-* ").strip()))
    return out


def _similar(a: str, b: str) -> float:
    wa = {w for w in re.findall(r"[a-z]{3,}", a.lower())}
    wb = {w for w in re.findall(r"[a-z]{3,}", b.lower())}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def build_resume(master: str, bullets: list[str], index_path: str, backend: str,
                 word_budget: int = 550, fill_remaining: bool = True
                 ) -> tuple[str, list[str], int]:
    """Assemble a tailored resume. Returns (markdown, orphans, filler_count).

    The tailored bullets are prioritised, not substituted for everything else.
    Experience the posting did not ask for still belongs on the page: leaving it
    out makes a short resume look thin and, worse, can erase an employer
    entirely and invent an employment gap. So once the tailored bullets are
    placed, remaining master bullets are copied in VERBATIM until the page
    budget is used up. Nothing in that filler is rewritten, so it carries no
    risk of invention.
    """
    sections = _master_sections(master)
    traced = trace_bullets(bullets, index_path, backend)
    by_section: dict[str, list[str]] = {}
    orphans = []
    for text, section, sim in traced:
        if not section or sim <= 0:
            orphans.append(text)
            continue
        by_section.setdefault(section, []).append(text)

    used_words = sum(len(b.split()) for b in bullets)
    filler_count = 0
    experience_subs = _experience_subsections(master)
    if fill_remaining:
        for section, text in _master_bullets(master):
            if used_words >= word_budget:
                break
            if section not in experience_subs:
                continue        # Projects, Certifications etc. are copied verbatim
            already = by_section.get(section, [])
            if any(_similar(text, t) > 0.6 for t in already):
                continue                      # a tailored bullet already covers it
            by_section.setdefault(section, []).append(text)
            used_words += len(text.split())
            filler_count += 1

    # Walk the master in document order so nothing is silently lost. Sections
    # the agent does not tailor - certifications, projects, volunteering - are
    # copied through verbatim. Dropping a section because the assembler does
    # not recognise it would quietly delete part of someone's career.
    out: list[str] = []
    current_h2 = None
    experience_h2 = None
    for line in master.splitlines():
        st = line.strip()
        if st.startswith("## "):
            current_h2 = st[3:].strip()
            if current_h2.lower().startswith("experience") or \
               current_h2.lower().startswith("relevant experience"):
                experience_h2 = current_h2
                out.append("## Experience")
            else:
                out.append(line)
            continue
        if st.startswith("### ") and current_h2 == experience_h2:
            sec = st[4:].strip()
            out.append(f"### {sec}")
            rows = by_section.get(sec, [])
            out.extend(f"- {r.lstrip('- ')}" for r in rows)
            if not rows:
                out.append("- (no bullet selected for this role)")
            continue
        if current_h2 == experience_h2 and st.startswith(("-", "*")):
            continue                      # bullets are re-emitted above, tailored
        out.append(line)

    # any tailored bullet whose section never appeared as a heading
    seen = "\n".join(out)
    for sec, rows in by_section.items():
        if sec in ("Summary", "_header"):
            continue
        if f"### {sec}" in seen or f"## {sec}" in seen:
            continue
        out.append(f"### {sec}")
        out.extend(f"- {r.lstrip('- ')}" for r in rows)
        out.append("")

    return "\n".join(out).rstrip() + "\n", orphans, filler_count


def write_package(posting, winner, branches, evidence: list[dict], master: str,
                  cfg: dict, out_root: str) -> Path:
    """Write the tailored resume and a review sheet. Returns the folder path."""
    folder = Path(out_root) / f"{_slug(posting.company)}_{_slug(posting.title)}"
    folder.mkdir(parents=True, exist_ok=True)

    bullets = [b.lstrip("- ").strip() for b in winner.draft.splitlines() if b.strip()]
    resume_md, orphans, filler = build_resume(
        master, bullets, cfg["retrieval"]["index_path"],
        cfg["retrieval"]["backend"],
        word_budget=cfg.get("resume", {}).get("word_budget", 550),
        fill_remaining=cfg.get("resume", {}).get("fill_remaining", True))
    (folder / "resume_tailored.md").write_text(resume_md)

    gaps = [r["requirement"] for r in evidence if not r["evidence"]]
    lines = [
        f"# Application package: {posting.title} — {posting.company}",
        "",
        f"Prepared {date.today().isoformat()} by JobPilot. **Status: NOT SUBMITTED.**",
        "Nothing is sent anywhere until you decide to send it.",
        "",
        "## The posting",
        f"- Location: {posting.location}",
        f"- Source: {posting.source}",
        f"- Link: {posting.url or 'n/a'}",
        "",
        "## What the agent did",
        f"- Strategy chosen: {winner.strategy}",
        f"- Requirements with resume evidence: {winner.requirements_hit}/{winner.requirements_total}",
        f"- Bullets grounded in your resume: {winner.supported_claims}/{winner.total_claims}",
    ]
    if winner.removed:
        lines.append(f"- Bullets dropped for lacking evidence: {winner.removed}")
    if filler:
        lines.append(f"- Additional bullets kept from your master resume, unedited: {filler}")
    lines += ["", "## Branches considered", "",
              "| Branch | Status | Coverage | Words | Why |", "|---|---|---|---|---|"]
    for b in branches:
        r = b.to_row()
        why = r["cut_reason"] or ("selected" if r["status"] == "winner" else "kept, not selected")
        lines.append(f"| {r['id']} | {r['status']} | {r['requirements']} | {r['words']} | {why} |")

    lines += ["", "## Gaps you should know about", ""]
    if gaps:
        lines.append("These requirements had no support in your resume, so nothing "
                     "in the draft claims them:")
        lines += [f"- {g[:150]}" for g in gaps]
    else:
        lines.append("None: every requirement had supporting evidence.")

    if orphans:
        lines += ["", "## Bullets left out of the resume", "",
                  "These could not be traced back to a section of your master resume, "
                  "so they were not written into the document:"]
        lines += [f"- {o[:150]}" for o in orphans]

    lines += ["", "## Before you send", "",
              "- [ ] Read `resume_tailored.md` line by line",
              "- [ ] Confirm every bullet is something you would say in an interview",
              "- [ ] Check the gaps above and decide whether to address them in a cover letter",
              "- [ ] Apply on the employer's own site using the link above",
              "- [ ] Record the outcome: `cli approve` or `cli reject`",
              ""]
    (folder / "REVIEW.md").write_text("\n".join(lines))
    return folder


# ------------------------------------------------------------- Word export

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""

ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""

STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr>
<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="21"/>
</w:rPr></w:rPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal">
<w:name w:val="Normal"/><w:pPr><w:spacing w:after="40"/></w:pPr></w:style>
</w:styles>"""


def _esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _para(text: str, *, size: int = 21, bold: bool = False, before: int = 0,
          after: int = 40, indent: int = 0) -> str:
    ind = f'<w:ind w:left="{indent}" w:hanging="180"/>' if indent else ""
    return (
        f'<w:p><w:pPr><w:spacing w:before="{before}" w:after="{after}"/>{ind}</w:pPr>'
        f'<w:r><w:rPr>{"<w:b/>" if bold else ""}<w:sz w:val="{size}"/>'
        f'<w:szCs w:val="{size}"/></w:rPr><w:t xml:space="preserve">{_esc(text)}</w:t>'
        f'</w:r></w:p>'
    )


def to_docx(markdown_text: str, out_path: str) -> str:
    """Convert a tailored resume to .docx using only the standard library.

    A .docx is a zip of XML parts, so writing one directly avoids a dependency
    that has to be installed and shipped. That matters twice over: the project
    stays installable when a package index is unreachable, and the deployment
    stays small enough for a free hosting tier.

    Kept as a plain function taking markdown and returning a path, so the web
    UI can expose it as a download button without duplicating any logic.
    """
    import zipfile

    body = []
    for raw in markdown_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith("# "):
            body.append(_para(line[2:].strip(), size=32, bold=True, after=20))
        elif line.startswith("## "):
            body.append(_para(line[3:].strip().upper(), size=22, bold=True,
                              before=160, after=60))
        elif line.startswith("### "):
            body.append(_para(line[4:].strip(), size=21, bold=True, before=100, after=30))
        elif line.startswith(("- ", "* ")):
            body.append(_para("\u2022  " + line[2:].strip(), indent=360, after=20))
        else:
            body.append(_para(line.strip()))

    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>' + "".join(body) +
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="864" w:right="1008" w:bottom="864" w:left="1008"/>'
        '</w:sectPr></w:body></w:document>'
    )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("word/_rels/document.xml.rels", DOC_RELS)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/document.xml", document)
    return out_path
