"""Put the report sections together into one file, in report order (plan task T20).

    python tools/build_report.py          -> report/report_draft.md

Sections are read from report/sections/ in the order of SECTIONS below; tables named in TABLES are
put after the section they belong to. A section that does not exist yet becomes a "[missing]" line, so
the gaps are easy to see. Comments (<!-- ... -->) are kept: they are notes for the editors.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"

# (file in report/sections/, owner from PLAN_3_WEEKS.md)
SECTIONS = [
    ("overview_draft.md", "Aya + Mohamed"),
    ("related_work_draft.md", "Boshra"),
    ("problem_formulation_draft.md", "Mohamed"),
    ("methods_draft.md", "Boshra"),
    ("training_course_draft.md", "Mohamed"),
    ("setup", "Firas"),  # report/tables/setup_table.md
    ("E1_draft.md", "Aya"),
    ("E2_draft.md", "Aya"),
    ("E3_draft.md", "Mohamed"),
    ("E6_draft.md", "Aya"),
    ("behaviour_draft.md", "Aya"),
    ("E4_draft.md", "Mohamed"),
    ("discussion_draft.md", "Aya"),
    ("limitations_draft.md", "Boshra"),
    ("reproducibility_draft.md", "Mohamed"),
]
TABLES = {"setup": "setup_table.md", "E1_draft.md": "E1_table.md", "E6_draft.md": "E6_table.md", "E4_draft.md": "E4_table.md"}


def main() -> None:
    parts = ["# Cooperative multi-agent reinforcement learning in a two-hero puzzle game (DRAFT)", "",
             "<!-- Built by `python tools/build_report.py` from report/sections/. Edit the sections, not this file. -->",
             ""]
    missing = []
    for name, owner in SECTIONS:
        path = REPORT / ("tables/" + TABLES[name] if name == "setup" else "sections/" + name)
        if path.exists():
            parts += [path.read_text(encoding="utf-8").strip(), ""]
            if name in TABLES and name != "setup":
                parts += [(REPORT / "tables" / TABLES[name]).read_text(encoding="utf-8").strip(), ""]
        else:
            parts += [f"## [missing: {name.removesuffix('_draft.md')}, owner {owner}]", ""]
            missing.append(f"{name} ({owner})")
    out = REPORT / "report_draft.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    words = sum(len(p.split()) for p in parts)
    print(f"wrote {out.relative_to(ROOT)}: about {words:,} words (~{words / 500:.0f} pages of text, without figures)")
    if missing:
        print("missing: " + ", ".join(missing))


if __name__ == "__main__":
    main()
