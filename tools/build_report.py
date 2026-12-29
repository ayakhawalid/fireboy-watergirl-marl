"""Put the report sections together into one file, in report order.

    python tools/build_report.py          -> report/report.md

Sections are read from report/sections/ in the order of SECTIONS below; tables named in TABLES are
put after the section they belong to. A section that does not exist yet becomes a "[missing]" line, so
the gaps are easy to see. Comments (<!-- ... -->) are kept: they are notes for the editors.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"

# (file in report/sections/, owner from docs/PLAN_3_WEEKS.md)
SECTIONS = [
    ("overview.md", "Aya + Mohamed"),
    ("related_work.md", "Boshra"),
    ("problem_formulation.md", "Mohamed"),
    ("methods.md", "Boshra"),
    ("training_course.md", "Mohamed"),
    ("setup", "Firas"),  # report/tables/setup_table.md
    ("E1.md", "Aya"),
    ("E2.md", "Aya"),
    ("E3.md", "Mohamed"),
    ("E4.md", "Mohamed"),
    ("E6.md", "Aya"),
    ("behaviour.md", "Aya"),
    ("discussion.md", "Aya"),
    ("limitations.md", "Boshra"),
    ("conclusion.md", "Aya"),  # next steps and the conclusion
    ("reproducibility.md", "Mohamed"),
    ("references.md", "Boshra"),
]
# Since 24 Dec the E1, E4 and E6 tables are inside their sections (short versions); report/tables/ keeps the
# full versions for reference, so only the setup section comes from a table file.
TABLES = {"setup": "setup_table.md"}


def main() -> None:
    parts = ["# Cooperative multi-agent reinforcement learning in a two-hero puzzle game", "",
             "<p style=\"text-align:center\">Boshra Dahamshi · Aya Khawaled · Firas Dakwar · Mohamed Shawki<br>"
             "Reinforcement Learning, University of Haifa · Prof. Teddy Lazebnik · December 2026</p>", "",
             "<!-- Built by `python tools/build_report.py` from report/sections/. Edit the sections, not this file. -->",
             ""]
    missing = []
    for name, owner in SECTIONS:
        path = REPORT / ("tables/" + TABLES[name] if name == "setup" else "sections/" + name)
        if path.exists():
            # figure links are written relative to report/sections/; the built file is in report/
            text = path.read_text(encoding="utf-8").strip()
            parts += [text.replace('src="../figures/', 'src="figures/').replace("](../figures/", "](figures/"), ""]
            if name in TABLES and name != "setup":
                parts += [(REPORT / "tables" / TABLES[name]).read_text(encoding="utf-8").strip(), ""]
        else:
            parts += [f"## [missing: {name.removesuffix('.md')}, owner {owner}]", ""]
            missing.append(f"{name} ({owner})")
    out = REPORT / "report.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    words = sum(len(p.split()) for p in parts)
    print(f"wrote {out.relative_to(ROOT)}: about {words:,} words (~{words / 500:.0f} pages of text, without figures)")
    if missing:
        print("missing: " + ", ".join(missing))


if __name__ == "__main__":
    main()
