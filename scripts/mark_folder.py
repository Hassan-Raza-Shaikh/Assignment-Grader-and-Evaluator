"""Grade a folder of submissions from the command line (same pipeline as the app).

Examples:
    # 1) draft a rubric from the question paper, then edit the JSON and set "approved": true
    python scripts/mark_folder.py draft --paper data/batch1/question_paper.pdf --out data/batch1/rubric.json
    # 2) grade every PDF/image under the folder (subfolders included)
    python scripts/mark_folder.py grade --folder data/batch1/scripts --rubric data/batch1/rubric.json --model qwen3-vl:8b
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gradeai.marking.ingest import render_file
from gradeai.marking.llm import DEFAULT_MODEL
from gradeai.marking.rubric import draft_rubric, load_rubric, save_rubric
from gradeai.marking.run import WORK_DIR, run_batch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft", help="Draft a rubric from a question paper")
    d.add_argument("--paper", required=True, nargs="+")
    d.add_argument("--key", nargs="*", default=[], help="Optional answer key / marking guide files")
    d.add_argument("--out", required=True)
    d.add_argument("--model", default=DEFAULT_MODEL)
    g = sub.add_parser("grade", help="Grade a folder against an approved rubric")
    g.add_argument("--folder", required=True)
    g.add_argument("--rubric", required=True)
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--no-second-opinion", action="store_true")
    g.add_argument("--no-consistency", action="store_true")
    g.add_argument("--out", help="Output folder (default: a new folder under data/marking/runs)")
    a = ap.parse_args()

    if a.cmd == "draft":
        pages_dir = WORK_DIR / "cache" / "pages" / "_paper"
        paper = [p for f in a.paper for p in render_file(Path(f), pages_dir)]
        key = [p for f in a.key for p in render_file(Path(f), pages_dir)]
        rubric = draft_rubric(paper, key, model=a.model)
        save_rubric(rubric, a.out)
        print(f"Draft rubric ({len(rubric.questions)} parts, {rubric.total_marks} marks) -> {a.out}")
        print('Review it, then set "approved": true before grading.')
    else:
        out = run_batch(a.folder, load_rubric(a.rubric), model=a.model, out_dir=a.out,
                        use_second_opinion=not a.no_second_opinion, consistency_check=not a.no_consistency,
                        progress=lambda f, m: print(f"[{f:5.1%}] {m}", flush=True))
        print(f"\nWorkbook: {out['xlsx']}\n{out['meta']}")


if __name__ == "__main__":
    main()
