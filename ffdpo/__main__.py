"""python -m ffdpo data | baseline | pairs | run | report   (see README.md)"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(prog="ffdpo", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="rebuild data/briefs.jsonl from SEC EDGAR and FRED downloads")
    d.add_argument("--raw", type=Path, required=True, help="download cache folder (finllm-qa/data/raw works)")
    for name, text in (("tune", "compare DPO settings on the validation set, one seed"),
                       ("baseline", "base model on validation and test"),
                       ("pairs", "sample the training briefs and build the preference pairs"),
                       ("run", "everything: baseline, pairs, SFT and DPO with three seeds")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--model", choices=["0.5b", "1.5b"], required=True)
    sub.add_parser("report", help="tables and figure from the saved commentaries (no GPU)")
    a = p.parse_args()

    if a.cmd == "data":
        from . import data
        data.build(a.raw)
    elif a.cmd == "report":
        from . import report
        report.report()
    else:
        from . import pipeline
        getattr(pipeline, a.cmd)(a.model)


if __name__ == "__main__":
    main()
