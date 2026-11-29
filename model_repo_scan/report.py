from typing import List, Tuple

from model_repo_scan.rules import Finding


def render(label: str, findings: List[Finding]) -> Tuple[str, int]:
    out: List[str] = ["source: " + label]
    problems = 0
    info = 0
    for item in findings:
        shown = ("info " if item.info else "") + item.rule
        out.append("%s: %s: %s" % (item.where, shown, item.detail))
        if item.info:
            info += 1
        else:
            problems += 1
    out.append("summary: %d findings, %d info" % (problems, info))
    return "\n".join(out) + "\n", 1 if problems else 0
