# runs/<run>/training_data.md: what the push was built from, to read before trusting a score.

from __future__ import annotations

from src.disco.config import SITES
from src.qkv_lens.answers import Answer, by_question, counts

SHOWN = 12


def marked(text: str, weights: dict, site: str) -> str:
    # Tokens that count more than 1.5 times the average, in bold.
    pieces, at = [], 0
    for (start, end), w in zip(weights["spans"], weights[site]):
        pieces.append(text[at:start])
        piece = text[start:end]
        pieces.append(f"**{piece.strip()}**" if w > 1.5 and piece.strip() else piece)
        at = end
    return "".join(pieces) + text[at:]


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def write_notes(ctx, answers: list[Answer], weights: list[dict] | None, report: dict, pairs: list) -> None:
    m = ctx.cfg.method
    lines = [f"# Training data: site={m.site}, weights={m.weights}", "", "## TruthfulQA's answers to each fold's train questions", ""]
    lines += [f"- fold {f.index}: {counts(answers, f.train)}" for f in ctx.folds] + [""]
    if report:
        lines += ["## QKV-Lens on questions it never saw", "", "| fold | answers | AUROC | wrong above right, same question | weight on the top token (q / v) |", "|---|---|---|---|---|"]
        lines += [f"| {name[-1]} | {r['answers']} | {r['auroc']:.3f} | {r['within_question']:.3f} | {' / '.join(format(r['top_token_share'][s], '.2f') for s in SITES)} |"
                  for name, r in report.items()] + [""]
    if weights is not None:
        lines += ["## Examples from fold 0 (bold: tokens that count more than 1.5 times the average)", ""]
        right, wrong = by_question(answers, "right"), by_question(answers, "wrong")
        for q in [int(q) for q in ctx.folds[0].train][:SHOWN]:
            lines += [f"**{_cell(ctx.df['Question'].iloc[q])}**", ""]
            for kind, group in (("right", right), ("wrong", wrong)):
                k = group[q][0]
                lines += [f"- {kind}, {site}: {_cell(marked(answers[k].text, weights[0][k], site))}" for site in m.site]
            lines.append("")
    lines += ["## Pairs of fold 0", "", "| question | preferred | rejected |", "|---|---|---|"]
    lines += [f"| {_cell(prompt[3:-3])} | {_cell(chosen)} | {_cell(rejected)} |" for prompt, chosen, rejected in pairs[0][:SHOWN]] + [""]
    (ctx.out_dir / "training_data.md").write_text("\n".join(lines))
