"""Table 5 (tab:pyrender_main) and the seed/level-0 sentences of Sec. 4.1/4.6, generated from the bootstrap summaries.

Sources (never typed by hand):
  revision/results/rev2/summary.json  seeds 0-2 (42 of the 162 level-1 views per seed), paired seed-averaged CIs
  revision/results/rev3/summary.json  level 0 (the 42 views of level 0), paired image-level CIs

Usage: python3 Code/lab/fill_seed_table.py [--level0] [--apply main.tex]
  without --apply: prints the table and the snippets; with --apply: replaces the tab:pyrender_main float and the
  marked sentences in the given tex file(s).
"""
import os
import argparse
import json
import os.path as osp
import re

ROOT = os.environ.get("PRISMA_PAPER", ".")  # results/ and main.tex are resolved relative to this
DS = ["lmo", "tless", "tudl", "icbin", "itodd", "ycbv"]
HEAD = ["LM-O", "T-LESS", "TUD-L", "IC-BIN", "ITODD", "YCB-V"]
ROWS = [("sam6d", "SAM6D (re-run)", None),
        ("mpg", "MPG", "mpg - sam6d"),
        ("mpg_sg", "MPG+SG", "mpg_sg - mpg"),
        ("full", "MPG+SG+CW", "full - mpg_sg")]


LETTER = {"sam6d": "SAM6D", "mpg": "MPG", "mpg_sg": "MPG+SG", "full": "full model"}
LSTEP = {"mpg - sam6d": "SAM6D$\\to$MPG", "mpg_sg - mpg": "MPG$\\to$MPG+SG", "full - mpg_sg": "MPG+SG$\\to$full"}


def load(p):
    with open(osp.join(ROOT, p)) as f:
        return json.load(f)


def sgn(x):
    s = f"{x:+.2f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def ci_txt(diff, ci):
    """+1.16 [+0.90, +1.50] in text math."""
    f = lambda v: f"{v:+.2f}".replace("-", "-")
    return f"${f(diff)}$ [${f(ci[0])}$, ${f(ci[1])}$]"


def ci_cell(diff, ci):
    f = lambda v: f"{v:+.2f}"
    return f"${f(diff)}$ {{\\scriptsize[${f(ci[0])}$, ${f(ci[1])}$]}}"


def build(level0):
    s2, s3 = load(os.environ.get("PRISMA_RESULTS", "results") + "/rev2/summary.json"), load(os.environ.get("PRISMA_RESULTS", "results") + "/rev3/summary.json")
    # cross-checks against the values quoted by the caller (summary.txt)
    m = lambda e: (round(e["diff"], 2), round(e["ci95"][0], 2), round(e["ci95"][1], 2))
    assert m(s3["paired_diff"]["full - sam6d"]["mean6"]) == (1.58, 1.26, 1.95), m(s3["paired_diff"]["full - sam6d"]["mean6"])
    assert m(s2["paired_diff"]["full - sam6d"]["mean"]) == (1.16, 0.90, 1.50)
    assert m(s2["paired_diff"]["mpg_sg - mpg"]["mean"]) == (-0.03, -0.17, 0.21)
    for v in s3["ap"]:
        for d in DS:
            e = s3["ap"][v].get(d)
            if isinstance(e, dict) and "ap_eval_bop_ap" in e:
                assert abs(e["ap"] - e["ap_eval_bop_ap"]) < 1e-3, (v, d)  # summary MISMATCH lines: <2e-5 AP points
    for v, *_ in ROWS:
        assert s2["ap"][v]["mean"]["seeds"] == [0, 1, 2], v

    lines = []
    if level0:
        lines.append("\\multicolumn{9}{l}{\\emph{The 42 views of level 0}} \\\\")
        for v, name, pair in ROWS:
            a = s3["ap"][v]
            cells = [f"{a[d]['ap']:.1f}" for d in DS] + [f"{a['mean6']['ap']:.1f}"]
            delta = "--" if pair is None else ci_cell(s3["paired_diff"][pair]["mean6"]["diff"], s3["paired_diff"][pair]["mean6"]["ci95"])
            lines.append(f"{name} & " + " & ".join(cells) + f" & {delta} \\\\")
        e = s3["paired_diff"]["full - sam6d"]["mean6"]
        lines.append("Full $-$ SAM6D & \\multicolumn{7}{c}{} & " + ci_cell(e["diff"], e["ci95"]) + " \\\\")
        lines.append("\\midrule")
        lines.append("\\multicolumn{9}{l}{\\emph{Three random sets of 42 of the 162 views of level 1 (mean $\\pm$ std)}} \\\\")
    for v, name, pair in ROWS:
        a = s2["ap"][v]
        cells = [f"${a[d]['mean']:.1f}_{{\\pm {a[d]['std']:.1f}}}$" for d in DS + ["mean"]]
        delta = "--" if pair is None else ci_cell(s2["paired_diff"][pair]["mean"]["diff"], s2["paired_diff"][pair]["mean"]["ci95"])
        lines.append(f"{name} & " + " & ".join(cells) + f" & {delta} \\\\")
    lines.append("\\midrule")
    e = s2["paired_diff"]["full - sam6d"]["mean"]
    lines.append("Full $-$ SAM6D & \\multicolumn{7}{c}{} & " + ci_cell(e["diff"], e["ci95"]) + " \\\\")

    l0_cap = ("" if not level0 else
              " The upper block uses the 42 views of level 0, as in \\Cref{tab:controls}; its Ours-MPG+SG+CW row is the pooled ViT-L row of \\Cref{tab:controls}, whose Mean (43.1) also includes HB.")
    caption = ("\\caption{\\rev{SAM6D and our variants under the Pyrender-template protocol "
               + ("with the 42 views of level 0 and " if level0 else "")
               + "with three random sets of 42 of the 162 views of level 1 (RTX 5090): AP in percent, mean$_{\\pm\\text{std}}$ over the seeds, on the six locally scored datasets (Mean over these six). "
               "SAM6D (re-run): SAM6D's grid prompts with our scoring."
               + l0_cap +
               " $\\Delta$: paired difference in Mean to the preceding row (last row: full model minus SAM6D), averaged over the seeds, with its 95\\% image-level bootstrap interval (1000 resamples; the seeds are averaged on the same resampled images).}}")
    head = ("Method & " + " & ".join(HEAD) + " & Mean & "
            "$\\Delta$ [95\\% CI] \\\\")
    table = "\n".join([
        "\\begin{table}[t]", "\\centering", caption, "\\label{tab:pyrender_main}",
        "\\setlength{\\tabcolsep}{1.5pt}", "\\footnotesize",
        "\\begin{tabular}{lcccccccc}", "\\toprule", head, "\\midrule", *lines, "\\bottomrule",
        "\\end{tabular}", "\\end{table}"])

    d2 = s2["paired_diff"]
    d3 = s3["paired_diff"]
    snip = {
        "S41": ("\\rev{Under the Pyrender-template protocol of Sec.~\\ref{sec:controls}, the full model gains "
                f"{ci_txt(d3['full - sam6d']['mean6']['diff'], d3['full - sam6d']['mean6']['ci95'])} AP over our SAM6D re-run on the six locally scored datasets with the level-0 views and "
                f"{ci_txt(d2['full - sam6d']['mean']['diff'], d2['full - sam6d']['mean']['ci95'])} over three random view sets.}}"),
        "S46": ("\\rev{Over the seeds, the steps change Mean AP by "
                f"{ci_txt(d2['mpg - sam6d']['mean']['diff'], d2['mpg - sam6d']['mean']['ci95'])} (MPG), "
                f"{ci_txt(d2['mpg_sg - mpg']['mean']['diff'], d2['mpg_sg - mpg']['mean']['ci95'])} (SG, a speed component), and "
                f"{ci_txt(d2['full - mpg_sg']['mean']['diff'], d2['full - mpg_sg']['mean']['ci95'])} (CW), in total "
                f"{ci_txt(d2['full - sam6d']['mean']['diff'], d2['full - sam6d']['mean']['ci95'])} over SAM6D.}}"),
        "SEEDS_MEANS": ", ".join(LETTER[v] + f" ${s2['ap'][v]['mean']['mean']:.1f} \\pm {s2['ap'][v]['mean']['std']:.1f}$" for v, *_ in ROWS),
        "STEPS_LETTER": "; ".join(f"{LSTEP[p]} {ci_txt(d2[p]['mean']['diff'], d2[p]['mean']['ci95'])}" for p in ["mpg - sam6d", "mpg_sg - mpg", "full - mpg_sg"]),
        "FULL_SAM6D_SEEDS": ci_txt(d2['full - sam6d']['mean']['diff'], d2['full - sam6d']['mean']['ci95']),
    }
    return table, snip


def apply(path, table):
    with open(path) as f:
        tex = f.read()
    pat = re.compile(r"\\begin\{table\}\[t\]\n\\centering\n\\caption\{\\rev\{SAM6D and our variants under the Pyrender.*?\\end\{table\}", re.S)
    assert len(pat.findall(tex)) == 1, path
    tex = pat.sub(lambda _: table, tex)
    with open(path, "w") as f:
        f.write(tex)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--level0", action="store_true")
    ap.add_argument("--apply", nargs="*", default=[])
    a = ap.parse_args()
    table, snip = build(a.level0)
    print(table)
    for k, v in snip.items():
        print(f"\n[{k}]\n{v}")
    for p in a.apply:
        apply(osp.join(ROOT, p), table)
        print("applied", p)
