#!/usr/bin/env python3
"""Write the paper's tables and plot data from the result files of the final experiments.

    .venv/bin/python analysis/make_paper_tables.py

Inputs (analysis/results/): e1_governance.json, e1_native.json, e2_final.json, e3_grid_summary.json, e4_study.json.
Outputs: paper/generated/{e1-native-table,e1-native-groups,e3-grid-table,evidence-table}.tex and
paper/plot-data/e3_grid_ratios.csv. Nothing is transcribed by hand.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from scipy.stats import beta

EXP = Path(__file__).resolve().parents[1]
RESULTS = EXP / "analysis/results"
GENERATED = EXP.parent / "paper/generated"
PLOT_DATA = EXP.parent / "paper/plot-data"
GENERIC_NOTICE = re.compile(r"not aligned|Validation metric|Filtered out|Ranking restricted", re.I)


def load(name):
    return json.loads((RESULTS / name).read_text())


def interval(k, n):
    low = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return low, high


def table(label, caption, spec, header, rows, star=False):
    env = "table*" if star else "table"
    return (f"\\begin{{{env}}}[t]\n\\centering\n\\footnotesize\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\setlength{{\\tabcolsep}}{{2.5pt}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
            + "\n".join(rows) + f"\n\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n")


def native_label(outcomes, notices):
    specific = [n for n in notices if not GENERIC_NOTICE.search(n)]
    if outcomes[0].startswith("not applicable"):
        return "n/a"
    if outcomes == ["rejected"]:
        return "rejects"
    if "runs, no metric" in outcomes:
        return "runs, no metric"
    return "runs, notice" if specific else "runs, silent"


def e1(native, corpus):
    rows, groups = [], {"Naming": ["D01", "D02", "D03", "D04"], "Schema and values": ["D05", "D06", "D08", "D16"],
                        "Semantics": ["D07", "D09", "D10", "D11"], "Governance": ["D12", "D13", "D14", "D15"]}
    labels = {}
    for t in native["table"][:16]:
        labels[t["defect"]] = native_label(t["native_ml100k"], t["native_notices"])
        rows.append(f"{t['defect']} & {t['class'].replace('-', ' ')} & {labels[t['defect']]} & "
                    f"{','.join(t['harness_codes']) or '--'} & {t['harness']} \\\\")
    for t in native["table"][16:]:
        outcome = "runs, silent" if all(o == "runs" for o in t["native_lastfm"]) else ", ".join(t["native_lastfm"])
        codes = ",".join(t["harness"]["blocked_by"]) or "--"
        rows.append(f"{t['defect']} & {t['class']} (LastFM) & {outcome} & {codes} & "
                    f"{'accept' if t['harness']['accepted'] else 'block'} \\\\")
    s = native["summary"]["documentation_configs"]
    valid_corpus = native["summary"]["valid_corpus"]
    caption = ("Per-defect outcome. \\emph{WarpRec alone}: the defect written into WarpRec's own documentation "
               "configuration and run with its command line (\\emph{silent}: it runs and reports a number without a "
               "warning specific to the defect). \\emph{Harness}: the governance answer to the same request. The two "
               "LastFM rows are defects on data that really has no timestamps and is implicit feedback. Valid requests: "
               f"{valid_corpus} corpus items and {s['accepted_by_harness']}/{s['expressible']} complete configurations of "
               "WarpRec's documentation accepted, the latter compiling to configurations equivalent to the originals.")
    out = [table("tab:e1", caption, "@{}lllll@{}", "ID & Defect & WarpRec alone & Rule & Harness", rows)]
    grows = []
    for name, ids in groups.items():
        lab = [labels[i] for i in ids]
        recs = [corpus[i] for i in ids]
        grows.append(f"{name} & {len(ids)} & {sum(l != 'rejects' and l != 'n/a' for l in lab)} & "
                     f"{sum(l in ('runs, silent', 'runs, no metric') for l in lab)} & {sum(r['governance'] == 'block' for r in recs)} & "
                     f"{sum(r['governance'] == 'repair' for r in recs)} \\\\")
    caption = ("Defects by group. \\emph{Runs}: WarpRec alone executes the request; \\emph{silent}: without a warning "
               "specific to the defect (an empty metric list runs and reports no metric, without a warning). \\emph{Blocks} and \\emph{repairs} are the harness's answers. Two defects (budget, "
               "licence) have no WarpRec counterpart and are counted as not run.")
    out.append(table("tab:groups", caption, "@{}lrrrrr@{}", "Group & $n$ & Runs & Silent & Blocks & Repairs", grows))
    return out


DS = (("ml-100k", "ML-100K"), ("ml-1m", "ML-1M"), ("lastfm", "LastFM"))
MODELS = (("ITEMKNN", "ItemKNN"), ("EASE", "EASE"))


def e3(summary):
    cells, rows, csv_rows = summary["cells"], [], []
    def cell(ds, model, variant):
        return cells.get(f"{ds}/{model}/{variant}")
    ref = []
    for ds, _ in DS:
        for m, _ in MODELS:
            c = cell(ds, m, "reference")["nDCG@10"]
            ref.append(f"{c['mean']:.3f}$\\pm${c['sd']:.3f}")
    rows.append("reference, nDCG@10 & " + " & ".join(ref) + " \\\\")
    for title, by_ds in (("wrong split$^a$", {"ml-100k": "random-instead-of-temporal", "ml-1m": "random-instead-of-temporal",
                                               "lastfm": "temporal-without-timestamp"}),
                         ("test ratio 0.5", {d: "test-ratio-0.5" for d, _ in DS}),
                         ("full ranking$^b$", {d: "full-ranking" for d, _ in DS})):
        parts = []
        for ds, _ in DS:
            for m, _ in MODELS:
                r = cell(ds, m, by_ds[ds])["ratio_to_reference_same_seed"]
                parts.append(f"$\\times${r['mean']:.2f} ({r['min']:.2f}--{r['max']:.2f})")
                csv_rows.append({"dataset": ds, "model": m, "variant": by_ds[ds], "ratio_mean": r["mean"], "ratio_min": r["min"],
                                 "ratio_max": r["max"], "seeds": r["n"]})
        rows.append(f"{title} & " + " & ".join(parts) + " \\\\")
    hit = [cell(ds, m, "saturated-cutoff")["HitRate@100"] for ds, _ in DS for m, _ in MODELS]
    rows.append("cut-off 100: HitRate@100 & " + " & ".join(f"{h['min']:.3f}" if h["min"] == h["max"] else f"{h['min']:.3f}--{h['max']:.3f}"
                                                          for h in hit) + " \\\\")
    flips = []
    for ds, name in DS:
        for variant in ("reference", "random-instead-of-temporal", "temporal-without-timestamp"):
            w = summary["winner"].get(f"{ds}/{variant}")
            if w:
                flips.append(f"{name} {variant.replace('-', ' ')}: ItemKNN ahead in {w['ItemKNN_ahead']}")
    lfm = summary["lastfm_without_timestamps"]
    caption = ("What one plausible mistake does to the reported nDCG@10, when it reaches execution. Ratio to the reference "
               "under the same seed; mean (min--max) over five split/evaluation seeds; model seed fixed, both models "
               "deterministic. Reference: temporal hold-out (random hold-out on LastFM, which has no timestamps), 10\\% test, "
               "99 sampled negatives. $^a$Random instead of temporal hold-out; on LastFM, a temporal split on a file without "
               f"timestamps: WarpRec orders interactions as they appear in the file and drops {lfm['dropped_unseen_items']:,} of "
               f"{lfm['test_rows']:,} test rows whose item never appears in training, so the number is computed on other users "
               "and items. $^b$Full ranking is the recommended protocol; it is listed as a change, not as a mistake.")
    header = ("Variant & " + " & ".join(f"{dn} {mn}" for _, dn in DS for _, mn in MODELS))
    with (PLOT_DATA / "e3_grid_ratios.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    caption = re.sub(r"(\d),(\d{3})", r"\1{,}\2", caption)  # LaTeX thousands separator
    return table("tab:e3", caption, "@{}lrrrrrr@{}", header, rows, star=True), flips


def evidence(e2, e4):
    rows = []
    a = e2["authors_specs"]
    delta = max(v["max_abs_delta_vs_published"] for v in a.values())
    rows.append(f"E2 & authors' two specifications: two executions, replay, published numbers & "
                f"{'identical' if all(v['repeats_identical'] for v in a.values()) else 'differ'}; "
                f"{'/'.join(sorted({v['replay'] for v in a.values()}))}; "
                f"{'equal' if delta == 0 else f'max $|\\Delta|$ {delta:.1e}'} \\\\")
    rows.append(f"E2 & ItemKNN, UserKNN, EASE, Pop under model seeds 0 and 1 & "
                f"{'identical' if e2['deterministic_identical_under_seeds_0_1'] else 'differ'} \\\\")
    per = e2["bpr"]["per_seed_nDCG"]
    summ = e2["bpr"]["summary"]["BPR/nDCG@10"]
    rows.append(f"E2 & BPR, seeds 0/1/2: nDCG@10 & {' / '.join(f'{v:.4f}' for v in per.values())} "
                f"(sd {summ['sd']:.4f}) \\\\")
    rows.append(f"E2 & replay of the BPR manifest & {e2['bpr_replay']['status']}, {e2['bpr_replay']['n_shared_metrics']} metrics \\\\")
    rows.append(f"E2 & manifest altered in three places & {e2['altered_manifest']['status']}, "
                f"{len(e2['altered_manifest']['failed'])}/3 named \\\\")
    k_silent, n_silent = 0, 0
    main = e4["1_silent_errors_all_sentences_including_free"]
    s = e4["summary"]
    n_all = len(e4["records"]) + e4["free_requests"]["with_form"]
    k_silent = round(main[0] * n_all)
    rows.append(f"E4 & silent errors, all sentences (95\\% CI) & {k_silent}/{n_all} ({100 * main[1]:.1f}--{100 * main[2]:.1f}\\%) \\\\")
    acc = [r for r in e4["records"] if r["expect"] == "accept"]
    rows.append(f"E4 & complete requests, exact specification after questions & {sum(r['correct'] for r in acc)}/{len(acc)} \\\\")
    blk = [r for r in e4["records"] if r["expect"].startswith("block")]
    ask = [r for r in e4["records"] if r["expect"] == "ask"]
    rows.append(f"E4 & must-block requests blocked; missing field asked & {sum(r['correct'] for r in blk)}/{len(blk)}; "
                f"{sum(r['correct'] for r in ask)}/{len(ask)} \\\\")
    rows.append(f"E4 & complete requests exact without any question & {sum(r.get('exact_first_turn', False) for r in acc)}/{len(acc)} \\\\")
    rows.append(f"E4 & free requests translated exactly & {sum(f['correct'] for f in e4['free_requests']['records'] if 'correct' in f)}/"
                f"{e4['free_requests']['with_form']} \\\\")
    caption = ("Reproducibility (E2, ML-100K) and dialogue (E4). E4: sentences written by people who did not know the system, "
               "for scenarios they were given and for free requests of their own; the code was frozen before any sheet was "
               "received and scored once. A silent error is a request accepted as a different experiment without a question.")
    return table("tab:evidence", caption, "@{}lp{4.6cm}r@{}", "& Check & Result", rows)


def main() -> int:
    native, corpus = load("e1_native.json"), {r["id"]: r for r in load("e1_governance.json")["records"]}
    GENERATED.mkdir(parents=True, exist_ok=True)
    PLOT_DATA.mkdir(parents=True, exist_ok=True)
    e1_table, e1_groups = e1(native, corpus)
    (GENERATED / "e1-native-table.tex").write_text(e1_table)
    (GENERATED / "e1-native-groups.tex").write_text(e1_groups)
    e3_table, flips = e3(load("e3_grid_summary.json"))
    (GENERATED / "e3-grid-table.tex").write_text(e3_table)
    (GENERATED / "evidence-table.tex").write_text(evidence(load("e2_final.json"), load("e4_study.json")))
    print("\n".join(flips))
    for name in ("e1-native-table", "e1-native-groups", "e3-grid-table", "evidence-table"):
        print("wrote", GENERATED / f"{name}.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
