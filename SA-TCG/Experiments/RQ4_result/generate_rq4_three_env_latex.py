"""Build the three-environment RQ4 LaTeX table from the merged run-level CSV."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
SOURCE = HERE / "rq4_run_level_records.csv"
OUTPUT = HERE / "rq4_three_environments.tex"
ENVS = ("CartPole", "LunarLander", "BipedalWalker")
ALGS = ("Random", "SA-TCG", "SimpleGA")
GROUPS = {
    "Single-step": ("MR1.1", "MR1.2", "MR1.3"),
    "Multi-step": ("MR2", "MR3.1", "MR3.2", "MR3.3"),
    "Global": ("MR4", "MR5"),
}


def profile_for(env, mr):
    if mr not in GROUPS["Global"]:
        return "primary_common_noise"
    if env in ("CartPole", "LunarLander"):
        return "mr45_independent_transition_streams"
    return "primary_common_noise"  # Complete BipedalWalker records; repeatability run is not validated.


def raw_value(row, field):
    path = EXPERIMENTS / Path(row["source_result_path"])
    obj = json.loads(path.read_text(encoding="utf-8"))
    if field == "process_cpu_seconds":
        return (obj.get("resource_usage") or {}).get(field)
    return obj.get(field)


def metric_value(rows, metric):
    if metric == "NETP":
        return sum(float(row.get("NETP_contribution") or 0) for row in rows)
    if metric == "Process CPU (s)":
        values = []
        for row in rows:
            value = row.get("process_cpu_seconds")
            if value in (None, ""):
                value = raw_value(row, "process_cpu_seconds")
            if value in (None, ""):
                raise RuntimeError("Missing process CPU time: {}".format(row["source_result_path"]))
            values.append(float(value))
        return mean(values)
    field = "TFF_seconds" if metric == "TFF (s)" else "IFF_candidate_pairs"
    values = []
    for row in rows:
        if str(row.get("found", "")).lower() != "true":
            continue
        value = row.get(field)
        if value in (None, ""):
            value = raw_value(row, field)
        if value in (None, ""):
            raise RuntimeError("Missing {} for successful run: {}".format(field, row["source_result_path"]))
        values.append(float(value))
    return mean(values) if values else None


def display(value, metric, overall=False):
    if value is None:
        return "N/A"
    if metric == "NETP":
        return "{} ({:.2f}\\%)".format(round(value), 100 * value / 1080) if overall else str(round(value))
    if metric == "TFF (s)":
        return "{:.3f}".format(value)
    return "{:.2f}".format(value)


def render_row(metric, env_values, overall=False):
    cells = [metric]
    for env in ENVS:
        values = env_values[env]
        present = [v for v in values.values() if v is not None]
        best = (max(present) if metric == "NETP" else min(present)) if present else None
        for alg in ALGS:
            value = values[alg]
            text = display(value, metric, overall)
            if best is not None and value is not None and abs(value - best) < 1e-10:
                text = r"\textbf{" + text + "}"
            cells.append(text)
    return "& " + " & ".join(cells) + r" \\"


def main():
    records = defaultdict(list)
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["environment"] not in ENVS or row["algorithm"] not in ALGS:
                continue
            if row["record_status"] != "complete_validated":
                continue
            if row["profile"] != profile_for(row["environment"], row["MR"]):
                continue
            records[(row["environment"], row["MR"], row["algorithm"])].append(row)

    for env in ENVS:
        for mr_group in GROUPS.values():
            for mr in mr_group:
                for alg in ALGS:
                    count = len(records[(env, mr, alg)])
                    if count != 120:
                        raise RuntimeError("Expected 120 validated records for {} / {} / {} using {}, found {}".format(
                            env, mr, alg, profile_for(env, mr), count))

    group_values = defaultdict(dict)
    overall_values = {env: {} for env in ENVS}
    metrics = ("NETP", "TFF (s)", "IFF", "Process CPU (s)")
    for group, mrs in GROUPS.items():
        for env in ENVS:
            group_values[group][env] = {}
            for alg in ALGS:
                rows = [r for mr in mrs for r in records[(env, mr, alg)]]
                group_values[group][env][alg] = {m: metric_value(rows, m) for m in metrics}
    for env in ENVS:
        for alg in ALGS:
            rows = [r for mrs in GROUPS.values() for mr in mrs for r in records[(env, mr, alg)]]
            overall_values[env][alg] = {m: metric_value(rows, m) for m in metrics}

    labels = {
        "Single-step": r"\makecell[l]{Local MDP\\Single-step\\(MR1.1--MR1.3)}",
        "Multi-step": r"\makecell[l]{Local MDP\\Multi-step\\(MR2, MR3.1--MR3.3)}",
        "Global": r"\makecell[l]{Global MDP\\(MR4, MR5)}",
    }
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{RQ4 -- Comparison of Random (Rnd), \textit{SA-TCG} (SA), and SimpleGA (SGA) on four metrics in three environments}",
        r"\label{tab:rq4-three-environments}", r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.98}", r"\setlength{\tabcolsep}{1.2pt}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llrrrrrrrrr@{}}", r"\toprule",
        r"\multirow{2}{*}{\textbf{MR group}} & \multirow{2}{*}{\textbf{Metric}} &",
        r"\multicolumn{3}{c}{\textsc{CartPole}} & \multicolumn{3}{c}{\textsc{LunarLander}} & \multicolumn{3}{c}{\textsc{BipedalWalker}} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}",
        r"& & \textit{Rnd} & \textit{SA} & \textit{SGA} & \textit{Rnd} & \textit{SA} & \textit{SGA} & \textit{Rnd} & \textit{SA} & \textit{SGA} \\",
        r"\midrule",
    ]
    for group, label in labels.items():
        lines.append(r"\multirow{4}{*}{" + label + "}")
        for metric in metrics:
            lines.append(render_row(metric, {e: {a: group_values[group][e][a][metric] for a in ALGS} for e in ENVS}))
        if group != "Global":
            lines.append(r"\addlinespace[1pt]")
    lines.extend([r"\midrule", r"\multirow{4}{*}{\textbf{Overall}}"])
    for metric in metrics:
        lines.append(render_row(metric, {e: {a: overall_values[e][a][metric] for a in ALGS} for e in ENVS}, overall=(metric == "NETP")))
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", r"}", r"\vspace{1pt}", r"\parbox{\textwidth}{\scriptsize",
        r"\textit{Note:} SGA denotes SimpleGA. NETP counts successful searches; denominators are 360 for single-step, 480 for multi-step, 240 for global MDP, and 1,080 overall. TFF and IFF are averaged over successful searches only; N/A means no successful search occurred. Process CPU time is averaged over all validated runs, including unsuccessful runs. MR4/MR5 use the independent-transition-stream profile for CartPole and LunarLander; BipedalWalker uses its complete primary common-noise records because its repeatability records are unavailable or unvalidated. Interpret the BipedalWalker global-MR results accordingly. Bold marks the best value (ties included); higher NETP and lower values for the other metrics are better.",
        r"}", r"\end{table*}", "",
    ])
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUTPUT)
    print("Validated records used:", sum(len(records[(e, mr, a)]) for e in ENVS for group in GROUPS.values() for mr in group for a in ALGS))
    for env in ENVS:
        print(env, "global NETP:", [group_values["Global"][env][a]["NETP"] for a in ALGS])


if __name__ == "__main__":
    main()
