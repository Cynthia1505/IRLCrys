"""Summarize realized calls and paired joint matches for the pilot budgets."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def index(path, method=None, expected=50):
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if method is None or r["method"] == method]
    records = {(row["target_id"],row["sample_id"]):row for row in rows}
    if len(rows) != expected or len(records) != expected:
        raise ValueError(f"Expected {expected} unique candidate records in {path}")
    return records


def main(root):
    protocol = json.loads((root/"protocol.json").read_text())
    attempts = protocol["attempts_per_arm"]
    raw = index(root/"raw.csv", expected=attempts)
    caps = protocol["caps"]
    report, scores = {}, {}
    raw_scores = index(root/"scores/candidates.csv","Raw LLM",expected=attempts)
    if raw_scores.keys() != raw.keys():
        raise ValueError("Raw scores differ from the shared cohort")
    scores["raw"] = {k:raw_scores[k]["Complex"] for k in raw}
    raw_report = dict(attempts=attempts,joint_hits=sum(s=="True" for s in scores["raw"].values()),
                      joint_unknown=sum(s=="" for s in scores["raw"].values()))
    reference = None
    for cap in caps:
        folder = root/f"cap-{cap}"
        run = json.loads((folder/"run.json").read_text())
        correction = dict(run["correction"])
        if correction.pop("max_interventions") != cap:
            raise ValueError(f"Wrong call cap in {folder}")
        config = (run["source_csv"], run["checkpoint"], run["mode"], run["seed"],
                  run["steps"], run["step_lr"], correction)
        if run["steps"] != protocol["steps"] or correction["check_steps"] != protocol["checks"]:
            raise ValueError(f"Unexpected diffusion or check schedule in {folder}")
        if reference is not None and config != reference:
            raise ValueError(f"Inconsistent run policy in {folder}")
        reference = config
        outcomes = index(folder/"results.csv", expected=attempts)
        scored = index(root/"scores/candidates.csv",f"Cap {cap}", expected=attempts)
        if not raw.keys() == outcomes.keys() == scored.keys():
            raise ValueError(f"Mismatched candidate keys for cap {cap}")
        calls = [int(outcomes[k]["llm_calls"]) for k in raw]
        if any(not 0 <= n <= cap for n in calls):
            raise ValueError(f"Call budget exceeded for cap {cap}")
        scores[cap] = {k:scored[k]["Complex"] for k in raw}
        report[cap] = dict(attempts=attempts,mean_llm_calls=mean(calls),
                           call_count_histogram={n:calls.count(n) for n in range(cap+1)},
                           candidates_using_7_to_9_calls=sum(n>=7 for n in calls),
                           joint_hits=sum(s=="True" for s in scores[cap].values()),
                           joint_unknown=sum(s=="" for s in scores[cap].values()))
    def contrast(lower, upper):
        pairs = [(scores[lower][k],scores[upper][k]) for k in raw]
        return dict(rescued=pairs.count(("False","True")),lost=pairs.count(("True","False")),
                    retained=pairs.count(("True","True")),neither=pairs.count(("False","False")),
                    unresolved=sum("" in pair for pair in pairs),
                    net_confirmed_hits=sum(int(b == "True")-int(a == "True") for a,b in pairs))

    result = dict(raw_baseline=raw_report,arms=report)
    if not protocol["pilot_only"]:
        diffusion = index(root/"scores/candidates.csv","REcrysllmgen",expected=attempts)
        if diffusion.keys() != raw.keys():
            raise ValueError("Diffusion scores differ from the shared cohort")
        scores["diffusion"] = {k:diffusion[k]["Complex"] for k in raw}
        result["diffusion_baseline"] = dict(
            method="REcrysllmgen",attempts=attempts,mean_llm_calls=0,
            joint_hits=sum(s=="True" for s in scores["diffusion"].values()),
            joint_unknown=sum(s=="" for s in scores["diffusion"].values()))
        result["diffusion_vs_raw"] = contrast("raw","diffusion")
    for i, upper in enumerate(caps):
        result[f"cap_{upper}_vs_raw"] = contrast("raw",upper)
        if "diffusion" in scores:
            result[f"cap_{upper}_vs_diffusion"] = contrast("diffusion",upper)
        for lower in caps[:i]:
            result[f"cap_{upper}_vs_cap_{lower}"] = contrast(lower,upper)
    summary = root/"summary.json"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(json.dumps(result,indent=2)+"\n")
    temporary.replace(summary)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
