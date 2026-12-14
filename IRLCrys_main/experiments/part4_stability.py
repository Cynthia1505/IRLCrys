"""Relax the frozen joint-hit cohort and evaluate a fixed CHGNet reference hull."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from ase.constraints import ExpCellFilter
from ase.optimize import FIRE
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from chgnet.model.dynamics import CHGNetCalculator
from pymatgen.core import Composition
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from crystal import parse_cif, read_rows, write_rows
from part4_library_novelty import SPACEGROUP_TOLERANCE, load_candidates
from study_properties import chgnet, total_energy, valid_cell

FMAX = 0.05
MAX_STEPS = 300
SPLITS = ("train", "val", "test")
HULL_THRESHOLDS = (.01, .025, .05, .10)


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text())


def get_structure(cif):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        structure = parse_cif(cif)
    valid_cell(structure)
    return structure


def spacegroup(structure):
    try:
        return int(SpacegroupAnalyzer(structure, **SPACEGROUP_TOLERANCE).get_space_group_number())
    except (ValueError, RuntimeError, TypeError):
        return None


def finite(x):
    result = float(x)
    if not math.isfinite(result):
        raise ValueError("Nonfinite CHGNet energy or force")
    return result


@lru_cache(maxsize=1)
def calculator():
    return CHGNetCalculator(model=chgnet(), use_device="cpu", on_isolated_atoms="error")


def relax_one(job):
    path, candidate = job
    if path.is_file():
        return load_json(path)["status"]
    start = perf_counter()
    result = dict(group=candidate["group"], target_id=candidate["target_id"], sample_id=candidate["sample_id"],
                  status="error", error="", steps=None, initial_energy_per_atom=None,
                  final_energy_per_atom=None, max_atomic_force=None, max_generalized_force=None,
                  initial_spacegroup=None, final_spacegroup=None, final_cif="")
    try:
        original = get_structure(candidate["refined_cif"])
        result["initial_spacegroup"] = spacegroup(original)
        atoms = AseAtomsAdaptor.get_atoms(original)
        atoms.calc = calculator()
        result["initial_energy_per_atom"] = finite(atoms.get_potential_energy()/len(atoms))
        filtered = ExpCellFilter(atoms)
        optimizer = FIRE(filtered, logfile=None)

        def check_cell():
            valid_cell(AseAtomsAdaptor.get_structure(atoms))

        optimizer.attach(check_cell, interval=1)
        converged = optimizer.run(fmax=FMAX, steps=MAX_STEPS)
        final = AseAtomsAdaptor.get_structure(atoms)
        valid_cell(final)
        if original.composition != final.composition:
            raise ValueError("Relaxation changed the elemental counts")
        result.update(status="converged" if converged else "step_limit", steps=optimizer.nsteps,
                      final_energy_per_atom=finite(atoms.get_potential_energy()/len(atoms)),
                      max_atomic_force=finite(np.linalg.norm(atoms.get_forces(),axis=1).max()),
                      max_generalized_force=finite(np.linalg.norm(filtered.get_forces(),axis=1).max()),
                      final_spacegroup=spacegroup(final), final_cif=final.to(fmt="cif"))
    except (ValueError, RuntimeError, TypeError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    result["seconds"] = perf_counter()-start
    save(path,result)
    return result["status"]


def cohort_records(args):
    rows = [dict(group=group,target_id=raw["target_id"],sample_id=raw["sample_id"],
                 conditions_json=raw["conditions_json"],refined_cif=raw["refined_cif"])
            for group,raw,score in load_candidates(args.part1) if score["Complex"]=="True"]
    if len(rows)!=376 or any(not row["refined_cif"] for row in rows):
        raise ValueError("Expected the 376 frozen joint hits with final CIFs")
    return rows


def relax(args):
    cohort = cohort_records(args)
    dest = args.output / "candidate-relaxation"
    dest.mkdir(parents=True, exist_ok=True)
    write_rows(args.output/"cohort.csv",cohort,cohort[0].keys())
    jobs = [(dest/f"{row['target_id']}.json",row) for row in cohort]
    status = Counter()
    print(f"Relaxing {len(jobs)} candidates with FIRE + ExpCellFilter, fmax={FMAX}, steps={MAX_STEPS}",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,state in enumerate(pool.map(relax_one,jobs,chunksize=1),1):
            status[state]+=1
            if n % 20 == 0 or n == len(jobs):
                print(f"Relaxation {n}/{len(jobs)}: {dict(status)}",flush=True)


def reference_one(row):
    result = dict(split=row["split"],material_id=row["material_id"],formula="",energy_per_atom=None,error="")
    try:
        structure = get_structure(row["cif"])
        result["formula"] = structure.composition.formula
        expected = set(Composition(row["pretty_formula"]).get_el_amt_dict())
        if set(structure.composition.get_el_amt_dict()) != expected:
            raise ValueError("Reference CIF elements disagree with the MP-20 label")
        result["energy_per_atom"] = finite(total_energy(structure))
    except (ValueError, RuntimeError, TypeError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def references(args):
    allowed = set()
    from itertools import combinations

    for row in cohort_records(args):
        elements = sorted(get_structure(row["refined_cif"]).composition.get_el_amt_dict())
        for size in range(1,len(elements)+1):
            allowed.update(combinations(elements,size))
    selected = []
    for split in SPLITS:
        path = args.mp20/f"{split}.csv"
        for row in read_rows(path,required=("material_id","pretty_formula","cif")):
            elements = tuple(sorted(Composition(row["pretty_formula"]).get_el_amt_dict()))
            if elements in allowed:
                selected.append(dict(split=split,**row))
    print(f"Reference single points: {len(selected)} MP-20 CIFs across {len(allowed)} eligible element sets",flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,result in enumerate(pool.map(reference_one,selected,chunksize=32),1):
            results.append(result)
            if n%500==0 or n==len(selected):
                print(f"Reference energies {n}/{len(selected)}",flush=True)
    write_rows(args.output/"reference-energies.csv",results,results[0].keys())


def energy_hull(entries, elements):
    """Build a fixed MP-20 hull for a system with elemental and full-system references."""
    refs = [entry for system, phases in entries.items() if system <= elements for entry in phases]
    missing = sorted(element for element in elements if not entries.get(frozenset((element,))))
    status = "covered"
    if missing:
        status = "missing_elemental_references"
    elif not entries.get(elements):
        status = "missing_full_system_reference"
    diagram = PhaseDiagram(refs) if status == "covered" else None
    return diagram, status, len(refs), " ".join(missing)


def relaxed_properties(payload):
    from evaluate_study import METRICS, TIERS, cumulative, independent_score

    name, cif, conditions = payload
    _, flags, values, _ = independent_score(cif,conditions,True)
    row = {f"post_{label}_hit":hit for label,hit in zip(METRICS,flags)}
    row.update({f"post_{tier}_hit":hit for tier,hit in zip(TIERS,cumulative(flags))})
    row.update({f"post_{key}":values.get(key) for key in ("formation_energy_per_atom","band_gap")})
    return name,row


def report(args):
    from collections import Counter
    from importlib.metadata import version

    cohort = cohort_records(args)
    available = read_rows(args.output/"reference-energies.csv",
                          required=("split","material_id","formula","energy_per_atom","error"))
    entries = defaultdict(list)
    for row in available:
        if row["energy_per_atom"]:
            composition = Composition(row["formula"])
            entry = PDEntry(composition,float(row["energy_per_atom"])*composition.num_atoms,name=row["material_id"])
            entries[frozenset(composition.get_el_amt_dict())].append(entry)
    print(f"Building fixed hulls from {sum(map(len,entries.values()))}/{len(available)} reference energies",flush=True)

    results, jobs = [], []
    diagrams = {}
    for candidate in cohort:
        name = candidate["target_id"]
        row = load_json(args.output/"candidate-relaxation"/f"{name}.json")
        original = get_structure(candidate["refined_cif"])
        elements = frozenset(original.composition.get_el_amt_dict())
        if elements not in diagrams:
            diagrams[elements] = energy_hull(entries,elements)
        diagram, hull_status, n_refs, missing = diagrams[elements]
        stable = row["status"] == "converged"
        final_cif = row.pop("final_cif")
        if stable:
            jobs.append((name,final_cif,json.loads(candidate["conditions_json"])))
        row.update(chemical_system="-".join(sorted(elements)),hull_coverage=hull_status,
                   hull_reference_phases=n_refs,missing_elemental_references=missing,
                   initial_signed_hull_gap=None,final_signed_hull_gap=None,
                   initial_energy_above_hull=None,final_energy_above_hull=None,
                   symmetry_changed=(row["initial_spacegroup"] != row["final_spacegroup"]
                                     if stable and None not in (row["initial_spacegroup"],row["final_spacegroup"])
                                     else None))
        if diagram:
            for stage in ("initial","final"):
                energy = row[f"{stage}_energy_per_atom"]
                if energy is None or (stage=="final" and not stable):
                    continue
                entry = PDEntry(original.composition,energy*len(original),name=name)
                _, gap = diagram.get_decomp_and_e_above_hull(entry,allow_negative=True,check_stable=False)
                row[f"{stage}_signed_hull_gap"] = float(gap)
                row[f"{stage}_energy_above_hull"] = max(0.,float(gap))
        results.append(row)
    print(f"Rescoring the four target conditions for {len(jobs)} converged structures",flush=True)
    post = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,(name,flags) in enumerate(pool.map(relaxed_properties,jobs,chunksize=4),1):
            post[name] = flags
            if n%50==0 or n==len(jobs):
                print(f"Post-relaxation scoring {n}/{len(jobs)}",flush=True)
    fields = sorted({field for row in post.values() for field in row})
    for row in results:
        row.update({field:post.get(row["target_id"],{}).get(field) for field in fields})

    converged = [row for row in results if row["status"]=="converged"]
    covered = [row for row in converged if row["final_energy_above_hull"] is not None]
    threshold_rows = []
    for limit in HULL_THRESHOLDS:
        for tag in ("initial","final"):
            count = sum(row[f"{tag}_energy_above_hull"] <= limit for row in covered)
            threshold_rows.append(dict(phase=tag,threshold_ev_per_atom=limit,count=count,
                                       paired_assessable=len(covered),rate=count/len(covered) if covered else None))
    gap_values = [row["final_signed_hull_gap"] for row in covered]
    post_joint_counts = Counter(str(row.get("post_Complex_hit")) for row in converged)
    symmetry_observed = [row for row in converged if row["symmetry_changed"] is not None]
    summary = dict(cohort_size=len(results),relaxation_status=Counter(row["status"] for row in results),
                   hull_coverage=Counter(row["hull_coverage"] for row in results),
                   converged_hull_coverage=Counter(row["hull_coverage"] for row in converged),
                   paired_hull_assessable=len(covered),reference_energy_rows=len(available),
                   reference_energy_successes=sum(map(len,entries.values())),
                   converged_post_joint_match=post_joint_counts,
                   converged_spacegroup_changed=sum(row["symmetry_changed"] for row in symmetry_observed),
                   converged_spacegroup_assessable=len(symmetry_observed),
                   negative_signed_reference_gap=sum(gap < -1e-8 for gap in gap_values),
                   median_signed_reference_gap=float(np.median(gap_values)) if gap_values else None,
                   thresholds=threshold_rows,
                   protocol=dict(fmax=FMAX,max_steps=MAX_STEPS,calculator="CHGNet checkpoint 0.3.0",
                                 optimizer="ASE FIRE, variable cell via ExpCellFilter",
                                 references="Full MP-20 CIFs in the candidate systems and their subsystems. "
                                            "Fixed reference energies are CHGNet single points on the supplied CIFs.",
                                 coverage="At least one scored elemental phase for every element and one scored "
                                          "phase in the full candidate chemical system.",
                                 signed_hull_gap="Candidate CHGNet energy per atom minus the fixed reference hull.",
                                 energy_above_hull="Nonnegative gap after including the candidate alone: max(0, signed gap).",
                                 software={p:version(p) for p in ("ase","chgnet","pymatgen","torch")}))
    write_rows(args.output/"candidate-stability.csv",results,results[0].keys())
    write_rows(args.output/"hull-thresholds.csv",threshold_rows,threshold_rows[0].keys())
    save(args.output/"summary.json",summary)
    plot_report(args.output,results,covered,summary)
    print(f"Stability report complete: {args.output}",flush=True)


def plot_report(output, results, covered, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1,3,figsize=(13.2,4.3),layout="constrained")
    statuses = ("converged","step_limit","error")
    bar = axes[0].bar(("Converged","Step limit","Failed"),
                      [summary["relaxation_status"].get(s,0) for s in statuses],
                      color=("#087F72","#B46838","#7C8790"))
    axes[0].bar_label(bar,padding=3)
    axes[0].set(ylabel="Candidates", title=f"A  CHGNet relaxation (n={len(results)})",
                ylim=(0,len(results)*1.15))
    if covered:
        before = np.array([r["initial_signed_hull_gap"] for r in covered])
        after = np.array([r["final_signed_hull_gap"] for r in covered])
        lower,upper = min(before.min(),after.min(),0),max(before.max(),after.max(),.025)
        axes[1].scatter(before,after,s=13,alpha=.55,color="#356FA6",edgecolors="none")
        axes[1].plot([lower,upper],[lower,upper],color=".5",lw=1)
        axes[1].axhline(.025,color="#087F72",ls="--",lw=1)
    axes[1].set(xlabel="Before relaxation (eV/atom)",ylabel="After relaxation (eV/atom)",
                title=f"B  Signed gap to fixed hull (n={len(covered)})")
    for stage,color in (("initial","#7893AC"),("final","#087F72")):
        rates = [r["rate"] for r in summary["thresholds"] if r["phase"]==stage]
        axes[2].plot(HULL_THRESHOLDS,[100*x if x is not None else np.nan for x in rates],
                     "o-",color=color,label={"initial":"Before","final":"After"}[stage])
    axes[2].set(xlabel="Energy-above-hull threshold (eV/atom)", ylabel="Candidates at or below threshold (%)",
                title="C  Near-hull threshold sensitivity",ylim=(0,105),xticks=HULL_THRESHOLDS)
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("CHGNet stability assessment of IRLCrys joint hits")
    for suffix in ("pdf","png"):
        fig.savefig(output/f"stability-overview.{suffix}",dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("relax","references","report"))
    parser.add_argument("--mp20",type=Path,required=True)
    parser.add_argument("--part1",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    {"relax":relax,"references":references,"report":report}[args.stage](args)


if __name__=="__main__":
    main()
