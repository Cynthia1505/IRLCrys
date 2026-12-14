"""Run independent quantum ESPRESSO validation on 50 frozen IRLCrys joint hits."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from shutil import copytree
import warnings
from time import perf_counter
from xml.etree import ElementTree as ET

from ase import Atoms
from ase.io.espresso import write_espresso_in
from ase.units import Bohr, Hartree
import numpy as np
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Composition, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

SPIN_SENSITIVE = set("V Cr Mn Fe Co Ni Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm U Np Pu".split())
SCF_TOL_RY = 1e-5
FORCE_TOL_EV_A = .05
IONIC_ENERGY_TOL_RY = 1e-4
PRESSURE_TOL_KBAR = 1.
ENERGY_TOL = .02
GAP_TOL = .10
SMEARING_RY = .01
MOLECULES = {"H":.74,"N":1.10,"O":1.21,"F":1.42,"Cl":1.99}
FACTOR = 1.25
RELAX_SPACING = .30
STATIC_SPACING = .22
BASE_FACTOR = 1.
SAMPLE_SIZE = 50


def structure(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        result = Structure.from_str(text,fmt="cif")
    if not result.is_ordered or result.volume<=0:
        raise ValueError("Expected a valid ordered CIF")
    return result



def save(path, obj):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def write_table(path, items):
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=items[0].keys())
        writer.writeheader()
        writer.writerows(items)
    temporary.replace(path)


def band_gap(bands):
    eigenvalues = np.array([np.fromstring(row.findtext("eigenvalues",""),sep=" ")
                            for row in bands.findall("ks_energies")])
    electrons = float(bands.findtext("nelec"))
    n_e = round(electrons)
    if abs(electrons-n_e)>1e-5:
        raise ValueError("Unexpected fractional total electron count")
    if bands.findtext("lsda") == "true":
        up = int(bands.findtext("nbnd_up"))
        groups = (eigenvalues[:,:up],eigenvalues[:,up:])
        fermi = float(bands.findtext("fermi_energy"))
        counts = [np.sum(g < fermi+1e-8,axis=1) for g in groups]
        if any(np.any(c!=c[0]) for c in counts) or sum(int(c[0]) for c in counts)!=n_e:
            return 0.
        occ = [int(c[0]) for c in counts]
    else:
        if n_e%2:
            return 0.
        groups,occ = (eigenvalues,),(n_e//2,)
    occupied,empty = [],[]
    for levels,n in zip(groups,occ):
        if n:
            occupied.append(float(levels[:,n-1].max()))
        if n<levels.shape[1]:
            empty.append(float(levels[:,n].min()))
    if not occupied or not empty:
        raise ValueError("Insufficient bands to determine the PBE gap")
    return max(0.,(min(empty)-max(occupied))*Hartree)


class SCFNotConverged(ValueError):
    pass


def parse_result(xml, calculation, report_gap=True):
    root=ET.parse(xml).getroot()
    output=root.find("output")
    exit_status=root.findtext("exit_status")
    if output.findtext("convergence_info/scf_conv/convergence_achieved")!="true":
        raise SCFNotConverged("Electronic SCF did not converge")
    if exit_status not in (None,"0"):
        raise ValueError(f"QE XML exit status {exit_status}")
    if calculation in ("vc-relax","relax") and output.findtext("convergence_info/opt_conv/convergence_achieved")!="true":
        raise ValueError("Ionic relaxation did not converge")
    atomic=output.find("atomic_structure")
    cell=[np.fromstring(atomic.findtext(f"cell/a{i}"),sep=" ")*Bohr for i in (1,2,3)]
    sites=atomic.findall("atomic_positions/atom")
    symbols=[site.attrib["name"].rstrip("0123456789") for site in sites]
    positions=[np.fromstring(site.text,sep=" ")*Bohr for site in sites]
    atoms=Atoms(symbols,positions=positions,cell=cell,pbc=True)
    force=np.fromstring(output.findtext("forces",""),sep=" ").reshape(-1,3)*Hartree/Bohr
    maximum=float(np.linalg.norm(force,axis=1).max()) if len(force) else None
    magnetization=output.find("magnetization")
    moment=magnetization.findtext("total") if magnetization is not None else None
    steps=output.findtext("convergence_info/opt_conv/n_opt_steps")
    return dict(energy_per_atom=float(output.findtext("total_energy/etot"))*Hartree/len(atoms),
                gap_ev=band_gap(output.find("band_structure")) if calculation=="scf" and report_gap else None,
                force_max_ev_ang=maximum,magnetization=float(moment) if moment else None,
                relaxation_steps=int(steps) if steps is not None else None),atoms


def initial_moments(atoms,spin):
    assigned={}
    moments=[]
    for element in atoms.get_chemical_symbols():
        seen=assigned.get(element,0)
        moment=2.0 if element in SPIN_SENSITIVE else 0.
        if spin=="afm" and seen%2:
            moment=-moment
        moments.append(moment)
        assigned[element]=seen+1
    return moments


def make_input(atoms, config, scratch, meta, pseudo_dir):
    calculation, factor, spacing, spin = (config[k] for k in ("calculation","factor","spacing","spin"))
    atoms=atoms.copy()
    symbols=set(atoms.get_chemical_symbols())
    ecutwfc=math.ceil(factor*max(meta[s]["cutoff_wfc"] for s in symbols))
    ecutrho=math.ceil(factor*max(meta[s]["cutoff_rho"] for s in symbols))
    mesh=[max(1,math.ceil(float(g)/spacing)) for g in 2*np.pi*np.linalg.norm(atoms.cell.reciprocal(),axis=1)]
    if config.get("molecular"):
        mesh=[1,1,1]
    system=dict(ecutwfc=ecutwfc,ecutrho=ecutrho,input_dft="PBE",occupations="smearing",
                smearing="cold",degauss=SMEARING_RY)
    if spin!="none":
        system["nspin"]=2
        if spin=="triplet":
            system["tot_magnetization"]=2.
        else:
            atoms.set_initial_magnetic_moments(initial_moments(atoms,spin))
    data=dict(control=dict(calculation=calculation,prefix="pw",outdir=str(scratch),pseudo_dir=str(pseudo_dir),
                           tprnfor=True,tstress=True,verbosity="high",disk_io="nowf"),
              system=system,electrons=dict(conv_thr=SCF_TOL_RY,electron_maxstep=120,mixing_beta=.2))
    if calculation in ("relax","vc-relax"):
        data["control"].update(nstep=config.get("nstep",160),etot_conv_thr=IONIC_ENERGY_TOL_RY,
                               forc_conv_thr=FORCE_TOL_EV_A*Bohr/(Hartree/2))
        data["system"]["nosym"]=True
        data["ions"]=dict(ion_dynamics="bfgs")
    if calculation=="vc-relax":
        data["cell"]=dict(cell_dynamics="bfgs",cell_dofree="all",press_conv_thr=PRESSURE_TOL_KBAR)
    return dict(ecutwfc=ecutwfc,ecutrho=ecutrho,kpts=mesh),data,atoms


def job(args, folder, atoms, config):
    folder.mkdir(parents=True,exist_ok=True)
    status=folder/"status.json"
    if status.is_file():
        existing=read_json(status)
        if existing["config"]!=config:
            raise ValueError(f"Input specification changed: {folder}")
        if existing["status"]=="ok":
            return existing
    scratch=args.scratch/folder.relative_to(args.output)
    scratch.mkdir(parents=True,exist_ok=True)
    actual,data,atoms=make_input(atoms,config,scratch,args.meta,args.pseudo_dir)
    prefix=Path(sys.executable).parent
    env={**os.environ,"PATH":str(prefix)+":"+os.environ["PATH"],"OMP_NUM_THREADS":"1",
         "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    command=[str(prefix/"mpirun"),"--bind-to","none","-np",str(args.ranks),
             str(prefix/"pw.x"),"-in","pw.in"]
    started=perf_counter()
    out=folder/"pw.out"
    result=dict(status="failed",config=config,**actual,energy_per_atom=None,gap_ev=None,
                force_max_ev_ang=None,magnetization=None,relaxation_steps=None,error="")
    try:
        for attempt in (1,2):
            if attempt == 2:
                data["electrons"].update(electron_maxstep=180, mixing_beta=.10)
            with (folder/"pw.in").open("w") as handle:
                write_espresso_in(handle,atoms,input_data=data,pseudopotentials={
                    symbol:args.meta[symbol]["filename"] for symbol in set(atoms.get_chemical_symbols())
                },kpts=actual["kpts"],crystal_coordinates=True)
            with out.open("w") as stream:
                returned=subprocess.run(command,cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                        timeout=args.timeout,check=False).returncode
            logs=out.read_text(errors="replace")
            xml=scratch/"pw.save"/"data-file-schema.xml"
            try:
                if returned != 0 or "JOB DONE" not in logs[-5000:]:
                    if "convergence NOT achieved" in logs:
                        raise SCFNotConverged(f"Electronic SCF stopped, return code {returned}")
                    raise ValueError(f"Incomplete QE run, return code {returned}")
                parsed,final=parse_result(xml,config["calculation"],report_gap=not config.get("molecular",False))
                break
            except SCFNotConverged:
                if attempt==2:
                    raise
                out.replace(folder/"pw-attempt1.out")
                (folder/"pw.in").replace(folder/"pw-attempt1.in")
        if config["calculation"] in ("relax","vc-relax"):
            AseAtomsAdaptor.get_structure(final).to(filename=folder/"relaxed.cif",fmt="cif")
        result.update(parsed,status="ok")
    except (OSError,ValueError,TypeError,AttributeError,ET.ParseError,subprocess.TimeoutExpired) as exc:
        result["error"]=f"{type(exc).__name__}: {exc}"
    result["seconds"]=perf_counter()-started
    save(status,result)
    print(f"{folder.relative_to(args.output)}: {result['status']} {result['seconds']:.1f}s"
          f"  {result['error']}",flush=True)
    return result


def config_for(calculation,factor,spacing,spin):
    return dict(calculation=calculation,factor=factor,spacing=spacing,spin=spin)


def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def input_record(output, folder, identifier, cif, **fields):
    path=output/folder/f"{identifier}.cif"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text()!=cif:
        raise ValueError(f"Frozen CIF differs on disk: {path}")
    path.write_text(cif)
    atoms=structure(cif)
    return dict(id=identifier,path=str(path.relative_to(output)),sha256=sha256(cif.encode()).hexdigest(),
                elements=sorted(atoms.composition.get_el_amt_dict()),**fields)


def read_atoms(output, record):
    cif=(output/record["path"]).read_text()
    if sha256(cif.encode()).hexdigest()!=record["sha256"]:
        raise ValueError(f"Frozen CIF changed: {record['path']}")
    return AseAtomsAdaptor.get_atoms(structure(cif))


def select_candidates(args, initial, converged):
    outcomes = {}
    if args.pilot_history:
        old = read_json(args.pilot_history/"cohort.json")
        systems = {row["target_id"]:tuple(sorted(row["elements"])) for row in old["pairs"]}
        for trial in read_csv(args.pilot_history/"pilot-results.csv"):
            tag=systems[trial["target_id"]]
            outcomes.setdefault(tag,set()).add(trial["status"])
    if args.previous_run:
        old=read_json(args.previous_run/"cohort.json")
        for row in old["candidates"]:
            files=(args.previous_run/"candidates"/row["id"]).glob("**/status.json")
            for file in files:
                trial=read_json(file)
                if trial["config"]["calculation"]=="scf" or "SCFNotConverged" in trial.get("error",""):
                    tag=tuple(sorted(row["elements"]))
                    outcomes.setdefault(tag,set()).add(trial["status"])

    rejected = {system for system,status in outcomes.items() if "failed" in status}
    failures = set().union(*rejected) if rejected else set()
    candidates=[]
    avoided=0
    for name in converged:
        crystal=structure(initial[name]["refined_cif"])
        system=tuple(sorted(crystal.composition.get_el_amt_dict()))
        if system in rejected:
            avoided+=1
            continue
        atoms=AseAtomsAdaptor.get_atoms(crystal)
        mesh=math.prod(max(1,math.ceil(float(g)/RELAX_SPACING))
                       for g in 2*np.pi*np.linalg.norm(atoms.cell.reciprocal(),axis=1))
        max_cutoff=max(args.meta[e]["cutoff_wfc"] for e in system)
        known=outcomes.get(system)=={"ok"}
        detail=dict(previous_scf_success=known,atom_count=len(crystal),element_count=len(system),
                    spin_sensitive=bool(set(system)&SPIN_SENSITIVE),
                    contains_element_in_failed_system=bool(set(system)&failures),
                    largest_sssp_cutoff_ry=max_cutoff,relaxation_mesh_size=mesh)
        rank=(not known,detail["contains_element_in_failed_system"],detail["spin_sensitive"],
              len(system),len(crystal),max_cutoff,mesh,name)
        candidates.append((rank,name,detail))
    if len(candidates)<SAMPLE_SIZE:
        raise ValueError(f"Only {len(candidates)} candidates remain after excluding the failed systems")
    ranked=sorted(candidates)[:SAMPLE_SIZE]
    metadata=dict(
        method="Deterministic selection for computational tractability, with target ID as the final tie-breaker.",
        ranking=["all recorded SCF tests succeeded for this chemical system",
                 "avoid elements seen in known failed systems","prefer no spin-sensitive elements",
                 "fewest elements","fewest sites in the input CIF","lowest largest SSSP cutoff",
                 "smallest relaxation mesh","material ID"],
        excluded_failed_systems=[list(system) for system in sorted(rejected)],
        excluded_candidates=avoided,
    )
    return [(name,detail) for _,name,detail in ranked],metadata


def prepare(args):
    path=args.output/"cohort.json"
    if path.exists():
        return read_json(path)

    initial={row["target_id"]:row for row in read_csv(args.stability/"cohort.csv")}
    converged=sorted(row["target_id"] for row in read_csv(args.stability/"candidate-stability.csv")
                     if row["status"]=="converged")
    if len(converged)!=375 or len(set(converged))!=375 or not set(converged)<=initial.keys():
        raise ValueError("Expected the 375 frozen CHGNet-converged joint hits")
    selected,selection=select_candidates(args,initial,converged)
    candidates=[input_record(args.output,"inputs/candidates",key,initial[key]["refined_cif"],
                             group=initial[key]["group"],sample_id=initial[key]["sample_id"],
                             target=json.loads(initial[key]["conditions_json"]),selection=details)
                for key,details in selected]
    elements=set().union(*(set(row["elements"]) for row in candidates))
    elemental_rows={}
    for split in ("train","val","test"):
        for row in read_csv(args.mp20/f"{split}.csv"):
            supplied=tuple(Composition(row["pretty_formula"]).get_el_amt_dict())
            if len(supplied)!=1 or supplied[0] not in elements-MOLECULES.keys():
                continue
            symbol=supplied[0]
            candidate=(float(row["e_above_hull"]),row["material_id"],row["cif"],split)
            if symbol not in elemental_rows or candidate[:2]<elemental_rows[symbol][:2]:
                elemental_rows[symbol]=candidate
    refs=[]
    for symbol in sorted(elements):
        if symbol in MOLECULES:
            length=MOLECULES[symbol]
            molecule=Atoms(f"{symbol}2",positions=((8,8,8-length/2),(8,8,8+length/2)),cell=(16,16,16),pbc=True)
            cif=AseAtomsAdaptor.get_structure(molecule).to(fmt="cif")
            refs.append(input_record(args.output,"inputs/elements",symbol,cif,source="isolated diatomic"))
        elif symbol in elemental_rows:
            _,name,cif,split=elemental_rows[symbol]
            refs.append(input_record(args.output,"inputs/elements",symbol,cif,source=f"MP-20 {split} {name}"))
    missing=sorted(elements-{row["id"] for row in refs})
    plan=dict(selection=selection,source_count=len(converged),candidates=candidates,elemental_references=refs,
              missing_elemental_structures=missing)
    save(path,plan)
    return plan


def calculate_structure(args, folder, atoms, molecular=False, audit=True):
    symbols=atoms.get_chemical_symbols()
    primary="triplet" if molecular and symbols[0]=="O" else (
        "fm" if not molecular and set(symbols)&SPIN_SENSITIVE else "none")
    choices=(primary,"none") if primary=="fm" else (primary,)
    relaxed=None
    spin=primary
    for spin in choices:
        cfg=dict(config_for("relax" if molecular else "vc-relax",FACTOR,RELAX_SPACING,spin),molecular=molecular)
        relax_folder=folder/f"relax-{spin}"
        relaxed=job(args,relax_folder,atoms,cfg)
        if relaxed["status"]=="ok":
            break
    if relaxed["status"]!="ok":
        return dict(status="relaxation_failed",spin=spin,relaxed=relaxed,relaxed_cif=None,final=None,audit=None)
    final_atoms=AseAtomsAdaptor.get_atoms(structure((relax_folder/"relaxed.cif").read_text()))
    final=job(args,folder/"static",final_atoms,
              dict(config_for("scf",FACTOR,STATIC_SPACING,spin),molecular=molecular))
    if audit and final["status"]=="ok":
        actual=job(args,folder/"resolution-check",final_atoms,
                   dict(config_for("scf",BASE_FACTOR,RELAX_SPACING,spin),molecular=False))
        known=actual["status"]=="ok"
        energy_delta=abs(final["energy_per_atom"]-actual["energy_per_atom"]) if known else None
        gap_delta=abs(final["gap_ev"]-actual["gap_ev"]) if known else None
        checks=dict(energy_delta_ev_atom=energy_delta,gap_delta_ev=gap_delta,
                    passed=(energy_delta<=ENERGY_TOL and gap_delta<=GAP_TOL) if known else None)
    else:
        checks=None
    return dict(status="ok" if final["status"]=="ok" else "static_failed",spin=spin,relaxed=relaxed,
                relaxed_cif=str((relax_folder/"relaxed.cif").relative_to(args.output)),final=final,audit=checks)


def measure(args, kind, record):
    folder=args.output/kind/record["id"]
    status=folder/"workflow-status.json"
    if status.is_file():
        return read_json(status)
    folder.mkdir(parents=True,exist_ok=True)
    state=calculate_structure(args,folder,read_atoms(args.output,record),
                              molecular=record.get("source")=="isolated diatomic",audit=kind=="candidates")
    save(status,state)
    return state


def within(value, target, tolerance):
    return abs(value-target)<=tolerance if value is not None else None


def report(args, plan):
    elemental={}
    for ref in plan["elemental_references"]:
        state=read_json(args.output/"elements"/ref["id"]/"workflow-status.json")
        if state["status"]=="ok":
            elemental[ref["id"]]=state["final"]["energy_per_atom"]
    matcher=StructureMatcher(ltol=.20,stol=.30,angle_tol=5,primitive_cell=True,scale=True,
                             attempt_supercell=False,allow_subset=False,comparator=ElementComparator())
    rows=[]
    for item in plan["candidates"]:
        name=item["id"]
        state=read_json(args.output/"candidates"/name/"workflow-status.json")
        initial=structure((args.output/item["path"]).read_text())
        final=structure((args.output/state["relaxed_cif"]).read_text()) if state["relaxed_cif"] else None
        target=item["target"]
        geometry=sg=formula=gap=eform=None
        if final is not None:
            geometry=bool(matcher.fit(initial,final))
            formula=final.composition.reduced_composition==Composition(target["pretty_formula"]).reduced_composition
            try:
                sg=SpacegroupAnalyzer(final,symprec=.20,angle_tolerance=5).get_space_group_number()
            except (ValueError,RuntimeError,TypeError):
                pass
            if state["status"]=="ok":
                amounts=final.composition.fractional_composition.get_el_amt_dict()
                if amounts.keys()<=elemental.keys():
                    eform=state["final"]["energy_per_atom"]-sum(f*elemental[e] for e,f in amounts.items())
                gap=state["final"]["gap_ev"]
        flags=(formula,sg==int(float(target["spacegroup.number"])) if sg is not None else None,
               within(eform,float(target["formation_energy_per_atom"]),.10),within(gap,float(target["band_gap"]),.30))
        sg_hit,energy_hit,gap_hit=flags[1:]
        joint=False if False in flags else None if None in flags else True
        check=state["audit"] or {}
        rows.append(dict(target_id=name,status=state["status"],relaxation_converged=final is not None,
                         geometry_preserved=geometry,composition_hit=formula,spacegroup_hit=sg_hit,
                         formation_energy_hit=energy_hit,band_gap_hit=gap_hit,joint_hit=joint,
                         spacegroup=sg,formation_energy_ev_atom=eform,pbe_gap_ev=gap,
                         resolution_energy_delta_ev_atom=check.get("energy_delta_ev_atom"),
                         resolution_gap_delta_ev=check.get("gap_delta_ev"),
                         resolution_check_passed=check.get("passed")))
    write_table(args.output/"dft50-results.csv",rows)
    save(args.output/"dft50-summary.json",dict(total=SAMPLE_SIZE,
         relaxation_converged=sum(row["relaxation_converged"] for row in rows),
         geometry_preserved=sum(row["geometry_preserved"] is True for row in rows),
         geometry_unresolved=sum(row["geometry_preserved"] is None for row in rows),
         joint_hit=sum(row["joint_hit"] is True for row in rows),
         joint_unresolved=sum(row["joint_hit"] is None for row in rows),
         missing_elemental_energies=sorted(set().union(*(set(item["elements"]) for item in plan["candidates"]))-elemental.keys()),
         elemental_energies=elemental))
    print("50-candidate DFT report complete",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("stability","mp20","output","scratch","pseudo-dir","sssp"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--ranks",type=int,default=6)
    parser.add_argument("--timeout",type=int,default=43200)
    parser.add_argument("--pilot-history",type=Path)
    parser.add_argument("--previous-run",type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    for name in ("output","scratch","pseudo_dir"):
        setattr(args,name,getattr(args,name).resolve())
    args.output.mkdir(parents=True,exist_ok=True)
    args.meta=read_json(args.sssp)
    plan=prepare(args)
    save(args.output/"protocol.json",dict(scf_tolerance_ry=SCF_TOL_RY,force_tolerance_ev_ang=FORCE_TOL_EV_A,
         ionic_energy_tolerance_ry=IONIC_ENERGY_TOL_RY,pressure_tolerance_kbar=PRESSURE_TOL_KBAR,
         resolution_energy_tolerance_ev_atom=ENERGY_TOL,resolution_gap_tolerance_ev=GAP_TOL,
         reference_resolution=dict(sssp_cutoff_multiplier=FACTOR,k_spacing_ang_inv=STATIC_SPACING),
         comparison_resolution=dict(sssp_cutoff_multiplier=BASE_FACTOR,k_spacing_ang_inv=RELAX_SPACING),
         relaxation_k_spacing_ang_inv=RELAX_SPACING,functional="PBE",pseudopotentials="SSSP 1.3.0 PBE Efficiency",
         resolution_check="Screen numerical sensitivity after each completed relaxation. Report observed deltas "
                          "and flag borderline condition scores for independent review.",
         target_formation_energy_tolerance_ev_atom=.10,target_gap_tolerance_ev=.30))
    print(f"Frozen {len(plan['candidates'])} candidates and {len(plan['elemental_references'])} elemental references",flush=True)
    if args.prepare_only:
        return
    if args.previous_run:
        prior=read_json(args.previous_run/"cohort.json")
        by_id={row["id"]:row for row in prior["elemental_references"]}
        for row in plan["elemental_references"]:
            previous=args.previous_run/"elements"/row["id"]
            current=args.output/"elements"/row["id"]
            status=previous/"workflow-status.json"
            if (row["id"] in by_id and row["sha256"]==by_id[row["id"]]["sha256"] and not current.exists()
                    and status.is_file() and read_json(status)["status"]=="ok"):
                copytree(previous,current)
                print(f"Reused converged elemental reference: {row['id']}",flush=True)
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures=[]
        for i,item in enumerate(plan["candidates"]):
            futures.append(pool.submit(measure,args,"candidates",item))
            if i<len(plan["elemental_references"]):
                futures.append(pool.submit(measure,args,"elements",plan["elemental_references"][i]))
        for item in plan["elemental_references"][len(plan["candidates"]):]:
            futures.append(pool.submit(measure,args,"elements",item))
        for future in as_completed(futures):
            future.result()
    report(args,plan)


if __name__=="__main__":
    main()
