"""Summarize refinement under monitored exclusive and shared GPU loads."""
import argparse
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import statistics

SCOPES = ("Exclusive", "Shared", "Transition or uncertain")
CLOCK_TOLERANCE = 2.0
MAX_POLL_GAP = 25.0


def parse_telemetry(timestamp, zone):
    return datetime.strptime(timestamp.strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone)


def read_windows(attempt):
    polluted = sorted({
        datetime.fromisoformat(line.split()[0])
        for line in (attempt / "foreign-pids.log").read_text().splitlines()
        if "T" in line
    })
    if not polluted or (attempt / "telemetry-error").exists():
        raise ValueError("Expected successful telemetry with GPU sharing observations")
    with (attempt / "gpu-telemetry.csv").open(newline="") as stream:
        samples = [parse_telemetry(row[0], polluted[0].tzinfo) for row in csv.reader(stream) if row]
    # Each telemetry row follows the process query in the same poll. Its timestamp
    # is compared with the second-resolution timestamp of the process log.
    shared_seconds = {t.replace(microsecond=0) for t in polluted}
    clean = []
    for t in samples:
        second = t.replace(microsecond=0)
        if second in shared_seconds or second - timedelta(seconds=1) in shared_seconds:
            continue
        if clean and (t-clean[-1][1]).total_seconds() <= MAX_POLL_GAP and not any(
            clean[-1][1] < sample <= t for sample in polluted
        ):
            clean[-1][1] = t
        else:
            clean.append([t,t])
    exclusive_until = max((t for t in samples if t < polluted[0]),default=None)
    windows = [[polluted[0], polluted[0]]]
    for time in polluted[1:]:
        if (time - windows[-1][-1]).total_seconds() > MAX_POLL_GAP:
            windows.append([time, time])
        else:
            windows[-1][1] = time
    return exclusive_until, clean, windows, polluted[0].tzinfo


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(attempt):
    output = attempt / "output"
    timing = output / "timing.json"
    manifest = json.loads(timing.read_text())
    with (output / "results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(r["target_id"],r["sample_id"]) for r in rows}
    if len(rows) != len(keys) or len(rows) != manifest["attempts"] or len(rows) != 300:
        raise ValueError("Expected 300 distinct candidate records")
    clean_until, exclusive, shared, zone = read_windows(attempt)
    run_start = datetime.fromtimestamp(timing.stat().st_mtime - manifest["wall_seconds"], tz=zone)
    durations = [float(row["candidate_wall_seconds"]) for row in rows]
    overhead = manifest["wall_seconds"] - sum(durations)
    if overhead < -1e-4:
        raise ValueError("Candidate time exceeds the measured wall time")
    start, details = 0., []
    for row, duration in zip(rows,durations):
        end = start + duration
        lower_start = run_start + timedelta(seconds=start-CLOCK_TOLERANCE)
        upper_end = run_start + timedelta(seconds=end+max(0.,overhead)+CLOCK_TOLERANCE)
        scope = SCOPES[2]
        if any(left <= lower_start and upper_end <= right for left,right in exclusive):
            scope = SCOPES[0]
        elif any(left <= lower_start and upper_end <= right for left,right in shared):
            scope = SCOPES[1]
        details.append(dict(target_id=row["target_id"],sample_id=row["sample_id"],status=row["status"],
                            coverage=scope,candidate_seconds=duration,llm_calls=row["llm_calls"],
                            correction_output_tokens=row["correction_output_tokens"],
                            earliest_start=lower_start.isoformat(),latest_end=upper_end.isoformat()))
        start = end
    summary = []
    for scope in SCOPES:
        group = [r for r in details if r["coverage"] == scope]
        eligible = [r for r in group if r["status"] != "invalid_proposal"]
        values = [r["candidate_seconds"] for r in eligible]
        seconds = sum(values)
        summary.append(dict(gpu_load=scope,attempts=len(group),valid_raw=len(eligible),
                            completed=sum(r["status"]=="ok" for r in eligible),measured_candidate_seconds=seconds,
                            mean_seconds=statistics.mean(values) if values else "",
                            median_seconds=statistics.median(values) if values else "",
                            candidates_per_hour=3600*len(values)/seconds if seconds else "",
                            mean_llm_calls=statistics.mean(int(r["llm_calls"]) for r in eligible) if values else "",
                            mean_output_tokens=statistics.mean(int(r["correction_output_tokens"]) for r in eligible) if values else ""))
    write_csv(output/"gpu-load-summary.csv",summary)
    write_csv(output/"gpu-load-candidates.csv",details)
    (output/"gpu-load-provenance.json").write_text(json.dumps(dict(
        last_exclusive_sample=clean_until.isoformat() if clean_until else None,
        exclusive_observation_windows=[[a.isoformat(),b.isoformat()] for a,b in exclusive],
        measured_candidate_start=run_start.isoformat(),
        shared_observation_windows=[[a.isoformat(),b.isoformat()] for a,b in shared],
        measured_wall_seconds=manifest["wall_seconds"],candidate_overhead_seconds=overhead,
        clock_tolerance_seconds=CLOCK_TOLERANCE,
        timing_anchor="Timing manifest mtime minus its measured wall duration; candidate order from results.csv",
        throughput_definition="Valid Raw candidates divided by their summed candidate processing time",
        interpretation="Descriptive comparison of consecutive candidate blocks; no repeated candidates across loads."
    ),indent=2)+"\n")
    with (output/"gpu-load-notes.md").open("w") as stream:
        mode = json.loads((output / "run.json").read_text())["mode"]
        stream.write(f"# {mode.replace('_',' ').capitalize()} timing under exclusive and shared GPU load\n\n")
        previous = clean_until.isoformat() if clean_until else "no sample"
        stream.write(f"GPU telemetry before the first shared observation recorded {previous} as the last exclusive sample. "
                     f"The first shared observation was {shared[0][0].isoformat()}.\n\n")
        stream.write("| GPU load | Valid Raw candidates | Mean seconds per candidate | Median seconds per candidate | Candidates per hour | "
                     "Mean LLM calls | Mean LLM output tokens |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in summary:
            fields = [row["gpu_load"], row["valid_raw"], row["mean_seconds"], row["median_seconds"],
                      row["candidates_per_hour"], row["mean_llm_calls"], row["mean_output_tokens"]]
            stream.write("| " + " | ".join(f"{v:.2f}" if isinstance(v,float) else str(v) for v in fields) + " |\n")
        if not summary[0]["valid_raw"]:
            stream.write("\nNo complete measured candidate was covered by an exclusive window. "
                         "Exclusive time and throughput are unavailable for this run.\n")
        stream.write("\nGroups are based on observed GPU load and can contain different candidates. "
                     "The full-run aggregate is labeled mixed load. "
                     "Candidates that straddle a telemetry boundary or have uncertain attribution are listed separately. "
                     "Invalid Raw rows remain in the 300-target experiment and are excluded from the per-candidate speed estimates. "
                     "Times cover refinement, feedback and candidate I/O. Raw generation, model loading, warm-up and offline scoring "
                     "are outside the per-candidate figures.\n")
    for row in summary:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt",type=Path)
    main(parser.parse_args().attempt)
