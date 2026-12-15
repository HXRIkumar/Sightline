"""Export a local traffic-engineering review record for a recorded event."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .field import source, timeline
from .field_run import sha


ACTIONS = {
    "accept": "Inspect the crossing and pickup layout on site. Include comparable observation windows before and after any change.",
    "reject": "Exclude this cue from confirmed cases. Keep the source reference for error analysis.",
    "uncertain": "Check the clip and road layout on site before counting this case.",
}


def export(folder, event_id, decision, note, output):
    if decision not in ACTIONS or not note.strip():
        raise ValueError("Choose a review decision and record a note")
    report = json.loads((folder / "review.json").read_text())
    event, = [item for item in report["events"] if item["id"] == event_id]
    capture = source(report["recording"])
    if sha(capture) != report["source_sha256"]:
        raise ValueError("Source mismatch")
    issue = next(row for row in timeline(folder) if row["n"] == event["frame"])
    cue, = [cue for cue in issue["cues"] if cue["id"] == event_id and cue["new"]]
    if any(cue[actor] != event[actor] for actor in ("walker", "vehicle")):
        raise ValueError("Track mismatch at cue")
    outcome = event["outcome"]
    record = {
        "evidence_id": report["evidence_id"],
        "source_sha256": report["source_sha256"],
        "timeline_sha256": report["timeline_sha256"],
        "site": report["site"],
        "recording": report["recording"],
        "case": event["case"],
        "event": event_id,
        "cue_frame": issue["n"],
        "cue_seconds": issue["t"],
        "track_ids": {"pedestrian": cue["walker"], "vehicle": cue["vehicle"]},
        "forecast_seconds": cue["eta"],
        "observed_closest_frame": outcome.get("minimum_frame"),
        "seconds_to_estimated_closest": outcome.get("to_minimum_s"),
        "possible_obstruction": event["obstruction"],
        "decision": decision,
        "note": note.strip(),
        "next_action": ACTIONS[decision],
        "qualification": "This is a local review record for recorded footage. Distances are approximate.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, mode="w", delete=False) as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("event")
    parser.add_argument("decision", choices=ACTIONS)
    parser.add_argument("note")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.folder, args.event, args.decision, args.note, args.output)
