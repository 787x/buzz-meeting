"""Generation-scoped corrections. Never rewrite audio or ASR rows."""
import json
import os
import tempfile
from datetime import datetime, timezone


def meeting_title(folder):
    try:
        path = folder / "title.txt"
        if folder.is_symlink() or folder.is_junction() or path.is_symlink():
            return ""
        with path.open(encoding="utf8") as stream:
            return stream.read(256).strip()
    except (OSError, UnicodeError):
        return ""


def edits_path(snapshot):
    track = snapshot.meeting.microphone
    if track is None or snapshot.final_generation is None:
        return None
    return track.path.parent / f"record-{snapshot.final_generation.generation_id}.json"


def read_edits(snapshot):
    path = edits_path(snapshot)
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, dict) or not isinstance(data.get("segments"), dict):
        raise ValueError("Invalid meeting edits")
    for entry in data["segments"].values():
        if not isinstance(entry, dict) or not isinstance(entry.get("text", ""), str):
            raise ValueError("Invalid correction")
    return data


def segment_key(segment):
    # Retrying a failed track can insert earlier segments in the merged order.
    return f"{segment.source_role.name}:{segment.source_track_ordinal}"


def save_edits(snapshot, edits, row, value):
    path = edits_path(snapshot)
    if path is None or read_edits(snapshot) != edits:
        raise ValueError("Meeting changed. Reopen it before editing.")
    segments = dict(edits.get("segments", {}))
    key = segment_key(snapshot.transcript.segments[row])
    segments[key] = {"text": value}
    data = dict(segments=segments, updated=datetime.now(timezone.utc).isoformat())
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(json.dumps(data, ensure_ascii=False).encode("utf8"))
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def current_lines(snapshot, edits):
    review = snapshot.speaker_review
    speakers = {}
    groups = {}
    if review:
        speakers = {str(s.id): s for s in review.speakers}
        for item in review.words:
            word = item.word
            key = (word.source_role, word.source_segment_ordinal)
            groups.setdefault(key, set()).add(
                (str(item.effective_speaker_id), item.overridden)
            )
    for segment in snapshot.transcript.segments:
        entry = edits.get("segments", {}).get(segment_key(segment), {})
        key = (segment.source_role, segment.source_track_ordinal)
        group = groups.get(key, set())
        ids = {pair[0] for pair in group}
        identity = next(iter(ids)) if len(ids) == 1 else None
        confirmed = bool(group) and all(pair[1] for pair in group)
        yield entry.get("text", segment.text), speakers.get(identity), confirmed
