"""Bounded, chronological map/reduce for the existing summary provider."""
from dataclasses import replace

from buzz.meeting.meeting_summary import meeting_summary_to_json
from buzz.meeting.meeting_summary_prompt import (
    MEETING_SUMMARY_PROMPT_INSTRUCTIONS,
    render_meeting_summary_request_json,
)
from buzz.meeting.meeting_summary_provenance import (
    validate_meeting_summary_timestamp_provenance,
)
from buzz.meeting.summary_provider import (
    MeetingSummaryTranscriptEntry,
    validate_summary_provider_result,
)


class NotesBudgetError(ValueError):
    pass


def _size(request):
    return len(render_meeting_summary_request_json(request).encode("utf8")) + len(
        MEETING_SUMMARY_PROMPT_INSTRUCTIONS.encode("utf8")
    )


def _slice(row, start, stop):
    spans = tuple(
        (max(a, start) - start, min(b, stop) - start, name, inferred)
        for a, b, name, inferred in row.speaker_spans
        if a < stop and b > start
    )
    return replace(row, text=row.text[start:stop], speaker_spans=spans)


def batches(request, budget):
    # A singleton includes the entire envelope. Each additional row costs
    # only the serialized entry and its separating comma.
    rows = []
    first = request.transcript[0]
    overhead = 2 * _size(replace(request, transcript=(first,))) - _size(
        replace(request, transcript=(first, first))
    )
    used = overhead
    pending = list(reversed(request.transcript))
    while pending:
        row = pending.pop()
        size = _size(replace(request, transcript=(row,)))
        if size > budget:
            if len(row.text) < 2:
                raise NotesBudgetError
            mid = len(row.text) // 2
            pending.extend((_slice(row, mid, len(row.text)), _slice(row, 0, mid)))
            continue
        if rows and used + size - overhead > budget:
            yield replace(request, transcript=tuple(rows))
            rows, used = [], overhead
        rows.append(row)
        used += size - overhead
    if rows:
        yield replace(request, transcript=tuple(rows))


def _evidence(part, result):
    # Keep each partial summary and its allowed boundaries in one request.
    cited = sorted(
        {
            (item.source_start_ns, item.source_end_ns)
            for group in (
                result.topics,
                result.decisions,
                result.action_items,
                result.open_questions,
                result.risks,
            )
            for item in group
            if item.source_start_ns is not None
        }
    )
    if not cited:
        first = part.transcript[0]
        cited = [(first.source_start_ns, first.source_end_ns)]
    return tuple(
        MeetingSummaryTranscriptEntry(
            meeting_summary_to_json(result) if i == 0 else "Evidence boundary",
            start,
            end,
            None,
        )
        for i, (start, end) in enumerate(cited)
    )


def _merge_batches(request, groups, budget):
    pending = ()
    for group in groups:
        rows = tuple(sorted(pending + group, key=lambda row: row.source_start_ns))
        if _size(replace(request, transcript=rows)) <= budget:
            pending = rows
            continue
        if not pending or _size(replace(request, transcript=group)) > budget:
            raise NotesBudgetError
        yield replace(request, transcript=pending)
        pending = group
    if pending:
        yield replace(request, transcript=pending)


def generate(provider, request, budget, progress, cancelled):
    stage = "Transcript"
    parts = list(batches(request, budget))
    merge = replace(request, guidance="Merge partial notes. " + request.guidance)
    while True:
        evidence = []
        for index, part in enumerate(parts, 1):
            if cancelled():
                return None
            progress(f"{stage} {index}/{len(parts)}")
            result = provider.summarize(part)
            if cancelled():
                return None
            validate_summary_provider_result(part, result)
            validate_meeting_summary_timestamp_provenance(part, result)
            if len(parts) == 1:
                return result
            evidence.append(_evidence(part, result))
        stage = "Merge"
        combined = list(_merge_batches(merge, evidence, budget))
        if len(combined) >= len(parts):
            raise NotesBudgetError
        parts = combined
