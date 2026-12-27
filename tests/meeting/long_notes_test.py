from dataclasses import replace

import pytest

from buzz.meeting.long_notes import generate, _size
from buzz.meeting.meeting_summary import Decision
from buzz.meeting.meeting_summary_provenance import (
    MeetingSummaryTimestampProvenanceError,
)
from buzz.meeting.summary_provider import (
    MeetingSummaryRequest,
    MeetingSummaryTranscriptEntry,
)
from tests.meeting.meeting_notes_test import summary


def request(count):
    return MeetingSummaryRequest(
        1,
        1,
        tuple(
            MeetingSummaryTranscriptEntry(
                f"{i} 会议" * 40, i * 1000000000, (i + 1) * 1000000000, "张", True
            )
            for i in range(count)
        ),
    )


class Recorder:
    def __init__(self):
        self.calls = []

    def summarize(self, part):
        self.calls.append(part)
        last = part.transcript[-1]
        return replace(
            summary(),
            decisions=(Decision("已通过", last.source_start_ns, last.source_end_ns),),
        )


def test_direct_then_multiple_rounds_keep_last_evidence():
    provider = Recorder()
    short = request(1)
    generate(provider, short, 6000, lambda _: None, lambda: False)
    assert provider.calls == [short]
    provider.calls.clear()
    data = request(7200)
    progress = []
    result = generate(provider, data, 6000, progress.append, lambda: False)
    assert all(_size(part) <= 6000 for part in provider.calls)
    assert [
        e for part in provider.calls if not part.guidance for e in part.transcript
    ] == list(data.transcript)
    assert result.decisions[0].source_end_ns == data.transcript[-1].source_end_ns
    assert progress[-1] == "Merge 1/1"


def test_split_oversized_row_and_cancel():
    provider = Recorder()
    data = request(1)
    row = replace(data.transcript[0], text="很长的文本" * 1000)
    data = replace(data, transcript=(row,))
    generate(provider, data, 7000, lambda _: None, lambda: False)
    assert (
        "".join(
            e.text
            for part in provider.calls
            if not part.guidance
            for e in part.transcript
        )
        == row.text
    )
    provider.calls.clear()
    assert (
        generate(provider, data, 7000, lambda _: None, lambda: bool(provider.calls))
        is None
    )
    assert len(provider.calls) == 1


def test_reject_evidence_from_different_chunk():
    provider = Recorder()
    provider.summarize = lambda part: replace(
        summary(), decisions=(Decision("x", 1, 2),)
    )
    with pytest.raises(MeetingSummaryTimestampProvenanceError):
        generate(provider, request(60), 6000, lambda _: None, lambda: False)
