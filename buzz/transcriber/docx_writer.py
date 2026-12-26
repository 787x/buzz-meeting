"""Minimal standard-library DOCX writing primitives."""

from collections.abc import Sequence
from dataclasses import dataclass
import re
import zipfile
from xml.sax.saxutils import escape

__all__ = [
    "PARAGRAPH_SPLIT_TIME",
    "DocxRun",
    "DocxWriter",
    "write_plain_docx",
    "write_speaker_docx",
]

# Same default gap (ms) used by the TXT exporter to split paragraphs.
PARAGRAPH_SPLIT_TIME = 2000

_CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.'
    'wordprocessingml.document.main+xml"/>'
    "</Types>"
)

_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" '
    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
    'Target="word/document.xml"/>'
    "</Relationships>"
)

_DOCUMENT_TEMPLATE = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:body>{body}<w:sectPr/></w:body>"
    "</w:document>"
)


@dataclass(frozen=True)
class DocxRun:
    text: str
    bold: bool = False
    color: str | None = None
    break_newlines: bool = False


class DocxWriter:
    """Assemble a small document and write it as a minimal DOCX package."""

    def __init__(self) -> None:
        self._paragraphs: list[str] = []

    def add_title(self, text: str) -> None:
        self._paragraphs.append(_title_xml(text))

    def add_heading(self, text: str) -> None:
        self._paragraphs.append(_heading_xml(text))

    def add_paragraph(
        self,
        content: str | Sequence[DocxRun],
        spacing_after: int | None = None,
    ) -> None:
        self._paragraphs.append(
            _paragraph_xml(_content_runs(content), spacing_after=spacing_after)
        )

    def add_bullet(self, content: str | Sequence[DocxRun]) -> None:
        runs = [DocxRun("• "), *_content_runs(content)]
        self._paragraphs.append(_paragraph_xml(runs))

    def write(self, out_path: str) -> None:
        _write_docx_package(out_path, self._paragraphs)


def write_plain_docx(
    out_path: str,
    title: str,
    segments,
    include_timestamps: bool,
) -> None:
    """Write transcript segments using the generic DOCX writer."""
    from buzz.transcriber.file_transcriber import to_timestamp

    writer = DocxWriter()
    writer.add_title(title)

    if include_timestamps:
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            stamp = (
                f"[{to_timestamp(segment.start_time)} --> "
                f"{to_timestamp(segment.end_time)}]"
            )
            writer.add_paragraph([DocxRun(stamp + " ", bold=True), DocxRun(text)])
    else:
        current = []
        previous_end = None
        for segment in segments:
            if (
                previous_end is not None
                and (segment.start_time - previous_end) >= PARAGRAPH_SPLIT_TIME
                and current
            ):
                writer.add_paragraph(" ".join(current))
                current = []
            text = segment.text.strip()
            if text:
                current.append(text)
            previous_end = segment.end_time
        if current:
            writer.add_paragraph(" ".join(current))

    writer.write(out_path)


def write_speaker_docx(
    out_path: str,
    title: str,
    segments,
    include_timestamps: bool,
    unassigned_label: str = "Unassigned",
) -> None:
    """Write speaker-grouped transcript segments to a DOCX file."""
    from buzz.speaker_transcript import SPEAKER_COLORS, group_speaker_segments

    writer = DocxWriter()
    writer.add_title(title)
    groups, speaker_order = group_speaker_segments(
        segments,
        paragraph_split_time=PARAGRAPH_SPLIT_TIME,
    )
    colors = {
        speaker: SPEAKER_COLORS[index % len(SPEAKER_COLORS)].lstrip("#")
        for index, speaker in enumerate(speaker_order)
    }

    for group in groups:
        if not group.text:
            continue
        speaker_label = group.speaker or unassigned_label
        label_runs = [
            DocxRun(
                f"● {speaker_label}",
                bold=True,
                color=colors.get(group.speaker, "757575"),
            )
        ]
        if include_timestamps:
            label_runs.append(
                DocxRun(
                    "  " + _timestamp_text(group.start_time, group.end_time),
                    bold=False,
                    color="666666",
                )
            )
        writer.add_paragraph(label_runs, spacing_after=40)
        writer.add_paragraph(
            [DocxRun(group.text, bold=False, color="000000", break_newlines=True)],
            spacing_after=220,
        )

    writer.write(out_path)


def _timestamp_text(start_time: int, end_time: int) -> str:
    from buzz.transcriber.file_transcriber import to_timestamp

    return f"[{to_timestamp(start_time)} – {to_timestamp(end_time)}]"


def _content_runs(content: str | Sequence[DocxRun]) -> list[DocxRun]:
    if isinstance(content, str):
        return [DocxRun(content)]
    return list(content)


def _run_xml(run: DocxRun) -> str:
    properties = []
    if run.bold:
        properties.append("<w:b/>")
    if run.color:
        properties.append(f'<w:color w:val="{run.color.lstrip("#")}"/>')
    run_properties = "<w:rPr>" + "".join(properties) + "</w:rPr>" if properties else ""
    if run.break_newlines:
        text_parts = run.text.split("\n")
        content = "<w:br/>".join(
            f'<w:t xml:space="preserve">{escape(part)}</w:t>' for part in text_parts
        )
    else:
        content = f'<w:t xml:space="preserve">{escape(run.text)}</w:t>'
    return f"<w:r>{run_properties}{content}</w:r>"


def _paragraph_xml(
    runs: Sequence[DocxRun],
    spacing_after: int | None = None,
) -> str:
    paragraph_properties = (
        f'<w:pPr><w:spacing w:after="{spacing_after}"/></w:pPr>'
        if spacing_after is not None
        else ""
    )
    return (
        "<w:p>"
        + paragraph_properties
        + "".join(_run_xml(run) for run in runs)
        + "</w:p>"
    )


def _title_xml(text: str) -> str:
    return (
        '<w:p><w:pPr><w:spacing w:after="200"/></w:pPr>'
        '<w:r><w:rPr><w:b/><w:sz w:val="36"/><w:szCs w:val="36"/></w:rPr>'
        f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
    )


def _heading_xml(text: str) -> str:
    return (
        '<w:p><w:pPr><w:spacing w:before="160" w:after="80"/></w:pPr>'
        '<w:r><w:rPr><w:b/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr>'
        f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
    )


def _write_docx_package(out_path: str, paragraphs: list[str]) -> None:
    document_xml = _DOCUMENT_TEMPLATE.format(body="".join(paragraphs))
    # XML escaping leaves characters forbidden by XML 1.0 intact. A single
    # pasted vertical tab can otherwise make the entire transcript unreadable.
    document_xml = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", " ", document_xml
    )
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        docx.writestr("_rels/.rels", _RELS_XML)
        docx.writestr("word/document.xml", document_xml)
