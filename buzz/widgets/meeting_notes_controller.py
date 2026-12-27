"""Application-lifetime Qt execution and ownership for AI Notes."""
from __future__ import annotations

import uuid
import hashlib
import re
from dataclasses import replace
from threading import Event
from buzz.meeting.long_notes import generate, NotesBudgetError
from buzz.meeting.summary_provider import (
    SummaryProviderTransportError,
    SummaryProviderRequestError,
    SummaryProviderResponseError,
)
from PyQt6.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot
from buzz.meeting.meeting_notes import NotesError, SourceChangedError
from buzz.meeting.openai_compatible_provider import OpenAICompatibleProvider
from buzz.meeting.portable_ai_request import render_portable_ai_meeting_request
from buzz.meeting.summary_provider import validate_summary_provider_result
from buzz.meeting.meeting_summary_provenance import (
    validate_meeting_summary_timestamp_provenance,
)


class NotesWorker(QObject):
    outcome = pyqtSignal(object, object, object, str)
    progress = pyqtSignal(object, str)
    cleaned = pyqtSignal()

    def __init__(self, operation_id, context, config, factory):
        super().__init__()
        self.operation_id = operation_id
        self.context = context
        self.config = config
        self.factory = factory
        self.provider = None
        self.budget = 24000
        self.cancelled = Event()
        self.stage = "Starting"

    def report(self, stage):
        self.stage = stage
        self.progress.emit(self.context.meeting_id, stage)

    @pyqtSlot()
    def run(self):
        result, error = None, ""
        try:
            self.provider = self.factory(self.config)
            if isinstance(self.provider, OpenAICompatibleProvider):
                self.provider.set_cancel_event(self.cancelled)
            result = generate(
                self.provider,
                self.context.request,
                self.budget,
                self.report,
                self.cancelled.is_set,
            )
            if result is None:
                raise ValueError
            validate_summary_provider_result(self.context.request, result)
            validate_meeting_summary_timestamp_provenance(self.context.request, result)
        except Exception as exc:
            # Never forward exceptions, headers, raw response, or configuration.
            reason = "Check configuration and retry."
            if isinstance(exc, NotesBudgetError):
                reason = "Cannot condense within budget. Increase input budget or request shorter notes."
            elif isinstance(exc, SummaryProviderTransportError):
                reason = "Network error or timeout. Check connectivity and timeout."
            elif isinstance(exc, SummaryProviderRequestError):
                status = re.search(r"HTTP status ([0-9]{3})$", str(exc))
                reason = (
                    f"HTTP {status[1]}. " if status else ""
                ) + "Check key, model, quota or reduce input budget."
            elif isinstance(exc, (SummaryProviderResponseError, ValueError)):
                reason = "Invalid summary or citations. Retry with a structured JSON capable model."
            error = f"{self.stage} failed. {reason} No partial notes saved."
            result = None
        self.outcome.emit(self.operation_id, self.context, result, error)
        # Owner-thread result handling acknowledges before cleanup can begin.

    @pyqtSlot()
    def cleanup(self):
        try:
            complete = self.provider is None or (
                self.provider.shutdown() is True and not self.provider.cleanup_required
            )
        except Exception:
            complete = False
        if not complete:
            QTimer.singleShot(250, self.cleanup)
            return
        self.cleaned.emit()


class MeetingNotesController(QObject):
    changed = pyqtSignal(object, object)  # originating meeting, newly saved ID or None
    status = pyqtSignal(object, str)
    idle = pyqtSignal()
    cleanup_requested = pyqtSignal()

    def __init__(self, service, parent=None, provider_factory=OpenAICompatibleProvider):
        super().__init__(parent)
        self.service = service
        self.provider_factory = provider_factory
        self.closing = False
        self.worker = None
        self.worker_thread = None
        self.operation_id = None
        self.operation_meeting_id = None
        self._delivered = False
        self.manual_contexts = {}
        self.references = {}
        self.candidates = {}

    def _owner(self):
        if QThread.currentThread() != self.thread():
            raise RuntimeError("AI Notes controller requires its owner thread")

    @property
    def busy(self):
        return self.operation_id is not None

    def copy_request(self, meeting_id, copy=None, guidance=""):
        self._owner()
        context = self.service.prepare(meeting_id)
        rendered = render_portable_ai_meeting_request(
            replace(context.request, guidance=guidance)
        )
        if copy is not None:
            # Repeatable after restart when the input and instructions are unchanged.
            source = f"{meeting_id}/{context.generation_id}/{context.review_id}/{context.review_revision}/{rendered}"
            reference = "BUZZ-" + hashlib.sha256(source.encode("utf8")).hexdigest()[:16]
            rendered = rendered.replace(
                "Return exactly one JSON object.",
                f"Start your answer with a line containing only {reference} then return exactly one JSON object.",
                1,
            )
            copy(rendered)
            self.references[meeting_id] = reference
        else:
            self.references.pop(meeting_id, None)
        self.manual_contexts[meeting_id] = context
        return rendered

    def import_response(self, meeting_id, text, *, repair=False):
        self._owner()
        context = self.manual_contexts.get(meeting_id)
        reference = self.references.get(meeting_id)
        if reference:
            header, _, text = text.strip().partition("\n")
            if header.strip() != reference:
                raise NotesError("Wrong request reference")
        summary = self.service.import_response(context, text, repair=repair)
        return self._save_result(context, summary)

    def revise(self, artifact, summary):
        self._owner()
        from buzz.meeting.meeting_summary import MeetingSummaryFreshness

        if self.service.freshness(artifact) is not MeetingSummaryFreshness.FRESH:
            raise SourceChangedError("Cannot apply edits to an older transcript.")
        return self._save_result(self.service.prepare(artifact.meeting_id), summary)

    def _save_result(self, context, summary):
        self._owner()
        # Do not discard a candidate awaiting an intentional save retry.
        if context.meeting_id in self.candidates:
            raise NotesError(
                "Retry or discard the pending save before creating another summary."
            )
        candidate = self.service.candidate(context, summary)
        self.candidates[context.meeting_id] = candidate
        return self.retry_save(context.meeting_id)

    def retry_save(self, meeting_id):
        self._owner()
        candidate = self.candidates[meeting_id]
        try:
            artifact = self.service.save(candidate)
        except SourceChangedError:
            del self.candidates[meeting_id]
            raise
        del self.candidates[meeting_id]
        self.changed.emit(meeting_id, artifact.summary_id)
        if self.closing and not self.busy:
            self.idle.emit()
        return artifact

    def discard_save(self, meeting_id):
        self._owner()
        self.candidates.pop(meeting_id, None)
        self.changed.emit(meeting_id, None)
        if self.closing and not self.busy:
            self.idle.emit()

    def cancel(self):
        if self.worker and not self._delivered:
            self.worker.cancelled.set()
            self.status.emit(self.operation_meeting_id, "Cancelling…")

    def submit(self, meeting_id, config, guidance="", budget=24000):
        self._owner()
        if self.closing or self.busy:
            raise NotesError("API generation is busy or the application is closing.")
        if meeting_id in self.candidates:
            raise NotesError("Retry or discard the pending save first.")
        context = self.service.prepare(meeting_id)
        self.operation_id = uuid.uuid4()
        self.operation_meeting_id = meeting_id
        self._delivered = False
        self.worker_thread = QThread(self)
        self.worker = NotesWorker(
            self.operation_id, context, config, self.provider_factory
        )
        self.worker.budget = budget
        self.worker.context = replace(
            context, request=replace(context.request, guidance=guidance)
        )
        self.worker.progress.connect(self.status)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.outcome.connect(self._outcome)
        self.cleanup_requested.connect(self.worker.cleanup)
        self.worker.cleaned.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self._finished)
        self.worker_thread.start()
        self.status.emit(meeting_id, "Generating AI Notes…")
        self.changed.emit(meeting_id, None)

    @pyqtSlot(object, object, object, str)
    def _outcome(self, operation_id, context, summary, error):
        self._owner()
        if (
            operation_id != self.operation_id
            or context.meeting_id != self.operation_meeting_id
        ):
            return
        try:
            context = replace(context, request=replace(context.request, guidance=""))
            if self.worker.cancelled.is_set():
                self.status.emit(context.meeting_id, "Cancelled. No notes saved.")
            elif error:
                self.status.emit(context.meeting_id, error)
            else:
                self._save_result(context, summary)
                self.status.emit(context.meeting_id, "AI Notes saved.")
        except SourceChangedError:
            self.status.emit(
                context.meeting_id,
                "Source changed or cannot be verified. Result was not saved.",
            )
        except Exception:
            message = (
                "Save failed. Retry Save retains the same summary."
                if context.meeting_id in self.candidates
                else "API result failed validation. Nothing was saved."
            )
            self.status.emit(context.meeting_id, message)
        finally:
            self._delivered = True
            self.changed.emit(context.meeting_id, None)
            self.cleanup_requested.emit()

    @pyqtSlot()
    def _finished(self):
        self._owner()
        if self.worker_thread is None:
            return
        if not self._delivered or not self.worker_thread.wait(0):
            QTimer.singleShot(10, self._finished)
            return
        meeting_id = self.operation_meeting_id
        self.worker = None
        self.worker_thread.deleteLater()
        self.worker_thread = None
        self.operation_id = self.operation_meeting_id = None
        self.changed.emit(meeting_id, None)
        self.idle.emit()

    def close(self):
        self._owner()
        self.closing = True
        return not self.busy and not self.candidates

    def prepare(self, meeting_id):
        self._owner()
        return self.service.prepare(meeting_id)

    def history(self, meeting_id):
        self._owner()
        return self.service.history(meeting_id)

    def freshness(self, artifact):
        self._owner()
        return self.service.freshness(artifact)

    def selected(self, meeting_id, summary_id):
        self._owner()
        return self.service.selected(meeting_id, summary_id)

    def export(self, meeting_id, summary_id, path, *, acknowledged=False):
        self._owner()
        return self.service.export(
            meeting_id, summary_id, path, acknowledged=acknowledged
        )
