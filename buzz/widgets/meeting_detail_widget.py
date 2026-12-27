"""Reusable meeting-detail window backed by pure meeting services."""

from __future__ import annotations

import logging
from PyQt6.QtCore import QFile, QSaveFile, QIODevice, QUrl
from PyQt6.QtGui import QDesktopServices
from buzz.meeting.record_edits import meeting_title
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from buzz.locale import _
from buzz.settings.settings import Settings
from buzz.meeting.record_edits import current_lines, read_edits, save_edits
from buzz.meeting.final_transcription import (
    FinalTranscriptionConfig,
    FinalTranscriptionStatus,
)
from buzz.meeting.meeting_audio_tracks import MeetingTrackRole
from buzz.meeting.meeting_detail import (
    MeetingDetailError,
    MeetingDetailLoadError,
    MeetingDetailNotFoundError,
    MeetingDetailService,
    MeetingDetailSnapshot,
    MeetingDetailSpeakerReviewState,
    MeetingDetailTranscriptState,
)
from buzz.meeting.meeting_session import MeetingRemoteSourceKind
from buzz.meeting.meeting_storage import StoredMeetingAudioTrack
from buzz.widgets.meeting_speaker_generation import can_generate_review
from buzz.meeting.speaker_review import (
    MeetingSpeakerReview,
    MeetingSpeakerReviewService,
    ReviewedSpeaker,
    ReviewedSpeakerWord,
    SpeakerReviewConfigError,
    SpeakerReviewError,
    SpeakerReviewNotFoundError,
    SpeakerReviewStaleError,
    SpeakerReviewStatus,
)
from buzz.widgets.meeting_presentation import (
    format_audio_status,
    format_duration,
    format_meeting_datetime,
    format_meeting_state,
    format_remote_source,
)


def _speaker_label(speaker: ReviewedSpeaker) -> str:
    return speaker.display_name or _("Speaker {number}").format(
        number=speaker.ordinal + 1
    )


class MeetingSpeakerWordTableModel(QAbstractTableModel):
    """Scalable word projection preserving the persisted aggregate order."""

    _HEADERS = (
        lambda: _("Time"),
        lambda: _("Word"),
        lambda: _("Speaker"),
        lambda: _("Assignment"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._words: tuple[ReviewedSpeakerWord, ...] = ()
        self._speakers: dict[uuid.UUID, ReviewedSpeaker] = {}

    def replace_review(self, review: MeetingSpeakerReview | None) -> None:
        self.beginResetModel()
        self._words = () if review is None else review.words
        self._speakers = (
            {}
            if review is None
            else {speaker.id: speaker for speaker in review.speakers}
        )
        self.endResetModel()

    def word_at(self, row: int) -> ReviewedSpeakerWord:
        if row < 0 or row >= len(self._words):
            raise IndexError("word row is out of range")
        return self._words[row]

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._words)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._HEADERS)

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if (
            role == Qt.ItemDataRole.DisplayRole
            and orientation == Qt.Orientation.Horizontal
            and 0 <= section < len(self._HEADERS)
        ):
            return self._HEADERS[section]()
        return None

    def data(
        self,
        index: QModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        reviewed_word = self.word_at(index.row())
        word = reviewed_word.word
        speaker = self._speakers.get(reviewed_word.effective_speaker_id)
        speaker_text = "" if speaker is None else _speaker_label(speaker)
        if not reviewed_word.overridden:
            assignment = _("Inherited")
        elif reviewed_word.effective_speaker_id is None:
            assignment = _("Explicitly unassigned")
        else:
            assignment = _("Assigned")
        return (
            f"{word.local_start_ms / 1000:.2f}s",
            word.text,
            speaker_text,
            assignment,
        )[index.column()]


class TranscriptView(QPlainTextEdit):
    play_line = pyqtSignal()

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if (
            event.button() == Qt.MouseButton.LeftButton
            and not self.textCursor().hasSelection()
        ):
            self.play_line.emit()


class MeetingDetailWidget(QWidget):
    """One reusable detail window; every refresh re-reads all aggregates."""

    library_changed = pyqtSignal()

    def __init__(
        self,
        detail_service: MeetingDetailService,
        speaker_review_service: MeetingSpeakerReviewService,
        preview_player_factory: Callable[[Path], Any],
        parent: QWidget | None = None,
        flags: Qt.WindowType = Qt.WindowType.Widget,
        final_transcription=None,
        meeting_notes=None,
        speaker_generation=None,
    ) -> None:
        super().__init__(parent, flags)
        self._detail_service = detail_service
        self._speaker_reviews = speaker_review_service
        self._preview_player_factory = preview_player_factory
        self._current_meeting_id: uuid.UUID | None = None
        self._snapshot: MeetingDetailSnapshot | None = None
        self._preview_player: Any | None = None
        self._final_transcription = final_transcription
        self._meeting_notes = meeting_notes
        self._speaker_generation = speaker_generation
        self.notes_panel = None
        self.setWindowTitle(_("Meeting Details"))
        self.resize(1000, 760)
        self._build_ui()
        self._clear_presentation()
        if speaker_generation is not None:
            speaker_generation.changed.connect(self._generation_changed)

    def _build_ui(self) -> None:
        self.state_label = QLabel(self)
        self.state_label.setWordWrap(True)

        metadata_group = QGroupBox(_("Meeting"), self)
        metadata_layout = QFormLayout(metadata_group)
        self.date_value = QLabel(metadata_group)
        self.duration_value = QLabel(metadata_group)
        self.source_value = QLabel(metadata_group)
        self.meeting_state_value = QLabel(metadata_group)
        self.audio_status_value = QLabel(metadata_group)
        metadata_layout.addRow(_("Date / Start"), self.date_value)
        metadata_layout.addRow(_("Duration"), self.duration_value)
        metadata_layout.addRow(_("Remote source"), self.source_value)
        metadata_layout.addRow(_("Meeting state"), self.meeting_state_value)
        metadata_layout.addRow(_("Audio status"), self.audio_status_value)

        audio_group = QGroupBox(_("Audio Tracks"), self)
        audio_layout = QVBoxLayout(audio_group)
        self.audio_table = QTableWidget(0, 6, audio_group)
        self.audio_table.setHorizontalHeaderLabels(
            [
                _("Role"),
                _("Asset"),
                _("Duration"),
                _("Recording state"),
                _("Published"),
                _("Complete"),
            ]
        )
        self.audio_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        audio_layout.addWidget(self.audio_table)

        transcript_group = QGroupBox(_("Final Transcript"), self)
        transcript_layout = QVBoxLayout(transcript_group)
        self.transcript_state_label = QLabel(transcript_group)
        self.transcript_edit = TranscriptView(transcript_group)
        self.transcript_edit.play_line.connect(self._play_line)
        self.transcript_edit.setCenterOnScroll(True)
        actions = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(_("Find text (Enter)"))
        self.search.returnPressed.connect(self._find_text)
        actions.addWidget(self.search)
        self.correct_button = QPushButton(_("Correct line"))
        self.correct_button.clicked.connect(self._correct_line)
        actions.addWidget(self.correct_button)
        self.line_speaker = QComboBox()
        actions.addWidget(self.line_speaker)
        self.assign_lines = QPushButton(_("Assign selection"))
        self.assign_lines.clicked.connect(self._assign_lines)
        actions.addWidget(self.assign_lines)
        self.export_button = QPushButton(_("Export TXT"))
        self.export_button.clicked.connect(self._export_record)
        actions.addWidget(self.export_button)
        transcript_layout.addLayout(actions)
        self.record_player = QVBoxLayout()
        transcript_layout.addLayout(self.record_player)
        self.transcript_edit.setReadOnly(True)
        transcript_layout.addWidget(self.transcript_state_label)
        self.progress_label = QLabel()
        transcript_layout.addWidget(self.progress_label)
        self.retry_transcription_button = QPushButton(
            _("Retry final transcription"), transcript_group
        )
        self.retry_transcription_button.setVisible(
            self._final_transcription is not None
        )
        self.retry_transcription_button.clicked.connect(self._retry_transcription)
        versions = QHBoxLayout()
        self.versions = QComboBox()
        self.versions.activated.connect(self._version_changed)
        self.version_id = None
        versions.addWidget(self.versions)
        original = QPushButton(_("Original text…"))
        original.clicked.connect(self._original)
        versions.addWidget(original)
        self.reprocess_button = QPushButton(_("Transcribe again…"))
        self.reprocess_button.clicked.connect(self._reprocess)
        versions.addWidget(self.reprocess_button)
        versions.addWidget(self.retry_transcription_button)
        self.cancel_button = QPushButton(_("Cancel transcription"))
        self.cancel_button.clicked.connect(self._cancel_transcription)
        versions.addWidget(self.cancel_button)
        transcript_layout.addLayout(versions)
        transcript_layout.addWidget(self.transcript_edit)

        review_group = QGroupBox(_("Speaker Review"), self)
        review_layout = QVBoxLayout(review_group)
        self.review_state_label = QLabel(review_group)
        review_layout.addWidget(self.review_state_label)
        self.generate_review_button = QPushButton(
            _("Generate Speaker Review"), review_group
        )
        self.generate_review_button.setVisible(self._speaker_generation is not None)
        self.generate_review_button.clicked.connect(self._generate_review)
        self.generation_status_label = QLabel(review_group)
        self.generation_status_label.setWordWrap(True)
        self.count = QSpinBox()
        self.count.setRange(0, 8)
        self.count.setSpecialValueText(_("Auto"))
        self.count.setPrefix(_("Speakers per track: "))
        self.count.setVisible(self._speaker_generation is not None)
        review_layout.addWidget(self.count)
        review_layout.addWidget(self.generate_review_button)
        review_layout.addWidget(self.generation_status_label)

        review_splitter = QSplitter(Qt.Orientation.Horizontal, review_group)
        speaker_panel = QWidget(review_splitter)
        speaker_layout = QVBoxLayout(speaker_panel)
        self.speaker_list = QListWidget(speaker_panel)
        self.speaker_list.currentRowChanged.connect(self._speaker_selection_changed)
        self.name_edit = QLineEdit(speaker_panel)
        speaker_buttons = QHBoxLayout()
        self.save_name_button = QPushButton(_("Save Name"), speaker_panel)
        self.add_speaker_button = QPushButton(_("Add Speaker"), speaker_panel)
        self.preview_button = QPushButton(_("Preview"), speaker_panel)
        speaker_buttons.addWidget(self.save_name_button)
        speaker_buttons.addWidget(self.add_speaker_button)
        speaker_buttons.addWidget(self.preview_button)
        self.merge_target_combo = QComboBox(speaker_panel)
        self.merge_button = QPushButton(_("Merge Into..."), speaker_panel)
        self.complete_button = QPushButton(_("Mark Review Complete"), speaker_panel)
        speaker_layout.addWidget(self.speaker_list)
        speaker_layout.addWidget(self.name_edit)
        speaker_layout.addLayout(speaker_buttons)
        speaker_layout.addWidget(self.merge_target_combo)
        speaker_layout.addWidget(self.merge_button)
        speaker_layout.addWidget(self.complete_button)

        word_panel = QWidget(review_splitter)
        word_layout = QVBoxLayout(word_panel)
        self.word_model = MeetingSpeakerWordTableModel(word_panel)
        self.word_table = QTableView(word_panel)
        self.word_table.setModel(self.word_model)
        self.word_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.word_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.word_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.assign_speaker_combo = QComboBox(word_panel)
        word_buttons = QHBoxLayout()
        self.assign_button = QPushButton(_("Assign to Speaker"), word_panel)
        self.unassign_button = QPushButton(_("Explicitly Unassign"), word_panel)
        self.clear_override_button = QPushButton(_("Clear Override"), word_panel)
        word_buttons.addWidget(self.assign_button)
        word_buttons.addWidget(self.unassign_button)
        word_buttons.addWidget(self.clear_override_button)
        word_layout.addWidget(self.word_table)
        word_layout.addWidget(self.assign_speaker_combo)
        word_layout.addLayout(word_buttons)
        review_splitter.addWidget(speaker_panel)
        review_splitter.addWidget(word_panel)
        review_layout.addWidget(review_splitter, 1)
        self.mutation_error_label = QLabel(review_group)
        review_layout.addWidget(self.mutation_error_label)
        self.preview_host = QVBoxLayout()
        review_layout.addLayout(self.preview_host)

        self.save_name_button.clicked.connect(self._rename_speaker)
        self.add_speaker_button.clicked.connect(self._add_speaker)
        self.merge_button.clicked.connect(self._merge_speaker)
        self.preview_button.clicked.connect(self._preview_speaker)
        self.assign_button.clicked.connect(self._assign_word)
        self.unassign_button.clicked.connect(self._unassign_word)
        self.clear_override_button.clicked.connect(self._clear_word_override)
        self.complete_button.clicked.connect(self._mark_completed)

        layout = QVBoxLayout(self)
        # Load errors apply to the whole meeting, regardless of the active area.
        layout.addWidget(self.state_label)
        self.tabs = QTabWidget(self)
        layout.addWidget(self.tabs)
        self.tabs.addTab(transcript_group, _("Transcript"))
        self.tabs.addTab(review_group, _("Speakers"))
        if self._meeting_notes is not None:
            from buzz.widgets.meeting_notes_panel import MeetingNotesPanel
            from buzz.widgets.meeting_notes_configuration import NotesConfiguration

            self.notes_panel = MeetingNotesPanel(
                self._meeting_notes, NotesConfiguration(), self.tabs
            )
            self.tabs.addTab(self.notes_panel, _("AI Notes"))
            self.notes_panel.locate.connect(self._locate)
            notes = QPushButton(_("AI Notes"))
            notes.clicked.connect(lambda: self.tabs.setCurrentWidget(self.notes_panel))
            versions.addWidget(notes)
        info = QWidget(self.tabs)
        info_layout = QVBoxLayout(info)
        controls = QHBoxLayout()
        for label, callback in (
            (_("Rename…"), self._rename),
            (_("Open recording folder"), self._folder),
            (_("Delete meeting…"), self._delete),
        ):
            button = QPushButton(label)
            button.clicked.connect(callback)
            controls.addWidget(button)
        info_layout.addLayout(controls)
        info_layout.addWidget(metadata_group)
        info_layout.addWidget(audio_group, 1)
        self.caption_group = QGroupBox(_("Live captions (preliminary)"))
        caption_layout = QVBoxLayout(self.caption_group)
        self.saved_captions = QPlainTextEdit()
        self.saved_captions.setReadOnly(True)
        caption_layout.addWidget(self.saved_captions)
        info_layout.addWidget(self.caption_group, 1)
        self.tabs.addTab(info, _("Info"))

    def _folder(self):
        if self._snapshot and self._snapshot.meeting.microphone:
            path = self._snapshot.meeting.microphone.path.parent
            if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                return
        self.state_label.setText(_("Meeting folder unavailable."))

    def _rename(self):
        if not self._snapshot or not self._snapshot.meeting.microphone:
            return
        folder = self._snapshot.meeting.microphone.path.parent
        title, ok = QInputDialog.getText(
            self, _("Rename meeting"), _("Title"), text=meeting_title(folder)
        )
        if ok and title.strip():
            data = title.strip()[:256].encode("utf8")
            output = QSaveFile(str(folder / "title.txt"))
            if (
                not output.open(QIODevice.OpenModeFlag.WriteOnly)
                or output.write(data) != len(data)
                or not output.commit()
            ):
                self.state_label.setText(_("Cannot save meeting title."))
                return
            self.refresh()
            self.library_changed.emit()

    def _delete(self):
        if not self._snapshot:
            return
        identity = self._current_meeting_id
        if (
            QMessageBox.warning(
                self,
                _("Delete meeting"),
                _(
                    "Permanently delete all transcript versions, speaker edits and notes for this meeting and move its entire recording folder to Trash? Separate exports elsewhere remain."
                )
                + "\n"
                + str(identity),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        if (
            identity != self._current_meeting_id
            or (self._final_transcription and self._final_transcription.pending)
            or (self._speaker_generation and self._speaker_generation.busy)
            or (
                self._meeting_notes
                and (
                    self._meeting_notes.busy
                    or identity in self._meeting_notes.candidates
                )
            )
        ):
            self.state_label.setText(
                _("Finish processing or resolve pending saves first.")
            )
            return
        self._stop_preview()
        try:
            path = self._detail_service.delete_finished(identity)
        except Exception:
            self.state_label.setText(
                _("Could not delete meeting. Check recording status and storage.")
            )
            return
        if self._meeting_notes:
            self._meeting_notes.manual_contexts.pop(identity, None)
            self._meeting_notes.references.pop(identity, None)
        if path.exists() and not QFile.moveToTrash(str(path))[0]:
            QMessageBox.warning(
                self,
                _("Recording folder retained"),
                _("Database records deleted. Folder could not move to Trash: ")
                + str(path),
            )
        self.library_changed.emit()
        self._current_meeting_id = self._snapshot = None
        self.close()

    def _original(self):
        if not self._snapshot or not self._snapshot.transcript:
            return
        from PyQt6.QtWidgets import QDialog

        dialog = QDialog(self)
        dialog.setWindowTitle(_("Original transcript"))
        dialog.resize(740, 510)
        layout = QVBoxLayout(dialog)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        text = "\n".join(segment.text for segment in self._snapshot.transcript.segments)
        view.setPlainText(text)
        layout.addWidget(view)
        export = QPushButton(_("Export original TXT"))
        export.clicked.connect(lambda: self._export_record(original=text))
        layout.addWidget(export)
        dialog.exec()

    def _locate(self, generation, start):
        latest = (
            self._snapshot
            and self._snapshot.final_generation
            and not self.version_id
            and self._snapshot.final_generation.generation_id == generation
        )
        self.version_id = None if latest else generation
        self.refresh()
        if self._snapshot and self._snapshot.transcript and self._lines:
            for row, segment in enumerate(self._snapshot.transcript.segments):
                if segment.start_ns == start:
                    self.tabs.setCurrentIndex(0)
                    cursor = self.transcript_edit.textCursor()
                    cursor.setPosition(
                        self.transcript_edit.document()
                        .findBlockByNumber(row)
                        .position()
                    )
                    cursor.select(cursor.SelectionType.BlockUnderCursor)
                    self.transcript_edit.setTextCursor(cursor)
                    self.transcript_edit.centerCursor()
                    return
        self.state_label.setText(_("Source transcript unavailable."))

    def open_meeting(self, meeting_id: uuid.UUID) -> None:
        self.version_id = None
        if meeting_id != self._current_meeting_id:
            self.tabs.setCurrentIndex(0)
        self._stop_preview()
        self._current_meeting_id = meeting_id
        self._snapshot = None
        self._clear_presentation()
        self.refresh()

    def refresh(self) -> None:
        if self._current_meeting_id is None:
            return
        if self.notes_panel is not None:
            self.notes_panel.open_meeting(self._current_meeting_id)
        meeting_id = self._current_meeting_id
        self._snapshot = None
        self._clear_presentation()
        try:
            if self.version_id:
                snapshot = self._detail_service.load(meeting_id, self.version_id)
            else:
                snapshot = self._detail_service.load(meeting_id)
        except MeetingDetailNotFoundError:
            self.state_label.setText(_("Meeting not found."))
            return
        except MeetingDetailLoadError as exc:
            self.state_label.setText(
                _("Meeting data is corrupt.")
                if exc.corrupt
                else _("Could not load meeting.")
            )
            return
        except MeetingDetailError:
            logging.exception("Could not load meeting detail")
            self.state_label.setText(_("Could not load meeting."))
            return
        self.setWindowTitle(_("Meeting Details"))
        if snapshot.meeting.microphone:
            folder = snapshot.meeting.microphone.path.parent
            self.setWindowTitle(meeting_title(folder) or _("Meeting Details"))
            try:
                captions = (folder / "captions.txt").read_text(encoding="utf8")
            except (OSError, ValueError):
                captions = ""
            if captions:
                self.saved_captions.setPlainText(captions)
                self.caption_group.show()
                if not snapshot.transcript or not snapshot.transcript.segments:
                    self.transcript_edit.setPlainText(captions)
        self._snapshot = snapshot
        self.state_label.clear()
        self._render(snapshot)

    def _clear_presentation(self) -> None:
        self.generate_review_button.setEnabled(False)
        self.generation_status_label.clear()
        self.retry_transcription_button.setEnabled(False)
        self.cancel_button.hide()
        self.reprocess_button.setVisible(False)
        self.caption_group.hide()
        self.saved_captions.clear()
        self.progress_label.clear()
        self.versions.clear()
        self.versions.hide()
        self.state_label.clear()
        for label in (
            self.date_value,
            self.duration_value,
            self.source_value,
            self.meeting_state_value,
            self.audio_status_value,
            self.transcript_state_label,
            self.review_state_label,
            self.mutation_error_label,
        ):
            label.clear()
        self.audio_table.setRowCount(0)
        self.transcript_edit.clear()
        self.line_speaker.clear()
        self._lines = []
        for button in (self.correct_button, self.assign_lines, self.export_button):
            button.setEnabled(False)
        self.speaker_list.clear()
        self.name_edit.clear()
        self.merge_target_combo.clear()
        self.assign_speaker_combo.clear()
        self.word_model.replace_review(None)
        self._set_mutations_enabled(False)
        self._stop_preview()

    def _render(self, snapshot: MeetingDetailSnapshot) -> None:
        meeting = snapshot.meeting
        display_at = meeting.started_at or meeting.created_at
        self.date_value.setText(format_meeting_datetime(display_at))
        self.duration_value.setText(
            format_duration(
                None if meeting.duration_ns is None else meeting.duration_ns / 1e9
            )
        )
        self.source_value.setText(format_remote_source(meeting.remote_source_kind))
        self.meeting_state_value.setText(format_meeting_state(meeting.state))
        self.audio_status_value.setText(
            format_audio_status(meeting.audio_state, meeting.audio_outcome)
        )
        self._render_audio_tracks(
            tuple(
                track
                for track in (meeting.microphone, meeting.remote)
                if track is not None
                and not (
                    track.role is MeetingTrackRole.REMOTE
                    and meeting.remote_source_kind
                    is MeetingRemoteSourceKind.MICROPHONE_ONLY
                )
            )
        )
        self._render_transcript(snapshot)
        self._render_review(snapshot)

    def _render_audio_tracks(self, tracks: tuple[StoredMeetingAudioTrack, ...]) -> None:
        self.audio_table.setRowCount(len(tracks))
        for row, track in enumerate(tracks):
            values = (
                _("Microphone")
                if track.role is MeetingTrackRole.MICROPHONE
                else _("Remote"),
                _("Available") if track.asset_exists_at_load else _("Missing"),
                format_duration(track.duration_seconds),
                track.recording_state.name.replace("_", " ").title(),
                _("Yes") if track.published else _("No"),
                _("Yes") if track.complete else _("No"),
            )
            for column, value in enumerate(values):
                self.audio_table.setItem(row, column, QTableWidgetItem(value))

    def _version_changed(self, index):
        self.version_id = self.versions.itemData(index)
        self.refresh()

    def _cancel_transcription(self):
        self.cancel_button.setEnabled(False)
        self._final_transcription.cancel(self._snapshot.meeting)

    def _reprocess(self):
        size, ok = QInputDialog.getItem(
            self,
            _("New transcript"),
            _("Local Faster Whisper model (previous versions are kept)"),
            ["TINY", "BASE", "SMALL", "MEDIUM", "LARGEV3"],
            2,
            False,
        )
        if ok:
            self.version_id = None
            self._final_transcription.reprocess(
                self._current_meeting_id,
                FinalTranscriptionConfig(profile_version=2, whisper_model_size=size),
            )

    def _render_transcript(self, snapshot: MeetingDetailSnapshot) -> None:
        generation = snapshot.final_generation
        if self._final_transcription and generation:
            history = self._detail_service.history(self._current_meeting_id)
            self.versions.addItem(_("Current transcript"), None)
            for identity, created in history[1:]:
                self.versions.addItem(str(created), uuid.UUID(identity))
            self.versions.setVisible(len(history) > 1)
            if self.version_id:
                self.versions.setCurrentIndex(self.versions.findData(self.version_id))
            self.cancel_button.setEnabled(True)
            self.cancel_button.setVisible(
                not self.version_id
                and bool(self._final_transcription.pending)
                and generation.status
                in (
                    FinalTranscriptionStatus.QUEUED,
                    FinalTranscriptionStatus.IN_PROGRESS,
                )
            )
            self.reprocess_button.setVisible(not self.version_id)
            self.reprocess_button.setEnabled(not self._final_transcription.pending)
        upgrade = generation is None or generation.profile_version == 1
        self.retry_transcription_button.setText(
            _("Start transcription")
            if generation is None
            else _("Transcribe with speaker timing")
            if upgrade
            else _("Retry final transcription")
        )
        self.retry_transcription_button.setEnabled(
            self._final_transcription is not None
            and not self.version_id
            and not self._final_transcription.pending
            and (
                upgrade
                or generation.status
                in (FinalTranscriptionStatus.FAILED, FinalTranscriptionStatus.PARTIAL)
            )
        )
        state = snapshot.transcript_state
        if state is MeetingDetailTranscriptState.NOT_AVAILABLE:
            self.transcript_state_label.setText(_("Not available"))
            return
        if state is MeetingDetailTranscriptState.CORRUPT:
            self.transcript_state_label.setText(_("Transcript data is corrupt."))
            return
        if state is MeetingDetailTranscriptState.LOAD_FAILED:
            self.transcript_state_label.setText(_("Could not load transcript."))
            return
        generation = snapshot.final_generation
        assert generation is not None
        labels = {
            FinalTranscriptionStatus.QUEUED: _("Queued"),
            FinalTranscriptionStatus.IN_PROGRESS: _("In progress"),
            FinalTranscriptionStatus.COMPLETED: _("Completed"),
            FinalTranscriptionStatus.PARTIAL: _("Partial"),
            FinalTranscriptionStatus.FAILED: _("Failed"),
        }
        completed = sum(track.status.name == "COMPLETED" for track in generation.tracks)
        details = [t.error_message for t in generation.tracks if t.error_message]
        self.transcript_state_label.setText(labels[generation.status])
        self.progress_label.setWordWrap(True)
        self.progress_label.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_label.setText(
            f"{completed}/{len(generation.tracks)} tracks  " + " ".join(details)[:300]
        )
        if snapshot.transcript is not None and snapshot.transcript.segments:
            try:
                self._edits = read_edits(snapshot)
            except (ValueError, OSError):
                self.transcript_state_label.setText(
                    _("Corrections unavailable. Showing original.")
                )
                self.transcript_edit.setPlainText(
                    "\n".join(s.text for s in snapshot.transcript.segments)
                )
                return
            self._lines = list(current_lines(snapshot, self._edits))
            self.line_speaker.addItem(_("Unknown"), None)
            if snapshot.speaker_review:
                for speaker in snapshot.speaker_review.speakers:
                    self.line_speaker.addItem(_speaker_label(speaker), speaker.id)
            self.assign_lines.setEnabled(bool(self._lines and snapshot.speaker_review))
            self.correct_button.setEnabled(bool(self._lines))
            self.export_button.setEnabled(bool(self._lines))
            lines = []
            for segment, (text, speaker, confirmed) in zip(
                snapshot.transcript.segments, self._lines
            ):
                seconds = max(0, segment.start_ns // 1_000_000_000)
                stamp = f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}"
                label = _speaker_label(speaker) if speaker else _("Unknown")
                if speaker and not confirmed:
                    label += _(" (auto)")
                source = (
                    _("Mic")
                    if segment.source_role is MeetingTrackRole.MICROPHONE
                    else _("Remote")
                )
                lines.append(
                    f"{stamp}  {source} · {label}   " + " ".join(text.splitlines())
                )
            self.transcript_edit.setPlainText("\n".join(lines))

    def _find_text(self):
        if not self.transcript_edit.find(self.search.text()):
            self.transcript_edit.moveCursor(
                self.transcript_edit.textCursor().MoveOperation.Start
            )
            self.transcript_edit.find(self.search.text())

    def _save_line(self, row, value):
        try:
            save_edits(self._snapshot, self._edits, row, value)
        except (ValueError, OSError) as exc:
            self.state_label.setText(str(exc))
            return
        self.refresh()
        cursor = self.transcript_edit.textCursor()
        cursor.setPosition(
            self.transcript_edit.document().findBlockByNumber(row).position()
        )
        self.transcript_edit.setTextCursor(cursor)

    def _correct_line(self):
        row = self.transcript_edit.textCursor().blockNumber()
        original = self._snapshot
        value, ok = QInputDialog.getMultiLineText(
            self, _("Correct transcript"), _("Text (saved on OK)"), self._lines[row][0]
        )
        if ok and value.strip():
            if self._snapshot is not original:
                self.state_label.setText(
                    _("Transcript refreshed. Select the line again.")
                )
                return
            self._save_line(row, value.strip())

    def _assign_lines(self):
        cursor = self.transcript_edit.textCursor()
        doc = self.transcript_edit.document()
        first = doc.findBlock(cursor.selectionStart()).blockNumber()
        last = doc.findBlock(
            max(cursor.selectionStart(), cursor.selectionEnd() - 1)
        ).blockNumber()
        self._mutate(
            self._speaker_reviews.assign_segments,
            self._review().id,
            self._snapshot.transcript.segments[first : last + 1],
            self.line_speaker.currentData(),
        )

    def _export_record(self, checked=False, *, original=None):
        path, _filter = QFileDialog.getSaveFileName(
            self, _("Export transcript"), "meeting.txt", "Text (*.txt)"
        )
        if path:
            try:
                destination = Path(path)
                if destination.suffix.lower() != ".txt":
                    destination = Path(path + ".txt")
                with destination.open("x", encoding="utf8") as stream:
                    stream.write(
                        original
                        if original is not None
                        else self.transcript_edit.toPlainText()
                    )
            except OSError as exc:
                self.state_label.setText(str(exc))

    def _play_line(self):
        if not self._lines:
            return
        segment = self._snapshot.transcript.segments[
            self.transcript_edit.textCursor().blockNumber()
        ]
        meeting = self._snapshot.meeting
        track = (
            meeting.microphone
            if segment.source_role is MeetingTrackRole.MICROPHONE
            else meeting.remote
        )
        if not track or not track.asset_exists_at_load:
            self.state_label.setText(_("Recording unavailable"))
            return
        self._stop_preview()
        player = self._preview_player_factory(track.path)
        self._preview_player = player
        if isinstance(player, QWidget):
            self.record_player.addWidget(player)
            player.show()
        player.set_range((segment.local_start_ms, segment.local_end_ms))
        player.toggle_play()

    def _retry_transcription(self):
        if self._snapshot is None:
            return
        generation = self._snapshot.final_generation
        if generation is None or generation.profile_version == 1:
            self._final_transcription.request(
                self._current_meeting_id,
                FinalTranscriptionConfig(
                    profile_version=2,
                    whisper_model_size=Settings().value(
                        Settings.Key.MEETING_MODEL_SIZE, "SMALL"
                    ),
                ),
            )
        else:
            self._final_transcription.retry(generation.generation_id)
        self.retry_transcription_button.setEnabled(False)

    def _render_review(self, snapshot: MeetingDetailSnapshot) -> None:
        self._render_generation()
        labels = {
            MeetingDetailSpeakerReviewState.NOT_APPLICABLE: _("Not applicable"),
            MeetingDetailSpeakerReviewState.ABSENT: _("No speaker review"),
            MeetingDetailSpeakerReviewState.FRESH: _("Available"),
            MeetingDetailSpeakerReviewState.STALE: _("Speaker review is stale."),
            MeetingDetailSpeakerReviewState.CORRUPT: _("Speaker review is corrupt."),
            MeetingDetailSpeakerReviewState.LOAD_FAILED: _(
                "Could not load speaker review."
            ),
        }
        self.review_state_label.setText(labels[snapshot.speaker_review_state])
        review = snapshot.speaker_review
        self.word_model.replace_review(review)
        if review is None:
            self._set_mutations_enabled(False)
            return
        for speaker in review.speakers:
            item = QListWidgetItem(_speaker_label(speaker))
            item.setData(Qt.ItemDataRole.UserRole, speaker.id)
            self.speaker_list.addItem(item)
            self.assign_speaker_combo.addItem(_speaker_label(speaker), speaker.id)
        self._set_mutations_enabled(True)
        self.add_speaker_button.setEnabled(True)
        self.complete_button.setEnabled(
            review.status is not SpeakerReviewStatus.COMPLETED
        )
        if review.speakers:
            self.speaker_list.setCurrentRow(0)

    def _render_generation(self):
        controller = self._speaker_generation
        self.generate_review_button.setEnabled(
            controller is not None
            and not self.version_id
            and not controller.closing
            and not controller.busy
            and self._snapshot is not None
            and can_generate_review(self._snapshot)
        )
        self.generation_status_label.setText(
            controller.message_for(self._current_meeting_id)
            if controller is not None
            else ""
        )

    def _generate_review(self):
        if (
            self._speaker_generation is not None
            and self._current_meeting_id is not None
        ):
            if self.count.value():
                self._speaker_generation.submit(
                    self._current_meeting_id, self.count.value()
                )
            else:
                self._speaker_generation.submit(self._current_meeting_id)

    def _generation_changed(self, meeting_id):
        if meeting_id == self._current_meeting_id:
            self.refresh()
        else:
            self._render_generation()

    def _set_mutations_enabled(self, enabled: bool) -> None:
        for widget in (
            self.name_edit,
            self.save_name_button,
            self.add_speaker_button,
            self.merge_target_combo,
            self.merge_button,
            self.preview_button,
            self.assign_speaker_combo,
            self.assign_button,
            self.unassign_button,
            self.clear_override_button,
            self.complete_button,
        ):
            widget.setEnabled(enabled)

    def _review(self) -> MeetingSpeakerReview | None:
        return None if self._snapshot is None else self._snapshot.speaker_review

    def _selected_speaker(self) -> ReviewedSpeaker | None:
        review = self._review()
        item = self.speaker_list.currentItem()
        if review is None or item is None:
            return None
        speaker_id = item.data(Qt.ItemDataRole.UserRole)
        return next(
            (speaker for speaker in review.speakers if speaker.id == speaker_id), None
        )

    def _speaker_selection_changed(self, _row: int) -> None:
        review = self._review()
        selected = self._selected_speaker()
        self.merge_target_combo.clear()
        if review is None or selected is None:
            self.name_edit.clear()
            return
        self.name_edit.setText(selected.display_name or "")
        for speaker in review.speakers:
            if speaker.id != selected.id:
                self.merge_target_combo.addItem(_speaker_label(speaker), speaker.id)
        self.merge_button.setEnabled(self.merge_target_combo.count() > 0)
        self.preview_button.setEnabled(self._preview_candidate(selected) is not None)

    def _selected_word(self) -> ReviewedSpeakerWord | None:
        rows = self.word_table.selectionModel().selectedRows()
        return None if not rows else self.word_model.word_at(rows[0].row())

    def _rename_speaker(self) -> None:
        review, speaker = self._review(), self._selected_speaker()
        if review is None or speaker is None:
            return
        self._mutate(
            self._speaker_reviews.rename_speaker,
            review.id,
            speaker.id,
            self.name_edit.text(),
        )

    def _add_speaker(self) -> None:
        review = self._review()
        if review is not None:
            self._mutate(
                self._speaker_reviews.create_speaker,
                review.id,
                self.name_edit.text(),
            )

    def _merge_speaker(self) -> None:
        review, source = self._review(), self._selected_speaker()
        target_id = self.merge_target_combo.currentData()
        if review is None or source is None or target_id is None:
            return
        reply = QMessageBox.question(
            self,
            _("Merge Speakers"),
            _("Merge the selected speaker into the target speaker?"),
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._mutate(
                self._speaker_reviews.merge_speakers,
                review.id,
                source.id,
                target_id,
            )

    def _assign_word(self) -> None:
        review, word = self._review(), self._selected_word()
        speaker_id = self.assign_speaker_combo.currentData()
        if review is None or word is None or speaker_id is None:
            return
        self._mutate(
            self._speaker_reviews.assign_word,
            review.id,
            word.word.source_role,
            word.word.source_word_ordinal,
            speaker_id,
        )

    def _unassign_word(self) -> None:
        review, word = self._review(), self._selected_word()
        if review is not None and word is not None:
            self._mutate(
                self._speaker_reviews.unassign_word,
                review.id,
                word.word.source_role,
                word.word.source_word_ordinal,
            )

    def _clear_word_override(self) -> None:
        review, word = self._review(), self._selected_word()
        if review is not None and word is not None:
            self._mutate(
                self._speaker_reviews.clear_word_override,
                review.id,
                word.word.source_role,
                word.word.source_word_ordinal,
            )

    def _mark_completed(self) -> None:
        review = self._review()
        if review is not None:
            self._mutate(self._speaker_reviews.mark_completed, review.id)

    def _mutate(self, operation: Callable[..., object], *args: object) -> None:
        self.mutation_error_label.clear()
        try:
            operation(*args)
        except SpeakerReviewStaleError:
            self.refresh()
            return
        except SpeakerReviewNotFoundError:
            self.refresh()
            return
        except SpeakerReviewConfigError as exc:
            self.mutation_error_label.setText(str(exc))
            return
        except SpeakerReviewError:
            logging.exception("Could not update speaker review")
            self.mutation_error_label.setText(_("Could not update speaker review."))
            self.refresh()
            return
        self.refresh()

    def _preview_candidate(
        self, speaker: ReviewedSpeaker
    ) -> tuple[Path, int, int] | None:
        snapshot, review = self._snapshot, self._review()
        if snapshot is None or review is None:
            return None
        cluster_keys = {
            cluster.machine_speaker
            for cluster in review.clusters
            if cluster.reviewed_speaker_id == speaker.id
        }
        for turn in review.turns:
            if turn.local_end_ms <= turn.local_start_ms:
                continue
            if not any(
                key.source_role is turn.source_role
                and key.speaker_index == turn.speaker_index
                for key in cluster_keys
            ):
                continue
            track = (
                snapshot.meeting.microphone
                if turn.source_role is MeetingTrackRole.MICROPHONE
                else snapshot.meeting.remote
            )
            if track is None or not track.asset_exists_at_load:
                continue
            return track.path, turn.local_start_ms, turn.local_end_ms
        return None

    def _preview_speaker(self) -> None:
        speaker = self._selected_speaker()
        if speaker is None:
            return
        candidate = self._preview_candidate(speaker)
        if candidate is None:
            return
        path, start_ms, end_ms = candidate
        self._stop_preview()
        player = self._preview_player_factory(path)
        self._preview_player = player
        if isinstance(player, QWidget):
            self.preview_host.addWidget(player)
            player.show()
        player.set_range((start_ms, end_ms))
        player.toggle_play()

    def _stop_preview(self) -> None:
        player, self._preview_player = self._preview_player, None
        if player is None:
            return
        stop = getattr(player, "stop", None)
        if callable(stop):
            stop()
        if isinstance(player, QWidget):
            player.close()
            player.deleteLater()

    def closeEvent(self, event) -> None:
        if self.notes_panel is not None:
            self.notes_panel.closed = True
        self._stop_preview()
        super().closeEvent(event)


__all__ = ["MeetingDetailWidget", "MeetingSpeakerWordTableModel"]
