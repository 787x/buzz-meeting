import logging
import os
import shutil
import tempfile
import threading
from functools import partial
import uuid
from typing import List
from unittest.mock import Mock, call, patch
from uuid import UUID

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QSize, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QApplication,
    QMessageBox,
    QPushButton,
    QToolBar,
    QTableView,
)
from pytestqt.qtbot import QtBot

from buzz import metadata_cache
from buzz.locale import _
from buzz.meeting.meeting_library import MeetingLibraryService
from buzz.meeting.meeting_detail import MeetingDetailNotFoundError, MeetingDetailService
from buzz.meeting.meeting_session import MeetingRemoteSourceKind
from buzz.meeting.speaker_review import MeetingSpeakerReviewService
from buzz.db.entity.transcription import Transcription
from buzz.db.service.transcription_service import TranscriptionService
from buzz.model_loader import TranscriptionModel, ModelType, WhisperModelSize
from buzz.transcriber.transcriber import (
    Task,
    OutputFormat,
    Segment,
    FileTranscriptionTask,
)
from buzz.transcriber.whisper_file_transcriber import (
    WhisperFileTranscriber,
    check_file_has_audio_stream,
)
from buzz.widgets.main_window import MainWindow as ProductionMainWindow
from buzz.widgets.meetings_library_widget import MeetingsLibraryWidget
from buzz.widgets.preferences_dialog.models.file_transcription_preferences import (
    FileTranscriptionPreferences,
)
from buzz.widgets.transcriber.file_transcriber_widget import FileTranscriberWidget
from buzz.widgets.transcription_tasks_table_widget import (
    TranscriptionTasksTableWidget,
)
from tests.widgets.meetings_library_widget_test import make_entry
from buzz.settings.settings import Settings
from buzz.transcriber.transcriber import FileTranscriptionOptions, TranscriptionOptions
from buzz.widgets.transcriber.speaker_identification_options_widget import (
    SpeakerIdentificationOptions,
)
from buzz.widgets.transcription_tasks_table_widget import Column

mock_transcriptions: List[Transcription] = [
    Transcription(status="completed"),
    Transcription(status="canceled"),
    Transcription(status="failed", error_message=_("Error")),
]
fake_meeting_library_service = Mock(spec=MeetingLibraryService)
fake_meeting_detail_service = Mock(spec=MeetingDetailService)
fake_speaker_review_service = Mock(spec=MeetingSpeakerReviewService)
fake_preview_player_factory = Mock()
MainWindow = partial(
    ProductionMainWindow,
    meeting_detail_service=fake_meeting_detail_service,
    meeting_speaker_review_service=fake_speaker_review_service,
    preview_player_factory=fake_preview_player_factory,
)


@pytest.fixture(scope="session")
def qapp_cls():
    return QApplication


@pytest.fixture(autouse=True)
def disable_plugin_initialization(monkeypatch):
    # Keep unrelated window tests independent of host GPU detection and the
    # delayed installer dialog. The prompt tests supply their own device state.
    monkeypatch.setattr("buzz.cuda_manager.is_nvidia_gpu_present", lambda: False)
    monkeypatch.setattr(
        "buzz.widgets.main_window.PluginManager.initialize", lambda self: None
    )


def get_test_asset(filename: str):
    return os.path.join(os.path.dirname(__file__), "../../testdata/", filename)


class _LocalArtifactWhisperFileTranscriber(WhisperFileTranscriber):
    """Keep MainWindow URL coverage independent of a downloaded ASR model."""

    seen_tasks = []

    def transcribe(self) -> List[Segment]:
        type(self).seen_tasks.append(self.transcription_task)
        self.progress.emit((0, 100))
        check_file_has_audio_stream(self.transcription_task.file_path)
        self.progress.emit((100, 100))
        return [Segment(start=0, end=100, text="local test transcript")]


class _LocalModel(TranscriptionModel):
    def __init__(self, model_path: str):
        super().__init__(
            model_type=ModelType.WHISPER,
            whisper_model_size=WhisperModelSize.TINY,
        )
        self.model_path = model_path

    def get_local_model_path(self):
        return self.model_path
@pytest.fixture(autouse=True)
def restore_file_transcriber_preferences():
    """MainWindow uses the real app settings, and FileTranscriberWidget saves its
    preferences (e.g. the TXT export format used in these tests) on close.
    Snapshot the group and restore it so tests don't leak into user settings."""
    settings = Settings().settings
    settings.beginGroup("file_transcriber")
    snapshot = {key: settings.value(key) for key in settings.allKeys()}
    settings.endGroup()

    yield

    settings.beginGroup("file_transcriber")
    settings.remove("")
    for key, value in snapshot.items():
        settings.setValue(key, value)
    settings.endGroup()
    settings.sync()


class TestMainWindow:
    def test_meetings_action_reuses_one_window_and_refreshes_once_per_trigger(
        self, qtbot, transcription_service
    ):
        meeting_service = Mock(spec=MeetingLibraryService)
        library_window = Mock()
        with patch(
            "buzz.widgets.main_window.MeetingsLibraryWidget",
            return_value=library_window,
        ) as library_widget_type:
            window = MainWindow(transcription_service, meeting_service)
            qtbot.add_widget(window)

            window.menu_bar.meetings_action.trigger()

            library_widget_type.assert_called_once_with(
                service=meeting_service,
                parent=window,
                flags=Qt.WindowType.Window,
            )
            assert window.meetings_library_widget is library_window
            library_window.refresh.assert_called_once_with()
            library_window.show.assert_called_once_with()
            library_window.raise_.assert_called_once_with()
            library_window.activateWindow.assert_called_once_with()

            window.menu_bar.meetings_action.trigger()

            library_widget_type.assert_called_once()
            assert library_window.refresh.call_count == 2
            assert library_window.show.call_count == 2
            assert library_window.raise_.call_count == 2
            assert library_window.activateWindow.call_count == 2

            library_window.close()
            window.menu_bar.meetings_action.trigger()

            library_widget_type.assert_called_once()
            assert window.meetings_library_widget is library_window
            assert library_window.refresh.call_count == 3
            window.close()

    def test_real_meetings_window_survives_close_and_is_reused(
        self, qtbot, transcription_service
    ):
        application = QApplication.instance()
        assert application is not None
        meeting_service = Mock(spec=MeetingLibraryService)
        meeting_service.list_meetings.return_value = ()

        with (
            patch(
                "buzz.widgets.application.setup_app_db",
                side_effect=AssertionError("real app database must not be opened"),
            ) as setup_app_db,
            patch(
                "buzz.widgets.application.Posthog",
                side_effect=AssertionError("telemetry must not be initialized"),
            ) as posthog,
        ):
            window = MainWindow(transcription_service, meeting_service)
            qtbot.add_widget(window)

            window.on_meetings_action_triggered()

            widget = window.meetings_library_widget
            assert isinstance(widget, MeetingsLibraryWidget)
            assert meeting_service.list_meetings.call_count == 1
            assert widget.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose) is False
            widget.source_filter.setCurrentIndex(
                widget.source_filter.findData(MeetingRemoteSourceKind.APPLICATION)
            )
            assert meeting_service.list_meetings.call_count == 1
            original_identity = widget

            widget.close()
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            QApplication.processEvents()

            assert not sip.isdeleted(widget)
            assert widget.table_model.rowCount() == 0

            window.on_meetings_action_triggered()

            assert window.meetings_library_widget is original_identity
            assert meeting_service.list_meetings.call_count == 2
            assert not sip.isdeleted(widget)
            assert widget.table_model.rowCount() == 0
            assert (
                widget.source_filter.currentData()
                == MeetingRemoteSourceKind.APPLICATION
            )
            assert widget.state_label.text() == _("No meetings yet.")
            assert QApplication.instance() is application
            setup_app_db.assert_not_called()
            posthog.assert_not_called()
            window.close()

    def test_library_new_meeting_routes_once_and_reuses_existing_capture_workflow(
        self, qtbot, transcription_service
    ):
        service = Mock(spec=MeetingLibraryService)
        service.list_meetings.return_value = ()
        controller = Mock(active=False)
        capture = Mock()
        window = MainWindow(
            transcription_service, service, meeting_controller=controller
        )
        qtbot.add_widget(window)
        with (
            patch.object(window, "on_new_meeting", wraps=window.on_new_meeting) as new,
            patch(
                "buzz.widgets.main_window.MeetingCaptureWidget", return_value=capture
            ) as capture_type,
        ):
            window.on_meetings_action_triggered()
            library = window.meetings_library_widget
            library.new_meeting_button.click()
            new.assert_called_once_with()
            capture_type.assert_called_once_with(controller, window)
            assert window.meeting_capture_widget is capture
            capture.show.assert_called_once_with()
            capture.raise_.assert_called_once_with()
            capture.activateWindow.assert_called_once_with()
            library.close()
            window.on_meetings_action_triggered()
            assert window.meetings_library_widget is library
            library.new_meeting_button.click()
            assert new.call_count == 2
            capture_type.assert_called_once()
            assert capture.show.call_count == 2
            assert service.list_meetings.call_count == 2
            controller.start.assert_not_called()
        window.close()

    def test_library_controls_open_uuid_through_reused_detail_without_starting_work(
        self, qtbot, transcription_service
    ):
        service = Mock(spec=MeetingLibraryService)
        first = make_entry(1)
        selected = make_entry(2, remote_source_kind=MeetingRemoteSourceKind.APPLICATION)
        service.list_meetings.return_value = (first, selected)
        controller = Mock(active=False)
        final, notes, speakers = Mock(), Mock(), Mock()
        detail = Mock()
        window = MainWindow(
            transcription_service,
            service,
            meeting_controller=controller,
            meeting_final=final,
            meeting_notes=notes,
            meeting_speakers=speakers,
        )
        qtbot.add_widget(window)
        with patch(
            "buzz.widgets.main_window.MeetingDetailWidget", return_value=detail
        ) as detail_type:
            window.on_meetings_action_triggered()
            library = window.meetings_library_widget
            library.source_filter.setCurrentIndex(
                library.source_filter.findData(MeetingRemoteSourceKind.APPLICATION)
            )
            library.table_view.selectRow(0)
            library.refresh_button.click()
            assert service.list_meetings.call_count == 2
            detail_type.assert_not_called()
            library.open_meeting_button.click()
            library.table_view.doubleClicked.emit(library.table_model.index(0, 0))
            qtbot.keyClick(library.table_view, Qt.Key.Key_Return)
            detail_type.assert_called_once()
            assert window.meeting_detail_widget is detail
            assert detail.open_meeting.call_args_list == [call(selected.session_id)] * 3
            assert window.centralWidget() is window.table_widget
            assert window.meeting_capture_widget is None
            controller.start.assert_not_called()
            final.request.assert_not_called()
            notes.request.assert_not_called()
            speakers.request.assert_not_called()
        window.close()

    def test_meetings_library_does_not_replace_legacy_central_widget(
        self, qtbot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        assert window.centralWidget() is window.table_widget
        assert isinstance(window.centralWidget(), TranscriptionTasksTableWidget)
        window.close()

    def test_meeting_library_uuid_opens_and_reuses_one_detail_window(
        self, qtbot, transcription_service
    ):
        detail_window = Mock()
        first = UUID(int=1)
        second = UUID(int=2)
        with patch(
            "buzz.widgets.main_window.MeetingDetailWidget",
            return_value=detail_window,
        ) as detail_widget_type:
            window = MainWindow(transcription_service, fake_meeting_library_service)
            qtbot.add_widget(window)

            window.on_meeting_open_requested(first)
            window.on_meeting_open_requested(second)

        detail_widget_type.assert_called_once_with(
            detail_service=fake_meeting_detail_service,
            speaker_review_service=fake_speaker_review_service,
            final_transcription=None,
            meeting_notes=None,
            speaker_generation=None,
            preview_player_factory=fake_preview_player_factory,
            parent=window,
            flags=Qt.WindowType.Window,
        )
        assert window.meeting_detail_widget is detail_window
        assert detail_window.open_meeting.call_args_list == [call(first), call(second)]
        assert detail_window.show.call_count == 2
        assert detail_window.raise_.call_count == 2
        assert detail_window.activateWindow.call_count == 2
        window.close()

    def test_real_meeting_detail_widget_close_reopen_keeps_same_qt_object(
        self, qtbot, transcription_service
    ):
        detail_service = Mock(spec=MeetingDetailService)
        detail_service.load.side_effect = MeetingDetailNotFoundError("missing")
        review_service = Mock(spec=MeetingSpeakerReviewService)
        window = ProductionMainWindow(
            transcription_service,
            fake_meeting_library_service,
            detail_service,
            review_service,
            Mock(),
        )
        qtbot.add_widget(window)
        meeting_id = UUID(int=3)

        window.on_meeting_open_requested(meeting_id)
        detail = window.meeting_detail_widget
        assert detail is not None
        assert not detail.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        detail.close()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        QApplication.processEvents()
        assert not sip.isdeleted(detail)

        window.on_meeting_open_requested(UUID(int=4))
        assert window.meeting_detail_widget is detail
        assert not sip.isdeleted(detail)
        window.close()

    def test_should_set_window_title_and_icon(self, qtbot, transcription_service):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        assert window.windowTitle() == "Buzz"
        assert window.windowIcon().pixmap(QSize(64, 64)).isNull() is False
        window.close()

    def test_file_quit_action_quits_through_system_tray(
        self, qtbot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        with patch.object(window.system_tray, "quit") as quit_mock:
            window.menu_bar.quit_action.trigger()

        quit_mock.assert_called_once()
        window.close()

    def test_tray_quit_retries_after_meeting_cleanup(self, qtbot, transcription_service):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        window.meeting_final = Mock()
        window.meeting_final.close.side_effect = [False, True]
        with patch.object(window.system_tray.app, "quit") as quit_app:
            window.system_tray.quit()
            quit_app.assert_not_called()
            assert not window.system_tray.closed
            qtbot.waitUntil(lambda: window.system_tray.closed)
            quit_app.assert_called_once()
        assert window.meeting_final.close.call_count == 2

    def test_queue_busy_changes_are_serialized_on_gui_thread(
        self, qtbot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        window.sleep_inhibitor = Mock()

        background_emit = threading.Thread(
            target=lambda: window.transcriber_worker.queue_busy_changed.emit(False)
        )
        background_emit.start()
        background_emit.join()
        window.transcriber_worker.queue_busy_changed.emit(True)

        qtbot.wait_until(
            lambda: window.sleep_inhibitor.set_busy.call_count == 2,
            timeout=1000,
        )
        assert window.sleep_inhibitor.set_busy.call_args_list == [
            call(False),
            call(True),
        ]
        window.close()

    @staticmethod
    def _schedule_cuda_prompt(window: MainWindow):
        """Run _maybe_show_cuda_prompt as on a machine with an NVIDIA GPU and
        CPU-only torch, without touching the real CUDA_PROMPT_SHOWN setting."""
        window.settings = Mock()
        window.settings.value.return_value = False
        with patch("buzz.cuda_manager.is_nvidia_gpu_present", return_value=True), \
                patch("buzz.cuda_manager.should_offer_cuda_prompt", return_value=True), \
                patch("buzz.cuda_manager.is_cuda_torch_installed", return_value=False):
            window._maybe_show_cuda_prompt()

    def test_cuda_prompt_shows_after_delay(self, qtbot: QtBot, transcription_service):
        with patch("buzz.cuda_manager.is_nvidia_gpu_present", return_value=False):
            window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        with patch("buzz.widgets.cuda_installer_widget.CudaInstallerDialog") as dialog:
            self._schedule_cuda_prompt(window)
            qtbot.waitUntil(lambda: dialog.called, timeout=2000)

        dialog.assert_called_once_with(window)

    def test_cuda_prompt_cancelled_on_close_before_deletion(
        self, qtbot: QtBot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.addWidget(window)
        with patch("buzz.widgets.cuda_installer_widget.CudaInstallerDialog") as dialog:
            self._schedule_cuda_prompt(window)
            assert window.close()
            qtbot.wait(800)
            dialog.assert_not_called()

    def test_cuda_prompt_does_not_fire_after_window_is_deleted(
        self, qtbot: QtBot, transcription_service
    ):
        with patch("buzz.cuda_manager.is_nvidia_gpu_present", return_value=False):
            window = MainWindow(transcription_service, fake_meeting_library_service)

        with patch("buzz.widgets.cuda_installer_widget.CudaInstallerDialog") as dialog:
            self._schedule_cuda_prompt(window)
            # The window goes away before the 500 ms prompt delay is up.
            window.close()
            sip.delete(window)
            qtbot.wait(800)

        dialog.assert_not_called()

    def test_should_run_file_transcription_task(
        self, qtbot: QtBot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)

        self._import_file_and_start_transcription(window)

        open_transcript_action = self._get_toolbar_action(window, _("Open Transcript"))
        assert open_transcript_action.isEnabled() is False

        table_widget = self._get_tasks_table(window)
        qtbot.wait_until(
            self._get_assert_task_status_callback(table_widget, 0, "completed"),
            timeout=2 * 60 * 1000,
        )

        table_widget.setCurrentIndex(table_widget.model().index(0, 0))
        assert open_transcript_action.isEnabled()
        window.close()

    @pytest.mark.parametrize("url", [None, "https://example.com/audio.mp3"])
    def test_imported_tasks_get_speaker_identification_options(
        self, qtbot: QtBot, transcription_service, url
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        file_paths = None if url else [
            get_test_asset("whisper-french.mp3"),
            get_test_asset("whisper-french.mp3"),
        ]

        with patch.object(window, "add_task") as add_task:
            window.on_file_transcriber_triggered((
                TranscriptionOptions(),
                FileTranscriptionOptions(file_paths=file_paths, url=url),
                "/path/to/model",
                SpeakerIdentificationOptions(
                    identify_speakers=True,
                    speaker_diarizer="sortformer",
                    speaker_count=None,
                    merge_speaker_sentences=False,
                ),
            ))

        tasks = [call[0][0] for call in add_task.call_args_list]
        assert len(tasks) == (1 if url else 2)
        for task in tasks:
            assert task.identify_speakers is True
            assert task.speaker_diarizer == "sortformer"
            assert task.speaker_count is None
            assert task.merge_speaker_sentences is False
        window.close()

    @staticmethod
    def _folder_watch_task() -> FileTranscriptionTask:
        file_path = get_test_asset("whisper-french.mp3")
        return FileTranscriptionTask(
            file_path=file_path,
            original_file_path=file_path,
            transcription_options=TranscriptionOptions(),
            file_transcription_options=FileTranscriptionOptions(
                file_paths=[file_path]
            ),
            model_path="",
            source=FileTranscriptionTask.Source.FOLDER_WATCH,
        )

    def test_folder_watch_task_is_listed_at_once_and_transcribed_once_settled(
        self, qtbot: QtBot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        task = self._folder_watch_task()

        with patch.object(window.transcriber_worker, "add_task") as add_task:
            window.on_folder_watch_task_found(task)
            assert transcription_service.is_transcription_queued(task.uid)
            add_task.assert_not_called()

            window.on_folder_watch_task_settled(task)
            add_task.assert_called_once_with(task)

        window.close()

    def test_folder_watch_task_stopped_before_it_settles_is_not_transcribed(
        self, qtbot: QtBot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        task = self._folder_watch_task()

        with patch.object(window.transcriber_worker, "add_task") as add_task:
            window.on_folder_watch_task_found(task)
            transcription_service.update_transcription_as_canceled(task.uid)

            window.on_folder_watch_task_settled(task)
            add_task.assert_not_called()

        window.close()

    def test_folder_watch_task_deleted_before_it_settles_is_not_transcribed(
        self, qtbot: QtBot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        task = self._folder_watch_task()

        with patch.object(window.transcriber_worker, "add_task") as add_task:
            window.on_folder_watch_task_found(task)

            table_widget = self._get_tasks_table(window)
            table_widget.selectRow(0)
            self._press_delete(table_widget)
            assert table_widget.model().rowCount() == 0

            window.on_folder_watch_task_settled(task)
            add_task.assert_not_called()

        window.close()

    def test_folder_watch_task_discarded_before_it_settles_is_canceled(
        self, qtbot: QtBot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)
        task = self._folder_watch_task()

        window.on_folder_watch_task_found(task)
        window.on_folder_watch_task_discarded(task)

        transcription = transcription_service.transcription_dao.find_by_id(
            str(task.uid)
        )
        assert transcription.status == FileTranscriptionTask.Status.CANCELED.value
        window.close()

    @staticmethod
    def _get_tasks_table(window: MainWindow) -> QTableView:
        return window.findChild(QTableView)

    def test_should_run_url_import_file_transcription_task(
        self, qtbot: QtBot, db, transcription_service, monkeypatch, tmp_path
    ):
        source_url = (
            "https://github.com/chidiwilliams/buzz/raw/main/testdata/whisper-french.mp3"
        )

        class FakeYoutubeDL:
            extract_calls = []
            download_calls = []

            def __init__(self, options):
                self.options = options

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def extract_info(self, requested_url, download):
                type(self).extract_calls.append((requested_url, download))
                if requested_url != source_url:
                    raise ValueError(f"unexpected URL: {requested_url}")
                assert download is True
                path = self.options["outtmpl"] % {"ext": "mp3"}
                shutil.copyfile(get_test_asset("whisper-french.mp3"), path)
                type(self).download_calls.append((requested_url,))
                return {"title": "whisper-french.mp3", "filepath": path}

        monkeypatch.setattr(
            "yt_dlp.YoutubeDL", FakeYoutubeDL
        )
        monkeypatch.setattr(
            "buzz.transcriber.whisper_file_transcriber.WhisperFileTranscriber",
            _LocalArtifactWhisperFileTranscriber,
        )

        local_model_path = tmp_path / "local-test-model.pt"
        local_model_path.write_bytes(b"local test model")
        model = _LocalModel(str(local_model_path))
        preferences = FileTranscriptionPreferences(
            language=None,
            task=Task.TRANSCRIBE,
            model=model,
            word_level_timings=False,
            extract_speech=False,
            initial_prompt="",
            enable_llm_translation=False,
            llm_prompt="",
            llm_model="",
            output_formats={OutputFormat.TXT},
        )
        monkeypatch.setattr(
            FileTranscriberWidget,
            "load_preferences",
            lambda _self: preferences,
        )
        _LocalArtifactWhisperFileTranscriber.seen_tasks = []

        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        with (
            patch(
                "buzz.widgets.import_url_dialog.ImportURLDialog.prompt"
            ) as prompt_mock,
            patch(
                "buzz.widgets.main_window.QFileDialog.getOpenFileNames",
                side_effect=AssertionError("file import dialog must not open"),
            ),
        ):
            prompt_mock.return_value = source_url
            window.menu_bar.import_url_action.trigger()

        file_transcriber_widget: FileTranscriberWidget = window.findChild(
            FileTranscriberWidget
        )
        run_button: QPushButton = file_transcriber_widget.findChild(QPushButton)
        run_button.click()

        table_widget = self._get_tasks_table(window)
        qtbot.wait_until(
            self._get_assert_task_status_callback(table_widget, 0, "completed"),
            timeout=2 * 60 * 1000,
        )

        assert FakeYoutubeDL.extract_calls == [
            (
                "https://github.com/chidiwilliams/buzz/raw/main/testdata/whisper-french.mp3",
                True,
            )
        ]
        assert FakeYoutubeDL.download_calls == [
            (
                "https://github.com/chidiwilliams/buzz/raw/main/testdata/whisper-french.mp3",
            )
        ]
        assert len(_LocalArtifactWhisperFileTranscriber.seen_tasks) == 1
        task = _LocalArtifactWhisperFileTranscriber.seen_tasks[0]
        assert task.url == (
            "https://github.com/chidiwilliams/buzz/raw/main/testdata/whisper-french.mp3"
        )
        assert task.source == FileTranscriptionTask.Source.URL_IMPORT
        assert os.path.isfile(task.file_path)
        assert os.path.getsize(task.file_path) > 0

        window.close()

    @pytest.mark.timeout(300)
    def test_should_run_and_cancel_transcription_task(
        self, qtbot, db, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        self._import_file_and_start_transcription(window, long_audio=True)

        table_widget = self._get_tasks_table(window)

        try:
            qtbot.wait_until(
                self._get_assert_task_status_callback(table_widget, 0, "in_progress"),
                timeout=60 * 1000,
            )
        except Exception:
            logging.error("Task never reached 'in_progress' status")
            assert False, "Task did not start as expected"

        logging.debug("Will cancel transcription task")

        table_widget.selectRow(0)

        # Force immediate processing of pending events before triggering cancellation
        qtbot.wait(100)

        window.toolbar.stop_transcription_action.trigger()

        # Give some time for the cancellation to be processed
        qtbot.wait(500)

        logging.debug("Will wait for task to reach 'canceled' status")

        try:
            qtbot.wait_until(
                self._get_assert_task_status_callback(table_widget, 0, "canceled"),
                timeout=30 * 1000,
            )
        except Exception:
            # On Windows, the cancellation might be slower, check final state
            final_status = self._get_status(table_widget, 0)
            logging.error(f"Task status after timeout: {final_status}")
            if "canceled" not in final_status.lower():
                assert (
                    False
                ), f"Task did not cancel as expected. Final status: {final_status}"

        logging.debug("Task canceled")

        qtbot.wait(200)

        table_widget.selectRow(0)
        assert window.toolbar.stop_transcription_action.isEnabled() is False
        assert window.toolbar.open_transcript_action.isEnabled() is False

        window.close()

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_load_tasks_from_cache(
        self, qtbot, transcription_dao, transcription_segment_dao, monkeypatch
    ):
        # Mock the queue worker to prevent it from processing tasks
        mock_queue_worker = Mock()
        mock_queue_worker.task_started = Mock()
        mock_queue_worker.task_progress = Mock()
        mock_queue_worker.task_download_progress = Mock()
        mock_queue_worker.task_error = Mock()
        mock_queue_worker.task_completed = Mock()
        mock_queue_worker.completed = Mock()
        mock_queue_worker.cancel_task = Mock()
        mock_queue_worker.add_task = Mock()
        mock_queue_worker.stop = Mock()

        monkeypatch.setattr(
            "buzz.widgets.main_window.FileTranscriberQueueWorker",
            Mock(return_value=mock_queue_worker),
        )

        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        assert table_widget.model().rowCount() == 3

        # Get all statuses and verify they match expected values
        statuses = [self._get_status(table_widget, i) for i in range(3)]
        expected_statuses = {"completed", "canceled", "failed"}
        assert (
            set(statuses) == expected_statuses
        ), f"Expected {expected_statuses}, got {statuses}"

        # Test that completed transcriptions enable the open action, others don't
        for i in range(3):
            table_widget.selectRow(i)
            status = self._get_status(table_widget, i)
            if status == "completed":
                assert window.toolbar.open_transcript_action.isEnabled()
            else:
                assert window.toolbar.open_transcript_action.isEnabled() is False
        window.close()

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_clear_history_with_rows_selected(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectAll()

        with patch("PyQt6.QtWidgets.QMessageBox.exec") as question_message_box_mock:
            question_message_box_mock.return_value = QMessageBox.StandardButton.Yes
            window.toolbar.clear_history_action.trigger()

        assert table_widget.model().rowCount() == 0
        window.close()

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_have_clear_history_action_disabled_with_no_rows_selected(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        assert window.toolbar.clear_history_action.isEnabled() is False
        window.close()

    @staticmethod
    def _press_delete(
        table_widget: QTableView, reply=QMessageBox.StandardButton.Yes
    ) -> Mock:
        with patch("PyQt6.QtWidgets.QMessageBox.exec") as question_message_box_mock:
            question_message_box_mock.return_value = reply
            table_widget.keyPressEvent(
                QKeyEvent(
                    QKeyEvent.Type.KeyPress,
                    Qt.Key.Key_Delete,
                    Qt.KeyboardModifier.NoModifier,
                )
            )
        return question_message_box_mock

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_clear_history_when_delete_pressed(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectAll()

        with patch.object(window.transcriber_worker, "cancel_task") as cancel_task:
            question_message_box_mock = self._press_delete(table_widget)

        question_message_box_mock.assert_called_once()
        cancel_task.assert_not_called()
        assert table_widget.model().rowCount() == 0
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao",
        [[Transcription(status="queued")], [Transcription(status="in_progress")]],
        ids=["queued", "in_progress"],
        indirect=True,
    )
    def test_should_cancel_and_delete_active_task_when_delete_pressed(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectRow(0)
        transcription = table_widget.selected_transcriptions()[0]

        with patch.object(window.transcriber_worker, "cancel_task") as cancel_task:
            question_message_box_mock = self._press_delete(table_widget)

        question_message_box_mock.assert_called_once()
        cancel_task.assert_called_once_with(transcription.id_as_uuid)
        assert table_widget.model().rowCount() == 0
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="in_progress")]], indirect=True
    )
    def test_should_keep_active_task_when_delete_is_not_confirmed(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectRow(0)

        with patch.object(window.transcriber_worker, "cancel_task") as cancel_task:
            self._press_delete(table_widget, reply=QMessageBox.StandardButton.No)

        cancel_task.assert_not_called()
        assert table_widget.model().rowCount() == 1
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao",
        [
            [
                Transcription(status="completed"),
                Transcription(status="queued"),
                Transcription(status="in_progress"),
                Transcription(status="failed", error_message=_("Error")),
            ]
        ],
        indirect=True,
    )
    def test_should_cancel_only_active_tasks_when_delete_pressed(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectAll()
        active_ids = {
            transcription.id_as_uuid
            for transcription in table_widget.selected_transcriptions()
            if transcription.status in ("queued", "in_progress")
        }

        with patch.object(window.transcriber_worker, "cancel_task") as cancel_task:
            self._press_delete(table_widget)

        assert cancel_task.call_count == 2
        assert {
            canceled.args[0] for canceled in cancel_task.call_args_list
        } == active_ids
        assert table_widget.model().rowCount() == 0
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="in_progress")]], indirect=True
    )
    def test_should_drop_completion_of_running_task_deleted_with_delete_key(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectRow(0)
        transcription = table_widget.selected_transcriptions()[0]

        # The queue worker is transcribing this task
        window.transcriber_worker.current.task = FileTranscriptionTask(
            transcription_options=TranscriptionOptions(),
            file_transcription_options=FileTranscriptionOptions(),
            model_path="",
            uid=transcription.id_as_uuid,
        )

        self._press_delete(table_widget)

        # Then the transcriber finishes it. Saving its segments would fail the
        # foreign key of the deleted row, and PyQt aborts on an exception
        # raised in a slot. Without a post-processing plugin the segments are
        # saved in the slot itself, whatever the local settings enable.
        with patch.object(
            window.plugin_manager, "has_enabled_post_hooks", return_value=False
        ), qtbot.capture_exceptions() as exceptions:
            window.transcriber_worker.on_task_completed(
                [Segment(start=0, end=1000, text="Bonjour")]
            )

        assert exceptions == []
        assert transcription_dao.find_by_id(transcription.id) is None
        window.close()

    @staticmethod
    def _task_for(transcription: Transcription) -> FileTranscriptionTask:
        return FileTranscriptionTask(
            transcription_options=TranscriptionOptions(),
            file_transcription_options=FileTranscriptionOptions(),
            model_path="",
            uid=transcription.id_as_uuid,
        )

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="in_progress")]], indirect=True
    )
    def test_should_ignore_result_that_arrives_after_delete(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectRow(0)
        transcription = table_widget.selected_transcriptions()[0]

        with patch.object(window.transcriber_worker, "cancel_task"):
            self._press_delete(table_widget)

        # The worker had already sent the result when the row was deleted
        with patch.object(
            window.plugin_manager, "has_enabled_post_hooks", return_value=False
        ), qtbot.capture_exceptions() as exceptions:
            window.on_task_completed(
                self._task_for(transcription),
                [Segment(start=0, end=1000, text="Bonjour")],
            )
            window.on_task_error(self._task_for(transcription), "Error")

        assert exceptions == []
        assert transcription_dao.find_by_id(transcription.id) is None
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="completed")]], indirect=True
    )
    def test_delete_key_deletes_metadata(
        self, qtbot, transcription_dao, transcription_segment_dao, metadata_dir
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectRow(0)
        transcription = table_widget.selected_transcriptions()[0]
        metadata_cache.save_metadata(transcription.id, "whisper_cpp", {})

        self._press_delete(table_widget)

        assert metadata_cache.list_metadata(transcription.id) == []
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="in_progress")]], indirect=True
    )
    @pytest.mark.parametrize("outcome", ["completed", "error"])
    def test_deletes_metadata_saved_after_delete(
        self, qtbot, transcription_dao, transcription_segment_dao, metadata_dir, outcome
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectRow(0)
        transcription = table_widget.selected_transcriptions()[0]

        with patch.object(window.transcriber_worker, "cancel_task"):
            self._press_delete(table_widget)

        # The transcriber saved its metadata before it learned of the delete
        metadata_cache.save_metadata(transcription.id, "openai_api", {})
        task = self._task_for(transcription)
        with patch.object(
            window.plugin_manager, "has_enabled_post_hooks", return_value=False
        ):
            if outcome == "completed":
                window.on_task_completed(task, [Segment(start=0, end=1000, text="Bonjour")])
            else:
                window.on_task_error(task, "Error")

        assert metadata_cache.list_metadata(transcription.id) == []
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="canceled")]], indirect=True
    )
    def test_canceled_transcription_keeps_metadata_on_late_result(
        self, qtbot, transcription_dao, transcription_segment_dao, metadata_dir
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        transcription = self._get_tasks_table(window).transcription(
            self._get_tasks_table(window).model().index(0, 0)
        )
        metadata_cache.save_metadata(transcription.id, "openai_api", {})

        with patch.object(
            window.plugin_manager, "has_enabled_post_hooks", return_value=False
        ):
            window.on_task_completed(self._task_for(transcription), [])

        assert metadata_cache.list_metadata(transcription.id) == ["openai_api"]
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="canceled")]], indirect=True
    )
    def test_should_keep_canceled_transcription_canceled_on_late_result(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        service = TranscriptionService(transcription_dao, transcription_segment_dao)
        window = MainWindow(service, fake_meeting_library_service)
        qtbot.add_widget(window)

        transcription = self._get_tasks_table(window).transcription(
            self._get_tasks_table(window).model().index(0, 0)
        )

        with patch.object(
            window.plugin_manager, "has_enabled_post_hooks", return_value=False
        ):
            window.on_task_completed(
                self._task_for(transcription),
                [Segment(start=0, end=1000, text="Bonjour")],
            )
            window.on_task_error(self._task_for(transcription), "Error")

        canceled = transcription_dao.find_by_id(transcription.id)
        assert canceled.status == "canceled"
        assert not canceled.error_message
        assert service.get_transcription_segments(transcription.id_as_uuid) == []
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="canceled")]], indirect=True
    )
    def test_should_quit_on_complete_when_last_result_is_ignored(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        transcription = self._get_tasks_table(window).transcription(
            self._get_tasks_table(window).model().index(0, 0)
        )
        window.quit_on_complete = True
        window.pending_quit_task_uids.add(transcription.id_as_uuid)

        with patch.object(window.system_tray, "quit") as quit_mock:
            window.on_task_completed(self._task_for(transcription), [])

        quit_mock.assert_called_once()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="completed")]], indirect=True
    )
    @pytest.mark.parametrize("quitting", [False, True], ids=["async", "quitting"])
    def test_viewer_closed_runs_plugin_hook(
        self, qtbot, transcription_dao, transcription_segment_dao, quitting
    ):
        service = TranscriptionService(transcription_dao, transcription_segment_dao)
        window = MainWindow(service, fake_meeting_library_service)
        qtbot.add_widget(window)
        transcription = self._get_tasks_table(window).transcription(
            self._get_tasks_table(window).model().index(0, 0)
        )
        window._quitting = quitting
        calling_threads = []

        with patch.object(
            window.plugin_manager, "has_enabled_post_hooks", return_value=True
        ), patch.object(
            window.plugin_manager,
            "run_on_viewer_closed",
            side_effect=lambda *_: calling_threads.append(threading.current_thread()),
        ) as run_mock:
            window.on_transcription_viewer_closed(transcription.id_as_uuid, True)
            qtbot.waitUntil(lambda: run_mock.call_count == 1)

        closed_transcription, modified = run_mock.call_args[0]
        assert closed_transcription.id == transcription.id
        assert modified is True
        assert (calling_threads[0] is threading.main_thread()) == quitting
        window._quitting = False
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="completed")]], indirect=True
    )
    def test_viewer_closed_skips_hook_without_plugins_or_transcript(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        service = TranscriptionService(transcription_dao, transcription_segment_dao)
        window = MainWindow(service, fake_meeting_library_service)
        qtbot.add_widget(window)
        transcription = self._get_tasks_table(window).transcription(
            self._get_tasks_table(window).model().index(0, 0)
        )

        with patch.object(
            window.plugin_manager, "run_on_viewer_closed"
        ) as run_mock:
            with patch.object(
                window.plugin_manager, "has_enabled_post_hooks", return_value=False
            ):
                window.on_transcription_viewer_closed(transcription.id_as_uuid, True)
            with patch.object(
                window.plugin_manager, "has_enabled_post_hooks", return_value=True
            ):
                # Deleted while its viewer was open
                window.on_transcription_viewer_closed(uuid.uuid4(), True)

        run_mock.assert_not_called()
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="in_progress")]], indirect=True
    )
    @pytest.mark.parametrize(
        "has_post_hooks,quit_on_complete",
        [
            (False, False),  # saved directly
            (True, True),  # plugin pipeline, run synchronously
            (True, False),  # plugin pipeline, run on a background thread
        ],
        ids=["no-plugins", "plugins-sync", "plugins-async"],
    )
    def test_should_mark_task_failed_when_result_cannot_be_saved(
        self,
        qtbot,
        transcription_dao,
        transcription_segment_dao,
        has_post_hooks,
        quit_on_complete,
    ):
        service = TranscriptionService(transcription_dao, transcription_segment_dao)
        window = MainWindow(service, fake_meeting_library_service)
        qtbot.add_widget(window)

        transcription = self._get_tasks_table(window).transcription(
            self._get_tasks_table(window).model().index(0, 0)
        )
        window.quit_on_complete = quit_on_complete
        window.pending_quit_task_uids.add(transcription.id_as_uuid)

        with patch.object(
            window.plugin_manager, "has_enabled_post_hooks", return_value=has_post_hooks
        ), patch.object(
            transcription_segment_dao, "insert", side_effect=Exception("disk full")
        ), patch.object(
            window.system_tray, "quit"
        ) as quit_mock, patch.object(
            # Closing the window closes the database the test still reads
            window, "close"
        ), qtbot.capture_exceptions() as exceptions:
            window.on_task_completed(
                self._task_for(transcription),
                [Segment(start=0, end=1000, text="Bonjour")],
            )
            qtbot.waitUntil(
                lambda: transcription_dao.find_by_id(transcription.id).status
                == "failed"
            )

        assert exceptions == []
        failed = transcription_dao.find_by_id(transcription.id)
        assert failed.error_message == "disk full"
        assert service.get_transcription_segments(transcription.id_as_uuid) == []
        assert quit_mock.call_count == (1 if quit_on_complete else 0)
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="canceled")]], indirect=True
    )
    def test_should_keep_task_canceled_while_plugins_ran_when_save_fails(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        transcription = self._get_tasks_table(window).transcription(
            self._get_tasks_table(window).model().index(0, 0)
        )

        # Background plugin work reports the failed save after the cancel
        window.on_task_save_failed(self._task_for(transcription), "disk full")

        canceled = transcription_dao.find_by_id(transcription.id)
        assert canceled.status == "canceled"
        assert not canceled.error_message
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao", [[Transcription(status="in_progress")]], indirect=True
    )
    def test_should_mark_skipped_task_failed_when_result_cannot_be_saved(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        service = TranscriptionService(transcription_dao, transcription_segment_dao)
        window = MainWindow(service, fake_meeting_library_service)
        qtbot.add_widget(window)

        transcription = self._get_tasks_table(window).transcription(
            self._get_tasks_table(window).model().index(0, 0)
        )
        task = self._task_for(transcription)
        task.status = FileTranscriptionTask.Status.SKIPPED

        with patch.object(
            transcription_segment_dao, "insert", side_effect=Exception("disk full")
        ):
            window.on_task_completed(task, [Segment(start=0, end=1000, text="Bonjour")])

        failed = transcription_dao.find_by_id(transcription.id)
        assert failed.status == "failed"
        assert failed.error_message == "disk full"
        assert service.get_transcription_segments(transcription.id_as_uuid) == []
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao",
        [
            [
                Transcription(status="completed", time_queued="2024-01-01T00:00:00"),
                Transcription(status="completed", time_queued="2024-01-02T00:00:00"),
            ]
        ],
        indirect=True,
    )
    def test_should_delete_selected_transcription_when_table_refreshes_during_confirmation(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        # Newest first (the default; the saved sort state may differ), so the
        # older transcription is on the second row
        table_widget = self._get_tasks_table(window)
        table_widget.sortByColumn(
            Column.TIME_QUEUED.value, Qt.SortOrder.DescendingOrder
        )
        table_widget.selectRow(1)
        selected = table_widget.selected_transcriptions()[0]
        assert selected.time_queued == "2024-01-01T00:00:00"
        other = table_widget.transcription(table_widget.model().index(0, 0))

        # A folder-watch file is found while the dialog is open, so every row
        # moves down by one
        found = Transcription(status="queued", time_queued="2024-01-03T00:00:00")

        def add_transcription_and_confirm():
            transcription_dao.insert(found)
            table_widget.refresh_all()
            return QMessageBox.StandardButton.Yes

        with patch(
            "PyQt6.QtWidgets.QMessageBox.exec",
            side_effect=add_transcription_and_confirm,
        ):
            window.toolbar.clear_history_action.trigger()

        assert transcription_dao.find_by_id(selected.id) is None
        assert transcription_dao.find_by_id(other.id) is not None
        assert transcription_dao.find_by_id(found.id) is not None
        assert table_widget.model().rowCount() == 2
        window.close()

    @pytest.mark.parametrize(
        "transcription_dao",
        [[Transcription(status="queued")], [Transcription(status="in_progress")]],
        ids=["queued", "in_progress"],
        indirect=True,
    )
    def test_should_cancel_and_delete_active_task_with_clear_history_action(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)
        table_widget.selectRow(0)
        transcription = table_widget.selected_transcriptions()[0]

        assert window.toolbar.clear_history_action.isEnabled()

        with patch.object(
            window.transcriber_worker, "cancel_task"
        ) as cancel_task, patch(
            "PyQt6.QtWidgets.QMessageBox.exec",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            window.toolbar.clear_history_action.trigger()

        cancel_task.assert_called_once_with(transcription.id_as_uuid)
        assert table_widget.model().rowCount() == 0
        window.close()

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_open_transcription_viewer_when_menu_action_is_clicked(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)

        # Find and select the completed transcription row
        completed_row = None
        for i in range(table_widget.model().rowCount()):
            if self._get_status(table_widget, i) == "completed":
                completed_row = i
                break

        assert completed_row is not None, "No completed transcription found"
        table_widget.selectRow(completed_row)

        window.toolbar.open_transcript_action.trigger()

        assert window.transcription_viewer_widget is not None

        window.close()

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_open_transcription_viewer_when_return_clicked(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        table_widget = self._get_tasks_table(window)

        # Find and select the completed transcription row
        completed_row = None
        for i in range(table_widget.model().rowCount()):
            if self._get_status(table_widget, i) == "completed":
                completed_row = i
                break

        assert completed_row is not None, "No completed transcription found"
        table_widget.selectRow(completed_row)

        table_widget.keyPressEvent(
            QKeyEvent(
                QKeyEvent.Type.KeyPress,
                Qt.Key.Key_Return,
                Qt.KeyboardModifier.NoModifier,
                "\r",
            )
        )

        assert window.transcription_viewer_widget is not None

        window.close()

    def _open_completed_transcription_viewer(self, window: MainWindow):
        table_widget = self._get_tasks_table(window)
        for i in range(table_widget.model().rowCount()):
            if self._get_status(table_widget, i) == "completed":
                table_widget.selectRow(i)
                break
        window.toolbar.open_transcript_action.trigger()
        return window.transcription_viewer_widget

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_delete_transcription_viewer_when_closed(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        viewer = self._open_completed_transcription_viewer(window)
        viewer.close()

        # A closed viewer left alive keeps its media player around until
        # exit, where PyQt's cleanup segfaults on it
        qtbot.waitUntil(lambda: sip.isdeleted(viewer))

        window.close()

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_delete_open_transcription_viewers_when_closed(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        first_viewer = self._open_completed_transcription_viewer(window)
        second_viewer = self._open_completed_transcription_viewer(window)

        window.close()

        assert sip.isdeleted(first_viewer)
        assert sip.isdeleted(second_viewer)
        assert window.transcription_viewer_widget is None

    @pytest.mark.parametrize("transcription_dao", [mock_transcriptions], indirect=True)
    def test_should_have_open_transcript_action_disabled_with_no_rows_selected(
        self, qtbot, transcription_dao, transcription_segment_dao
    ):
        window = MainWindow(
            TranscriptionService(transcription_dao, transcription_segment_dao),
            fake_meeting_library_service,
        )
        qtbot.add_widget(window)

        assert window.toolbar.open_transcript_action.isEnabled() is False
        window.close()

    def test_import_folder_opens_file_transcriber_with_supported_files(
        self, qtbot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        with tempfile.TemporaryDirectory() as folder:
            # Create supported and unsupported files
            supported = ["audio.mp3", "video.mp4", "clip.wav"]
            unsupported = ["document.txt", "image.png"]
            subdir = os.path.join(folder, "sub")
            os.makedirs(subdir)
            nested = "nested.flac"

            for name in supported + unsupported:
                open(os.path.join(folder, name), "w").close()
            open(os.path.join(subdir, nested), "w").close()

            with patch(
                "PyQt6.QtWidgets.QFileDialog.getExistingDirectory"
            ) as mock_dir, patch.object(
                window, "open_file_transcriber_widget"
            ) as mock_open:
                mock_dir.return_value = folder
                window.on_import_folder_action_triggered()

            collected = mock_open.call_args[0][0]
            collected_names = {os.path.basename(p) for p in collected}
            assert collected_names == {
                "audio.mp3",
                "video.mp4",
                "clip.wav",
                "nested.flac",
            }

        window.close()

    def test_import_folder_does_nothing_when_cancelled(
        self, qtbot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        with patch(
            "PyQt6.QtWidgets.QFileDialog.getExistingDirectory"
        ) as mock_dir, patch.object(
            window, "open_file_transcriber_widget"
        ) as mock_open:
            mock_dir.return_value = ""
            window.on_import_folder_action_triggered()

        mock_open.assert_not_called()
        window.close()

    def test_import_folder_does_nothing_when_no_supported_files(
        self, qtbot, transcription_service
    ):
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        with tempfile.TemporaryDirectory() as folder:
            open(os.path.join(folder, "readme.txt"), "w").close()
            open(os.path.join(folder, "image.jpg"), "w").close()

            with patch(
                "PyQt6.QtWidgets.QFileDialog.getExistingDirectory"
            ) as mock_dir, patch.object(
                window, "open_file_transcriber_widget"
            ) as mock_open:
                mock_dir.return_value = folder
                window.on_import_folder_action_triggered()

        mock_open.assert_not_called()
        window.close()

    def test_remembers_last_import_folder_for_file_dialog(
        self, qtbot, transcription_service
    ):
        from buzz.settings.settings import Settings

        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        with tempfile.TemporaryDirectory() as folder:
            file_path = os.path.join(folder, "audio.mp3")
            open(file_path, "w").close()

            with patch(
                "PyQt6.QtWidgets.QFileDialog.getOpenFileNames"
            ) as mock_dialog, patch.object(window, "open_file_transcriber_widget"):
                mock_dialog.return_value = ([file_path], "")
                window.on_new_transcription_action_triggered()

            # The selected file's folder should be persisted
            assert window.settings.value(
                Settings.Key.LAST_IMPORT_FOLDER, ""
            ) == os.path.dirname(file_path)

            # On the next open, the dialog should be pre-pointed at that folder
            with patch(
                "PyQt6.QtWidgets.QFileDialog.getOpenFileNames"
            ) as mock_dialog, patch.object(window, "open_file_transcriber_widget"):
                mock_dialog.return_value = ([], "")
                window.on_new_transcription_action_triggered()
                assert mock_dialog.call_args[0][2] == os.path.dirname(file_path)

        window.settings.set_value(Settings.Key.LAST_IMPORT_FOLDER, "")
        window.close()

    def test_remembers_last_import_folder_for_folder_dialog(
        self, qtbot, transcription_service
    ):
        from buzz.settings.settings import Settings

        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        with tempfile.TemporaryDirectory() as folder:
            open(os.path.join(folder, "audio.mp3"), "w").close()

            with patch(
                "PyQt6.QtWidgets.QFileDialog.getExistingDirectory"
            ) as mock_dir, patch.object(window, "open_file_transcriber_widget"):
                mock_dir.return_value = folder
                window.on_import_folder_action_triggered()

            assert window.settings.value(Settings.Key.LAST_IMPORT_FOLDER, "") == folder

            # The next folder dialog should start at the remembered folder
            with patch(
                "PyQt6.QtWidgets.QFileDialog.getExistingDirectory"
            ) as mock_dir, patch.object(window, "open_file_transcriber_widget"):
                mock_dir.return_value = ""
                window.on_import_folder_action_triggered()
                assert mock_dir.call_args[0][2] == folder

        window.settings.set_value(Settings.Key.LAST_IMPORT_FOLDER, "")
        window.close()

    @staticmethod
    def _default_file_transcription_preferences() -> FileTranscriptionPreferences:
        return FileTranscriptionPreferences(
            language=None,
            task=Task.TRANSCRIBE,
            model=TranscriptionModel(
                model_type=ModelType.WHISPER,
                whisper_model_size=WhisperModelSize.TINY,
            ),
            word_level_timings=False,
            extract_speech=False,
            initial_prompt="",
            enable_llm_translation=False,
            llm_prompt="",
            llm_model="",
            output_formats={OutputFormat.TXT},
        )

    @staticmethod
    def _import_file_and_start_transcription(
        window: MainWindow, long_audio: bool = False
    ):
        default_prefs = TestMainWindow._default_file_transcription_preferences()

        with patch(
            "PyQt6.QtWidgets.QFileDialog.getOpenFileNames"
        ) as open_file_names_mock, patch.object(
            FileTranscriberWidget, "load_preferences", return_value=default_prefs
        ):
            open_file_names_mock.return_value = (
                [
                    get_test_asset(
                        "audio-long.mp3" if long_audio else "whisper-french.mp3"
                    )
                ],
                "",
            )
            new_transcription_action = TestMainWindow._get_toolbar_action(
                window, _("New File Transcription")
            )
            new_transcription_action.trigger()

        file_transcriber_widget: FileTranscriberWidget = window.findChild(
            FileTranscriberWidget
        )
        run_button: QPushButton = file_transcriber_widget.findChild(QPushButton)
        run_button.click()

    @staticmethod
    def _get_assert_task_status_callback(
        table_widget: QTableView,
        row_index: int,
        expected_status: str,
    ):
        def assert_task_status():
            assert table_widget.model().rowCount() > 0
            assert expected_status in TestMainWindow._get_status(
                table_widget, row_index
            )

        return assert_task_status

    @staticmethod
    def _get_status(table_widget: QTableView, row_index: int):
        return table_widget.model().index(row_index, 9).data()

    @staticmethod
    def _get_toolbar_action(window: MainWindow, text: str):
        toolbar: QToolBar = window.findChild(QToolBar)
        return [action for action in toolbar.actions() if action.text() == text][0]


class TestMainWindowFolderWatch:
    def test_should_store_new_file_path_after_folder_watch_move(
        self, qtbot: QtBot, db, transcription_service, tmp_path
    ):
        """The transcription must point at the moved file, so audio still plays."""
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        input_directory = tmp_path / "input"
        output_directory = tmp_path / "output"
        input_directory.mkdir()
        output_directory.mkdir()

        input_path = input_directory / "whisper-french.mp3"
        shutil.copy(get_test_asset("whisper-french.mp3"), input_path)

        task = FileTranscriptionTask(
            transcription_options=TranscriptionOptions(),
            file_transcription_options=FileTranscriptionOptions(
                file_paths=[str(input_path)]
            ),
            model_path="",
            file_path=str(input_path),
            original_file_path=str(input_path),
            output_directory=str(output_directory),
            source=FileTranscriptionTask.Source.FOLDER_WATCH,
        )
        transcription_service.create_transcription(task)

        # The transcriber moves the file and updates the task before completing.
        moved_path = output_directory / "whisper-french.mp3"
        shutil.move(input_path, moved_path)
        task.file_path = str(moved_path)

        window.on_task_completed(task, [])

        transcription = transcription_service.transcription_dao.find_by_id(
            str(task.uid)
        )
        assert transcription.file == str(moved_path)

        window.close()


class TestMainWindowUrlImport:
    def test_should_store_downloaded_audio_not_extracted_speech(
        self, qtbot: QtBot, db, transcription_service, tmp_path
    ):
        """The speech file is deleted after completion, so the transcription
        has to keep pointing at the downloaded audio."""
        window = MainWindow(transcription_service, fake_meeting_library_service)
        qtbot.add_widget(window)

        downloaded_path = tmp_path / "audio.wav"
        speech_path = tmp_path / "audio_speech.mp3"
        task = FileTranscriptionTask(
            transcription_options=TranscriptionOptions(extract_speech=True),
            file_transcription_options=FileTranscriptionOptions(),
            model_path="",
            url="https://example.com/audio.mp3",
            source=FileTranscriptionTask.Source.URL_IMPORT,
        )
        transcription_service.create_transcription(task)

        # Download, then speech extraction, update the task before completing.
        task.original_file_path = str(downloaded_path)
        task.file_path = str(speech_path)

        window.on_task_completed(task, [])

        transcription = transcription_service.transcription_dao.find_by_id(
            str(task.uid)
        )
        assert transcription.file == str(downloaded_path)
        assert transcription.name == "audio"

        window.close()
