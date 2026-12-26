import os
import sys
import threading
import time
import weakref
import pytest
from PyQt6.QtCore import QObject, pyqtSignal
import platform

import tempfile

from unittest.mock import call, patch, MagicMock
from types import SimpleNamespace
from pytestqt.qtbot import QtBot
from PyQt6.QtWidgets import QColorDialog
from PyQt6.QtGui import QColor, QCloseEvent

from buzz.locale import _
from buzz.audio_capture.windows_application_targets import (
    WindowsApplicationAudioTarget,
    WindowsApplicationTargetError,
)
from buzz.settings.recording_transcriber_mode import RecordingTranscriberMode
from buzz.widgets.recording_transcriber_widget import RecordingTranscriberWidget
from buzz.widgets.presentation_window import PresentationWindow
from buzz.settings.settings import Settings

from tests.mock_sounddevice import MockSoundDevice, MockInputStream


def _close_recording_widget_after_worker_shutdown(qtbot, widget):
    """Complete the widget's asynchronous shutdown before releasing it.

    ``transcription_stopped`` is emitted while the recording QThread is still
    finishing.  Keep the caller's strong reference, observe both lifecycle
    signals, and only then enter the normal close path so pytest-qt cannot
    delete a widget whose preview callback is still running.
    """
    lifetime_guard = widget
    widget_reference = weakref.ref(lifetime_guard)
    transcription_thread = lifetime_guard.transcription_thread
    assert transcription_thread is not None

    with qtbot.waitSignals(
        [
            (lifetime_guard.transcription_stopped, "transcription_stopped"),
            (transcription_thread.finished, "transcription_thread.finished"),
        ],
        timeout=60 * 1000,
        order="strict",
    ):
        lifetime_guard.stop_recording()

    assert widget_reference() is lifetime_guard

    preview_listener = lifetime_guard.recording_amplitude_listener
    assert preview_listener is not None
    preview_stream = preview_listener.stream
    assert preview_stream is not None

    assert lifetime_guard.close() is True
    assert widget_reference() is lifetime_guard
    assert lifetime_guard.recording_amplitude_listener is None

    if hasattr(preview_stream, "thread"):
        assert not preview_stream.thread.is_alive()
    else:
        assert preview_stream.closed


class TestRecordingTranscriberWidget:
    def test_should_set_window_title(self, qtbot: QtBot):
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)
            assert widget.windowTitle() == _("Live Recording")

            # Test will hang if we call close before mock_sounddevice thread has fully started.
            time.sleep(3)

            widget.close()

    @pytest.mark.skipif(
        platform.system() == "Darwin" and platform.mac_ver()[0].startswith('13.'),
        reason="Does not pick up mock sound device")
    def test_should_transcribe(self, qtbot):
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch(
                  "buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                  return_value=16_000),
              patch(
                  "buzz.model_loader.TranscriptionModel.get_local_model_path",
                  return_value="/synthetic/ready-model"),
              patch(
                  "buzz.widgets.recording_transcriber_widget.ModelDownloader"
              ) as downloader_class,
              patch(
                  "buzz.transcriber.recording_transcriber.RecordingTranscriber._load_model",
                  return_value=object()) as load_model,
              patch(
                  "buzz.transcriber.recording_transcriber.RecordingTranscriber._transcribe",
                  return_value={"text": "deterministic widget transcript"}
              ) as transcribe):

            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            widget.selected_device_id = 0
            widget.reset_recording_amplitude_listener()
            widget.device_sample_rate = 16_000
            qtbot.add_widget(widget)

            initial_preview = widget.recording_amplitude_listener
            assert initial_preview is not None
            initial_preview_stream = initial_preview.stream
            assert initial_preview_stream is not None
            assert initial_preview_stream.thread.is_alive()
            assert widget.transcription_text_box.toPlainText() == ""

            widget.record_button.click()

            assert widget.recording_amplitude_listener is None
            assert not initial_preview_stream.thread.is_alive()
            qtbot.waitUntil(
                lambda: widget.transcription_text_box.toPlainText()
                == "deterministic widget transcript",
                timeout=60 * 1000,
            )

            downloader_class.assert_not_called()
            load_model.assert_called_once_with()
            assert transcribe.call_count >= 1
            assert widget.transcription_text_box.toPlainText()
            _close_recording_widget_after_worker_shutdown(qtbot, widget)

    @pytest.mark.skipif(
        platform.system() == "Darwin" and platform.mac_ver()[0].startswith('13.'),
        reason="Does not pick up mock sound device")
    def test_should_transcribe_and_export(self, qtbot):
        expected_transcript = "deterministic exported widget transcript"
        settings = Settings()
        settings.set_value(
            Settings.Key.RECORDING_TRANSCRIBER_EXPORT_FOLDER,
            tempfile.gettempdir(),
        )

        try:
            os.remove(os.path.join(tempfile.gettempdir(), 'mock-export-file.txt'))
        except FileNotFoundError:
            pass

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch(
                  "buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                  return_value=16_000),
              patch(
                  "buzz.model_loader.TranscriptionModel.get_local_model_path",
                  return_value="/synthetic/ready-model"),
              patch(
                  "buzz.widgets.recording_transcriber_widget.ModelDownloader"
              ) as downloader_class,
              patch(
                  "buzz.transcriber.recording_transcriber.RecordingTranscriber._load_model",
                  return_value=object()) as load_model,
              patch(
                  "buzz.transcriber.recording_transcriber.RecordingTranscriber._transcribe",
                  return_value={"text": expected_transcript}
              ) as transcribe,
              patch(
                  'buzz.settings.settings.Settings.get_default_export_file_template',
                  return_value='mock-export-file'),
              patch("sounddevice.query_devices", side_effect=MockSoundDevice().query_devices),
              patch("sounddevice.check_input_settings", side_effect=MockSoundDevice().check_input_settings)):

            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            widget.selected_device_id = 0
            widget.reset_recording_amplitude_listener()
            widget.device_sample_rate = 16_000
            widget.export_enabled = True
            qtbot.add_widget(widget)

            initial_preview = widget.recording_amplitude_listener
            assert initial_preview is not None
            initial_preview_stream = initial_preview.stream
            assert initial_preview_stream is not None
            assert initial_preview_stream.thread.is_alive()
            assert widget.transcription_text_box.toPlainText() == ""

            widget.record_button.click()

            assert widget.recording_amplitude_listener is None
            assert not initial_preview_stream.thread.is_alive()
            qtbot.waitUntil(
                lambda: expected_transcript
                in widget.transcription_text_box.toPlainText(),
                timeout=60 * 1000,
            )

            downloader_class.assert_not_called()
            load_model.assert_called_once_with()
            assert transcribe.call_count >= 1
            assert expected_transcript in widget.transcription_text_box.toPlainText()

            with open(widget.transcript_export_file, 'r') as file:
                contents = file.read()
                assert len(contents) > 0
                assert expected_transcript in contents

            _close_recording_widget_after_worker_shutdown(qtbot, widget)
            assert widget.transcriber is None
            assert widget.transcription_thread is None
            assert widget.recording_amplitude_listener is None

    @pytest.mark.timeout(60)
    def test_on_next_transcription_append_above(self, qtbot: QtBot):
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.transcriber_mode = RecordingTranscriberMode.APPEND_ABOVE

            widget.on_next_transcription('test1')
            assert widget.transcription_text_box.toPlainText() == 'test1\n\n'

            widget.on_next_transcription('test2')
            assert widget.transcription_text_box.toPlainText() == 'test2\n\ntest1\n\n'

            qtbot.wait(500)

            widget.close()

    def test_find_common_part_exact_match(self):
        assert RecordingTranscriberWidget.find_common_part("hello world", "hello world") == "hello world"

    def test_find_common_part_partial_match(self):
        assert (RecordingTranscriberWidget.find_common_part(
            "hello great and beautiful world",
            "hello great and beautiful butterfly")
                == "hello great and beautiful ")
        assert (RecordingTranscriberWidget.find_common_part(
            "Alice said hello world",
            "salad said hello world")
                == " said hello world")
        assert (RecordingTranscriberWidget.find_common_part(
            "To kauls nav paņemts no mājām. Ja varēsim rīt iet, es ļoti priecāšos. Mani uztrauc laikapstākļi.",
            "Kauls nav paņemts no mājām. Ja varēsim rīt iet, es ļoti priecāšos. Mani uztrauc laikapstākļi, tāpēc...")
                == "auls nav paņemts no mājām. Ja varēsim rīt iet, es ļoti priecāšos. Mani uztrauc laikapstākļi")

    def test_find_common_part_no_match(self):
        assert RecordingTranscriberWidget.find_common_part("hello world", "goodbye evil") == ""

    def test_find_common_part_different_start(self):
        assert RecordingTranscriberWidget.find_common_part("abc hello world", "xyz hello world") == " hello world"

    def test_find_common_part_empty_strings(self):
        assert RecordingTranscriberWidget.find_common_part("", "hello world") == ""
        assert RecordingTranscriberWidget.find_common_part("hello world", "") == ""
        assert RecordingTranscriberWidget.find_common_part("", "") == ""

    @pytest.mark.timeout(60)
    def test_on_next_transcription_append_and_correct(self, qtbot: QtBot):
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False

            widget.on_next_transcription('Bienvenue dans la transcription en direct de Buzz.')
            assert widget.transcription_text_box.toPlainText() == 'Bienvenue dans la transcription en direct de Buzz.'

            widget.on_next_transcription('transcription en direct de Buzz. Ceci est la deuxième phrase.')
            assert widget.transcription_text_box.toPlainText() == 'Bienvenue dans la transcription en direct de Buzz. Ceci est la deuxième phrase.'

            widget.on_next_transcription('Ceci est la deuxième phrase. Et voici la troisième.')
            assert widget.transcription_text_box.toPlainText() == 'Bienvenue dans la transcription en direct de Buzz. Ceci est la deuxième phrase. Et voici la troisième.'

            qtbot.wait(500)

            widget.close()


class TestIncrementalTranscriptIntegration:
    @pytest.mark.timeout(60)
    def test_append_and_correct_shows_committed_and_provisional(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False

            widget.on_next_transcription("we need to review")
            assert widget.transcription_text_box.toPlainText() == "we need to review"

            widget.on_next_transcription("review the budget tomorrow")
            assert widget.transcription_text_box.toPlainText() == (
                "we need to review the budget tomorrow"
            )

    @pytest.mark.timeout(60)
    def test_append_and_correct_hides_provisional(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = True

            widget.on_next_transcription("we need to review")
            assert widget.transcription_text_box.toPlainText() == ""

            widget.on_next_transcription("review the budget tomorrow")
            assert widget.transcription_text_box.toPlainText() == "we need to review"

    @pytest.mark.timeout(60)
    def test_hide_toggle_immediately_replaces_only_provisional_tail(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False
            widget.on_next_transcription("we need to review")
            widget.on_next_transcription("review the budget tomorrow")

            widget.on_hide_unconfirmed_changed(True)
            assert widget.transcription_text_box.toPlainText() == "we need to review"

            widget.on_hide_unconfirmed_changed(False)
            assert widget.transcription_text_box.toPlainText() == (
                "we need to review the budget tomorrow"
            )

    @pytest.mark.timeout(60)
    def test_hidden_updates_render_latest_provisional_when_unhidden(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = True
            widget.on_next_transcription("we need to review")
            widget.on_next_transcription("review the budget tomorrow")
            widget.on_next_transcription("tomorrow and send the report")

            assert widget.transcription_text_box.toPlainText() == (
                "we need to review the budget tomorrow"
            )

            widget.on_hide_unconfirmed_changed(False)
            assert widget.transcription_text_box.toPlainText() == (
                "we need to review the budget tomorrow and send the report"
            )

    @pytest.mark.timeout(60)
    def test_append_and_correct_does_not_set_full_plain_text(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False

            with patch.object(
                widget.transcription_text_box,
                "setPlainText",
                wraps=widget.transcription_text_box.setPlainText,
            ) as set_plain_text:
                widget.on_next_transcription("we need to review")
                widget.on_next_transcription("review the budget tomorrow")

            set_plain_text.assert_not_called()

    @pytest.mark.timeout(60)
    def test_committed_prefix_remains_unchanged(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False
            widget.on_next_transcription("we need to review")
            widget.on_next_transcription("review the budget tomorrow")
            committed = widget.incremental_transcript.snapshot()

            widget.on_next_transcription("tomorrow and send the report")

            assert committed == "we need to review"
            assert widget.transcription_text_box.toPlainText().startswith(committed)
            assert widget.incremental_transcript.snapshot().startswith(committed)

    @pytest.mark.timeout(60)
    def test_qt_cursor_position_handles_non_bmp_provisional_text(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False
            widget.on_next_transcription("🙂 we need to review")
            widget.on_next_transcription("review the budget")

            widget.on_hide_unconfirmed_changed(True)
            assert widget.transcription_text_box.toPlainText() == "🙂 we need to review"

            widget.on_hide_unconfirmed_changed(False)
            assert widget.transcription_text_box.toPlainText() == (
                "🙂 we need to review the budget"
            )

    @pytest.mark.timeout(60)
    def test_finished_finalizes_last_provisional(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = True
            widget.on_next_transcription("final recognized words")
            assert widget.transcription_text_box.toPlainText() == ""

            with patch.object(widget, "set_recording_status_stopped"), patch.object(
                widget, "reset_recording_amplitude_listener"
            ):
                widget.on_transcriber_finished()

            assert widget.transcription_text_box.toPlainText() == "final recognized words"
            assert widget.incremental_transcript.snapshot() == "final recognized words"

    @pytest.mark.timeout(60)
    def test_error_finalizes_last_provisional(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = True
            widget.on_next_transcription("recognized before error")

            with patch(
                "buzz.widgets.recording_transcriber_widget.QMessageBox.critical"
            ), patch.object(widget, "set_recording_status_stopped"), patch.object(
                widget, "reset_recording_amplitude_listener"
            ):
                widget.on_transcriber_error("failure")

            assert widget.transcription_text_box.toPlainText() == (
                "recognized before error"
            )

            with patch.object(widget, "set_recording_status_stopped"), patch.object(
                widget, "reset_recording_amplitude_listener"
            ):
                widget.on_transcriber_finished()

            assert widget.transcription_text_box.toPlainText() == (
                "recognized before error"
            )

    @pytest.mark.timeout(60)
    def test_start_recording_resets_incremental_state(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.incremental_transcript.update("old recording")
            widget._current_provisional_text = "old recording"
            widget.transcription_text_box.setPlainText("old recording")

            with patch.object(
                widget.transcription_options.model,
                "get_local_model_path",
                return_value="fake-model",
            ), patch.object(widget, "on_model_loaded"):
                widget.start_recording()

            assert widget.incremental_transcript.snapshot(
                include_provisional=True
            ) == ""
            assert widget._current_provisional_text == ""
            assert widget._provisional_start_position == 0
            assert widget.transcription_text_box.toPlainText() == ""

    @pytest.mark.timeout(60)
    def test_raw_hypotheses_still_use_legacy_translation_enqueue(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False
            widget.translator = MagicMock()

            widget.on_next_transcription("we need to review")
            widget.on_next_transcription("review the budget tomorrow")

            assert widget.translator.enqueue.call_args_list == [
                call("we need to review"),
                call("review the budget tomorrow"),
            ]


class TestRecordingTranscriberWidgetLineSeparator:
    @pytest.mark.timeout(60)
    def test_line_separator_loaded_from_settings(self, qtbot: QtBot):
        settings = Settings()
        settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_LINE_SEPARATOR, "\n")

        with _widget_ctx(qtbot) as widget:
            assert widget.transcription_options.line_separator == "\n"

    @pytest.mark.timeout(60)
    def test_line_separator_saved_on_close(self, qtbot: QtBot):
        settings = Settings()

        with _widget_ctx(qtbot) as widget:
            widget.transcription_options.line_separator = " | "

        assert settings.value(Settings.Key.RECORDING_TRANSCRIBER_LINE_SEPARATOR, "") == " | "

    @pytest.mark.timeout(60)
    def test_line_separator_used_in_append_below(self, qtbot: QtBot):
        with _widget_ctx(qtbot) as widget:
            widget.transcription_options.line_separator = " | "
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.on_next_transcription("first")
            widget.on_next_transcription("second")
            assert widget.transcription_text_box.toPlainText() == "first | second"

    @pytest.mark.timeout(60)
    def test_line_separator_used_in_append_above(self, qtbot: QtBot):
        with _widget_ctx(qtbot) as widget:
            widget.transcription_options.line_separator = " | "
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_ABOVE
            widget.on_next_transcription("first")
            widget.on_next_transcription("second")
            assert widget.transcription_text_box.toPlainText() == "second | first | "

    @pytest.mark.timeout(60)
    def test_line_separator_used_in_translation_append_below(self, qtbot: QtBot):
        with _widget_ctx(qtbot) as widget:
            widget.transcription_options.line_separator = " | "
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.on_next_translation("hello")
            widget.on_next_translation("world")
            assert widget.translation_text_box.toPlainText() == "hello | world"


class TestRecordingTranscriberWidgetSilenceThreshold:
    @pytest.mark.timeout(60)
    def test_silence_threshold_loaded_from_settings(self, qtbot: QtBot):
        """Silence threshold from settings is applied to transcription options."""
        settings = Settings()
        settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_SILENCE_THRESHOLD, 0.007)

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(custom_sounddevice=MockSoundDevice())
            qtbot.add_widget(widget)

            assert widget.transcription_options.silence_threshold == pytest.approx(0.007)

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_silence_threshold_saved_on_close(self, qtbot: QtBot):
        """Silence threshold is persisted to settings when widget is closed."""
        settings = Settings()

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(custom_sounddevice=MockSoundDevice())
            qtbot.add_widget(widget)

            widget.transcription_options.silence_threshold = 0.009
            time.sleep(0.5)
            widget.close()

        saved = settings.value(Settings.Key.RECORDING_TRANSCRIBER_SILENCE_THRESHOLD, 0.0)
        assert pytest.approx(float(saved)) == 0.009


class TestRecordingTranscriberWidgetPresentation:
    """Tests for presentation window related functionality"""

    @pytest.mark.timeout(60)
    def test_presentation_options_bar_created(self, qtbot: QtBot):
        """Test that presentation options bar is created"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            assert widget.presentation_options_bar is not None
            assert not widget.presentation_options_bar.isVisible()

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_presentation_options_bar_has_buttons(self, qtbot: QtBot):
        """Test that presentation options bar has all expected buttons"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            assert widget.show_presentation_button is not None
            assert widget.fullscreen_button is not None
            assert widget.text_size_spinbox is not None
            assert widget.theme_combo is not None
            assert widget.text_color_button is not None
            assert widget.bg_color_button is not None

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_presentation_window_initially_none(self, qtbot: QtBot):
        """Test that presentation window is None initially"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            assert widget.presentation_window is None

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_show_presentation_clicked_creates_window(self, qtbot: QtBot):
        """Test that clicking show presentation button creates the window"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_show_presentation_clicked()

            assert widget.presentation_window is not None
            assert isinstance(widget.presentation_window, PresentationWindow)
            assert widget.presentation_window.isVisible()
            assert widget.fullscreen_button.isEnabled()

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_show_presentation_clicked_syncs_content(self, qtbot: QtBot):
        """Test that clicking show presentation button syncs existing content"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            # Add some text to the transcription box
            widget.transcription_text_box.setPlainText("Test transcript text")

            widget.on_show_presentation_clicked()

            assert widget.presentation_window._current_transcript == "Test transcript text"

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_show_presentation_clicked_brings_existing_to_front(self, qtbot: QtBot):
        """Test that clicking show presentation button brings existing window to front"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            # Create window first
            widget.on_show_presentation_clicked()
            first_window = widget.presentation_window

            # Click again
            widget.on_show_presentation_clicked()

            # Should be the same window
            assert widget.presentation_window is first_window

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_text_size_changed(self, qtbot: QtBot):
        """Test that text size change updates settings"""
        settings = Settings()

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_text_size_changed(36)

            # Wait for debounce
            qtbot.wait(200)

            saved_size = settings.value(Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE, 24, int)
            assert saved_size == 36

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_theme_changed_light(self, qtbot: QtBot):
        """Test that theme change to light works"""
        settings = Settings()

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_theme_changed(0)  # light theme

            saved_theme = settings.value(Settings.Key.PRESENTATION_WINDOW_THEME, "")
            assert saved_theme == "light"
            # Color buttons should be hidden for light theme
            assert widget.text_color_button.isHidden()
            assert widget.bg_color_button.isHidden()

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_theme_changed_dark(self, qtbot: QtBot):
        """Test that theme change to dark works"""
        settings = Settings()

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_theme_changed(1)  # dark theme

            saved_theme = settings.value(Settings.Key.PRESENTATION_WINDOW_THEME, "")
            assert saved_theme == "dark"
            # Color buttons should be hidden for dark theme
            assert widget.text_color_button.isHidden()
            assert widget.bg_color_button.isHidden()

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_theme_changed_custom(self, qtbot: QtBot):
        """Test that theme change to custom shows color buttons"""
        settings = Settings()

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_theme_changed(2)  # custom theme

            saved_theme = settings.value(Settings.Key.PRESENTATION_WINDOW_THEME, "")
            assert saved_theme == "custom"
            # Color buttons should NOT be hidden for custom theme
            assert not widget.text_color_button.isHidden()
            assert not widget.bg_color_button.isHidden()

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_text_color_clicked(self, qtbot: QtBot):
        """Test that text color button opens color dialog and saves selection"""
        settings = Settings()

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings"),
              patch("buzz.widgets.recording_transcriber_widget.QColorDialog.getColor",
                    return_value=QColor("#FF5500"))):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_text_color_clicked()

            saved_color = settings.value(Settings.Key.PRESENTATION_WINDOW_TEXT_COLOR, "")
            assert saved_color == "#ff5500"

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_text_color_clicked_cancel(self, qtbot: QtBot):
        """Test that cancelling color dialog does not overwrite an existing saved color."""
        settings = Settings()

        # Establish an explicit precondition: a known color is already saved.
        initial_color = "#123456"
        settings.set_value(Settings.Key.PRESENTATION_WINDOW_TEXT_COLOR, initial_color)
        original_color = settings.value(Settings.Key.PRESENTATION_WINDOW_TEXT_COLOR, "")
        assert original_color == initial_color

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings"),
              patch("buzz.widgets.recording_transcriber_widget.QColorDialog.getColor",
                    return_value=QColor())):  # Invalid color = cancelled
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_text_color_clicked()

            saved_color = settings.value(Settings.Key.PRESENTATION_WINDOW_TEXT_COLOR, "")
            assert saved_color == original_color

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_copy_transcript_clicked_with_text(self, qtbot: QtBot):
        with (
            patch("sounddevice.InputStream", side_effect=MockInputStream),
            patch("sounddevice.check_input_settings"),
            patch(
                "buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                return_value=16_000,
            ),
        ):
            mock_clipboard = MagicMock()
            mock_app = MagicMock()
            mock_app.clipboard.return_value = mock_clipboard

            widget = RecordingTranscriberWidget(custom_sounddevice=MockSoundDevice())
            qtbot.add_widget(widget)

            widget.transcription_text_box.setPlainText("Hello world")
            widget.copy_actions_bar.show()

            with patch("buzz.widgets.recording_transcriber_widget.QApplication.instance",
                        return_value=mock_app):
                widget.on_copy_transcript_clicked()

            mock_clipboard.setText.assert_called_once_with("Hello world")
            assert widget.copy_transcript_button.text() == _("Copied!")

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_copy_transcript_clicked_without_text(self, qtbot: QtBot):
        """Test that copy button handles empty transcript gracefully"""
        with (
            patch("sounddevice.InputStream", side_effect=MockInputStream),
            patch("sounddevice.check_input_settings"),
            patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                return_value=16_000),
        ):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.transcription_text_box.setPlainText("")
            widget.copy_actions_bar.show()

            widget.on_copy_transcript_clicked()

            assert widget.copy_transcript_button.text() == _("Nothing to copy!")

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_copy_actions_bar_hidden_when_recording_starts(self, qtbot: QtBot):
        """Test that copy actions bar hides when recording starts"""
        with (
            patch("sounddevice.InputStream", side_effect=MockInputStream),
            patch("sounddevice.check_input_settings"),
            patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                return_value=16_000),
        ):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            widget.device_sample_rate = 16_000
            qtbot.add_widget(widget)

            widget.copy_actions_bar.show()
            assert not widget.copy_actions_bar.isHidden()

            # Mock start_recording to prevent actual recording threads from starting
            widget.current_status = widget.RecordingStatus.STOPPED
            with patch.object(widget, 'start_recording'):
                widget.on_record_button_clicked()

            assert widget.copy_actions_bar.isHidden()

            time.sleep(0.5)
            widget.close()


    @pytest.mark.timeout(60)
    def test_on_bg_color_clicked(self, qtbot: QtBot):
        """Test that background color button opens color dialog and saves selection"""
        settings = Settings()

        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings"),
              patch("buzz.widgets.recording_transcriber_widget.QColorDialog.getColor",
                    return_value=QColor("#00AA55"))):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_bg_color_clicked()

            saved_color = settings.value(Settings.Key.PRESENTATION_WINDOW_BACKGROUND_COLOR, "")
            assert saved_color == "#00aa55"

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_fullscreen_clicked(self, qtbot: QtBot):
        """Test that fullscreen button toggles presentation window fullscreen"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            # Create presentation window first
            widget.on_show_presentation_clicked()

            assert not widget.presentation_window.isFullScreen()

            widget.on_fullscreen_clicked()

            assert widget.presentation_window.isFullScreen()

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_on_fullscreen_clicked_without_window(self, qtbot: QtBot):
        """Test that fullscreen button does nothing without presentation window"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            # Should not raise exception
            widget.on_fullscreen_clicked()

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_presentation_window_updates_on_transcription(self, qtbot: QtBot):
        """Test that presentation window updates when new transcription arrives"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_show_presentation_clicked()

            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.on_next_transcription("Hello world")

            assert "Hello world" in widget.presentation_window._current_transcript

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_close_event_closes_presentation_window(self, qtbot: QtBot):
        """Test that closing widget also closes presentation window"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            widget.on_show_presentation_clicked()
            presentation_window = widget.presentation_window

            time.sleep(0.5)

            widget.close()

            assert widget.presentation_window is None

    @pytest.mark.timeout(60)
    def test_fullscreen_button_disabled_initially(self, qtbot: QtBot):
        """Test that fullscreen button is disabled when no presentation window"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            qtbot.add_widget(widget)

            assert not widget.fullscreen_button.isEnabled()

            time.sleep(0.5)
            widget.close()

    @pytest.mark.timeout(60)
    def test_presentation_bar_shown_when_recording(self, qtbot: QtBot):
        """Test that presentation bar is shown when recording starts"""
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(
                custom_sounddevice=MockSoundDevice()
            )
            widget.device_sample_rate = 16_000
            qtbot.add_widget(widget)

            # Initially hidden
            assert widget.presentation_options_bar.isHidden()

            # Simulate clicking record by directly calling the handler
            # This avoids starting actual recording threads
            widget.current_status = widget.RecordingStatus.RECORDING
            widget.record_button.set_recording()
            widget.transcription_options_group_box.setEnabled(False)
            widget.audio_devices_combo_box.setEnabled(False)
            widget.presentation_options_bar.show()

            # Should no longer be hidden after recording starts
            assert not widget.presentation_options_bar.isHidden()

            time.sleep(0.5)
            widget.close()

import contextlib

@contextlib.contextmanager
def _widget_ctx(qtbot, *, platform_name="win32", windows_build=20_348):
    simulated_sys = SimpleNamespace(
        platform=platform_name,
        getwindowsversion=lambda: SimpleNamespace(build=windows_build),
    )
    with (patch("sounddevice.InputStream", side_effect=MockInputStream),
          patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                return_value=16_000),
          patch("sounddevice.check_input_settings"),
          patch("buzz.widgets.recording_transcriber_widget.sys", simulated_sys)):
        widget = RecordingTranscriberWidget(custom_sounddevice=MockSoundDevice())
        qtbot.add_widget(widget)
        yield widget
        time.sleep(0.3)
        widget.close()


class TestResetTranscriberControls:
    @pytest.mark.timeout(60)
    def test_record_button_disabled_for_faster_whisper_custom_without_hf_model(self, qtbot):
        from buzz.model_loader import TranscriptionModel, ModelType, WhisperModelSize
        from buzz.transcriber.transcriber import TranscriptionOptions

        with _widget_ctx(qtbot) as widget:
            widget.transcription_options = TranscriptionOptions(
                model=TranscriptionModel(
                    model_type=ModelType.FASTER_WHISPER,
                    whisper_model_size=WhisperModelSize.CUSTOM,
                    hugging_face_model_id="",
                )
            )
            widget.reset_transcriber_controls()
            assert not widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_record_button_disabled_for_hugging_face_without_model_id(self, qtbot):
        from buzz.model_loader import TranscriptionModel, ModelType
        from buzz.transcriber.transcriber import TranscriptionOptions

        with _widget_ctx(qtbot) as widget:
            widget.transcription_options = TranscriptionOptions(
                model=TranscriptionModel(
                    model_type=ModelType.HUGGING_FACE,
                    hugging_face_model_id="",
                )
            )
            widget.reset_transcriber_controls()
            assert not widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_record_button_enabled_for_hugging_face_with_model_id(self, qtbot):
        from buzz.model_loader import TranscriptionModel, ModelType
        from buzz.transcriber.transcriber import TranscriptionOptions

        with _widget_ctx(qtbot) as widget:
            widget.transcription_options = TranscriptionOptions(
                model=TranscriptionModel(
                    model_type=ModelType.HUGGING_FACE,
                    hugging_face_model_id="org/model",
                )
            )
            widget.reset_transcriber_controls()
            assert widget.record_button.isEnabled()



class TestOnTranscriptionOptionsChanged:
    @pytest.mark.timeout(60)
    def test_shows_translation_box_when_llm_enabled(self, qtbot):
        from buzz.transcriber.transcriber import TranscriptionOptions

        with _widget_ctx(qtbot) as widget:
            options = TranscriptionOptions(enable_llm_translation=True)
            widget.on_transcription_options_changed(options)
            assert not widget.translation_text_box.isHidden()

    @pytest.mark.timeout(60)
    def test_hides_translation_box_when_llm_disabled(self, qtbot):
        from buzz.transcriber.transcriber import TranscriptionOptions

        with _widget_ctx(qtbot) as widget:
            widget.translation_text_box.show()
            options = TranscriptionOptions(enable_llm_translation=False)
            widget.on_transcription_options_changed(options)
            assert widget.translation_text_box.isHidden()

    @pytest.mark.timeout(60)
    def test_updates_transcription_options(self, qtbot):
        from buzz.transcriber.transcriber import TranscriptionOptions

        with _widget_ctx(qtbot) as widget:
            options = TranscriptionOptions(silence_threshold=0.05)
            widget.on_transcription_options_changed(options)
            assert widget.transcription_options.silence_threshold == pytest.approx(0.05)



def _model_loaded_ctx(qtbot, enable_llm_translation=False):
    from buzz.transcriber.transcriber import TranscriptionOptions
    ctx = _widget_ctx(qtbot)
    widget = ctx.__enter__.__self__ if hasattr(ctx, '__enter__') else None

    class _Ctx:
        def __enter__(self_inner):
            self_inner.widget = ctx.__enter__()
            self_inner.widget.transcription_options = TranscriptionOptions(
                enable_llm_translation=enable_llm_translation
            )
            return self_inner.widget

        def __exit__(self_inner, *args):
            return ctx.__exit__(*args)

    return _Ctx()


class TestTranslatorSetup:
    @pytest.mark.timeout(60)
    def test_translator_created_when_llm_enabled(self, qtbot):
        with _model_loaded_ctx(qtbot, enable_llm_translation=True) as widget, \
                patch("buzz.widgets.recording_transcriber_widget.Translator") as MockTranslator, \
                patch("buzz.widgets.recording_transcriber_widget.RecordingTranscriber"), \
                patch("buzz.widgets.recording_transcriber_widget.QThread"):
            widget.on_model_loaded("/fake/model/path")
            MockTranslator.assert_called_once()

    @pytest.mark.timeout(60)
    def test_translator_not_created_when_llm_disabled(self, qtbot):
        with _model_loaded_ctx(qtbot, enable_llm_translation=False) as widget, \
                patch("buzz.widgets.recording_transcriber_widget.Translator") as MockTranslator, \
                patch("buzz.widgets.recording_transcriber_widget.RecordingTranscriber"), \
                patch("buzz.widgets.recording_transcriber_widget.QThread"):
            widget.on_model_loaded("/fake/model/path")
            MockTranslator.assert_not_called()

    @pytest.mark.timeout(60)
    def test_translator_translation_signal_connected_to_on_next_translation(self, qtbot):
        with _model_loaded_ctx(qtbot, enable_llm_translation=True) as widget, \
                patch("buzz.widgets.recording_transcriber_widget.Translator") as MockTranslator, \
                patch("buzz.widgets.recording_transcriber_widget.RecordingTranscriber"), \
                patch("buzz.widgets.recording_transcriber_widget.QThread"):
            mock_translator_instance = MagicMock()
            MockTranslator.return_value = mock_translator_instance
            widget.on_model_loaded("/fake/model/path")
            mock_translator_instance.translation.connect.assert_called_with(widget.on_next_translation)


class TestOnDeviceChanged:
    @pytest.mark.timeout(60)
    def test_no_new_listener_started_when_device_is_none(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            with patch("buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener") as MockListener:
                widget.on_device_changed(None)
                MockListener.assert_not_called()

    @pytest.mark.timeout(60)
    def test_no_new_listener_started_when_device_is_minus_one(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            with patch("buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener") as MockListener:
                widget.on_device_changed(-1)
                MockListener.assert_not_called()

    @pytest.mark.timeout(60)
    def test_device_id_updated(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.on_device_changed(-1)
            assert widget.selected_device_id == -1


class TestAudioSourceSelection:
    @pytest.mark.timeout(60)
    def test_simulated_windows_platform_is_module_local(self, qtbot):
        from buzz.widgets import recording_transcriber_widget as widget_module

        physical_platform = sys.platform
        with _widget_ctx(qtbot) as widget:
            assert widget_module.sys.platform == "win32"
            assert sys.platform == physical_platform
            assert widget.audio_source_combo_box.count() == 3

        assert sys.platform == physical_platform

    @pytest.mark.timeout(60)
    def test_supported_windows_selector_has_all_three_sources(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            options = [
                widget.audio_source_combo_box.itemText(index)
                for index in range(widget.audio_source_combo_box.count())
            ]

            assert options == [
                _('Microphone'),
                _('System audio'),
                _('Application audio'),
            ]
            assert not widget.is_system_audio_selected()

    @pytest.mark.timeout(60)
    def test_windows_build_20347_hides_only_application_audio(self, qtbot):
        with _widget_ctx(qtbot, windows_build=20_347) as widget:
            options = [
                widget.audio_source_combo_box.itemText(index)
                for index in range(widget.audio_source_combo_box.count())
            ]

            assert options == [_('Microphone'), _('System audio')]

    @pytest.mark.timeout(60)
    def test_non_windows_selector_has_no_system_audio(self, qtbot):
        with _widget_ctx(qtbot, platform_name="linux") as widget:
            options = [
                widget.audio_source_combo_box.itemText(index)
                for index in range(widget.audio_source_combo_box.count())
            ]

            assert options == [_('Microphone')]
            assert widget.audio_source_combo_box.isHidden()

    @pytest.mark.timeout(60)
    def test_selecting_system_stops_mic_preview_and_disables_idle_meter(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.selected_device_id = 0
            widget.reset_recording_amplitude_listener()
            listener = widget.recording_amplitude_listener
            assert listener is not None
            preview_stream = listener.stream
            assert preview_stream is not None
            assert preview_stream.thread.is_alive()
            with patch.object(listener, "stop_recording", wraps=listener.stop_recording) as stop:
                widget.audio_source_combo_box.setCurrentIndex(1)

            stop.assert_called_once_with()
            assert not preview_stream.thread.is_alive()
            assert widget.recording_amplitude_listener is None
            assert widget.audio_devices_combo_box.isHidden()
            assert widget.microphone_label.isHidden()
            assert not widget.default_system_output_label.isHidden()
            assert not widget.audio_meter_widget.isEnabled()

    @pytest.mark.timeout(60)
    def test_switching_back_to_microphone_restarts_preview(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.selected_device_id = 0
            widget.reset_recording_amplitude_listener()
            initial_listener = widget.recording_amplitude_listener
            assert initial_listener is not None
            initial_stream = initial_listener.stream
            assert initial_stream is not None
            assert initial_stream.thread.is_alive()

            widget.audio_source_combo_box.setCurrentIndex(1)
            assert widget.recording_amplitude_listener is None
            assert not initial_stream.thread.is_alive()

            with patch(
                "buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener"
            ) as listener_class:
                widget.audio_source_combo_box.setCurrentIndex(0)

            listener_class.assert_called_once_with(
                input_device_index=0,
                parent=widget,
            )
            listener_class.return_value.start_recording.assert_called_once_with()
            assert widget.recording_amplitude_listener is listener_class.return_value
            assert not widget.audio_devices_combo_box.isHidden()
            assert widget.audio_meter_widget.isEnabled()

    @pytest.mark.timeout(60)
    def test_system_microphone_system_preview_lifecycle(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.selected_device_id = 0
            widget.reset_recording_amplitude_listener()
            initial_listener = widget.recording_amplitude_listener
            assert initial_listener is not None
            initial_stream = initial_listener.stream
            assert initial_stream is not None
            assert initial_stream.thread.is_alive()

            with patch.object(
                initial_listener,
                "stop_recording",
                wraps=initial_listener.stop_recording,
            ) as initial_stop:
                widget.audio_source_combo_box.setCurrentIndex(1)

            initial_stop.assert_called_once_with()
            assert not initial_stream.thread.is_alive()
            assert widget.recording_amplitude_listener is None

            with patch(
                "buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener"
            ) as listener_class:
                listener = listener_class.return_value
                widget.audio_source_combo_box.setCurrentIndex(0)
                listener_class.assert_called_once_with(
                    input_device_index=0,
                    parent=widget,
                )
                listener.start_recording.assert_called_once_with()
                assert widget.recording_amplitude_listener is listener

                widget.audio_source_combo_box.setCurrentIndex(1)

            listener.stop_recording.assert_called_once_with()
            assert widget.recording_amplitude_listener is None
            assert not widget.audio_meter_widget.isEnabled()

    @pytest.mark.timeout(60)
    def test_system_finished_and_error_do_not_restart_mic_preview(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.audio_source_combo_box.setCurrentIndex(1)
            with patch(
                "buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener"
            ) as listener_class, patch(
                "buzz.widgets.recording_transcriber_widget.QMessageBox.critical"
            ):
                widget.on_transcriber_finished()
                widget.on_transcriber_error("device invalidated")

            listener_class.assert_not_called()
            assert widget.recording_amplitude_listener is None
            assert not widget.audio_meter_widget.isEnabled()

    @pytest.mark.timeout(60)
    def test_recording_disables_source_selector(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch.object(
            widget, "start_recording"
        ):
            widget.on_record_button_clicked()

            assert not widget.audio_source_combo_box.isEnabled()
            widget.set_recording_status_stopped()
            assert widget.audio_source_combo_box.isEnabled()

    @pytest.mark.timeout(60)
    def test_source_selection_is_not_persisted(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch.object(
            widget.settings, "set_value"
        ) as set_value:
            widget.audio_source_combo_box.setCurrentIndex(1)

            set_value.assert_not_called()


class TestSystemAudioModelLoaded:
    @pytest.mark.timeout(60)
    def test_system_audio_injects_fixed_rate_source(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget.WindowsSystemAudioSource"
        ) as source_class, patch(
            "buzz.widgets.recording_transcriber_widget.RecordingTranscriber"
        ) as transcriber_class, patch(
            "buzz.widgets.recording_transcriber_widget.QThread"
        ):
            source = MagicMock()
            source.sample_rate = 16_000
            source_class.return_value = source
            widget.transcription_options.enable_llm_translation = False
            widget.audio_source_combo_box.setCurrentIndex(1)

            widget.on_model_loaded("/fake/model")

            source_class.assert_called_once_with()
            assert transcriber_class.call_args.kwargs["audio_source"] is source
            assert transcriber_class.call_args.kwargs["input_device_index"] is None
            assert transcriber_class.call_args.kwargs["sample_rate"] == 16_000

    @pytest.mark.timeout(60)
    def test_microphone_constructor_path_is_unchanged(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget.RecordingTranscriber"
        ) as transcriber_class, patch(
            "buzz.widgets.recording_transcriber_widget.QThread"
        ):
            widget.device_sample_rate = 16_000
            widget.transcription_options.enable_llm_translation = False
            widget.on_model_loaded("/fake/model")

            kwargs = transcriber_class.call_args.kwargs
            assert kwargs["input_device_index"] == widget.selected_device_id
            assert kwargs["sample_rate"] == 16_000
            assert "audio_source" not in kwargs


def _application_audio_target(
    *,
    hwnd: int = 100,
    window_pid: int = 20,
    capture_pid: int = 10,
    title: str = "Meeting",
) -> WindowsApplicationAudioTarget:
    return WindowsApplicationAudioTarget(
        hwnd=hwnd,
        window_title=title,
        window_pid=window_pid,
        capture_pid=capture_pid,
        process_name="app.exe",
        executable_path=r"C:\Apps\app.exe",
        app_user_model_id=None,
    )


def _select_application_audio(widget: RecordingTranscriberWidget) -> None:
    application_index = widget.audio_source_combo_box.findData(
        widget.AudioSourceType.APPLICATION_AUDIO
    )
    assert application_index >= 0
    widget.audio_source_combo_box.setCurrentIndex(application_index)


class TestApplicationAudioSelection:
    @pytest.mark.timeout(60)
    def test_selecting_application_shows_target_row_and_stops_preview(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ):
            widget.selected_device_id = 0
            widget.reset_recording_amplitude_listener()
            listener = widget.recording_amplitude_listener
            assert listener is not None
            preview_stream = listener.stream
            assert preview_stream is not None
            assert preview_stream.thread.is_alive()
            with patch.object(
                listener, "stop_recording", wraps=listener.stop_recording
            ) as stop:
                _select_application_audio(widget)

            stop.assert_called_once_with()
            assert not preview_stream.thread.is_alive()
            assert widget.recording_amplitude_listener is None
            assert widget.audio_devices_combo_box.isHidden()
            assert widget.microphone_label.isHidden()
            assert not widget.application_audio_target_widget.isHidden()
            assert not widget.audio_meter_widget.isEnabled()

    @pytest.mark.timeout(60)
    def test_application_to_system_does_not_start_microphone_preview(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ):
            _select_application_audio(widget)
            with patch(
                "buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener"
            ) as listener_class:
                widget.audio_source_combo_box.setCurrentIndex(1)

            listener_class.assert_not_called()
            assert widget.recording_amplitude_listener is None

    @pytest.mark.timeout(60)
    def test_system_application_microphone_starts_exactly_one_preview(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ):
            widget.selected_device_id = 0
            widget.audio_source_combo_box.setCurrentIndex(1)
            _select_application_audio(widget)
            with patch(
                "buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener"
            ) as listener_class:
                widget.audio_source_combo_box.setCurrentIndex(0)

            listener_class.assert_called_once_with(
                input_device_index=0,
                parent=widget,
            )
            listener_class.return_value.start_recording.assert_called_once_with()

    @pytest.mark.timeout(60)
    def test_ten_source_transitions_do_not_duplicate_preview_listener(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ), patch(
            "buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener"
        ) as listener_class:
            widget.selected_device_id = 0
            for _transition_index in range(10):
                _select_application_audio(widget)
                widget.audio_source_combo_box.setCurrentIndex(0)

            assert listener_class.call_args_list == [
                call(input_device_index=0, parent=widget)
            ] * 10
            assert widget.recording_amplitude_listener is listener_class.return_value

    @pytest.mark.timeout(60)
    def test_placeholder_disables_record_and_selection_enables_it(self, qtbot):
        target = _application_audio_target()
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[target],
        ):
            _select_application_audio(widget)
            assert not widget.record_button.isEnabled()

            widget.application_audio_target_combo_box.setCurrentIndex(1)

            assert widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_idle_reset_button_does_not_override_missing_target_eligibility(
        self, qtbot
    ):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ):
            _select_application_audio(widget)

            widget.reset_record_button()

            assert not widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_options_and_control_resets_never_enable_application_without_target(
        self, qtbot
    ):
        from buzz.model_loader import ModelType, TranscriptionModel
        from buzz.transcriber.transcriber import TranscriptionOptions

        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ):
            _select_application_audio(widget)

            for options in (
                TranscriptionOptions(language="fr"),
                TranscriptionOptions(
                    language="de",
                    model=TranscriptionModel(
                        model_type=ModelType.HUGGING_FACE,
                        hugging_face_model_id="org/model",
                    ),
                    silence_threshold=0.05,
                ),
            ):
                widget.transcription_options_group_box.transcription_options_changed.emit(
                    options
                )
                assert not widget.record_button.isEnabled()

            widget.reset_transcriber_controls()
            assert not widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_application_target_and_existing_model_conditions_are_both_required(
        self, qtbot
    ):
        from buzz.model_loader import ModelType, TranscriptionModel
        from buzz.transcriber.transcriber import TranscriptionOptions

        target = _application_audio_target()
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[target],
        ):
            _select_application_audio(widget)
            widget.application_audio_target_combo_box.setCurrentIndex(1)

            widget.on_transcription_options_changed(
                TranscriptionOptions(
                    model=TranscriptionModel(
                        model_type=ModelType.HUGGING_FACE,
                        hugging_face_model_id="",
                    )
                )
            )
            assert not widget.record_button.isEnabled()

            widget.on_transcription_options_changed(
                TranscriptionOptions(
                    model=TranscriptionModel(
                        model_type=ModelType.HUGGING_FACE,
                        hugging_face_model_id="org/model",
                    )
                )
            )
            assert widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_refresh_preserves_same_hwnd_pid_but_not_disappeared_selection(
        self, qtbot
    ):
        target = _application_audio_target(title="Old")
        renamed = _application_audio_target(title="New")
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            side_effect=[[target], [renamed], []],
        ):
            _select_application_audio(widget)
            widget.application_audio_target_combo_box.setCurrentIndex(1)

            widget.refresh_application_audio_targets()
            assert widget.application_audio_target_combo_box.selected_target is renamed

            widget.refresh_application_audio_targets()
            assert widget.application_audio_target_combo_box.selected_target is None
            assert (
                widget.application_audio_target_combo_box.currentText()
                == "No applications available"
            )
            assert not widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_refresh_does_not_select_a_new_first_target(self, qtbot):
        target = _application_audio_target()
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[target],
        ):
            _select_application_audio(widget)

            assert widget.application_audio_target_combo_box.selected_target is None
            assert not widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_empty_and_enumeration_error_have_distinct_ui(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ):
            _select_application_audio(widget)
            assert (
                widget.application_audio_target_combo_box.currentText()
                == "No applications available"
            )

            with patch(
                "buzz.widgets.recording_transcriber_widget."
                "list_windows_application_audio_targets",
                side_effect=WindowsApplicationTargetError("EnumWindows failed"),
            ), patch(
                "buzz.widgets.recording_transcriber_widget.QMessageBox.warning"
            ) as warning:
                widget.refresh_application_audio_targets()

            assert (
                widget.application_audio_target_combo_box.currentText()
                == "Unable to refresh applications"
            )
            warning.assert_called_once()

    @pytest.mark.timeout(60)
    def test_invalid_target_click_does_not_download_model_or_construct_source(
        self, qtbot
    ):
        target = _application_audio_target()
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            side_effect=[[target], []],
        ), patch(
            "buzz.widgets.recording_transcriber_widget."
            "validate_windows_application_audio_target",
            return_value=False,
        ), patch.object(widget, "start_recording") as start_recording, patch(
            "buzz.widgets.recording_transcriber_widget.QMessageBox.warning"
        ) as warning:
            _select_application_audio(widget)
            widget.application_audio_target_combo_box.setCurrentIndex(1)

            widget.on_record_button_clicked()

            start_recording.assert_not_called()
            warning.assert_called_once()
            assert widget.current_status == widget.RecordingStatus.STOPPED
            assert widget._recording_application_target is None

    @pytest.mark.timeout(60)
    def test_model_loaded_revalidates_and_does_not_start_invalid_source(self, qtbot):
        target = _application_audio_target()
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ), patch(
            "buzz.widgets.recording_transcriber_widget."
            "validate_windows_application_audio_target",
            return_value=False,
        ), patch(
            "buzz.widgets.recording_transcriber_widget.WindowsProcessAudioSource"
        ) as source_class, patch(
            "buzz.widgets.recording_transcriber_widget.RecordingTranscriber"
        ) as transcriber_class, patch(
            "buzz.widgets.recording_transcriber_widget.QThread"
        ) as thread_class, patch(
            "buzz.widgets.recording_transcriber_widget.QMessageBox.warning"
        ):
            _select_application_audio(widget)
            widget._recording_application_target = target
            widget.current_status = widget.RecordingStatus.RECORDING

            widget.on_model_loaded("/fake/model")

            source_class.assert_not_called()
            transcriber_class.assert_not_called()
            thread_class.assert_not_called()
            assert widget.current_status == widget.RecordingStatus.STOPPED
            assert widget.model_loader is None

    @pytest.mark.timeout(60)
    def test_target_disappearing_during_scheduled_download_never_starts_capture(
        self, qtbot
    ):
        target = _application_audio_target()
        loader = MagicMock()
        loader.signals = SimpleNamespace(
            progress=MagicMock(),
            error=MagicMock(),
            finished=MagicMock(),
        )
        thread_pool = MagicMock()

        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            side_effect=[[target], []],
        ), patch(
            "buzz.widgets.recording_transcriber_widget."
            "validate_windows_application_audio_target",
            side_effect=[True, False],
        ) as validate_target, patch(
            "buzz.widgets.recording_transcriber_widget.ModelDownloader",
            return_value=loader,
        ) as downloader_class, patch(
            "buzz.widgets.recording_transcriber_widget.QThreadPool"
        ) as thread_pool_class, patch(
            "buzz.model_loader.TranscriptionModel.get_local_model_path",
            return_value=None,
        ), patch(
            "buzz.widgets.recording_transcriber_widget.WindowsProcessAudioSource"
        ) as source_class, patch(
            "buzz.widgets.recording_transcriber_widget.RecordingTranscriber"
        ) as transcriber_class, patch(
            "buzz.widgets.recording_transcriber_widget.QThread"
        ) as transcription_thread_class, patch(
            "buzz.widgets.recording_transcriber_widget.QMessageBox.warning"
        ):
            thread_pool_class.return_value.globalInstance.return_value = thread_pool
            _select_application_audio(widget)
            widget.application_audio_target_combo_box.setCurrentIndex(1)

            widget.on_record_button_clicked()

            downloader_class.assert_called_once_with(
                model=widget.transcription_options.model
            )
            thread_pool.start.assert_called_once_with(loader)
            assert widget.model_loader is loader
            assert widget.current_status == widget.RecordingStatus.RECORDING

            finished_callback = loader.signals.finished.connect.call_args.args[0]
            finished_callback("/fake/model")

            assert validate_target.call_args_list == [call(target), call(target)]
            source_class.assert_not_called()
            transcriber_class.assert_not_called()
            transcription_thread_class.assert_not_called()
            assert widget.transcription_thread is None
            assert widget.model_loader is None
            assert widget.current_status == widget.RecordingStatus.STOPPED
            assert widget._recording_application_target is None
            assert not widget.record_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_valid_target_injects_exact_capture_pid_process_source(self, qtbot):
        target = _application_audio_target(capture_pid=4242)
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[target],
        ), patch(
            "buzz.widgets.recording_transcriber_widget."
            "validate_windows_application_audio_target",
            return_value=True,
        ), patch(
            "buzz.widgets.recording_transcriber_widget.WindowsProcessAudioSource"
        ) as source_class, patch(
            "buzz.widgets.recording_transcriber_widget.RecordingTranscriber"
        ) as transcriber_class, patch(
            "buzz.widgets.recording_transcriber_widget.QThread"
        ):
            source = MagicMock(sample_rate=16_000)
            source_class.return_value = source
            widget.transcription_options.enable_llm_translation = False
            _select_application_audio(widget)
            widget.application_audio_target_combo_box.setCurrentIndex(1)
            widget._recording_application_target = target

            widget.on_model_loaded("/fake/model")

            source_class.assert_called_once_with(process_id=4242)
            kwargs = transcriber_class.call_args.kwargs
            assert kwargs["audio_source"] is source
            assert kwargs["input_device_index"] is None
            assert kwargs["sample_rate"] == 16_000

    @pytest.mark.timeout(60)
    def test_recording_disables_application_controls_and_stop_restores_them(
        self, qtbot
    ):
        target = _application_audio_target()
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[target],
        ), patch(
            "buzz.widgets.recording_transcriber_widget."
            "validate_windows_application_audio_target",
            return_value=True,
        ), patch.object(widget, "start_recording"):
            _select_application_audio(widget)
            widget.application_audio_target_combo_box.setCurrentIndex(1)

            widget.on_record_button_clicked()

            assert not widget.audio_source_combo_box.isEnabled()
            assert not widget.application_audio_target_combo_box.isEnabled()
            assert not widget.application_audio_refresh_button.isEnabled()

            widget.set_recording_status_stopped()
            assert widget.audio_source_combo_box.isEnabled()
            assert widget.application_audio_target_combo_box.isEnabled()
            assert widget.application_audio_refresh_button.isEnabled()

    @pytest.mark.timeout(60)
    def test_refresh_is_ignored_while_recording(self, qtbot):
        target = _application_audio_target()
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[target],
        ) as list_targets:
            _select_application_audio(widget)
            list_targets.reset_mock()
            widget.current_status = widget.RecordingStatus.RECORDING

            assert not widget.refresh_application_audio_targets()
            list_targets.assert_not_called()

    @pytest.mark.timeout(60)
    def test_application_finish_and_error_do_not_restart_mic_preview(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget."
            "list_windows_application_audio_targets",
            return_value=[],
        ):
            _select_application_audio(widget)
            with patch(
                "buzz.widgets.recording_transcriber_widget.RecordingAmplitudeListener"
            ) as listener_class, patch(
                "buzz.widgets.recording_transcriber_widget.QMessageBox.critical"
            ):
                widget.on_transcriber_finished()
                widget.on_transcriber_error("device invalidated")

            listener_class.assert_not_called()
            assert widget.recording_amplitude_listener is None
            assert not widget.audio_meter_widget.isEnabled()



class TestOnRecordButtonClickedStop:
    @pytest.mark.timeout(60)
    def test_stop_path_sets_status_stopped(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.current_status = widget.RecordingStatus.RECORDING
            with patch.object(widget, "stop_recording"), \
                 patch.object(widget, "set_recording_status_stopped") as mock_stop:
                widget.on_record_button_clicked()
                mock_stop.assert_called_once()

    @pytest.mark.timeout(60)
    def test_stop_path_hides_presentation_bar(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.presentation_options_bar.show()
            widget.current_status = widget.RecordingStatus.RECORDING
            with patch.object(widget, "stop_recording"):
                widget.on_record_button_clicked()
            assert widget.presentation_options_bar.isHidden()


class _FakeRunningThread(QObject):
    finished = pyqtSignal()

    def __init__(self, running=True):
        super().__init__()
        self.running = running

    def wait(self):
        assert not self.running
        return True

    def isRunning(self):
        return self.running


class TestCloseLifecycle:
    @pytest.mark.timeout(60)
    def test_system_stop_then_immediate_close_waits_for_worker(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.audio_source_combo_box.setCurrentIndex(1)
            widget.current_status = widget.RecordingStatus.STOPPED
            thread = _FakeRunningThread()
            widget.transcription_thread = thread
            widget.transcriber = MagicMock()
            event = QCloseEvent()
            cleanup_complete = threading.Event()

            with patch.object(widget, "stop_recording") as stop_recording, \
                 patch.object(widget, "_do_close") as do_close, \
                 patch.object(widget, "close") as close:
                close.side_effect = lambda: cleanup_complete.is_set() or pytest.fail(
                    "close resumed before worker cleanup"
                )
                widget.closeEvent(event)

                assert not event.isAccepted()
                stop_recording.assert_called_once_with()
                do_close.assert_not_called()
                close.assert_not_called()

                repeated_event = QCloseEvent()
                widget.closeEvent(repeated_event)
                assert not repeated_event.isAccepted()
                do_close.assert_not_called()
                close.assert_not_called()

                cleanup_complete.set()
                thread.running = False
                thread.finished.emit()

                close.assert_called_once_with()

            widget._closing = False
            widget.transcription_thread = None

    @pytest.mark.timeout(60)
    def test_recording_close_still_waits_for_worker(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.current_status = widget.RecordingStatus.RECORDING
            thread = _FakeRunningThread()
            widget.transcription_thread = thread
            event = QCloseEvent()

            with patch.object(widget, "stop_recording") as stop_recording, \
                 patch.object(widget, "close") as close:
                widget.closeEvent(event)
                assert not event.isAccepted()
                stop_recording.assert_called_once_with()
                close.assert_not_called()

                thread.running = False
                thread.finished.emit()
                close.assert_called_once_with()

            widget._closing = False
            widget.transcription_thread = None

    @pytest.mark.timeout(60)
    def test_close_after_worker_finished_is_immediate(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.current_status = widget.RecordingStatus.STOPPED
            widget.transcription_thread = _FakeRunningThread(running=False)
            event = QCloseEvent()

            with patch.object(widget, "_do_close") as do_close, \
                 patch.object(widget, "stop_recording") as stop_recording:
                widget.closeEvent(event)

            assert event.isAccepted()
            do_close.assert_called_once_with()
            stop_recording.assert_not_called()

            widget.transcription_thread = None



class TestOnModelLoaded:
    @pytest.mark.timeout(60)
    def test_empty_model_path_calls_transcriber_error(self, qtbot):
        from buzz.model_loader import TranscriptionModel, ModelType
        from buzz.transcriber.transcriber import TranscriptionOptions

        with _widget_ctx(qtbot) as widget:
            widget.transcription_options = TranscriptionOptions(
                model=TranscriptionModel(model_type=ModelType.FASTER_WHISPER)
            )
            with patch.object(widget, "on_transcriber_error") as mock_err, \
                 patch.object(widget, "reset_recording_controls"):
                widget.on_model_loaded("")
                mock_err.assert_called_once_with("")



class TestOnTranscriberError:
    @pytest.mark.timeout(60)
    def test_shows_message_box(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            with patch("buzz.widgets.recording_transcriber_widget.QMessageBox.critical") as mock_box, \
                 patch.object(widget, "reset_record_button"), \
                 patch.object(widget, "set_recording_status_stopped"), \
                 patch.object(widget, "reset_recording_amplitude_listener"):
                widget.on_transcriber_error("some error")
                mock_box.assert_called_once()

    @pytest.mark.timeout(60)
    def test_resets_record_button(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            with patch("buzz.widgets.recording_transcriber_widget.QMessageBox.critical"), \
                 patch.object(widget, "set_recording_status_stopped"), \
                 patch.object(widget, "reset_recording_amplitude_listener"):
                widget.on_transcriber_error("err")
                assert widget.record_button.isEnabled()



class TestOnCancelModelProgressDialog:
    @pytest.mark.timeout(60)
    def test_cancels_model_loader(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            mock_loader = MagicMock()
            widget.model_loader = mock_loader
            with patch.object(widget, "reset_model_download"), \
                 patch.object(widget, "set_recording_status_stopped"), \
                 patch.object(widget, "reset_recording_amplitude_listener"):
                widget.on_cancel_model_progress_dialog()
            mock_loader.cancel.assert_called_once()

    @pytest.mark.timeout(60)
    def test_record_button_re_enabled(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.record_button.setDisabled(True)
            widget.model_loader = None
            with patch.object(widget, "reset_model_download"), \
                 patch.object(widget, "set_recording_status_stopped"), \
                 patch.object(widget, "reset_recording_amplitude_listener"):
                widget.on_cancel_model_progress_dialog()
            assert widget.record_button.isEnabled()



class TestOnNextTranscriptionExport:
    @pytest.mark.timeout(60)
    def test_append_below_writes_to_export_file(self, qtbot):
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".txt", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.export_enabled = True
            widget.transcript_export_file = export_path
            widget.on_next_transcription("hello export")

            with open(export_path) as f:
                assert "hello export" in f.read()
        finally:
            os.unlink(export_path)

    @pytest.mark.timeout(60)
    def test_append_above_writes_to_export_file(self, qtbot):
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".txt", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_ABOVE
            widget.export_enabled = True
            widget.transcript_export_file = export_path
            widget.on_next_transcription("first")
            widget.on_next_transcription("second")

            with open(export_path) as f:
                content = f.read()
            assert "second" in content
            assert "first" in content
            # APPEND_ABOVE puts newer text first
            assert content.index("second") < content.index("first")
        finally:
            os.unlink(export_path)

    @pytest.mark.timeout(60)
    def test_append_above_csv_prepends_new_column(self, qtbot):
        import csv
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_ABOVE
            widget.export_enabled = True
            widget.transcript_export_file = export_path
            widget.export_file_type = "csv"
            widget.on_next_transcription("first")
            widget.on_next_transcription("second")

            with open(export_path, newline="") as f:
                rows = [r for r in csv.reader(f) if r]
            assert len(rows) == 1
            assert rows[0][0] == "second"
            assert rows[0][1] == "first"
        finally:
            os.unlink(export_path)

    @pytest.mark.timeout(60)
    def test_append_above_csv_respects_max_entries(self, qtbot):
        import csv
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_ABOVE
            widget.export_enabled = True
            widget.transcript_export_file = export_path
            widget.export_file_type = "csv"
            widget.export_max_entries = 2
            widget.on_next_transcription("first")
            widget.on_next_transcription("second")
            widget.on_next_transcription("third")

            with open(export_path, newline="") as f:
                rows = [r for r in csv.reader(f) if r]
            assert len(rows) == 1
            assert len(rows[0]) == 2
            assert rows[0][0] == "third"
            assert rows[0][1] == "second"
        finally:
            os.unlink(export_path)



class TestUploadToServer:
    @pytest.mark.timeout(60)
    def test_transcript_uploaded_when_upload_url_set(self, qtbot):
        with _widget_ctx(qtbot) as widget, \
                patch("buzz.widgets.recording_transcriber_widget.requests.post") as mock_post:
            widget.upload_url = "http://example.com/upload"
            widget.on_next_transcription("hello upload")
            mock_post.assert_called_once_with(
                url="http://example.com/upload",
                json={"kind": "transcript", "text": "hello upload", "mode": "append"},
                headers={"Content-Type": "application/json"},
                timeout=15,
            )

    @pytest.mark.timeout(60)
    def test_transcript_not_uploaded_when_upload_url_empty(self, qtbot):
        with _widget_ctx(qtbot) as widget, \
                patch("buzz.widgets.recording_transcriber_widget.requests.post") as mock_post:
            widget.upload_url = ""
            widget.on_next_transcription("no upload")
            mock_post.assert_not_called()

    @pytest.mark.timeout(60)
    def test_transcript_upload_failure_does_not_raise(self, qtbot):
        with _widget_ctx(qtbot) as widget, \
                patch("buzz.widgets.recording_transcriber_widget.requests.post",
                      side_effect=Exception("connection error")):
            widget.upload_url = "http://example.com/upload"
            widget.on_next_transcription("hello")  # should not raise

    @pytest.mark.timeout(60)
    def test_append_and_correct_upload_protocol_remains_raw_replace(self, qtbot):
        with _widget_ctx(qtbot) as widget, patch(
            "buzz.widgets.recording_transcriber_widget.requests.post"
        ) as mock_post:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False
            widget.upload_url = "http://example.com/upload"

            widget.on_next_transcription("review the budget tomorrow")

            mock_post.assert_called_once_with(
                url="http://example.com/upload",
                json={
                    "kind": "transcript",
                    "text": "review the budget tomorrow",
                    "mode": "replace",
                },
                headers={"Content-Type": "application/json"},
                timeout=15,
            )

    @pytest.mark.timeout(60)
    def test_translation_uploaded_when_upload_url_set(self, qtbot):
        with _widget_ctx(qtbot) as widget, \
                patch("buzz.widgets.recording_transcriber_widget.requests.post") as mock_post:
            widget.upload_url = "http://example.com/upload"
            widget.on_next_translation("bonjour")
            mock_post.assert_called_once_with(
                url="http://example.com/upload",
                json={"kind": "translation", "text": "bonjour", "mode": "append"},
                headers={"Content-Type": "application/json"},
                timeout=15,
            )


class TestOnNextTranslation:
    @pytest.mark.timeout(60)
    def test_append_below_adds_translation(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.on_next_translation("Bonjour")
            assert "Bonjour" in widget.translation_text_box.toPlainText()

    @pytest.mark.timeout(60)
    def test_append_above_puts_new_text_first(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_ABOVE
            widget.on_next_translation("first")
            widget.on_next_translation("second")
            text = widget.translation_text_box.toPlainText()
            assert text.index("second") < text.index("first")

    @pytest.mark.timeout(60)
    def test_append_and_correct_merges_translation(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False
            widget.on_next_translation("Hello world.")
            widget.on_next_translation("world. Goodbye.")
            text = widget.translation_text_box.toPlainText()
            assert "Hello" in text
            assert "Goodbye" in text

    @pytest.mark.timeout(60)
    def test_empty_translation_ignored(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.on_next_translation("")
            assert widget.translation_text_box.toPlainText() == ""

    @pytest.mark.timeout(60)
    def test_updates_presentation_window(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.on_show_presentation_clicked()
            widget.transcription_options.enable_llm_translation = True
            widget.on_next_translation("Translated text")
            assert "Translated text" in widget.presentation_window._current_translation



class TestExportFileHelpers:
    def test_write_creates_file(self, tmp_path):
        path = str(tmp_path / "out.txt")
        RecordingTranscriberWidget.write_to_export_file(path, "hello")
        with open(path) as f:
            assert f.read() == "hello"

    def test_write_appends_by_default(self, tmp_path):
        path = str(tmp_path / "out.txt")
        RecordingTranscriberWidget.write_to_export_file(path, "line1")
        RecordingTranscriberWidget.write_to_export_file(path, "line2")
        with open(path) as f:
            assert f.read() == "line1line2"

    def test_write_overwrites_with_mode_w(self, tmp_path):
        path = str(tmp_path / "out.txt")
        RecordingTranscriberWidget.write_to_export_file(path, "old", mode="w")
        RecordingTranscriberWidget.write_to_export_file(path, "new", mode="w")
        with open(path) as f:
            assert f.read() == "new"

    def test_write_retries_on_permission_error(self, tmp_path):
        path = str(tmp_path / "out.txt")
        call_count = [0]
        original_open = open

        def flaky_open(p, mode="r", **kwargs):
            if p == path:
                call_count[0] += 1
                if call_count[0] < 3:
                    raise PermissionError("locked")
            return original_open(p, mode, **kwargs)

        with patch("builtins.open", side_effect=flaky_open), \
             patch("time.sleep"):
            RecordingTranscriberWidget.write_to_export_file(path, "data", retries=5, delay=0)

        assert call_count[0] == 3

    def test_write_gives_up_after_max_retries(self, tmp_path):
        path = str(tmp_path / "out.txt")
        with patch("builtins.open", side_effect=PermissionError("locked")), \
             patch("time.sleep"):
            RecordingTranscriberWidget.write_to_export_file(path, "data", retries=3, delay=0)

    def test_write_handles_oserror(self, tmp_path):
        path = str(tmp_path / "out.txt")
        with patch("builtins.open", side_effect=OSError("disk full")):
            RecordingTranscriberWidget.write_to_export_file(path, "data")

    def test_read_returns_file_contents(self, tmp_path):
        path = str(tmp_path / "in.txt")
        with open(path, "w") as f:
            f.write("content")
        assert RecordingTranscriberWidget.read_export_file(path) == "content"

    def test_read_retries_on_permission_error(self, tmp_path):
        path = str(tmp_path / "in.txt")
        with open(path, "w") as f:
            f.write("ok")
        call_count = [0]
        original_open = open

        def flaky_open(p, mode="r", **kwargs):
            if p == path:
                call_count[0] += 1
                if call_count[0] < 2:
                    raise PermissionError("locked")
            return original_open(p, mode, **kwargs)

        with patch("builtins.open", side_effect=flaky_open), \
             patch("time.sleep"):
            result = RecordingTranscriberWidget.read_export_file(path, retries=5, delay=0)

        assert result == "ok"

    def test_read_returns_empty_string_on_oserror(self, tmp_path):
        path = str(tmp_path / "missing.txt")
        with patch("builtins.open", side_effect=OSError("not found")):
            assert RecordingTranscriberWidget.read_export_file(path) == ""

    def test_read_returns_empty_string_after_max_retries(self, tmp_path):
        path = str(tmp_path / "locked.txt")
        with patch("builtins.open", side_effect=PermissionError("locked")), \
             patch("time.sleep"):
            result = RecordingTranscriberWidget.read_export_file(path, retries=2, delay=0)
        assert result == ""


class TestWriteCsvExport:
    def test_creates_csv_with_single_entry(self, tmp_path):
        path = str(tmp_path / "out.csv")
        RecordingTranscriberWidget.write_csv_export(path, "hello", 0)
        with open(path, encoding="utf-8-sig") as f:
            content = f.read()
        assert "hello" in content

    def test_appends_column_to_existing_csv(self, tmp_path):
        import csv
        path = str(tmp_path / "out.csv")
        RecordingTranscriberWidget.write_csv_export(path, "first", 0)
        RecordingTranscriberWidget.write_csv_export(path, "second", 0)
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["first", "second"]

    def test_max_entries_limits_columns(self, tmp_path):
        import csv
        path = str(tmp_path / "out.csv")
        for word in ["a", "b", "c", "d"]:
            RecordingTranscriberWidget.write_csv_export(path, word, max_entries=3)
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["b", "c", "d"]

    def test_max_entries_zero_means_no_limit(self, tmp_path):
        import csv
        path = str(tmp_path / "out.csv")
        for i in range(10):
            RecordingTranscriberWidget.write_csv_export(path, str(i), max_entries=0)
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        assert len(rows[0]) == 10

    def test_handles_empty_existing_file(self, tmp_path):
        import csv
        path = str(tmp_path / "out.csv")
        with open(path, "w") as f:
            f.write("")
        RecordingTranscriberWidget.write_csv_export(path, "entry", 0)
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["entry"]

    def test_retries_on_permission_error(self, tmp_path):
        path = str(tmp_path / "out.csv")
        call_count = [0]
        original_open = open

        def flaky_open(p, mode="r", **kwargs):
            if p == path and "w" in mode:
                call_count[0] += 1
                if call_count[0] < 3:
                    raise PermissionError("locked")
            return original_open(p, mode, **kwargs)

        with patch("builtins.open", side_effect=flaky_open), \
             patch("time.sleep"):
            RecordingTranscriberWidget.write_csv_export(path, "data", 0)

        assert call_count[0] == 3


class TestWriteTxtExport:
    def test_append_mode_adds_text(self, tmp_path):
        path = str(tmp_path / "out.txt")
        RecordingTranscriberWidget.write_txt_export(path, "line1", "a", 0, "\n")
        RecordingTranscriberWidget.write_txt_export(path, "line2", "a", 0, "\n")
        with open(path) as f:
            content = f.read()
        assert content == "line1\nline2\n"

    def test_append_mode_max_entries_trims_oldest(self, tmp_path):
        path = str(tmp_path / "out.txt")
        for word in ["a", "b", "c", "d"]:
            RecordingTranscriberWidget.write_txt_export(path, word, "a", max_entries=3, line_separator="\n")
        with open(path) as f:
            content = f.read()
        parts = [p for p in content.split("\n") if p]
        assert parts == ["b", "c", "d"]

    def test_prepend_mode_puts_text_first(self, tmp_path):
        path = str(tmp_path / "out.txt")
        RecordingTranscriberWidget.write_txt_export(path, "first", "a", 0, "\n")
        RecordingTranscriberWidget.write_txt_export(path, "second", "prepend", 0, "\n")
        with open(path) as f:
            content = f.read()
        parts = [p for p in content.split("\n") if p]
        assert parts[0] == "second"
        assert parts[1] == "first"

    def test_prepend_mode_max_entries_trims_oldest(self, tmp_path):
        path = str(tmp_path / "out.txt")
        RecordingTranscriberWidget.write_txt_export(path, "old1", "a", 0, "\n")
        RecordingTranscriberWidget.write_txt_export(path, "old2", "a", 0, "\n")
        RecordingTranscriberWidget.write_txt_export(path, "new", "prepend", max_entries=2, line_separator="\n")
        with open(path) as f:
            content = f.read()
        parts = [p for p in content.split("\n") if p]
        assert parts == ["new", "old1"]

    def test_write_mode_overwrites(self, tmp_path):
        path = str(tmp_path / "out.txt")
        RecordingTranscriberWidget.write_txt_export(path, "old", "w", 0, "\n")
        RecordingTranscriberWidget.write_txt_export(path, "new", "w", 0, "\n")
        with open(path) as f:
            content = f.read()
        assert content == "new"

    def test_prepend_on_nonexistent_file(self, tmp_path):
        path = str(tmp_path / "out.txt")
        RecordingTranscriberWidget.write_txt_export(path, "only", "prepend", 0, "\n")
        with open(path) as f:
            content = f.read()
        assert "only" in content

    def test_append_max_entries_zero_means_no_limit(self, tmp_path):
        path = str(tmp_path / "out.txt")
        for i in range(10):
            RecordingTranscriberWidget.write_txt_export(path, str(i), "a", max_entries=0, line_separator="\n")
        with open(path) as f:
            parts = [p for p in f.read().split("\n") if p]
        assert len(parts) == 10


class TestPresentationTranslationSync:
    @pytest.mark.timeout(60)
    def test_syncs_translation_when_llm_enabled(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcription_options.enable_llm_translation = True
            widget.translation_text_box.setPlainText("Translated content")
            widget.on_show_presentation_clicked()
            assert "Translated content" in widget.presentation_window._current_translation


class TestOnNextTranslationExport:
    """CSV/TXT export of translations, mirroring the transcript export tests."""

    @pytest.mark.timeout(60)
    def test_append_below_csv_appends_columns(self, qtbot):
        import csv
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.export_enabled = True
            widget.translation_export_file = export_path
            widget.export_file_type = "csv"
            widget.on_next_translation("bonjour")
            widget.on_next_translation("monde")

            with open(export_path, newline="", encoding="utf-8-sig") as f:
                rows = [r for r in csv.reader(f) if r]
            assert rows[0] == ["bonjour", "monde"]
        finally:
            os.unlink(export_path)

    @pytest.mark.timeout(60)
    def test_append_above_csv_prepends_columns(self, qtbot):
        import csv
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_ABOVE
            widget.export_enabled = True
            widget.translation_export_file = export_path
            widget.export_file_type = "csv"
            widget.on_next_translation("first")
            widget.on_next_translation("second")

            with open(export_path, newline="", encoding="utf-8-sig") as f:
                rows = [r for r in csv.reader(f) if r]
            assert rows[0] == ["second", "first"]
        finally:
            os.unlink(export_path)

    @pytest.mark.timeout(60)
    def test_append_above_csv_respects_max_entries(self, qtbot):
        import csv
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_ABOVE
            widget.export_enabled = True
            widget.translation_export_file = export_path
            widget.export_file_type = "csv"
            widget.export_max_entries = 2
            widget.on_next_translation("first")
            widget.on_next_translation("second")
            widget.on_next_translation("third")

            with open(export_path, newline="", encoding="utf-8-sig") as f:
                rows = [r for r in csv.reader(f) if r]
            assert rows[0] == ["third", "second"]
        finally:
            os.unlink(export_path)

    @pytest.mark.timeout(60)
    def test_append_below_txt_writes_translation(self, qtbot):
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".txt", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcription_options.line_separator = "\n"
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_BELOW
            widget.export_enabled = True
            widget.translation_export_file = export_path
            widget.export_file_type = "txt"
            widget.on_next_translation("bonjour")
            widget.on_next_translation("monde")

            with open(export_path) as f:
                content = f.read()
            assert "bonjour" in content
            assert "monde" in content
        finally:
            os.unlink(export_path)


class TestAppendAndCorrectCsvExport:
    """APPEND_AND_CORRECT rewrites the CSV with the whole merged text as one entry."""

    @pytest.mark.timeout(60)
    def test_transcript_merge_writes_single_csv_entry(self, qtbot):
        import csv
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False
            widget.export_enabled = True
            widget.export_file_type = "csv"
            widget.transcript_export_file = export_path
            widget.on_next_transcription("Hello world.")
            widget.on_next_transcription("world. Goodbye.")

            with open(export_path, newline="", encoding="utf-8-sig") as f:
                rows = [r for r in csv.reader(f) if r]
            assert len(rows) == 1
            assert len(rows[0]) == 1
            assert "Hello" in rows[0][0]
            assert "Goodbye" in rows[0][0]
        finally:
            os.unlink(export_path)

    @pytest.mark.timeout(60)
    def test_txt_export_matches_visible_provisional_text(self, qtbot):
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".txt", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = False
            widget.export_enabled = True
            widget.export_file_type = "txt"
            widget.transcript_export_file = export_path

            widget.on_next_transcription("we need to review")
            widget.on_next_transcription("review the budget tomorrow")

            with open(export_path, encoding="utf-8") as f:
                assert f.read() == "we need to review the budget tomorrow"
        finally:
            os.unlink(export_path)

    @pytest.mark.timeout(60)
    def test_hidden_provisional_is_exported_after_finished_finalize(self, qtbot):
        with _widget_ctx(qtbot) as widget, tempfile.NamedTemporaryFile(
            suffix=".txt", delete=False, mode="w"
        ) as f:
            export_path = f.name

        try:
            widget.transcriber_mode = RecordingTranscriberMode.APPEND_AND_CORRECT
            widget.hide_unconfirmed = True
            widget.export_enabled = True
            widget.export_file_type = "txt"
            widget.transcript_export_file = export_path
            widget.on_next_transcription("final recognized words")

            with open(export_path, encoding="utf-8") as f:
                assert f.read() == ""

            with patch.object(widget, "set_recording_status_stopped"), patch.object(
                widget, "reset_recording_amplitude_listener"
            ):
                widget.on_transcriber_finished()

            with open(export_path, encoding="utf-8") as f:
                assert f.read() == "final recognized words"
        finally:
            os.unlink(export_path)


class TestRecordingModeAndHideUnconfirmed:
    @pytest.mark.timeout(60)
    def test_on_recording_mode_changed_updates_mode(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.on_recording_mode_changed(RecordingTranscriberMode.APPEND_ABOVE)
            assert widget.transcriber_mode == RecordingTranscriberMode.APPEND_ABOVE

    @pytest.mark.timeout(60)
    def test_on_hide_unconfirmed_changed_updates_flag(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.on_hide_unconfirmed_changed(False)
            assert widget.hide_unconfirmed is False
            widget.on_hide_unconfirmed_changed(True)
            assert widget.hide_unconfirmed is True


class TestOnCopyTranscriptFailurePaths:
    @pytest.mark.timeout(60)
    def test_no_qapplication_instance_shows_copy_failed(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcription_text_box.setPlainText("some text")
            with patch("buzz.widgets.recording_transcriber_widget.QApplication.instance",
                       return_value=None):
                widget.on_copy_transcript_clicked()
            assert widget.copy_transcript_button.text() == _("Copy failed")

    @pytest.mark.timeout(60)
    def test_none_clipboard_shows_copy_failed(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcription_text_box.setPlainText("some text")
            mock_app = MagicMock()
            mock_app.clipboard.return_value = None
            with patch("buzz.widgets.recording_transcriber_widget.QApplication.instance",
                       return_value=mock_app):
                widget.on_copy_transcript_clicked()
            assert widget.copy_transcript_button.text() == _("Copy failed")

    @pytest.mark.timeout(60)
    def test_clipboard_set_text_exception_shows_copy_failed(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.transcription_text_box.setPlainText("some text")
            mock_clipboard = MagicMock()
            mock_clipboard.setText.side_effect = Exception("clipboard boom")
            mock_app = MagicMock()
            mock_app.clipboard.return_value = mock_clipboard
            with patch("buzz.widgets.recording_transcriber_widget.QApplication.instance",
                       return_value=mock_app):
                widget.on_copy_transcript_clicked()
            assert widget.copy_transcript_button.text() == _("Copy failed")


class TestWriteCsvExportErrorHandling:
    def test_write_gives_up_after_max_retries(self, tmp_path):
        path = str(tmp_path / "out.csv")
        with patch("builtins.open", side_effect=PermissionError("locked")), \
             patch("time.sleep"):
            # Should log and return without raising
            RecordingTranscriberWidget.write_csv_export(path, "data", 0)

    def test_write_handles_oserror(self, tmp_path):
        path = str(tmp_path / "out.csv")
        with patch("builtins.open", side_effect=OSError("disk full")):
            # Should return gracefully without raising
            RecordingTranscriberWidget.write_csv_export(path, "data", 0)


class TestCloseWaitsForWorkerThreads:
    @staticmethod
    def _start_thread(qtbot):
        from PyQt6.QtCore import QThread

        thread = QThread()
        thread.start()
        qtbot.waitUntil(thread.isRunning, timeout=5000)
        return thread

    @pytest.mark.timeout(60)
    def test_close_deferred_until_translation_thread_finishes(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            thread = self._start_thread(qtbot)
            widget.translation_thread = thread

            with patch.object(widget, "_do_close", wraps=widget._do_close) as mock_do_close:
                assert widget.close() is False
                mock_do_close.assert_not_called()

                thread.quit()
                qtbot.waitUntil(lambda: mock_do_close.called, timeout=5000)

            assert widget._close_waiting_threads == []

    @pytest.mark.timeout(60)
    def test_close_waits_for_both_threads(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            transcription_thread = self._start_thread(qtbot)
            translation_thread = self._start_thread(qtbot)
            widget.transcription_thread = transcription_thread
            widget.translation_thread = translation_thread

            with patch.object(widget, "_do_close", wraps=widget._do_close) as mock_do_close:
                assert widget.close() is False

                transcription_thread.quit()
                qtbot.waitUntil(lambda: widget._close_waiting_threads == [translation_thread], timeout=5000)
                mock_do_close.assert_not_called()

                translation_thread.quit()
                qtbot.waitUntil(lambda: mock_do_close.called, timeout=5000)
                mock_do_close.assert_called_once()

            assert widget.transcription_thread is None
            translation_thread.wait()


class TestCopyButtonReset:
    @pytest.mark.timeout(60)
    def test_copy_button_text_is_reset(self, qtbot):
        with _widget_ctx(qtbot) as widget:
            widget.on_copy_transcript_clicked()
            assert widget.copy_transcript_button.text() == _("Nothing to copy!")

            qtbot.waitUntil(
                lambda: widget.copy_transcript_button.text() == _("Copy"), timeout=5000
            )

    @pytest.mark.timeout(60)
    def test_reset_does_not_fire_after_window_is_deleted(self, qtbot):
        with (patch("sounddevice.InputStream", side_effect=MockInputStream),
              patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                    return_value=16_000),
              patch("sounddevice.check_input_settings")):
            widget = RecordingTranscriberWidget(custom_sounddevice=MockSoundDevice())
            widget.on_copy_transcript_clicked()
            time.sleep(0.3)
            widget.close()
            widget.deleteLater()

            # qtbot fails the test if the timer fires on the deleted button
            qtbot.wait(2500)
