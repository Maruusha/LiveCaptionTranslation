"""Responsive progress dialog used while accepted captions finish."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class FinishingCaptionsDialog(QDialog):
    """Explain shutdown progress without blocking the Qt event loop."""

    finish_now_requested = Signal()
    defer_translation_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        closing_application: bool = False,
        can_defer_translation: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("finishingCaptionsDialog")
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        self.message = QLabel()
        self.message.setObjectName("finishingCaptionsMessage")
        self.message.setWordWrap(True)

        self.progress = QProgressBar()
        self.progress.setObjectName("finishingCaptionsProgress")
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)

        self.detail = QLabel()
        self.detail.setObjectName("finishingCaptionsDetail")
        self.detail.setWordWrap(True)

        buttons = QDialogButtonBox()
        self.hide_progress_button = QPushButton("Hide progress")
        self.hide_progress_button.setObjectName("hideFinishingProgressButton")
        self.hide_progress_button.setDefault(True)
        self.finish_now_button = QPushButton()
        self.finish_now_button.setObjectName("finishNowButton")
        self.translate_later_button = QPushButton("Translate later")
        self.translate_later_button.setObjectName("translateLaterButton")
        buttons.addButton(
            self.hide_progress_button,
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        buttons.addButton(
            self.finish_now_button,
            QDialogButtonBox.ButtonRole.DestructiveRole,
        )
        buttons.addButton(
            self.translate_later_button, QDialogButtonBox.ButtonRole.ActionRole
        )
        self.translate_later_button.setVisible(can_defer_translation)

        self.hide_progress_button.clicked.connect(self._hide_progress)
        self.finish_now_button.clicked.connect(self.finish_now_requested.emit)
        self.translate_later_button.clicked.connect(
            self.defer_translation_requested.emit
        )
        self.translations_deferred = False
        self.captions_skipped = False

        layout = QVBoxLayout()
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        layout.addWidget(self.message)
        layout.addWidget(self.progress)
        layout.addWidget(self.detail)
        layout.addWidget(buttons)
        self.setLayout(layout)

        self.set_closing_application(closing_application)
        self.update_progress(remaining_captions=0, estimated_seconds=None)

    def set_closing_application(self, closing_application: bool) -> None:
        if closing_application:
            self.setWindowTitle("Finishing captions before closing")
            self.message.setText(
                "Audio capture has stopped. Accepted captions are still being "
                "processed before the application closes."
            )
            self.finish_now_button.setText("Skip queued captions")
            self.finish_now_button.show()
        else:
            self.setWindowTitle("Finishing captions")
            self.message.setText(
                "Audio capture has stopped. Accepted captions are still being "
                "processed."
            )
            self.finish_now_button.setText("Skip remaining")
            self.finish_now_button.show()

    def update_progress(
        self,
        *,
        remaining_captions: int,
        estimated_seconds: float | None,
        remaining_speaker_checks: int = 0,
    ) -> None:
        if remaining_captions <= 0 and remaining_speaker_checks <= 0:
            self.detail.setText("Releasing the audio device and finishing cleanup…")
            return

        counts = []
        if remaining_captions:
            noun = "caption" if remaining_captions == 1 else "captions"
            counts.append(f"{remaining_captions} {noun}")
        if remaining_speaker_checks:
            noun = "speaker check" if remaining_speaker_checks == 1 else "speaker checks"
            counts.append(f"{remaining_speaker_checks} {noun}")
        if estimated_seconds is None:
            estimate = "Estimating the remaining time…"
        else:
            rounded_seconds = max(1, math.ceil(estimated_seconds))
            if rounded_seconds < 60:
                estimate = f"Estimated time: about {rounded_seconds} seconds."
            else:
                rounded_minutes = max(1, math.ceil(rounded_seconds / 60))
                minute_noun = "minute" if rounded_minutes == 1 else "minutes"
                estimate = f"Estimated time: about {rounded_minutes} {minute_noun}."
        self.detail.setText(
            f"{' and '.join(counts)} remaining. {estimate}"
        )

    def show_finishing_current_caption(self) -> None:
        self.captions_skipped = True
        self.message.setText(
            "Queued captions were skipped. Work already in progress is finishing."
        )
        self.finish_now_button.setEnabled(False)
        self.translate_later_button.setEnabled(False)

    def show_cleanup_wait(self, *, releasing_device: bool) -> None:
        self.detail.setText(
            "Still waiting for Windows to release the audio device."
            if releasing_device else "Still waiting for caption workers to finish."
        )

    def show_translations_deferred(self) -> None:
        self.translations_deferred = True
        self.message.setText(
            "Finishing accepted speech. Pending translations will be saved "
            "with this conversation so you can finish them later."
        )
        self.finish_now_button.setEnabled(False)
        self.translate_later_button.setEnabled(False)

    def _hide_progress(self) -> None:
        """Hide this modal view while the owning window keeps processing."""
        self.hide()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Closing the progress view never cancels queued captions."""
        self._hide_progress()
        event.ignore()

