"""Live Camera / Imported Video view with graceful hardware-free fallback."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.observation import FrameObservation, MarkerDetection, MarkerID, SampleStatus
from chaoscam.core.config import DEFAULT_PALETTE
from chaoscam.ui.themes.dark_lab import status_pill_style
from chaoscam.visualization.camera_overlay import CameraOverlayRenderer


class LiveExperimentView(QWidget):
    """Live webcam and video file analyzer with scientific marker overlays."""

    cameraStatusChanged = Signal(str, bool)  # (status_text, is_live)
    recordingChanged = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cap: cv2.VideoCapture | None = None
        self._overlay = CameraOverlayRenderer()
        self._calibration: CalibrationData | None = None
        self._recording = False
        self._source_mode = "idle"
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._grab_frame)
        self._frame_count = 0
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        t = QLabel("Live Experiment & Video Capture")
        t.setObjectName("sectionTitle")
        st = QLabel("Track physical P0 / P1 / P2 markers or inspect imported high-speed recordings.")
        st.setObjectName("sectionSubtitle")
        title_col.addWidget(t)
        title_col.addWidget(st)
        hdr.addLayout(title_col)
        hdr.addStretch(1)

        self._quality_pill = QLabel("TRACKING: IDLE")
        self._quality_pill.setStyleSheet(status_pill_style("text_secondary"))
        self._cam_pill = QLabel("CAMERA: OFFLINE")
        self._cam_pill.setStyleSheet(status_pill_style("gold"))
        hdr.addWidget(self._quality_pill)
        hdr.addWidget(self._cam_pill)
        root.addLayout(hdr)

        # Toolbar
        tb = QHBoxLayout()
        tb.setSpacing(8)
        self._btn_cam = QPushButton("Start Webcam")
        self._btn_cam.setObjectName("primaryButton")
        self._btn_cam.clicked.connect(self.toggle_camera)

        self._btn_load = QPushButton("Load Video File...")
        self._btn_load.clicked.connect(self.open_video_dialog)

        self._btn_record = QPushButton("Record Run")
        self._btn_record.setObjectName("dangerButton")
        self._btn_record.setCheckable(True)
        self._btn_record.toggled.connect(self._on_record_toggled)

        self._chk_overlay = QCheckBox("Scientific Overlay")
        self._chk_overlay.setChecked(True)

        tb.addWidget(self._btn_cam)
        tb.addWidget(self._btn_load)
        tb.addWidget(self._btn_record)
        tb.addSpacing(8)
        tb.addWidget(self._chk_overlay)
        tb.addStretch(1)

        self._frame_lbl_info = QLabel("Frames: 0")
        self._frame_lbl_info.setObjectName("monoReadout")
        tb.addWidget(self._frame_lbl_info)
        root.addLayout(tb)

        # Video viewport
        vp_frame = QFrame()
        vp_frame.setObjectName("surfaceCard")
        vp_lay = QVBoxLayout(vp_frame)
        vp_lay.setContentsMargins(6, 6, 6, 6)

        self._video_lbl = QLabel()
        self._video_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_lbl.setMinimumHeight(340)
        self._video_lbl.setStyleSheet(
            f"background-color: {DEFAULT_PALETTE['background']};"
            f"color: {DEFAULT_PALETTE['text_secondary']};"
            f"font-family: 'JetBrains Mono', Menlo, Consolas, monospace;"
            f"font-size: 12px; border: 1px solid {DEFAULT_PALETTE['border']}; border-radius: 4px;"
        )
        self._video_lbl.setText(
            "NO VIDEO SOURCE ACTIVE\n\n"
            "Click 'Start Webcam' to connect a camera or 'Load Video File...' to analyze MP4/AVI/MOV footage.\n"
            "Markers carry explicit provenance: MEASURED · ESTIMATED · MISSING (never silently fabricated)."
        )
        vp_lay.addWidget(self._video_lbl, 1)
        root.addWidget(vp_frame, 1)

        # Provenance footer legend
        leg = QHBoxLayout()
        leg.setSpacing(12)
        for color_key, text in [
            ("white", "P0/P1/P2 MEASURED"),
            ("cyan", "ESTIMATE (EKF)"),
            ("gold", "OPEN-LOOP FORECAST"),
            ("green", "HISTORY TRAIL"),
            ("red", "MISSING / ERROR"),
        ]:
            pill = QLabel(text)
            pill.setStyleSheet(status_pill_style(color_key))
            leg.addWidget(pill)
        leg.addStretch(1)
        self._msg_lbl = QLabel("Ready.")
        self._msg_lbl.setObjectName("secondaryText")
        leg.addWidget(self._msg_lbl)
        root.addLayout(leg)

    def set_calibration(self, calib: CalibrationData | None) -> None:
        self._calibration = calib

    def toggle_camera(self) -> None:
        if self._source_mode == "camera":
            self.stop_capture()
            return
        self.stop_capture()
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            self._cam_pill.setText("CAMERA: UNAVAILABLE")
            self._cam_pill.setStyleSheet(status_pill_style("red"))
            self._msg_lbl.setText(
                "No camera hardware detected (graceful fallback). Load a video file instead."
            )
            self.cameraStatusChanged.emit("No Hardware", False)
            return
        self._cap = cap
        self._source_mode = "camera"
        self._btn_cam.setText("Stop Webcam")
        self._cam_pill.setText("CAMERA: LIVE")
        self._cam_pill.setStyleSheet(status_pill_style("green"))
        self._timer.start()
        self.cameraStatusChanged.emit("Live", True)

    def open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Pendulum Video",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        if path:
            self.load_video_file(path)

    def load_video_file(self, path: str) -> bool:
        self.stop_capture()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            self._msg_lbl.setText(f"Could not open video file: {path}")
            return False
        self._cap = cap
        self._source_mode = "file"
        self._frame_count = 0
        self._cam_pill.setText("VIDEO: LOADED")
        self._cam_pill.setStyleSheet(status_pill_style("cyan"))
        self._msg_lbl.setText(f"Playing: {path}")
        self._timer.start()
        self.cameraStatusChanged.emit("Video File", True)
        return True

    def stop_capture(self) -> None:
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._source_mode = "idle"
        self._btn_cam.setText("Start Webcam")
        self._cam_pill.setText("CAMERA: OFFLINE")
        self._cam_pill.setStyleSheet(status_pill_style("gold"))
        self._quality_pill.setText("TRACKING: IDLE")
        self._quality_pill.setStyleSheet(status_pill_style("text_secondary"))
        self.cameraStatusChanged.emit("Offline", False)

    def _on_record_toggled(self, checked: bool) -> None:
        self._recording = checked
        self._btn_record.setText("Stop Recording" if checked else "Record Run")
        self.recordingChanged.emit(checked)

    def _grab_frame(self) -> None:
        if self._cap is None:
            return
        ok, frame = self._cap.read()
        if not ok:
            if self._source_mode == "file":
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return
        self._frame_count += 1
        self._frame_lbl_info.setText(f"Frames: {self._frame_count}")

        if self._chk_overlay.isChecked():
            obs = FrameObservation(
                frame_index=self._frame_count,
                timestamp=self._frame_count / 30.0,
                markers={
                    MarkerID.P0: MarkerDetection.missing(MarkerID.P0),
                    MarkerID.P1: MarkerDetection.missing(MarkerID.P1),
                    MarkerID.P2: MarkerDetection.missing(MarkerID.P2),
                },
                quality_score=0.0,
            )
            annotated = self._overlay.render(
                frame, observation=obs, calibration=self._calibration, show_legend=True
            )
            self._quality_pill.setText("TRACKING: AWAITING MARKERS")
            self._quality_pill.setStyleSheet(status_pill_style("red"))
        else:
            annotated = frame

        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self._video_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._video_lbl.setPixmap(pix)

    def closeEvent(self, event) -> None:
        self.stop_capture()
        super().closeEvent(event)
