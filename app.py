"""Simple Chinese desktop GUI for Demucs vocals-only extraction."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

APP_DIR = Path(__file__).resolve().parent
LOG_PATH = APP_DIR / "app.log"
DEFAULT_CUSTOM_OUT_DIR = APP_DIR / "输出人声"


def _setup_logging_and_stdio() -> None:
    """Redirect missing stdio streams (when launched via pythonw) and configure logging."""
    log_stream = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = log_stream
    if sys.stderr is None:
        sys.stderr = log_stream

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(log_stream)],
    )


_setup_logging_and_stdio()

from vocal_extractor import (  # noqa: E402
    SUPPORTED_EXTENSIONS,
    SeparationCancelledError,
    VocalExtractor,
    get_device_info,
)

logger = logging.getLogger(__name__)


class ExtractionWorker(QThread):
    """Background worker thread running Demucs vocal extraction without freezing UI."""

    progress_changed = Signal(int)
    status_changed = Signal(str)
    succeeded = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        extractor: VocalExtractor,
        input_path: Path,
        output_dir: Path,
        output_format: str,
        model_name: str,
    ) -> None:
        super().__init__()
        self._extractor = extractor
        self._input_path = input_path
        self._output_dir = output_dir
        self._output_format = output_format
        self._model_name = model_name
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        """Signal the running separation callback to abort cleanly."""
        self._cancel_event.set()

    def run(self) -> None:
        try:
            output_path = self._extractor.extract_vocals(
                input_path=self._input_path,
                output_dir=self._output_dir,
                output_format=self._output_format,
                model_name=self._model_name,
                progress_cb=self.progress_changed.emit,
                status_cb=self.status_changed.emit,
                cancel_check=self._cancel_event.is_set,
            )
            self.succeeded.emit(str(output_path))
        except SeparationCancelledError:
            logger.info("Vocal extraction cancelled by user.")
            self.cancelled.emit()
        except Exception as exc:
            logger.exception("Vocal extraction failed.")
            self.failed.emit(str(exc))


class VocalExtractorWindow(QMainWindow):
    """Main desktop window with drag-and-drop and guided 3-step controls."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Demucs 纯人声提取小工具")
        self.setMinimumSize(680, 610)
        self.resize(700, 640)
        self.setAcceptDrops(True)

        self._extractor = VocalExtractor()
        self._worker: Optional[ExtractionWorker] = None
        self._selected_file: Optional[Path] = None
        self._custom_output_dir: Path = DEFAULT_CUSTOM_OUT_DIR
        self._last_output_file: Optional[Path] = None

        self._build_ui()
        self._apply_styles()
        self._refresh_device_badge()
        self._update_output_dir_label()
        self._update_controls_state()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header
        header_layout = QVBoxLayout()
        header_layout.setSpacing(4)
        title_label = QLabel("一键提取歌曲纯人声")
        title_label.setObjectName("titleLabel")
        subtitle_label = QLabel("基于 Demucs AI 人声分离 · 选择 MP3 或 WAV 歌曲，输出纯人声音频")
        subtitle_label.setObjectName("subtitleLabel")
        self.device_badge = QLabel("正在检测加速设备...")
        self.device_badge.setObjectName("deviceBadge")
        header_layout.addWidget(title_label)
        header_layout.addWidget(subtitle_label)
        header_layout.addWidget(self.device_badge, alignment=Qt.AlignmentFlag.AlignLeft)
        root.addLayout(header_layout)

        # Card 1: Select song
        card1, card1_layout = self._create_card("第一步：选择一首歌曲（支持 MP3 / WAV）")
        file_row = QHBoxLayout()
        file_row.setSpacing(12)
        self.file_label = QLabel("还没有选择歌曲\n您可以点击右侧按钮选择，或直接把歌曲文件拖到这里")
        self.file_label.setObjectName("dropBoxLabel")
        self.file_label.setWordWrap(True)
        self.file_label.setMinimumHeight(58)
        self.choose_file_btn = QPushButton("选择歌曲")
        self.choose_file_btn.setObjectName("secondaryButton")
        self.choose_file_btn.setMinimumSize(128, 44)
        self.choose_file_btn.clicked.connect(self._on_choose_file)
        file_row.addWidget(self.file_label, stretch=1)
        file_row.addWidget(self.choose_file_btn)
        card1_layout.addLayout(file_row)
        root.addWidget(card1)

        # Card 2: Output settings
        card2, card2_layout = self._create_card("第二步：输出设置")

        format_row = QHBoxLayout()
        format_row.setSpacing(16)
        format_title = QLabel("输出格式：")
        format_title.setObjectName("fieldLabel")
        self.wav_radio = QRadioButton("WAV 无损音质（推荐，音质最好）")
        self.mp3_radio = QRadioButton("MP3 高音质（320kbps，体积较小）")
        self.wav_radio.setChecked(True)
        self.format_group = QButtonGroup(self)
        self.format_group.addButton(self.wav_radio)
        self.format_group.addButton(self.mp3_radio)
        format_row.addWidget(format_title)
        format_row.addWidget(self.wav_radio)
        format_row.addWidget(self.mp3_radio)
        format_row.addStretch(1)
        card2_layout.addLayout(format_row)

        model_row = QHBoxLayout()
        model_row.setSpacing(12)
        model_title = QLabel("分离模式：")
        model_title.setObjectName("fieldLabel")
        self.model_combo = QComboBox()
        self.model_combo.addItem("标准快速模式（推荐：速度快且人声清晰）", "htdemucs")
        self.model_combo.addItem("高精细模式（细节更干净，耗时约 4 倍）", "htdemucs_ft")
        model_row.addWidget(model_title)
        model_row.addWidget(self.model_combo, stretch=1)
        card2_layout.addLayout(model_row)

        dir_top_row = QHBoxLayout()
        dir_top_row.setSpacing(12)
        self.same_dir_checkbox = QCheckBox("保存到原歌曲所在文件夹（推荐）")
        self.same_dir_checkbox.setChecked(True)
        self.same_dir_checkbox.toggled.connect(self._on_same_dir_toggled)
        self.choose_dir_btn = QPushButton("另选保存文件夹")
        self.choose_dir_btn.setObjectName("ghostButton")
        self.choose_dir_btn.clicked.connect(self._on_choose_output_dir)
        dir_top_row.addWidget(self.same_dir_checkbox)
        dir_top_row.addStretch(1)
        dir_top_row.addWidget(self.choose_dir_btn)
        card2_layout.addLayout(dir_top_row)

        self.output_dir_label = QLabel("")
        self.output_dir_label.setObjectName("hintLabel")
        self.output_dir_label.setWordWrap(True)
        card2_layout.addWidget(self.output_dir_label)
        root.addWidget(card2)

        # Card 3: Run & results
        card3, card3_layout = self._create_card("第三步：提取纯人声与查看结果")

        action_row = QHBoxLayout()
        action_row.setSpacing(12)
        self.start_btn = QPushButton("开始提取人声")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.setMinimumHeight(46)
        self.start_btn.clicked.connect(self._on_start_extraction)

        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("dangerButton")
        self.cancel_btn.setMinimumSize(96, 46)
        self.cancel_btn.clicked.connect(self._on_cancel_extraction)

        action_row.addWidget(self.start_btn, stretch=1)
        action_row.addWidget(self.cancel_btn)
        card3_layout.addLayout(action_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setMinimumHeight(22)
        card3_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("准备就绪：请先选择一首 MP3 或 WAV 歌曲。")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        card3_layout.addWidget(self.status_label)

        result_row = QHBoxLayout()
        result_row.setSpacing(12)
        self.open_folder_btn = QPushButton("打开文件所在文件夹")
        self.open_folder_btn.setObjectName("successButton")
        self.open_folder_btn.setMinimumHeight(40)
        self.open_folder_btn.clicked.connect(self._on_open_output_folder)

        self.play_btn = QPushButton("试听纯人声")
        self.play_btn.setObjectName("secondaryButton")
        self.play_btn.setMinimumHeight(40)
        self.play_btn.clicked.connect(self._on_play_output)

        result_row.addWidget(self.open_folder_btn, stretch=1)
        result_row.addWidget(self.play_btn, stretch=1)
        card3_layout.addLayout(result_row)
        root.addWidget(card3)

    def _create_card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        heading = QLabel(title)
        heading.setObjectName("cardTitle")
        layout.addWidget(heading)
        return card, layout

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #F4F6FA;
            }
            QLabel {
                color: #1E293B;
            }
            #titleLabel {
                font-size: 22px;
                font-weight: 700;
                color: #0F172A;
            }
            #subtitleLabel {
                font-size: 13px;
                color: #475569;
            }
            #deviceBadge {
                background-color: #E0F2FE;
                color: #0369A1;
                border: 1px solid #BAE6FD;
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 12px;
                font-weight: 600;
                margin-top: 2px;
            }
            #card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
            }
            #cardTitle {
                font-size: 14px;
                font-weight: 700;
                color: #0F172A;
            }
            #fieldLabel {
                font-size: 13px;
                font-weight: 600;
                color: #334155;
            }
            #dropBoxLabel {
                background-color: #F8FAFC;
                border: 1.5px dashed #CBD5E1;
                border-radius: 8px;
                padding: 10px 12px;
                color: #475569;
                font-size: 13px;
            }
            #hintLabel {
                font-size: 12px;
                color: #64748B;
            }
            #statusLabel {
                font-size: 13px;
                color: #334155;
            }
            QPushButton {
                border-radius: 8px;
                font-size: 14px;
                font-weight: 600;
                padding: 8px 14px;
            }
            #primaryButton {
                background-color: #2563EB;
                color: #FFFFFF;
                border: none;
            }
            #primaryButton:hover {
                background-color: #1D4ED8;
            }
            #primaryButton:disabled {
                background-color: #93C5FD;
                color: #F8FAFC;
            }
            #secondaryButton {
                background-color: #EEF2FF;
                color: #1E40AF;
                border: 1px solid #C7D2FE;
            }
            #secondaryButton:hover {
                background-color: #E0E7FF;
            }
            #secondaryButton:disabled {
                background-color: #F1F5F9;
                color: #94A3B8;
                border-color: #E2E8F0;
            }
            #ghostButton {
                background-color: #F8FAFC;
                color: #334155;
                border: 1px solid #CBD5E1;
                font-size: 12px;
                padding: 5px 10px;
            }
            #ghostButton:hover {
                background-color: #F1F5F9;
            }
            #dangerButton {
                background-color: #FEE2E2;
                color: #B91C1C;
                border: 1px solid #FECACA;
            }
            #dangerButton:hover {
                background-color: #FECACA;
            }
            #dangerButton:disabled {
                background-color: #F8FAFC;
                color: #CBD5E1;
                border-color: #E2E8F0;
            }
            #successButton {
                background-color: #16A34A;
                color: #FFFFFF;
                border: none;
            }
            #successButton:hover {
                background-color: #15803D;
            }
            #successButton:disabled {
                background-color: #DCFCE7;
                color: #86EFAC;
            }
            QComboBox {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 6px 10px;
                font-size: 13px;
            }
            QProgressBar {
                background-color: #E2E8F0;
                border: none;
                border-radius: 8px;
                text-align: center;
                font-size: 12px;
                font-weight: 600;
                color: #0F172A;
            }
            QProgressBar::chunk {
                background-color: #2563EB;
                border-radius: 8px;
            }
            """
        )

    def _refresh_device_badge(self) -> None:
        device, label = get_device_info()
        prefix = "⚡ " if device == "cuda" else "💻 "
        self.device_badge.setText(prefix + label)

    def _current_output_dir(self) -> Path:
        if self.same_dir_checkbox.isChecked() and self._selected_file is not None:
            return self._selected_file.parent
        return self._custom_output_dir

    def _update_output_dir_label(self) -> None:
        if self.same_dir_checkbox.isChecked() and self._selected_file is None:
            self.output_dir_label.setText("保存位置：选定歌曲后，将自动保存到该歌曲所在的文件夹")
        else:
            self.output_dir_label.setText(f"保存位置：{self._current_output_dir()}")

    def _is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _update_controls_state(self) -> None:
        running = self._is_running()
        has_file = self._selected_file is not None
        has_result = self._last_output_file is not None and self._last_output_file.exists()

        self.choose_file_btn.setEnabled(not running)
        self.wav_radio.setEnabled(not running)
        self.mp3_radio.setEnabled(not running)
        self.model_combo.setEnabled(not running)
        self.same_dir_checkbox.setEnabled(not running)
        self.choose_dir_btn.setEnabled(not running)

        self.start_btn.setEnabled((not running) and has_file)
        self.cancel_btn.setEnabled(running)
        self.open_folder_btn.setEnabled((not running) and has_result)
        self.play_btn.setEnabled((not running) and has_result)

    def _set_selected_file(self, path: Path) -> None:
        if not path.is_file():
            QMessageBox.warning(self, "文件无效", f"找不到文件：\n{path}")
            return
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            QMessageBox.warning(
                self,
                "格式不支持",
                "请选择 MP3 或 WAV 格式的歌曲文件（也支持 FLAC / M4A / OGG）。",
            )
            return

        self._selected_file = path
        self._last_output_file = None
        self.progress_bar.setValue(0)
        self.file_label.setText(f"已选歌曲：{path.name}\n路径：{path}")
        self.status_label.setText("已选好歌曲，点击“开始提取人声”即可开始处理。")
        self._update_output_dir_label()
        self._update_controls_state()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._is_running():
            event.ignore()
            return
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        if self._is_running():
            return
        urls = event.mimeData().urls()
        if not urls:
            return
        local_path = urls[0].toLocalFile()
        if local_path:
            self._set_selected_file(Path(local_path))

    def _on_choose_file(self) -> None:
        start_dir = str(self._selected_file.parent) if self._selected_file else str(Path.home() / "Music")
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择一首歌曲",
            start_dir,
            "常见歌曲文件 (*.mp3 *.wav);;MP3 文件 (*.mp3);;WAV 文件 (*.wav);;所有音频文件 (*.mp3 *.wav *.flac *.m4a *.ogg *.aac)",
        )
        if file_path:
            self._set_selected_file(Path(file_path))

    def _on_same_dir_toggled(self) -> None:
        self._update_output_dir_label()

    def _on_choose_output_dir(self) -> None:
        initial = str(self._current_output_dir())
        chosen = QFileDialog.getExistingDirectory(self, "选择输出文件夹", initial)
        if chosen:
            self._custom_output_dir = Path(chosen)
            self.same_dir_checkbox.setChecked(False)
            self._update_output_dir_label()

    def _on_start_extraction(self) -> None:
        if self._selected_file is None or self._is_running():
            return

        output_format = "mp3" if self.mp3_radio.isChecked() else "wav"
        model_name = str(self.model_combo.currentData())
        output_dir = self._current_output_dir()

        self._last_output_file = None
        self.progress_bar.setValue(0)
        self.status_label.setText("正在准备启动人声分离...")

        self._worker = ExtractionWorker(
            extractor=self._extractor,
            input_path=self._selected_file,
            output_dir=output_dir,
            output_format=output_format,
            model_name=model_name,
        )
        self._worker.progress_changed.connect(self.progress_bar.setValue)
        self._worker.status_changed.connect(self.status_label.setText)
        self._worker.succeeded.connect(self._on_extraction_succeeded)
        self._worker.failed.connect(self._on_extraction_failed)
        self._worker.cancelled.connect(self._on_extraction_cancelled)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()
        self._update_controls_state()

    def _on_cancel_extraction(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.status_label.setText("正在取消提取，请稍候...")
            self.cancel_btn.setEnabled(False)
            self._worker.request_cancel()

    def _on_extraction_succeeded(self, output_path_str: str) -> None:
        self._last_output_file = Path(output_path_str)
        self.progress_bar.setValue(100)
        self.status_label.setText(f"✅ 提取完成！纯人声文件已保存到：\n{self._last_output_file}")

    def _on_extraction_failed(self, error_text: str) -> None:
        self.status_label.setText(f"❌ 提取失败：{error_text}")
        QMessageBox.critical(
            self,
            "提取失败",
            f"处理这首歌时出现了问题：\n\n{error_text}\n\n（详细信息已记录在 {LOG_PATH}）",
        )

    def _on_extraction_cancelled(self) -> None:
        self.progress_bar.setValue(0)
        self.status_label.setText("已取消本次人声提取。")

    def _on_worker_finished(self) -> None:
        self._worker = None
        self._update_controls_state()

    def _on_open_output_folder(self) -> None:
        if self._last_output_file and self._last_output_file.exists():
            subprocess.Popen(["explorer", "/select,", str(self._last_output_file)])

    def _on_play_output(self) -> None:
        if self._last_output_file and self._last_output_file.exists():
            os.startfile(str(self._last_output_file))

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._is_running():
            answer = QMessageBox.question(
                self,
                "确认退出",
                "当前正在提取人声，确定要取消并关闭程序吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            if self._worker is not None:
                self._worker.request_cancel()
                self._worker.wait(5000)
        event.accept()


def main() -> int:
    """Launch the Demucs Vocal Extractor desktop application."""
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    window = VocalExtractorWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        err = traceback.format_exc()
        logger.critical("Fatal startup error:\n%s", err)
        try:
            app = QApplication.instance() or QApplication(sys.argv)
            QMessageBox.critical(
                None,
                "启动失败",
                f"程序启动时遇到错误：\n\n{err}\n\n日志位置：{LOG_PATH}",
            )
        except Exception:
            pass
        sys.exit(1)
