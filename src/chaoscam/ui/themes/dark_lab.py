"""Complete cinematic dark laboratory QSS stylesheet using DEFAULT_PALETTE."""

from __future__ import annotations

from chaoscam.core.config import DEFAULT_PALETTE

P = DEFAULT_PALETTE


def status_pill_style(color_key: str = "cyan") -> str:
    """Return inline QSS for a crisp compact scientific status badge."""
    hex_c = P.get(color_key, color_key)
    # Subtle tinted fill using hex alpha
    bg_map = {
        "cyan": "rgba(0, 229, 255, 28)",
        "white": "rgba(240, 246, 252, 24)",
        "gold": "rgba(248, 197, 85, 28)",
        "magenta": "rgba(244, 114, 182, 28)",
        "green": "rgba(48, 217, 154, 28)",
        "red": "rgba(255, 83, 100, 28)",
        "text_secondary": "rgba(145, 161, 181, 24)",
    }
    bg = bg_map.get(color_key, "rgba(18, 26, 38, 220)")
    return (
        f"background-color: {bg};"
        f"color: {hex_c};"
        f"border: 1px solid {hex_c};"
        f"border-radius: 8px;"
        f"padding: 1px 6px;"
        f"font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;"
        f"font-size: 9px;"
        f"font-weight: 600;"
    )


def build_dark_lab_stylesheet() -> str:
    """Generate the global ChaosCam dark laboratory Qt stylesheet."""
    return f"""
    QWidget {{
        background-color: {P['background']};
        color: {P['white']};
        font-family: 'Inter', 'SF Pro Display', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
        font-size: 12px;
        selection-background-color: {P['cyan']};
        selection-color: {P['background']};
    }}

    QMainWindow, QDialog {{
        background-color: {P['background']};
    }}

    QLabel {{
        background-color: transparent;
        color: {P['white']};
    }}

    QLabel#secondaryText {{
        color: {P['text_secondary']};
        font-size: 11px;
    }}

    QLabel#sectionTitle {{
        color: {P['white']};
        font-size: 17px;
        font-weight: 600;
        letter-spacing: 0.3px;
    }}

    QLabel#sectionSubtitle {{
        color: {P['text_secondary']};
        font-size: 12px;
    }}

    QLabel#panelHeader {{
        color: {P['text_secondary']};
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.0px;
    }}

    QLabel#brandTitle {{
        color: {P['white']};
        font-size: 15px;
        font-weight: 700;
        letter-spacing: 0.8px;
    }}

    QLabel#brandSubtitle {{
        color: {P['cyan']};
        font-size: 9px;
        font-weight: 600;
        letter-spacing: 0.6px;
    }}

    QLabel#monoReadout {{
        font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
        color: {P['white']};
        font-size: 13px;
        font-weight: 600;
    }}

    /* Structural panels */
    QFrame#surfaceCard, QWidget#surfacePanel {{
        background-color: {P['surface']};
        border: 1px solid {P['border']};
        border-radius: 6px;
    }}

    QFrame#elevatedCard {{
        background-color: {P['elevated']};
        border: 1px solid {P['border']};
        border-radius: 6px;
    }}

    QFrame#sidebar {{
        background-color: {P['surface']};
        border-right: 1px solid {P['border']};
    }}

    QFrame#telemetryPanel {{
        background-color: {P['surface']};
        border-left: 1px solid {P['border']};
    }}

    QFrame#topBar {{
        background-color: {P['surface']};
        border-bottom: 1px solid {P['border']};
    }}

    QFrame#separator {{
        background-color: {P['border']};
        border: none;
        max-height: 1px;
        min-height: 1px;
    }}

    /* Sidebar navigation buttons */
    QPushButton#navButton {{
        background-color: transparent;
        color: {P['text_secondary']};
        border: none;
        border-left: 2px solid transparent;
        border-radius: 0px;
        text-align: left;
        padding: 7px 12px 7px 14px;
        font-size: 12px;
        font-weight: 500;
    }}

    QPushButton#navButton:hover {{
        background-color: {P['elevated']};
        color: {P['white']};
    }}

    QPushButton#navButton:checked {{
        background-color: {P['elevated']};
        color: {P['cyan']};
        border-left: 2px solid {P['cyan']};
        font-weight: 600;
    }}

    /* Standard & action buttons */
    QPushButton {{
        background-color: {P['elevated']};
        color: {P['white']};
        border: 1px solid {P['border']};
        border-radius: 5px;
        padding: 5px 12px;
        font-size: 12px;
        font-weight: 500;
    }}

    QPushButton:hover {{
        border-color: {P['cyan']};
        color: {P['cyan']};
    }}

    QPushButton:pressed {{
        background-color: {P['surface']};
    }}

    QPushButton:disabled {{
        color: {P['border']};
        border-color: {P['border']};
        background-color: {P['surface']};
    }}

    QPushButton:checked {{
        background-color: rgba(0, 229, 255, 30);
        border-color: {P['cyan']};
        color: {P['cyan']};
    }}

    QPushButton#primaryButton {{
        background-color: {P['cyan']};
        color: {P['background']};
        border: 1px solid {P['cyan']};
        font-weight: 700;
    }}

    QPushButton#primaryButton:hover {{
        background-color: {P['white']};
        border-color: {P['white']};
        color: {P['background']};
    }}

    QPushButton#goldButton {{
        background-color: rgba(248, 197, 85, 28);
        color: {P['gold']};
        border: 1px solid {P['gold']};
        font-weight: 600;
    }}

    QPushButton#goldButton:hover {{
        background-color: rgba(248, 197, 85, 55);
    }}

    QPushButton#dangerButton {{
        background-color: rgba(255, 83, 100, 24);
        color: {P['red']};
        border: 1px solid {P['red']};
        font-weight: 600;
    }}

    /* Inputs */
    QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
        background-color: {P['elevated']};
        color: {P['white']};
        border: 1px solid {P['border']};
        border-radius: 4px;
        padding: 4px 8px;
        font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
        font-size: 11px;
    }}

    QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {{
        border-color: {P['cyan']};
    }}

    QComboBox::drop-down {{
        border: none;
        width: 18px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {P['elevated']};
        color: {P['white']};
        border: 1px solid {P['border']};
        selection-background-color: {P['cyan']};
        selection-color: {P['background']};
    }}

    /* Sliders */
    QSlider::groove:horizontal {{
        background: {P['border']};
        height: 4px;
        border-radius: 2px;
    }}

    QSlider::sub-page:horizontal {{
        background: {P['cyan']};
        height: 4px;
        border-radius: 2px;
    }}

    QSlider::handle:horizontal {{
        background: {P['white']};
        border: 2px solid {P['cyan']};
        width: 12px;
        height: 12px;
        margin: -5px 0;
        border-radius: 7px;
    }}

    /* Checkboxes */
    QCheckBox {{
        spacing: 6px;
        color: {P['text_secondary']};
        background-color: transparent;
    }}

    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 3px;
        border: 1px solid {P['border']};
        background-color: {P['elevated']};
    }}

    QCheckBox::indicator:checked {{
        background-color: {P['cyan']};
        border-color: {P['cyan']};
    }}

    /* Tabs */
    QTabWidget::pane {{
        background-color: {P['surface']};
        border: 1px solid {P['border']};
        border-radius: 5px;
        top: -1px;
    }}

    QTabBar::tab {{
        background-color: {P['background']};
        color: {P['text_secondary']};
        border: 1px solid {P['border']};
        border-bottom: none;
        padding: 6px 12px;
        margin-right: 2px;
        border-top-left-radius: 4px;
        border-top-right-radius: 4px;
        font-size: 11px;
        font-weight: 500;
    }}

    QTabBar::tab:selected {{
        background-color: {P['surface']};
        color: {P['cyan']};
        border-top: 2px solid {P['cyan']};
        font-weight: 600;
    }}

    QTabBar::tab:hover:!selected {{
        color: {P['white']};
    }}

    /* Group boxes */
    QGroupBox {{
        background-color: {P['surface']};
        border: 1px solid {P['border']};
        border-radius: 6px;
        margin-top: 10px;
        padding: 10px 8px 8px 8px;
        font-size: 11px;
        font-weight: 600;
        color: {P['text_secondary']};
    }}

    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px;
        padding: 0 4px;
        background-color: {P['surface']};
        color: {P['text_secondary']};
    }}

    /* Tables */
    QTableWidget, QTreeWidget, QListWidget {{
        background-color: {P['surface']};
        alternate-background-color: {P['elevated']};
        border: 1px solid {P['border']};
        border-radius: 5px;
        gridline-color: {P['border']};
        font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
        font-size: 11px;
    }}

    QHeaderView::section {{
        background-color: {P['elevated']};
        color: {P['text_secondary']};
        border: none;
        border-right: 1px solid {P['border']};
        border-bottom: 1px solid {P['border']};
        padding: 5px 8px;
        font-size: 10px;
        font-weight: 700;
    }}

    /* Dock widgets */
    QDockWidget {{
        background-color: {P['surface']};
        color: {P['white']};
        border: 1px solid {P['border']};
        titlebar-close-icon: none;
        titlebar-normal-icon: none;
    }}

    QDockWidget::title {{
        background-color: {P['elevated']};
        border-bottom: 1px solid {P['border']};
        padding: 5px 10px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.8px;
        color: {P['text_secondary']};
    }}

    /* Scrollbars */
    QScrollBar:vertical {{
        background-color: {P['background']};
        width: 8px;
        margin: 0;
    }}

    QScrollBar::handle:vertical {{
        background-color: {P['border']};
        border-radius: 4px;
        min-height: 24px;
    }}

    QScrollBar::handle:vertical:hover {{
        background-color: {P['text_secondary']};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        height: 0;
        width: 0;
    }}

    QScrollBar:horizontal {{
        background-color: {P['background']};
        height: 8px;
        margin: 0;
    }}

    QScrollBar::handle:horizontal {{
        background-color: {P['border']};
        border-radius: 4px;
        min-width: 24px;
    }}

    /* Progress bar */
    QProgressBar {{
        background-color: {P['elevated']};
        border: 1px solid {P['border']};
        border-radius: 4px;
        text-align: center;
        color: {P['white']};
        font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
        font-size: 10px;
        max-height: 14px;
    }}

    QProgressBar::chunk {{
        background-color: {P['cyan']};
        border-radius: 3px;
    }}

    /* Plain text / status log */
    QTextEdit, QPlainTextEdit {{
        background-color: {P['background']};
        border: 1px solid {P['border']};
        border-radius: 5px;
        color: {P['text_secondary']};
        font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
        font-size: 11px;
    }}

    /* Splitter */
    QSplitter::handle {{
        background-color: {P['border']};
    }}

    QStatusBar {{
        background-color: {P['surface']};
        border-top: 1px solid {P['border']};
        color: {P['text_secondary']};
        font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
        font-size: 10px;
    }}

    QToolTip {{
        background-color: {P['elevated']};
        color: {P['white']};
        border: 1px solid {P['cyan']};
        padding: 4px 6px;
        font-size: 11px;
    }}
    """
