"""槽口标定抽屉：配合画布拖拽 / 方向键微调 8 个槽口锚点与裁剪框尺寸，并写入 ``*.local.yaml``。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from livesop.core.wafer_slots import SlotLayout

from .panels import card, chip, muted, set_chip


class CalibrationPanel(QWidget):
    """右侧抽屉里的槽口标定控制面板，与画布双向同步。"""

    layout_changed = Signal(object)
    slot_selected = Signal(int)
    move_all_toggled = Signal(bool)
    freeze_toggled = Signal(bool)
    save_requested = Signal()
    revert_requested = Signal()
    close_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout: SlotLayout | None = None
        self._selected = 0
        self._syncing = False

        self.setFixedWidth(340)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame, body, header = card('槽口标定')
        outer.addWidget(frame)

        self.status_chip = chip('未修改', 'neutral')
        header.addWidget(self.status_chip)

        # 快捷工具栏
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.freeze_button = QPushButton('定格画面')
        self.freeze_button.setCheckable(True)
        self.freeze_button.setToolTip('定格当前这一帧，方便对着清晰画面微调槽口（仍实时计算概率）')
        self.freeze_button.clicked.connect(self._on_freeze_clicked)
        tools.addWidget(self.freeze_button)

        self.move_all_button = QPushButton('整体平移')
        self.move_all_button.setCheckable(True)
        self.move_all_button.setToolTip('开启后拖动画面或按方向键同时移动全部 8 个槽口（也可随时按住 Alt 拖动）')
        self.move_all_button.toggled.connect(self.move_all_toggled)
        tools.addWidget(self.move_all_button)

        self.interpolate_button = QPushButton('首尾等分')
        self.interpolate_button.setToolTip('按槽 1 和槽 8 的位置，自动等分排列中间槽 2–7')
        self.interpolate_button.clicked.connect(self._on_interpolate)
        tools.addWidget(self.interpolate_button)
        body.addLayout(tools)

        # 可滚动内容区（避免低分辨率屏幕截断）
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet('QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }')
        content = QWidget()
        content.setObjectName('plain')
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 4, 0)
        content_layout.setSpacing(10)

        # 8 个槽口坐标表
        anchors_header = muted('锚点坐标（槽顶中心 X, Y）— 点选槽号或直接拖动画面')
        anchors_header.setWordWrap(True)
        content_layout.addWidget(anchors_header)

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(4, 1)

        self.slot_group = QButtonGroup(self)
        self.slot_buttons: list[QPushButton] = []
        self.anchor_spins: list[tuple[QSpinBox, QSpinBox]] = []
        for index in range(8):
            button = QPushButton(f'槽 {index + 1}')
            button.setCheckable(True)
            button.setMinimumWidth(48)
            button.clicked.connect(lambda _checked=False, idx=index: self._on_slot_clicked(idx))
            self.slot_group.addButton(button, index)
            self.slot_buttons.append(button)

            x_spin = QSpinBox()
            x_spin.setRange(0, 4096)
            x_spin.valueChanged.connect(lambda _value, idx=index: self._on_anchor_spin(idx))
            y_spin = QSpinBox()
            y_spin.setRange(0, 4096)
            y_spin.valueChanged.connect(lambda _value, idx=index: self._on_anchor_spin(idx))
            self.anchor_spins.append((x_spin, y_spin))

            grid.addWidget(button, index, 0)
            grid.addWidget(muted('X'), index, 1)
            grid.addWidget(x_spin, index, 2)
            grid.addWidget(muted('Y'), index, 3)
            grid.addWidget(y_spin, index, 4)
        content_layout.addLayout(grid)

        # 裁剪框尺寸 box: [half_w, above, below]
        box_title = muted('裁剪框尺寸（左右半宽 / 槽顶往上 / 槽顶往下）')
        content_layout.addWidget(box_title)
        box_row = QHBoxLayout()
        box_row.setSpacing(6)
        self.half_w_spin = QSpinBox()
        self.half_w_spin.setRange(2, 400)
        self.above_spin = QSpinBox()
        self.above_spin.setRange(0, 400)
        self.below_spin = QSpinBox()
        self.below_spin.setRange(2, 400)
        for label_text, spin in (
            ('半宽', self.half_w_spin),
            ('上延', self.above_spin),
            ('下延', self.below_spin),
        ):
            spin.valueChanged.connect(self._on_box_spin)
            box_row.addWidget(muted(label_text))
            box_row.addWidget(spin, 1)
        content_layout.addLayout(box_row)

        content_layout.addStretch(1)
        scroll.setWidget(content)
        body.addWidget(scroll, 1)

        # 说明 + 底部操作按钮
        self.hint_label = muted('')
        self.hint_label.setWordWrap(True)
        body.addWidget(self.hint_label)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.save_button = QPushButton('保存')
        self.save_button.setObjectName('primary')
        self.save_button.setToolTip('写入本机覆盖配置（*.local.yaml），不修改仓库默认配置')
        self.save_button.clicked.connect(self.save_requested)
        self.revert_button = QPushButton('恢复原值')
        self.revert_button.setToolTip('撤销本次未保存的全部调整')
        self.revert_button.clicked.connect(self.revert_requested)
        self.close_button = QPushButton('退出')
        self.close_button.clicked.connect(self.close_requested)
        actions.addWidget(self.save_button)
        actions.addWidget(self.revert_button)
        actions.addStretch(1)
        actions.addWidget(self.close_button)
        body.addLayout(actions)

    # ------------------------------------------------------------------ 外部同步

    def load(self, layout: SlotLayout, target_path: Path, *, frozen: bool = False) -> None:
        self._target_path = target_path
        self.move_all_button.setChecked(False)
        self.set_frozen(frozen)
        self.set_layout(layout, dirty=False)
        self.select_slot(0)
        self.hint_label.setText(f'参考坐标 {layout.frame_w}×{layout.frame_h} · 保存到 {target_path.name}')

    def set_layout(self, layout: SlotLayout, *, dirty: bool) -> None:
        self._layout = layout
        self._syncing = True
        try:
            max_x = max(1, layout.frame_w - 1)
            max_y = max(1, layout.frame_h - 1)
            for (x_spin, y_spin), (cx, top) in zip(self.anchor_spins, layout.anchors):
                x_spin.setRange(0, max_x)
                y_spin.setRange(0, max_y)
                if x_spin.value() != cx:
                    x_spin.setValue(cx)
                if y_spin.value() != top:
                    y_spin.setValue(top)
            self.half_w_spin.setRange(2, max(2, layout.frame_w // 2))
            self.above_spin.setRange(0, max(2, layout.frame_h // 2))
            self.below_spin.setRange(2, max(2, layout.frame_h // 2))
            if self.half_w_spin.value() != layout.half_w:
                self.half_w_spin.setValue(layout.half_w)
            if self.above_spin.value() != layout.above:
                self.above_spin.setValue(layout.above)
            if self.below_spin.value() != layout.below:
                self.below_spin.setValue(layout.below)
        finally:
            self._syncing = False
        self.save_button.setEnabled(dirty)
        self.revert_button.setEnabled(dirty)
        set_chip(self.status_chip, '未保存' if dirty else '未修改', 'warn' if dirty else 'neutral')

    def select_slot(self, index: int) -> None:
        clamped = max(0, min(len(self.slot_buttons) - 1, index))
        self._selected = clamped
        self.slot_buttons[clamped].setChecked(True)

    def set_frozen(self, frozen: bool) -> None:
        self.freeze_button.blockSignals(True)
        self.freeze_button.setChecked(bool(frozen))
        self.freeze_button.setText('恢复实时' if frozen else '定格画面')
        self.freeze_button.blockSignals(False)

    def mark_saved(self, path: Path) -> None:
        self.save_button.setEnabled(False)
        self.revert_button.setEnabled(False)
        set_chip(self.status_chip, '已保存', 'ok')
        self.hint_label.setText(f'已写入 {path.name}（重启后自动生效）')

    def show_note(self, text: str, tone: str = 'warn') -> None:
        set_chip(self.status_chip, text, tone)

    def current_layout(self) -> SlotLayout | None:
        return self._layout

    # ------------------------------------------------------------------ 内部事件

    def _on_freeze_clicked(self, checked: bool) -> None:
        self.freeze_button.setText('恢复实时' if checked else '定格画面')
        self.freeze_toggled.emit(checked)

    def _on_slot_clicked(self, index: int) -> None:
        self._selected = index
        self.slot_selected.emit(index)

    def _on_anchor_spin(self, index: int) -> None:
        if self._syncing or self._layout is None:
            return
        x_spin, y_spin = self.anchor_spins[index]
        updated = self._layout.with_anchor(index, x_spin.value(), y_spin.value())
        if index != self._selected:
            self.select_slot(index)
            self.slot_selected.emit(index)
        if updated != self._layout:
            self._layout = updated
            self.layout_changed.emit(updated)

    def _on_box_spin(self) -> None:
        if self._syncing or self._layout is None:
            return
        updated = self._layout.with_box(
            self.half_w_spin.value(),
            self.above_spin.value(),
            self.below_spin.value(),
        )
        if updated != self._layout:
            self._layout = updated
            self.layout_changed.emit(updated)

    def _on_interpolate(self) -> None:
        if self._layout is None:
            return
        updated = self._layout.interpolate_between_ends()
        if updated != self._layout:
            self._layout = updated
            self.layout_changed.emit(updated)


__all__ = ['CalibrationPanel']
