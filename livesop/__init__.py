"""视觉 SOP 检测。

两层：``livesop.core`` 不碰 Qt（视频源、最新帧槽位、拉流、SOP 状态机、检测引擎、告警、宿主），
``livesop.ui`` 是 PySide6 界面，只渲染宿主给出的视图与最新帧。
"""

__version__ = '0.1.0'
