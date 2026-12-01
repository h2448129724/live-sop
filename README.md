# live-sop

视觉 SOP 检测：接入视频流（RTSP 摄像头 / USB 相机 / 海康面阵相机 / 本地视频循环），按 SOP 步骤状态机判断作业顺序与节拍，
异常时告警并抓拍取证。PySide6 桌面程序，部署在 Windows 工控机上 7×24 运行。

> 状态：演示版。检测引擎先用 `MockInspectionEngine` 占位（按橙色手套的位置推进步骤），视频、状态机、告警、界面整条链路已经通。
> 不涉及 MES / PLC。

## 运行

```bash
pip install -r requirements.txt
```

```bash
python main.py
```

不需要摄像头：默认配置 `configs/demo.yaml` 用程序合成的工位画面。其他用法：

| 想做什么 | 命令 |
|---|---|
| 四路分屏演示 | `python main.py configs/demo-grid.yaml` |
| 指定启动视图 | `python main.py --view board`（`board` 看板 / `workbench` 工程调试 / `grid` 2×2 分屏） |
| 生成一段演示视频，测“本地视频循环” | `python scripts/make_demo_video.py`，然后在调试栏切到 `file:samples/demo.mp4` |
| 不弹窗口截图（核对界面） | `python scripts/screenshot.py --offscreen --out data/shots/a.png` |
| 跑测试 | `pip install -r requirements_test.txt`，然后 `python -m pytest` |

### 接真摄像头

在 `configs/` 下建 `<配置名>.local.yaml`（不进仓库），只写要覆盖的部分：

```yaml
# configs/demo.local.yaml
channels:
  main:
    source: "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102"   # 子码流即可
```

视频源写法：`synthetic:`（合成画面）、`file:路径`（循环播放）、`usb:0`（可加 `,width=1280,height=720,fps=30`）、`rtsp://…`。
界面和日志里显示的地址都去掉了账号密码。

#### 自动搜索相机

顶栏“视频源”旁边点 **搜索相机**，约 2 秒后搜到的相机加进视频源下拉框（选中即切换）：

* **海康面阵相机**（经 MVS 枚举 GigE / USB3）：选中就连上，写法是 `hik:序列号`。
* **网络摄像机**（ONVIF WS-Discovery 与海康 SADP 组播探测，每块网卡都发）：选中时弹框问账号密码，填好才连，
  地址按 `rtsp://账号:密码@IP:554/Streaming/Channels/102` 拼（账号密码不写进配置，界面上也不显示）。
  认不出厂家的只给 `rtsp://…@IP:554/`，用下拉里的“自定义…”补路径。标着“未激活”的海康摄像机要先用海康 SADP 工具激活、设密码。
* 下拉最后一项“自定义…”可以直接输入任意写法。
* 搜到的只在这次运行里有效；要长期用，把写法抄进 `*.local.yaml` 的 `source`。
* 组播被交换机或防火墙拦了就搜不到网络摄像机（Windows 防火墙第一次可能弹窗，要允许 Python 访问网络）。SADP 报文格式来自公开资料，**未在现场验证**。

#### 海康面阵相机（GigE / USB3）

只写序列号就行：

```yaml
channels:
  main:
    source: "hik:DA1234567"          # 可加 ,exposure_us=8000,gain=6,pixel_format=mono8,timeout_ms=1000
```

* 这台电脑要装海康 MVS（运行时版本与相机驱动一致），程序不自带；`python scripts/list_hik_cameras.py` 列出能枚举到的相机和序列号。
* 相机是独占打开的：MVS 客户端开着同一台相机时连不上。GigE 相机的 IP 要和网卡在同一网段（不在同一网段也能枚举到序列号，但打不开）。
* 连续取流、每次只取最新一帧；曝光、增益、像素格式不写就沿用相机当前设置，写了但相机不支持只记警告。
* 厂商的 ctypes 封装放在 `3rdparty/MvImport/`（来自 cosmos 仓库）。**还没在现场相机上验证过。**

## 界面

以画面为主：顶栏一行，画面占满宽度，下面一条状态条；告警、调试是从右侧滑出的抽屉，平时收起。

* **顶栏**：标题、视频源（选中即切换）、搜索相机、连接状态；右边是“告警”（有待确认的告警时变红并显示条数）、
  “调试”（只在工程调试视图）、视图切换。
* **画面**：等比缩放的视频，叠层（ROI、检测框、出片检查的 8 个槽口框）按归一化坐标画在画布上。
  工程调试视图左上角一行小字：读取 / 推理 / 显示帧率、延迟、丢帧；看板不显示。
* **状态条**（画面下方）：
  * 左边是当前步骤（“第 1 步 出片”）。
  * 中间是分格进度：引擎给的一排格子，出片检查是 8 个槽口，左右顺序和画面一致；有片绿、拿不准（概率在两个阈值之间）黄、空的灰色虚线框。
    工程调试里格子右下角是有片概率。
  * 下面一条用时条：本轮用时和“标准”比。标准 = 最近 20 个 PASS 节拍用时的中位数（满 5 个才给）。满格是标准的两倍（不超过超时），
    标准线在中间；没到标准蓝，过了标准黄，到超时的八成红。还没有标准时按超时画。
  * 右边是引擎给的大字（出片检查：有片 x / 8、缺几号）、上轮结果和 PASS / NG 计数。
  * 横幅：本轮完成（绿，“出片完成 · 4.2 s”，现场复位后自动开始下一轮）、停住（NG / 超时，带“消音放行”“复位”）、没有画面。
* **告警抽屉**：带抓拍缩略图，确认异常 / 标记误报；双击看大图。内存里最多留 200 条，抓拍与处理记录落在 `data/alarms/`。
* **调试抽屉**（工程调试视图）：SOP 步骤明细（每步状态与耗时、复位、消音放行）；推进步骤、注入 NG、注入超时、模拟断流。
* **视频断开时 SOP 不计时**：步骤用时、节拍用时、超时都暂停，重连后接着算（断流本身照样报“视频断流”告警）。
* **看板**：给远处的操作员看，状态条用大号字和大格子。**F11** 全屏 / 退出全屏，Esc 退出全屏；配置里写 `fullscreen: true` 启动就全屏。

### 出片检查的节拍

8 个槽口都有片并稳住 0.4 秒，“出片”通过，状态条停在“出片完成”。片被拿走、槽口空出来（有片不超过 6 个并持续 0.6 秒）后
才开始下一轮，所以“出片用时”不含拿片的时间。拿没拿完是下一阶段（第 2 步）的事，现在不判。

## 代码结构

```
main.py                  入口
livesop/core/            不碰 Qt，可单测
  sources.py             视频源（RTSP / USB / 文件循环 / 合成）与写法解析
  hik.py                 海康面阵相机（MVS SDK，按序列号打开、连续取流）
  discovery.py           自动搜索相机：海康面阵（MVS 枚举）、网络摄像机（ONVIF / 海康 SADP 组播探测）
  latest.py              LatestSlot：写入即覆盖的“最新一份”
  reader.py              拉流线程：重连退避、断流判断、看门狗、切源
  sop.py                 SOP 步骤状态机
  engine.py              检测引擎接口、结果结构、带状态机的引擎底座
  mock_engine.py         Mock 引擎
  overlay.py             归一化叠层与坐标换算
  alarms.py              告警簿：上限、限流、抓拍落盘、处理留痕
  channel.py             一路 = 拉流 + 推理 + 两个最新槽位
  host.py                宿主：多路通道、纯数据视图、操作指令
  config.py              配置读取与校验
livesop/ui/              PySide6 界面，只渲染宿主的视图与最新帧
configs/                 工位配置
scripts/                 截图、生成演示视频、列出海康相机
3rdparty/MvImport/       海康 MVS 的 ctypes 封装（厂商代码，原样保留）
tests/                   pytest
docs/design.md           设计说明（线程模型、接口、后续）
```

接真算法：写一个继承 `SopEngineBase` 的引擎，实现 `inspect(帧, 状态机)`，在 `mock_engine.py` 的 `ENGINES` 里登记，配置里写 `engine.kind`。
