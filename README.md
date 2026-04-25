# 基于大模型的零样本仿真机械臂操作框架

本项目是一个轻量级的具身智能个人项目原型，目标是搭建一个
**Zero-Shot Robotic Manipulation via LLM** 系统：输入自然语言任务，
由大模型生成结构化动作计划，再在 PyBullet 仿真环境中控制机械臂完成操作。

当前版本已经实现一个完整闭环：

1. 使用 PyBullet 构建桌面机械臂场景。
2. 获取机械臂末端、夹爪、物体位置等世界状态。
3. 将自然语言任务和场景状态交给规划器。
4. 规划器输出 JSON 格式的高层动作序列。
5. 将 `pick`、`place` 等技能原语映射为机械臂控制。
6. 执行后返回动作轨迹和任务成功判定。

默认使用 `mock` 规划器，因此不需要 API Key 也能直接运行。需要真实大模型规划时，可以切换到 `openai` 模式。

## 环境配置

推荐使用 Python 3.10 或 3.11。当前项目也已经在 Python 3.12 下通过本地编译安装 PyBullet 跑通。

如果你是第一次配置：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

如果你在本仓库里继续使用我已经配置好的环境，直接激活即可：

```powershell
.\.venv\Scripts\activate
```

然后确认依赖可用：

```powershell
python -c "import pybullet, numpy, openai, dotenv; print('deps-ok')"
```

## Windows 下 PyBullet 安装问题

如果安装 PyBullet 时出现：

```text
No space left on device
```

通常是因为 pip 在 C 盘临时目录中编译 PyBullet，而 C 盘空间不足。可以把临时目录切到 D 盘：

```powershell
New-Item -ItemType Directory -Force -Path D:\pip-build-temp | Out-Null
$env:TEMP="D:\pip-build-temp"
$env:TMP="D:\pip-build-temp"
pip install pybullet==3.2.7 -i https://pypi.tuna.tsinghua.edu.cn/simple --no-cache-dir
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 快速运行

无 GUI 运行，适合快速测试：

```powershell
python main.py --task "Put the red cube into the tray."
```

打开 PyBullet 可视化窗口：

```powershell
python main.py --gui --task "Move the blue cube to the left target."
```

交互式连续执行多条指令：

```powershell
python main.py --gui --interactive
```

启动后可以连续输入：

```text
Put the red cube into the tray.
Move the blue cube to the left target.
Place the green cube on the right target.
```

交互式会话支持几个控制命令：

```text
state   查看当前世界状态
reset   重置仿真场景
exit    退出程序
```

如果运行成功，输出中会包含：

```json
"success": true
```

并且动作轨迹类似：

```text
pick -> place -> done
```

## 使用 OpenAI 规划器

先修改 `.env`：

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=你的_API_Key
OPENAI_MODEL=gpt-4.1-mini
PYBULLET_GUI=0
```

然后运行：

```powershell
python main.py --provider openai --task "Place the green cube on the right target."
```

如果暂时没有 API Key，保持默认配置即可：

```env
LLM_PROVIDER=mock
```

`mock` 模式会使用确定性规则生成动作计划，方便调试仿真和执行模块。

## 项目结构

```text
.
├── main.py                 # 命令行入口
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── core
│   ├── config.py           # 配置读取
│   ├── schemas.py          # WorldState、PlanStep 等数据结构
│   ├── llm_planner.py      # Mock / OpenAI 规划器
│   ├── skills.py           # 技能原语注册表
│   ├── environment.py      # PyBullet 仿真环境和机械臂执行
│   └── evaluate.py         # 单轮任务评估
```

## 当前支持的技能原语

- `move_to`：移动机械臂末端到指定位置。
- `open_gripper`：打开夹爪。
- `close_gripper`：闭合夹爪。
- `pick`：靠近、抓取并抬起指定物体。
- `place`：将当前抓取的物体放到指定目标区域。
- `done`：结束任务。

## 当前 Demo 任务

当前场景包含：

- Franka Panda 机械臂
- 一个桌面
- 三个可抓取方块：`red_cube`、`blue_cube`、`green_cube`
- 三个放置目标：`tray`、`left_target`、`right_target`

示例任务：

```text
Put the red cube into the tray.
Move the blue cube to the left target.
Place the green cube on the right target.
```

系统会根据颜色和目标区域生成高层计划，例如：

```json
{
  "steps": [
    {"action": "pick", "args": {"object": "red_cube"}},
    {"action": "place", "args": {"target": "tray"}},
    {"action": "done", "args": {}}
  ]
}
```

## 后续扩展方向

为了让项目更适合作为保研展示，可以继续扩展：

1. 多任务评测：构建 `tasks.json`，统计成功率、失败原因和平均动作步数。
2. 失败重规划：动作失败后重新读取世界状态，并让 LLM 再规划。
3. 视觉输入：加入 RGB-D 图像，把世界状态从“真值坐标”升级为感知结果。
4. 项目展示：补充架构图、实验表格、Demo 视频和英文摘要。

## 一句话总结

这是一个可运行的 LLM + PyBullet 具身智能原型系统，已经具备自然语言任务输入、结构化任务规划、机械臂技能执行和成功率评估的核心框架。
