# 多层次演化差异可视分析原型

探索性原型，默认数据是手工合成数据，不是真实模型输出，也不是论文复现。先阅读 [验证报告](docs/验证报告.md) 和 [架构与数据](docs/架构与数据.md)。

在本目录 PowerShell 中安装并启动：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

默认打开合成样例；可一次上传多个符合结构的 JSON。选择两次运行，查看群体轨迹和运行对，选择时间范围与角色，查看状态、事件和原始文本。`python -m unittest -v` 检查合成案例。互动记录不能证明因果。

可选真实模型：`simulate.py` 是参考论文思路的独立轻量实现，非原代码直接适配，尚未通过真实接口测试。确认服务与价格后，在环境中安全设置 `OPENAI_API_KEY`，运行 `python simulate.py --model <模型名> --seed 1 --steps 2`。每步最多两次请求，最多 20 步，无自动重试。结果存于独立 `results/<run_id>/run.json`；失败时记录未完成状态，界面拒绝不完整运行。模型自报观点不是内部信念；解析失败为缺失。实际成本以服务商账单为准。`results/` 默认不提交。

来源：[Chuang 等人代码](https://github.com/yunshiuan/llm-agent-opinion-dynamics)，提交 `edfd7c91c366307ee06344477dcc8082eb720215`，MIT，Copyright 2023 UW Psych Knowledge and Concepts Lab。原代码未复制；检查和差异见验证报告。
