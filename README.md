# 面向大语言模型社会模拟的多层次演化差异可视分析

当前原型支持从群体轨迹追踪到个体与原始事件。北京百炼 qwen4-max 的 v1 真实记录揭示了空发言和末端截断；v2 为采集、质量判断和运行比较提供统一入口。实测范围见[验证报告](docs/验证报告.md)，实验规模与停止规则见[实验计划](docs/v2-plan.md)。

## 本机运行

在项目根目录执行。已建立 .venv 的工作副本可直接执行第三行。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
~~~

界面默认使用两个已知差异的合成运行。“本地数据”也列出 results 下的运行。单选可逐步检查覆盖率、参与角色、事件原文与标签来源。多选后查看资格，选择排序、运行对和窗口即可联动下方事件。亦可直接上传一个或多个同格式 JSON。真实结果留在本机。

## 采集与核查

只做 3 人 2 步质量试验：`.\.venv\Scripts\python simulate.py --bailian-pilot`。按计划继续正式实验：双击“开始百炼实验.cmd”，或运行 `.\.venv\Scripts\python simulate.py --experiment`。两者都从质量试验开始，每次执行会新建运行。请先在北京百炼核对有效额度、到期时间及同一模型已生效的用完即停开关，再在本地输入余额下界及密钥。避免重启已有批次。脚本只调用 qwen4-max。每次提交请求前后均保留检查点。

~~~powershell
.\.venv\Scripts\python evaluate.py
.\.venv\Scripts\python -m unittest -v
~~~

evaluate.py 离线重算各次请求用量、结束原因、失败类别、资格、运行对及窗口。未知用量为 null。服务商账单决定实际应付。硬中断后读取原 run.json 审计；若存在 v2-active.lock，先核对原进程已退出及账单，之后才可人工解除失效锁。请保留原始目录，新试验使用新 ID。详见[架构与数据](docs/架构与数据.md)。

## 研究来源

校园场景为技术验证。实现参考 [Chuang 等人的论文](https://aclanthology.org/2024.findings-naacl.211/) 和[代码](https://github.com/yunshiuan/llm-agent-opinion-dynamics/tree/edfd7c91c366307ee06344477dcc8082eb720215)的角色、随机配对、发言和接收机制。上游为 MIT，Copyright 2023 UW Psych Knowledge and Concepts Lab，许可原文见 [NOTICE](docs/upstream-MIT.txt)。本项目独立实现校园提示词、结构化观点、两条有效历史及多层次数据处理；直接复现实验仍需单独验证。
