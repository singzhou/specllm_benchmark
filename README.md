# SpecLLM Benchmark

用于 vLLM OpenAI 接口的并发评测，支持 C-Eval 投机接受率采集、按类别发送场景校验预算和 Agent 工具调用或最终回答评测。

- [完整使用指南](docs/usage.md)
- [C-Eval 接受率采集](docs/usage.md#采集-ceval-接受率)
- [按类别发送场景校验请求](docs/usage.md#按类别发送场景校验请求)

在仓库根目录安装客户端依赖并运行。

```bash
python -m pip install -r requirements.txt
python agent_benchmark.py --help
python scenario_scripts/collect_ceval_acceptance.py --help
```
