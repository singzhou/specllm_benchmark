# SpecLLM Benchmark 使用指南

## 安装与数据集

在仓库根目录用 Python 3.9 或更新版本安装客户端依赖。采集接受率和运行 Agent 评测均可在能访问推理服务的机器上执行。启动服务的容器需要安装匹配的 vLLM、vLLM Ascend 和 CANN。

```bash
python -m pip install -r requirements.txt
```

| 数据集 | 用途 |
| --- | --- |
| `testsets/ceval_200.jsonl` | 200 道 C-Eval 题，使用 `id`、`category` 和 `turns` |
| `testsets/common_200_openai.jsonl` | 200 条通用请求，使用 OpenAI 格式的 `messages` |
| `testsets/MAE-{CN,M}-wenshu-{toolcall,final-answer}.jsonl` | Agent 工具调用和工具结果总结，包含 `messages` 及 `tools` |

自定义数据同样按每行一个 JSON 对象组织。采集要求 `id` 唯一，支持字符串或整数，报告中的题目键统一为字符串。`category` 缺省为 `default`。`turns` 可用字符串列表，客户端会转换为 user 消息。显式提供 `messages` 时，使用已有角色和内容。若提供 `tools`，客户端会随请求发送。

## 启动 Ascend 推理服务

场景校验用带该实现的 vLLM Ascend `codex/030-naie-scenario-verification` 分支及其匹配的 vLLM 0.30 环境。两个脚本均由 Bash 执行，固定使用 TP4，客户端模型名为 `qwen`。`--max-num-seqs` 控制服务端可并行调度的序列数，客户端的 `--concurrency` 独立控制同时发出的请求数。

```text
bash run_server_scenario.sh <max-num-seqs> <model-path> <draft-model-path>
    [devices] [port] [verify-mode] [spec-tokens] [method] [probabilistic] [profiler-dir]

bash run_server_qwen36_dspark_mrv2_adaptive_verify.sh <max-num-seqs> <model-path> <draft-model-path>
    [devices] [port] [verify-mode] [spec-tokens] [method] [probabilistic] [profiler-dir]
```

| 位置 | 参数 | 说明 |
| --- | --- | --- |
| 1 | `max-num-seqs` | 必填正整数，传给服务端 `--max-num-seqs` |
| 2 | `model-path` | 必填，主模型路径 |
| 3 | `draft-model-path` | 必填，草稿模型路径。权重内置于主模型的 MTP 传两次同一路径 |
| 4 | `devices` | 默认 `4,5,6,7`，前四卡用 `0,1,2,3` |
| 5 | `port` | 默认 `47008` |
| 6 | `verify-mode` | 默认 `av`。`none` 使用固定宽度，`av` 启用 DSpark 自适应校验，`scenario` 启用逐请求场景校验，仅 `run_server_scenario.sh` 接受 |
| 7 | `spec-tokens` | 每轮最多提议的草稿数 K，默认 `7` |
| 8 | `method` | 默认 `dspark`。两个脚本均接受 `mtp`，`run_server_scenario.sh` 还接受 `dflash`，方法与模式的组合由服务端校验 |
| 9 | `probabilistic` | 默认 `true`。设为 `false` 使用 greedy 草稿采样 |
| 10 | `profiler-dir` | 可选，指定后才配置 torch profiler |

两个脚本都会加上 `--per-request-spec-decode-metrics summary`。日志保存在当前目录的 `<method>_<mode>_sample_<sampling>_port<port>.log`。容器可用 `CANN_ENV` 指定 CANN 的 `set_env.sh`，默认先找 `/opt/cann-9.2.1/set_env.sh`，再找 `/usr/local/Ascend/ascend-toolkit/set_env.sh`。自定义 OPP 可以用 `OPP_ENV` 指定其环境脚本。

先在前四卡起固定宽度的 DSpark 服务，给后续压测采集基线。下例在 Ascend 容器内执行。

```bash
MODEL=/opt/models/Qwen3.8-27B
DRAFT=/mnt/models/Qwen3.8-27b-fullvocab-step60000
bash run_server_scenario.sh 96 "$MODEL" "$DRAFT" 0,1,2,3 43118 none 7 dspark true
```

服务启动期间保持上面的终端运行，在另一个终端用 `curl -f http://127.0.0.1:43118/health` 检查就绪。

## 采集 C-Eval 接受率

采集脚本调用 `/v1/chat/completions`，发送流式请求并读取 SSE 尾包的 `metrics.speculative_decoding`。使用固定宽度服务采集预算，且全程保持模型、K、采样参数与后续实验匹配。脚本对每道题发送一次请求，采集阶段不设置 `expected_verify_tokens`。以下命令输出逐类别和逐题统计到同一个新 JSON 文件。

```bash
python scenario_scripts/collect_ceval_acceptance.py \
  --dataset testsets/ceval_200.jsonl \
  --ip 127.0.0.1 --port 43118 --model qwen \
  --concurrency 8 --max-tokens 8192 --temperature 0 --top-p 1 \
  --enable-thinking --request-timeout 600 \
  --output results/ceval-baseline-c8.json
```

换用 `--concurrency 32` 或 `48` 时给每轮使用独立文件。`--output` 可指定绝对路径或相对当前目录的路径，脚本会创建父目录，已有文件会保留。服务端须启用逐请求投机指标并实际执行投机解码。任一请求缺少计数、流响应中途断开或各响应报告的 K 不一致时，采集以失败退出。

报告以 `schema_version: 1` 标记，包含 `num_speculative_tokens`、采样设置、`overall`、按类别索引的 `categories` 和按题目 ID 索引的 `questions`。逐题还保留完成 token 数和客户端 TTFT、TPOT、E2E（毫秒）。TTFT 与 TPOT 取服务端返回 token ID 的流事件，TPOT 用首尾 token 时间差除以完成 token 数减一，缺少可核对的 token ID 时这两项为空。

| 统计字段 | 口径 |
| --- | --- |
| `draft_acceptance_rate` | 接受的草稿 token 总数 ÷ 提议的草稿 token 总数，按草稿数加权，取值 0 到 1 |
| `mean_request_draft_acceptance_rate` | 对有草稿的请求先算各自接受率，再取算术平均 |
| `mean_acceptance_length` | 1 + 接受的草稿 token 总数 ÷ 投机步数，包含一个额外 token |
| `expected_verify_tokens` | 1 + ceil(K × 草稿加权接受率)，基准实验使用的预算换算，包含 1 个 anchor，范围 1 到 K+1 |

有草稿且全部被拒绝时预算为 1。无草稿计数的类别或题目输出 `null` 预算。实际预算可在同一 schema 的报告里复核，例如 K=7、草稿加权接受率 4/7 时，对应校验宽度 5。

## 按类别发送场景校验请求

停止基线服务，保持卡、模型、K 和采样配置一致，只把启动模式切为 `scenario`。

```bash
MODEL=/opt/models/Qwen3.8-27B
DRAFT=/mnt/models/Qwen3.8-27b-fullvocab-step60000
bash run_server_scenario.sh 96 "$MODEL" "$DRAFT" 0,1,2,3 43118 scenario 7 dspark true
```

服务就绪后，把采集结果传给 Agent 压测。

```bash
python agent_benchmark.py \
  --dataset testsets/ceval_200.jsonl \
  --ip 127.0.0.1 --port 43118 --model qwen \
  --concurrency 8 --spec_step_num 7 --eval_target final_answer \
  --max_tokens 8192 --temperature 0 --top_p 1 --enable_thinking \
  --request_timeout 600 \
  --scenario-budget-file results/ceval-baseline-c8.json \
  --output_file results/ceval-scenario-c8.jsonl
```

Agent 按数据行的原始 `category` 查找 `categories[category].expected_verify_tokens`，把整数放到请求 JSON 顶层。`--spec_step_num` 可省略，由报告中的 K 补齐。显式指定时须和报告 K 相同，服务端也应使用相同的 K。结果头记录报告路径，每个请求的 `req_js` 记录实际发出的字段。

C-Eval 的学科名与 MAE 的类别名不同，正式对比应在类别一致的数据上使用预算。部分未覆盖的类别和空预算类别，以及合成预热请求，发送普通请求，由服务端决定宽度。当前启动脚本的场景模式会在这些请求上使用完整宽度。Agent 会打印覆盖率，如果整场无可用匹配则在发请求前退出。`questions` 中的题目级预算供分析或逐题客户端使用，Agent 按类别取预算。

手工验证请求示例。

```bash
curl -fsS http://127.0.0.1:43118/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"解释质数的定义"}],"max_tokens":64,"expected_verify_tokens":5}'
```

做基线对照时用固定宽度服务运行同一条 Agent 命令，省略 `--scenario-budget-file` 并更换输出文件名。评估性能时用同一客户端比较两组结果，并记录服务配置、并发、响应 token 数和有效请求数。用本轮题目建立预算再压测这批题时，结果反映同数据回放场景。评估新题泛化时使用独立校准集。

## 常规 Agent 压测与结果分析

`agent_benchmark.py` 始终走 Chat Completions。`--eval_target final_answer` 发送完整消息历史。`--eval_target tool_call` 在最后一次 assistant 工具调用前截断，让模型生成该工具调用。没有工具调用历史时使用全部消息。默认在计时前预热 2 × 并发数个请求，`--warmup-requests` 和 `--warmup-max-tokens` 可调，前者设为 0 可关闭。结果 JSONL 文件名自动加时间戳，结果目录下面生成 `目录名_analyzer.xlsx`，分别写入 `Overall` 和 `Categories` 工作表。

没有逐请求投机计数时，Agent 可以用整场 `/metrics` 前后差值补全。此时须独占服务，避免混入其他请求。`--metrics-by-category` 会依次运行各个类别并分别抓取 `/metrics`，每类内部保持并发。混合类别压测沿用默认调度即可。对已有结果重新导出 Excel 时，传带实际时间戳的文件路径。

```bash
python agent_benchmark.py --analyze_only --output_file results/ACTUAL_RESULT.jsonl
```

其他入口如下。

- `run_existing_vllm_benchmark.sh` 用于复用已启动的服务并按脚本配置批跑 Agent 数据集。例如 `HOST=127.0.0.1 PORT=43118 MODEL_NAME=qwen SPEC_STEPS=7 CONCURRENCY=8 bash run_existing_vllm_benchmark.sh`。各阶段与数据集列表位于脚本顶部。
- `test_vllm_openapi_chat_request_multi_concurrency.py` 用于内置题目的快速并发测试。在模型环境里用 `python -m pip install rich transformers` 安装该脚本的额外依赖，再运行 `python test_vllm_openapi_chat_request_multi_concurrency.py --ip 127.0.0.1 --port 43118 --q_num 16 --model_path /opt/models/Qwen3.8-27B`。
- `estimate_spec_acceptance.py` 用于对旧的 Agent JSONL 做离线 SSE 文本估算，需要 `transformers` 和匹配的 tokenizer。运行 `python estimate_spec_acceptance.py --input results/ACTUAL_RESULT.jsonl --tokenizer-path /opt/models/Qwen3.8-27B --spec-step-num 7`。生成的估算报告使用独立格式。场景预算用在线采集脚本生成。

## Profiling 和客户端测试

需要 profiling 时，在启动命令最后传采集目录，例如 `/opt/z00830407/current_profiling/scenario-c8`。就绪后调用 `POST /start_profile`，执行测试，再调用 `POST /stop_profile`。

```bash
curl -fsS -X POST http://127.0.0.1:43118/start_profile
# 执行要采集的测试请求
curl -fsS -X POST http://127.0.0.1:43118/stop_profile
python -c 'from torch_npu.profiler.profiler import analyse; import sys; analyse(profiler_path=sys.argv[1], max_process_number=4)' \
  /opt/z00830407/current_profiling/scenario-c8
```

正式时延对比使用独立的无 profiling 轮次，确认原始 profiling 无需保留后清理本轮目录。

客户端测试通过本地 HTTP/SSE 模拟服务覆盖请求、接收和写出结果。运行时无需 NPU。

```bash
python -m pip install pytest
python -m pytest -q tests
bash -n run_server_scenario.sh
bash -n run_server_qwen36_dspark_mrv2_adaptive_verify.sh
```
