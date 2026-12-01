#!/usr/bin/env bash
set -eo pipefail

usage() {
    cat <<EOF
Usage: bash ${0##*/} <max-num-seqs> <model-path> <draft-model-path>
    [devices] [port] [verify-mode] [spec-tokens] [method] [probabilistic] [profiler-dir]

Defaults: devices=4,5,6,7 port=47008 verify-mode=av spec-tokens=7 method=dspark probabilistic=true
Verify modes: scenario|av|none (true/false also accepted for av/none)
Methods: dspark|dflash|mtp
For integrated MTP weights, pass the target model path as both model paths.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
if (( $# < 3 || $# > 10 )) || [[ -z "$2" || -z "$3" ]]; then
    usage >&2
    exit 2
fi

MAX_NUM_SEQS="$1"
MODEL="$2"
D_MODEL="$3"
shift 3
DEVICES="${1:-4,5,6,7}"
PORT="${2:-47008}"
AV_MODE="${3:-av}"
NUM_SPECULATIVE_TOKENS="${4:-7}"
SPEC_METHOD="${5:-dspark}"
DRAFT_SAMPLE_PROBABILISTIC="${6:-true}"
PROFILER_DIR="${7:-}"

[[ "${MAX_NUM_SEQS}" =~ ^[1-9][0-9]*$ ]] || {
    echo "Error: max-num-seqs must be a positive integer" >&2
    exit 2
}
if [[ ! "${PORT}" =~ ^[1-9][0-9]{0,4}$ ]] || ((PORT > 65535)); then
    echo "Error: port must be an integer in 1..65535" >&2
    exit 2
fi

# 校验投机 Token 数
[[ "${NUM_SPECULATIVE_TOKENS}" =~ ^[1-9][0-9]*$ ]] || {
    echo "Error: num_speculative_tokens must be a positive integer"
    exit 1
}

# 校验投机推理方法
SPEC_METHOD="$(printf '%s' "${SPEC_METHOD}" | tr '[:upper:]' '[:lower:]')"

case "${SPEC_METHOD}" in
    dspark|dflash|mtp)
        ;;
    *)
        echo "Error: Unknown speculative method '${SPEC_METHOD}'. Use 'dspark', dflash or 'mtp'."
        exit 1
        ;;
esac

# 解析 Draft 采样方法开关
DRAFT_SAMPLE_PROBABILISTIC="$(printf '%s' "${DRAFT_SAMPLE_PROBABILISTIC}" | tr '[:upper:]' '[:lower:]')"
case "${DRAFT_SAMPLE_PROBABILISTIC}" in
    true|1|yes)
        DRAFT_SAMPLE_METHOD="probabilistic"
        ;;
    false|0|no)
        DRAFT_SAMPLE_METHOD="greedy"
        ;;
    *)
        echo "Error: Unknown draft sample probabilistic flag '${DRAFT_SAMPLE_PROBABILISTIC}'. Use 'true' or 'false'."
        exit 1
        ;;
esac

# Capture Size：投机步数 + 1 的倍数
CAPTURE_STEP=$((NUM_SPECULATIVE_TOKENS + 1))
MAX_CAPTURE_SIZE=$((MAX_NUM_SEQS * CAPTURE_STEP))

# 解析动态校验开关
ENABLE_SCENARIO="false"
case "$(printf '%s' "${AV_MODE}" | tr '[:upper:]' '[:lower:]')" in
    scenario)
        ENABLE_AV="false"
        ENABLE_SCENARIO="true"
        AV_TAG="scenario"
        ;;
    av|true|1)
        ENABLE_AV="true"
        AV_TAG="av"
        ;;
    none|false|0)
        ENABLE_AV="false"
        AV_TAG="none"
        ;;
    *)
        echo "Error: Unknown adaptive verification mode '${AV_MODE}'. Use 'scenario', 'av'/'true', or 'none'/'false'."
        exit 1
        ;;
esac

echo "============================================================"
echo "Starting vLLM Server"
echo "Devices             : ${DEVICES}"
echo "Port                : ${PORT}"
echo "Max sequences       : ${MAX_NUM_SEQS}"
echo "Model               : ${MODEL}"
echo "Draft model         : ${D_MODEL}"
echo "Spec Method         : ${SPEC_METHOD}"
echo "Spec Tokens         : ${NUM_SPECULATIVE_TOKENS}"
echo "Adaptive-V          : ${ENABLE_AV} (${AV_TAG})"
echo "Scenario verification: ${ENABLE_SCENARIO}"
echo "Draft Sample Method : ${DRAFT_SAMPLE_METHOD}"

if [[ -n "${PROFILER_DIR}" ]]; then
    echo "Profiler            : Enabled -> ${PROFILER_DIR}"
else
    echo "Profiler            : Disabled"
fi

echo "============================================================"

# Allow launcher reuse across container images with different CANN installations.
if [[ -z "${CANN_ENV:-}" ]]; then
    CANN_ENV=/opt/cann-9.2.1/set_env.sh
    if [[ ! -f "${CANN_ENV}" ]]; then
        CANN_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
    fi
fi
# shellcheck source=/dev/null
source "${CANN_ENV}"

export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-}"
if [[ -n "${OPP_ENV:-}" ]]; then
    # shellcheck source=/dev/null
    source "${OPP_ENV}"
elif [[ -f /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/omni_custom_transformer/bin/set_env.bash ]]; then
    # shellcheck source=/dev/null
    source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/omni_custom_transformer/bin/set_env.bash
fi

export ASCEND_RT_VISIBLE_DEVICES="${DEVICES}"
export VLLM_ASCEND_ENABLE_DSPARK_FIA_SINK=2
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_DISABLE_COMPILE_CACHE=1

LOG_FILE="${SPEC_METHOD}_${AV_TAG}_sample_${DRAFT_SAMPLE_METHOD}_port${PORT}.log"

case "${SPEC_METHOD}" in
    dspark)
        export VLLM_ASCEND_FA4_TARGET_ATTN=1
        export VLLM_ASCEND_FA4_AV_SKIP_CPU_LENGTH_SYNC=1
        ;;
    dflash)
        export VLLM_ASCEND_FA4_TARGET_ATTN=1
        ;;
esac

SPEC_CONFIG=$(python - "${NUM_SPECULATIVE_TOKENS}" "${SPEC_METHOD}" "${MODEL}" \
    "${D_MODEL}" "${ENABLE_AV}" "${DRAFT_SAMPLE_METHOD}" <<'PYTHON'
import json
import sys

k, method, target, draft, adaptive, sampling = sys.argv[1:]
config = {
    "num_speculative_tokens": int(k),
    "method": method,
    "draft_sample_method": sampling,
}
if method != "mtp" or draft != target:
    config["model"] = draft
if method == "dspark":
    config["enable_adaptive_verification"] = adaptive == "true"
print(json.dumps(config))
PYTHON
)

# 构建启动命令参数数组
cmd=(
    python -m vllm.entrypoints.openai.api_server
    --model "${MODEL}"
    --port "${PORT}"
    --data-parallel-size 1
    --tensor-parallel-size 4
    --gpu-memory-utilization 0.92
    --trust-remote-code
    --served-model-name qwen
    --max-model-len 131032
    --max-num-batched-tokens 4096
    --max-num-seqs "${MAX_NUM_SEQS}"
    --host "0.0.0.0"
    --block-size 128
    --mamba-cache-mode align
    --enable-prefix-caching
    --tokenizer-mode auto
    --enable-auto-tool-choice
    --tool-call-parser qwen3_coder
    --reasoning-parser qwen3
    --async-scheduling
    --enable-log-requests
    --mamba-ssm-cache-dtype bfloat16
    --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"max_cudagraph_capture_size\":${MAX_CAPTURE_SIZE}}"
    --speculative-config "${SPEC_CONFIG}"
    --per-request-spec-decode-metrics summary
)

if [[ "${ENABLE_SCENARIO}" == "true" ]]; then
    cmd+=(
        --additional-config '{"scenario_verification_config":{"enabled":true}}'
    )
fi

# 如果指定了 profiling 路径，动态添加参数并创建目录
if [[ -n "${PROFILER_DIR}" ]]; then
    mkdir -p "${PROFILER_DIR}"
    PROFILER_CONFIG=$(python -c 'import json, sys; print(json.dumps({
        "profiler": "torch", "torch_profiler_dir": sys.argv[1], "torch_profiler_with_stack": True
    }))' "${PROFILER_DIR}")
    cmd+=(--profiler-config "${PROFILER_CONFIG}")
fi

"${cmd[@]}" 2>&1 | tee "${LOG_FILE}"
