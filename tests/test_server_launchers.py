"""Check actual shell command assembly without starting an NPU service."""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]
SCENARIO = BENCH / 'run_server_scenario.sh'
ADAPTIVE = BENCH / 'run_server_qwen36_dspark_mrv2_adaptive_verify.sh'


@pytest.fixture
def launcher_env(tmp_path):
    cann_env = tmp_path / 'test-cann.sh'
    cann_env.write_text('export TEST_CANN_SOURCED=1\n')
    opp_env = tmp_path / 'test-opp.sh'
    opp_env.write_text('export TEST_OPP_SOURCED=1\n')
    mock = tmp_path / 'python'
    python = shlex.quote(sys.executable)
    mock.write_text(f'''#!/usr/bin/env bash
if [[ "$1" == "-m" ]]; then
    exec {python} -c 'import json, os, sys; print(json.dumps({{
        "argv": sys.argv[1:], "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "cann": os.environ["TEST_CANN_SOURCED"], "opp": os.environ["TEST_OPP_SOURCED"],
    }})); sys.exit(int(os.getenv("TEST_SERVER_EXIT", 0)))' "$@"
fi
exec {python} "$@"
''')
    mock.chmod(0o755)
    return {**os.environ, 'PATH': f'{tmp_path}{os.pathsep}{os.environ["PATH"]}',
            'CANN_ENV': str(cann_env), 'OPP_ENV': str(opp_env)}


@pytest.mark.parametrize(('launcher', 'mode'), [(SCENARIO, 'scenario'), (ADAPTIVE, 'av')])
def test_launcher_passes_required_parameters_and_preserves_mode(tmp_path, launcher_env, launcher, mode):
    target, draft, profile = '/model dir/Qwen', '/draft dir/Qwen"export', tmp_path / 'profiling dir'
    result = subprocess.run(
        ['bash', str(launcher), '3', target, draft, '0,1,2,3', '43118', mode, '7',
         'dspark', 'false', str(profile)],
        cwd=tmp_path, env=launcher_env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    captured = json.loads(result.stdout.splitlines()[-1])
    assert captured['devices'] == '0,1,2,3'
    assert captured['cann'] == captured['opp'] == '1'
    argv = captured['argv']
    args = {
        key: argv[argv.index(key) + 1] for key in (
            '--model', '--max-num-seqs', '--speculative-config', '--compilation-config',
            '--per-request-spec-decode-metrics', '--profiler-config',
        )
    }
    assert args['--model'] == target
    assert args['--max-num-seqs'] == '3'
    assert args['--per-request-spec-decode-metrics'] == 'summary'
    assert json.loads(args['--speculative-config']) == {
        'method': 'dspark', 'model': draft, 'num_speculative_tokens': 7,
        'enable_adaptive_verification': mode == 'av', 'draft_sample_method': 'greedy',
    }
    assert json.loads(args['--profiler-config'])['torch_profiler_dir'] == str(profile)
    compile_config = json.loads(args['--compilation-config'])
    assert compile_config['max_cudagraph_capture_size'] == 24
    if mode == 'scenario':
        assert json.loads(argv[argv.index('--additional-config') + 1]) == {
            'scenario_verification_config': {'enabled': True},
        }
    else:
        assert '--additional-config' not in argv
        assert compile_config['cudagraph_capture_sizes'] == [8, 16, 24]


@pytest.mark.parametrize('launcher', [SCENARIO, ADAPTIVE])
def test_launcher_requires_paths_and_surfaces_service_exit(tmp_path, launcher_env, launcher):
    invalid = subprocess.run(
        ['bash', str(launcher), '3', '/target'], cwd=tmp_path, env=launcher_env,
        capture_output=True, text=True, timeout=10,
    )
    assert invalid.returncode == 2 and 'Usage:' in invalid.stderr
    stopped = subprocess.run(
        ['bash', str(launcher), '3', '/same/model', '/same/model', '0,1,2,3',
         '43118', 'none', '3', 'mtp'],
        cwd=tmp_path, env={**launcher_env, 'TEST_SERVER_EXIT': '7'},
        capture_output=True, text=True, timeout=10,
    )
    assert stopped.returncode == 7, stopped.stdout + stopped.stderr
    argv = json.loads(stopped.stdout.splitlines()[-1])['argv']
    assert json.loads(argv[argv.index('--speculative-config') + 1]) == {
        'method': 'mtp', 'num_speculative_tokens': 3, 'draft_sample_method': 'probabilistic',
    }
