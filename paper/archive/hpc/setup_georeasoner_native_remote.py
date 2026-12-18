"""Prepare ONLY GeoReasoner's environment and assets, without allocating a GPU."""
from pathlib import Path
import json
import os
import subprocess
import sys
from datetime import datetime, timezone


def main():
    source = Path(__file__).resolve().parents[1]
    root = Path('/datastore/binhvp/DinhThienPhuc').resolve()
    runs = Path(os.environ['GEO_RUNS']).resolve()
    assert source.is_relative_to(root/'projects') and runs.is_relative_to(root/'runs')
    runs.mkdir(parents=True, exist_ok=True)
    status = runs/'preparation_status.json'
    config = Path(os.environ.get('GEO_NATIVE_CONFIG', source/'configs/geopaper_native_20261125.json')).resolve()
    assert config.is_relative_to(source/'configs')

    def state(stage, **kwargs):
        value = {'stage': stage, 'at_utc': datetime.now(timezone.utc).isoformat(),
                 'model': 'georeasoner', 'gpu_allocations': 0, **kwargs}
        temp = status.with_suffix('.tmp')
        temp.write_text(json.dumps(value, indent=2))
        temp.replace(status)
        print(json.dumps(value), flush=True)

    environment = dict(os.environ, UV_CACHE_DIR=str(root/'cache/uv'),
        UV_PYTHON_INSTALL_DIR=str(root/'runtime/python'), UV_TOOL_DIR=str(root/'tools/uv_tools'),
        UV_PYTHON_BIN_DIR=str(root/'tools/bin'), UV_NO_MODIFY_PATH='1')
    base = root/'envs/foundation_v3/bin/python'
    try:
        state('bootstrap_python311')
        uv_package = root/'tools/geopaper_uv'
        if not (uv_package/'uv').exists():
            subprocess.run([str(base), '-m', 'pip', 'install', '--disable-pip-version-check',
                '--no-deps', '--target', str(uv_package), 'uv==0.9.5'], env=environment, check=True)
        environment['PYTHONPATH'] = str(uv_package)
        subprocess.run([str(base), '-m', 'uv', 'python', 'install', '3.11.14'], env=environment, check=True)
        python311 = subprocess.check_output([str(base), '-m', 'uv', 'python', 'find', '3.11.14'],
                                            env=environment, text=True).strip()
        environment['GEO_LEGACY_PYTHON'] = python311
        environment['PYTHONPATH'] = str(source)
        state('install_legacy_environment', interpreter=python311)
        subprocess.run(['bash', str(source/'hpc/setup_geopaper_native.sh'), 'legacy'],
                       cwd=source, env=environment, check=True)
        legacy = root/'envs/geopaper_legacy/bin/python'
        subprocess.run([str(legacy), '-c',
            'import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__)'],
            cwd=source, env=environment, check=True)
        state('download_verified_georeasoner_assets')
        subprocess.run([str(legacy), '-m', 'geofusion.geopaper_native', 'download',
            '--config', str(config), '--model', 'georeasoner',
            '--models-root', str(root/'models/geopaper_native'), '--output', str(runs/'georeasoner/download')],
            cwd=source, env=environment, check=True)
        state('cpu_import_original_qwen')
        subprocess.run([str(legacy), str(source/'hpc/check_georeasoner_runtime_cpu.py'),
                        '--source', str(source), '--runs', str(runs), '--config', str(config)],
                       cwd=source, env=environment, check=True)
        state('ready_for_one_gpu_job', models_downloaded=['georeasoner'], new_slurm_jobs_submitted=0)
    except Exception as exc:
        state('failed', exception=type(exc).__name__, message=str(exc))
        raise


if __name__ == '__main__':
    main()
