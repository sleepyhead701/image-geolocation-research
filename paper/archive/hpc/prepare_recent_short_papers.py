"""Prepare isolated CPU dependencies and pinned assets, without a Slurm job."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from prepare_paper_campaign import environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    root, source, out = (Path(c[k]) for k in ('root', 'source', 'output'))
    environment(root, 'modern')
    state = {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'gpu_used': False, 'tasks': {}}
    for task in c['tasks']:
        key = task['key']
        began = time.monotonic()
        with (out / (key + '_cpu_prepare.log')).open('w') as log:
            try:
                subprocess.run(task['prepare'], cwd=source, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=900)
                if key == 'plonk':
                    code = ("import sys;sys.path.insert(0," + repr(task['official']) + ");"
                            "from plonk.models.pretrained_models import Plonk;"
                            "from plonk.models.samplers.riemannian_flow_sampler import riemannian_flow_sampler;"
                            "from plonk.models.preconditioning import DDPMPrecond;"
                            "from plonk.models.schedulers import SigmoidScheduler;"
                            "import torch;torch.set_num_threads(2);"
                            "m=Plonk.from_pretrained(" + repr(task['weights']) + ",local_files_only=True,strict=True);"
                            "print(type(m).__name__,sum(p.numel() for p in m.parameters()))")
                else:
                    code = ("from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration;"
                            "import qwen_vl_utils,peft;"
                            "p=AutoProcessor.from_pretrained(" + repr(task['models_root'] + '/gaea_09349d6e449a') + ",local_files_only=True,use_fast=False);"
                            "print(type(p).__name__)")
                subprocess.run([c['python'], '-c', code], cwd=source, stdout=log,
                               stderr=subprocess.STDOUT, check=True, timeout=120)
                state['tasks'][key] = {'state': 'ready', 'elapsed_seconds': time.monotonic() - began}
            except Exception as error:
                state['tasks'][key] = {'state': 'unavailable', 'error': str(error),
                                       'elapsed_seconds': time.monotonic() - began}
        (out / 'cpu_preparation.json').write_text(json.dumps(state, indent=2))
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
