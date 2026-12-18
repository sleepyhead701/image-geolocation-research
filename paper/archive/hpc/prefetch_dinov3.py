"""Download authorized DINOv3 to the user's HPC directory, without persisting tokens."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parent))
from deploy_gated_v2 import SSH,REMOTE_ROOT


def main():
    token_path=Path.home()/'.cache/huggingface/token'
    if not token_path.is_file():raise SystemExit('Log in to Hugging Face locally first.')
    token=token_path.read_text().strip()
    repo='facebook/dinov3-vitb16-pretrain-lvd1689m'
    revision='5931719e67bbdb9737e363e781fb0c67687896bc'
    request=urllib.request.Request(f'https://huggingface.co/{repo}/resolve/{revision}/config.json',
                                   headers={'Authorization':'Bearer '+token})
    try:
        with urllib.request.urlopen(request,timeout=30) as response:response.read()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f'Hugging Face access not approved (HTTP {exc.code}); request access from Meta.') from None
    code=f'''
import json,sys
from pathlib import Path
from huggingface_hub import snapshot_download
token=sys.stdin.buffer.read().decode().strip()
destination=Path({REMOTE_ROOT!r})/'models/foundation_v3/dinov3_{revision[:12]}'
snapshot_download({repo!r},revision={revision!r},local_dir=str(destination),
 allow_patterns=['config.json','preprocessor_config.json','model.safetensors'],token=token,max_workers=3)
print(json.dumps({{'downloaded':'dinov3','directory':str(destination)}}))
'''
    command=('cd '+REMOTE_ROOT+' && source projects/geoguessr/hpc/environment.sh </dev/null && '
        'export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 && '
        'envs/foundation_v3/bin/python -c '+shlex.quote(code))
    result=subprocess.run([*SSH,command],input=token.encode(),capture_output=True,timeout=1800)
    # Never print arbitrary exception bodies from an authenticated downloader.
    if result.returncode:raise SystemExit('Authorized download failed; rerun to resume. Token was not saved.')
    print(result.stdout.decode().strip())


if __name__=='__main__':main()
