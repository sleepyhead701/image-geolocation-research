"""Resume the validated Dec-7 deployment after clearing disposable pip downloads.

The original source, archive, experiment plans and submission receipt are reused.
Every copied source file is checked again before the original preflight and
single-MIG submission flow. No sbatch operation is automatically retried.
"""
from pathlib import Path
import ast
import json

from deploy_gated_v2 import ROOT, REMOTE_ROOT, remote_python, upload


NAME = 'lt_soups_matched_ablations_20261207_164003'


def main():
    stage = ROOT / 'tmp' / NAME
    code = (stage / 'deploy_remote.py').read_text(encoding='utf-8')
    start = code.index('  assert not source.exists(),')
    end = code.index('  python=root/', start)
    preparation = code[start:end].splitlines()[1:]
    # The original immutable overlay is retained, including its recorded hashes.
    wrapped = '  if not source.exists():\n' + ''.join(' ' + line + '\n' for line in preparation)
    verification = '''  inventory=json.loads((original/'snapshot_sha256.json').read_text())
  for folder in ('geofusion','geobaseline','artifacts/streetclip_visual_split_20261110'):
   for p in (original/folder).rglob('*'):
    if not p.is_file() or '__pycache__' in p.parts:continue
    relative=p.relative_to(original).as_posix()
    assert sha(p)==inventory[relative],str(p)
    assert sha(source/relative)==expected.get(relative,inventory[relative]),relative
  random_dir=random_source/'artifacts/lt_soups_geolocation_20261201/random_control_subsets'
  random_inventory=json.loads((random_source/'snapshot_sha256.json').read_text())
  for p in random_dir.rglob('*'):
   if not p.is_file():continue
   assert sha(p)==random_inventory[p.relative_to(random_source).as_posix()],str(p)
   assert sha(source/'artifacts/matched_ablation_random_subsets'/p.relative_to(random_dir))==sha(p)
  for relative,checksum in expected.items():assert sha(source/relative)==checksum,relative
  cleanup=json.loads((root/'logs/lt_soups_matched_ablations_quota_cleanup_20261207.json').read_text())
  assert cleanup['state']=='cleanup_complete' and cleanup['capacity_probe']['passed']
  assert cleanup['deleted_path']==str(root/'tmp/pip-unpack-m8rtcqdn')
'''
    code = code[:start] + wrapped + verification + code[end:]
    compile(code, 'resume_matched_deployment_remote.py', 'exec')
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'verify' for t in node.targets):
            compile(ast.literal_eval(node.value), 'real_input_preflight.py', 'exec')
    script = stage / 'resume_deploy_remote.py'
    script.write_text(code, encoding='utf-8', newline='\n')
    remote = upload(script, REMOTE_ROOT + '/tmp/' + NAME + '_resume_deploy.py')
    result = remote_python('import runpy; runpy.run_path(' + repr(remote['path']) + ',run_name="__main__")', timeout=900)
    result['resume_deployer'] = remote
    receipt = ROOT / 'artifacts' / (NAME + '.deployment.json')
    receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'receipt': str(receipt), **result}), flush=True)


if __name__ == '__main__':
    main()
