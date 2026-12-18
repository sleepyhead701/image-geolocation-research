"""Read-only SFTP copy of paired predictions; check server hashes before/after."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tmp/hpc_ssh_deps_20261202'))
import paramiko


def main():
    client=paramiko.SSHClient();client.load_system_host_keys(str(Path.home()/'.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    key=paramiko.Ed25519Key.from_private_key_file(str(Path.home()/'.ssh/id_ed25519'))
    client.connect('hpc.example.invalid',username='binhvp',pkey=key,allow_agent=False,look_for_keys=False,
                   timeout=15,banner_timeout=15,auth_timeout=20)
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'outputs'/('lt_soups_paired_inputs_'+stamp);out.mkdir(parents=True,exist_ok=False)
    root='/datastore/binhvp/DinhThienPhuc'
    prepared=root+'/projects/geoguessr_lt_soups_geolocation_20261201_171212/artifacts/streetclip_visual_split_20261110'
    files={name:prepared+'/'+name for name in ('manifest.csv','labels.json','class_support.csv')}
    for seed in (406,407,408):
        for method,folder in [('baseline',f'{root}/runs/geobench_20261121_143145/ours/seed_{seed}/test'),
                              ('kmeans',f'{root}/runs/lt_soups_tau05_reranker_20261203_155325/seed_{seed}/classifier_tau05_retrained_rerank/test')]:
            for filename in ('predictions.csv','metrics.json'):
                files[f'{method}/seed_{seed}/{filename}']=folder+'/'+filename
    proof={}
    try:
        with client.open_sftp() as sftp:
            for relative,remote in files.items():
                prior=sftp.stat(remote);local=out/relative;local.parent.mkdir(parents=True,exist_ok=True)
                with sftp.open(remote,'rb') as source,local.open('wb') as target:
                    digest=hashlib.sha256()
                    while block:=source.read(1024*1024):target.write(block);digest.update(block)
                after=sftp.stat(remote)
                with sftp.open(remote,'rb') as source:
                    again=hashlib.sha256()
                    while block:=source.read(1024*1024):again.update(block)
                assert prior.st_size==after.st_size==local.stat().st_size and prior.st_mtime==after.st_mtime
                assert digest.hexdigest()==again.hexdigest()
                proof[relative]={'remote':remote,'bytes':prior.st_size,'sha256':digest.hexdigest(),
                                 'remote_mtime':prior.st_mtime,'source_unchanged':True}
    finally:client.close()
    (out/'download_proof.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'directory':str(out),'files':len(proof),'all_sources_unchanged':True}),flush=True)


if __name__=='__main__':main()
