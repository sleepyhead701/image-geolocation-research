from pathlib import Path
import json,subprocess,shlex,io,tarfile,sys,hashlib
folder=Path('analysis/doi_chieu_co_che_20261214')
root='/datastore/binhvp/DinhThienPhuc/runs/'
def fetch(names):
    files=[p for p in names if not (folder/p).exists()]
    if not files:return
    assert all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in files)
    cmd=['ssh','-F','F:/geoguessr/hpc/ssh_config','-o','BatchMode=yes','-o','ConnectTimeout=7','-o','ConnectionAttempts=1','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','uit-hpc','cd '+root+' && tar -czf - -- '+' '.join(map(shlex.quote,files))]
    data=subprocess.run(cmd,stdout=subprocess.PIPE,timeout=115)
    print(len(data.stdout),data.returncode)
    with tarfile.open(fileobj=io.BytesIO(data.stdout),mode='r:gz') as tar:
        for t in tar:
            if not t.isfile() or t.name not in files or t.size>12_000_000:continue
            b=tar.extractfile(t).read()
            f=folder/t.name;f.parent.mkdir(parents=True,exist_ok=True)
            if t.name.endswith('.json'):json.loads(b)
            f.write_bytes(b)
    print("missing",len([p for p in files if not(folder/p).is_file()]))
p2='learned_local_20261214_133200/'
p1='discriminative_local_20261213_154254/'
seeds=[406,407,408]
arms=['E0_baseline','E6_pair_crop','E7_global_context','E8_candidate_embedding','E9_full','E10_selective','E9_uniform_gate_control']
def dataset(d):
    p=p2+d+'/'
    fetch([p+'complete.json',p+'selection_sealed_before_test.json']+[p+f'seed_{s}/{a}/test/predictions.csv' for a in arms for s in seeds]+[p+f'seed_{s}/learned_pair_evidence_cases.json' for s in seeds])
if __name__=='__main__':
    if sys.argv[1]=='geo':
        dataset('geoguessr')
        fetch([p1+f'seed_{s}/pair_evidence_cases.json' for s in seeds]+['candidate_study_20261212_154729/adaptive/seed_'+str(s)+'/handoff/test/scores.npz' for s in seeds])
    elif sys.argv[1]=='osv':dataset('osv')
    elif sys.argv[1]=='pair':fetch(['crop_contribution_20261214_141600/complete.json'])

