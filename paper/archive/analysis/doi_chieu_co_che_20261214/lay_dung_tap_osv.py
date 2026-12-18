from lien_ket_du_lieu import *
import gzip,csv
clahe='fulltrain_clahe_v2_pair_20261213_003250/'
nat='osv_native_repair_20261120_212429/'
ext='external_osv5m_eval_repaired_20261119_214913/'
osvd='osv100k_data_repair_20261120_212429/'
def select(args,to):
    p=folder/to
    if p.is_file():return
    cmd=['ssh','-F','F:/geoguessr/hpc/ssh_config','-o','BatchMode=yes','-o','ConnectTimeout=7','-o','ConnectionAttempts=1','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','uit-hpc','cd '+root+' && '+args+' | gzip -1c']
    proc=subprocess.run(cmd,stdout=subprocess.PIPE,check=True,timeout=105)
    data=gzip.decompress(proc.stdout); assert len(data)>30000
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    print(to,len(data),flush=True)
if __name__=='__main__':
    fetch([clahe+x+'/complete.json' for x in ['clahe','uniform_clahe']]+[osvd+'country_counts.csv',osvd+'complete.json',p2+'osv/selection_sealed_before_test.json']+[p2+'geoguessr/seed_'+str(x)+'/E10_selective/test_mask_summary.json' for x in seeds])
    fs=[nat+f'seed_{s}/test/{v}/predictions.csv' for s in seeds for v in ['global','rerank']]
    fetch(fs)
    select("cut -d, -f2,5,6,8,12 "+osvd+"test.csv",osvd+"dimensions_sequence.csv")
    for s in seeds:
        for v in ['global','rerank']:
            old=ext+f'seed_{s}/external_{v}/predictions.csv'
            select("awk -F, 'NR==FNR {ids[$1]=1;next} ($1 in ids)' "+fs[0]+" "+old,ext+f'seed_{s}/external_{v}/osv10k.csv')
