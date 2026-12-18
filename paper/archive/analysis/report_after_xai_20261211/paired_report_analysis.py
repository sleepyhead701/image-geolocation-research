"""Post-hoc paired uncertainty analysis using already saved predictions."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from geofusion.paired_prediction_statistics import paired_bootstrap


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    labels=json.loads((ROOT/'artifacts/streetclip_visual_split_20261110/labels.json').read_text(encoding='utf-8'))
    ids={label:i for i,label in enumerate(labels)}
    records=[r for r in csv_rows(ROOT/'artifacts/streetclip_visual_split_20261110/manifest.csv') if r['split']=='test']
    truth=np.array([int(r['label_id']) for r in records]);groups=np.array([r['group_id'] for r in records])
    sizes=np.array([int(r['unique_images']) for r in csv_rows(ROOT/'artifacts/streetclip_visual_split_20261110/class_support.csv')])
    index=json.loads((OUT/'paired_inputs_index.json').read_text(encoding='utf-8'))
    arrays={}
    for name,item in index.items():
        rows=csv_rows(OUT/'paired_inputs'/item['predictions']);mapping={r['relative_path']:r for r in rows}
        assert len(mapping)==len(rows)==len(records)
        predictions=[];hits=[]
        for row in records:
            pred=mapping[row['relative_path']];top=json.loads(pred['top5_labels'])
            assert pred['true_label']==row['label'] and top[0]==pred['predicted_label']
            predictions.append(ids[pred['predicted_label']]);hits.append(row['label'] in top)
        arrays[name]=(np.array(predictions),np.array(hits))
    comparisons=[('full_train_vs_release','baseline','full_train',[406,407,408],10000),
                 ('full_train_vs_kmeans','kmeans','full_train',[406,407,408],10000),
                 ('cues_vs_release_seed406','baseline','geographic_cues',[406],5000)]
    result={'computed_at_utc':datetime.now(timezone.utc).isoformat(),
        'method':'Paired class-stratified visual-group percentile bootstrap; fixed 111 supported labels; shared draws across methods and seeds',
        'post_hoc_analysis_for_report':True,'new_training_or_inference':False,
        'limitations':['Intervals are conditional on this development test and available trained seeds.',
                       'Only three seed pairs for full-train, one for cue supervision.',
                       'Singleton groups do not estimate unseen within-class variability.',
                       'No multiplicity adjustment; bootstrap positive fractions are not p-values.'],
        'comparisons':{}}
    for key,old,new,seeds,reps in comparisons:
        def arr(method,part):return np.stack([arrays[f'{method}/{seed}'][part] for seed in seeds])
        value,conditional,hierarchical=paired_bootstrap(truth,groups,arr(old,0),arr(new,0),arr(old,1),arr(new,1),
             124,sizes,replicates=reps,seed=20261211)
        value['seeds']=seeds
        result['comparisons'][key]=value
        np.savez_compressed(OUT/(key+'_bootstrap.npz'),conditional=conditional,hierarchical=hierarchical)
        (OUT/'new_paired_statistics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'comparison':key,'macro_f1':value['metrics']['macro_f1_supported']}),flush=True)


if __name__=='__main__':
    main()
