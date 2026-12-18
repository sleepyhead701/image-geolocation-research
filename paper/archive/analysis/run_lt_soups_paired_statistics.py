"""Audit paired input predictions and compute predeclared confidence intervals."""
from datetime import datetime,timedelta,timezone
from html import escape
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geofusion.paired_prediction_statistics import paired_bootstrap,metrics,FIELDS


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    folder=max(ROOT.glob('outputs/lt_soups_paired_inputs_*'))
    proof=json.loads((folder/'download_proof.json').read_text())
    for relative,meta in proof.items():
        assert hashlib.sha256((folder/relative).read_bytes()).hexdigest()==meta['sha256']
    manifest=csv_rows(folder/'manifest.csv')
    assert proof['manifest.csv']['sha256']=='ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
    rows=[r for r in manifest if r['split']=='test'];assert len(rows)==7504
    groups=np.array([r['group_id'] for r in rows])
    assert set(groups).isdisjoint({r['group_id'] for r in manifest if r['split']!='test'})
    labels=json.loads((folder/'labels.json').read_text());ids={name:i for i,name in enumerate(labels)}
    targets=np.array([int(r['label_id']) for r in rows])
    support=csv_rows(folder/'class_support.csv');sizes=np.array([int(r['unique_images']) for r in support])
    pred={};top5={};observed={}
    for method in ('baseline','kmeans'):
        pred[method]=[];top5[method]=[];observed[method]=[]
        for seed in (406,407,408):
            d=folder/method/f'seed_{seed}'
            values=csv_rows(d/'predictions.csv');mapping={r['relative_path']:r for r in values}
            assert len(mapping)==len(values)==len(rows) and set(mapping)=={r['relative_path'] for r in rows}
            choices=[];hits=[]
            for row in rows:
                value=mapping[row['relative_path']];ranked=json.loads(value['top5_labels'])
                assert value['true_label']==row['label'] and ranked[0]==value['predicted_label']
                assert len(ranked)==len(set(ranked))==5 and all(label in ids for label in ranked)
                choices.append(ids[value['predicted_label']]);hits.append(row['label'] in ranked)
            pred[method].append(choices);top5[method].append(hits)
            computed=metrics(targets,np.array(choices),np.array(hits),np.ones(len(rows)),124,
                             np.bincount(targets,minlength=124)>0,sizes)
            expected=json.loads((d/'metrics.json').read_text())
            values_expected=[expected[k] for k in FIELDS[:3]]+[
                expected['cohorts_by_unique_image_count'][g]['macro_f1_supported'] for g in ('1-19','20-99')]
            np.testing.assert_allclose(computed,values_expected,atol=1e-12,rtol=0)
            observed[method].append(dict(zip(FIELDS,computed.tolist())))
    def progress(i,n):print(json.dumps({'stage':'paired_group_bootstrap','completed':i,'total':n}),flush=True)
    result,conditional,hierarchical=paired_bootstrap(targets,groups,np.array(pred['baseline']),np.array(pred['kmeans']),
        np.array(top5['baseline']),np.array(top5['kmeans']),124,sizes,progress=progress)
    result.update({'seeds':[406,407,408],'observed_metrics':observed,'input_directory':str(folder),
        'primary_metric':'macro_f1_supported','test_used_for_training_or_selection':False,
        'method':'Paired class-stratified visual-group percentile bootstrap; shared draws across methods/seeds',
        'conditional_inference':'Test-group sampling uncertainty conditional on these three trained seed pairs',
        'hierarchical_inference':'Sensitivity adding paired seed resampling; only three available seeds',
        'limitations':['Bootstrap positive fractions are not p-values.',
                      'Exact seed sign-flip has only 8 assignments; minimum two-sided p is 0.25.',
                      'Class stratification fixes supported labels; singleton groups cannot estimate unseen within-class variability.',
                      'Secondary metric intervals are nominal and not adjusted for multiplicity.'],
        'sources':['https://aclanthology.org/P18-1128/',
                   'https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html']})
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'outputs'/('lt_soups_paired_statistics_'+stamp);out.mkdir(parents=True,exist_ok=False)
    (out/'paired_statistics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    np.savez_compressed(out/'bootstrap_deltas.npz',conditional=conditional,hierarchical=hierarchical)
    table=''
    for name,m in result['metrics'].items():
        ci=m['conditional_group_bootstrap_95ci_pp'];hi=m['hierarchical_seed_group_bootstrap_95ci_pp']
        table+=f'<tr><td>{escape(name)}</td><td>{m["observed_delta_pp"]:+.3f}</td><td>[{ci[0]:+.3f}, {ci[1]:+.3f}]</td><td>[{hi[0]:+.3f}, {hi[1]:+.3f}]</td><td>{m["exact_two_sided_seed_signflip_p"]:.3f}</td></tr>'
    html='''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kiểm định LT-Soups so với baseline</title><style>
body{font:16px/1.65 "Segoe UI",Arial,sans-serif;max-width:1150px;margin:36px auto;padding:0 24px;color:#203044}table{border-collapse:collapse;width:100%}th,td{border:1px solid #d5dfe7;padding:10px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef4f8}h1{font-size:28px}
</style><h1>Kiểm định ghép cặp: LT-Soups K-Means và baseline</h1>
<p>Phương pháp mới là classifier τ=0,5 + reranker học lại, job 254421. Baseline là Release 64,33%. Cùng 7.504 ảnh, ba seed 406/407/408; không huấn luyện thêm.</p>
<p>10.000 bootstrap, seed 20261207. Lấy mẫu lại nhóm ảnh thị giác trong từng lớp; cùng lượt lấy mẫu cho hai phương pháp và mọi seed. Tính metric riêng từng seed rồi trung bình. Khoảng conditional giữ ba seed cố định; khoảng hierarchical còn lấy mẫu lại ba cặp seed.</p>
<table><tr><th>Metric</th><th>Chênh lệch (điểm %)</th><th>95% CI conditional</th><th>95% CI hierarchical</th><th>p sign-flip theo seed</th></tr>'''+table+'''</table>
<p>Chỉ ba cặp seed nên phép sign-flip có 8 hoán đổi, p hai phía nhỏ nhất là 0,25. Các khoảng bootstrap là chẩn đoán theo dữ liệu và thiết kế lấy mẫu đã mô tả, không chứng minh phương pháp tốt hơn trên mọi dataset. Tỷ lệ bootstrap có chênh lệch dương không phải p-value. Metric chính được xác định trước là Macro-F1; khoảng cho metric phụ chưa điều chỉnh nhiều phép kiểm định.</p>
<p><a href="paired_statistics.json">Số liệu, giả định và kết quả từng seed</a> · <a href="bootstrap_deltas.npz">Phân phối bootstrap</a> · <a href="https://aclanthology.org/P18-1128/">Hướng dẫn kiểm định</a></p></html>'''
    (out/'statistics_report.html').write_text(html,encoding='utf-8')
    print(json.dumps({'output':str(out),'images':result['images'],'groups':result['visual_groups'],
                      'macro_f1':result['metrics']['macro_f1_supported']},ensure_ascii=True))


if __name__=='__main__':main()
