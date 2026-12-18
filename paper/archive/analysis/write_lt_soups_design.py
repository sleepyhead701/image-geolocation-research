"""Generate the implementation decisions, train statistics and research report."""
from collections import Counter
import csv
import html
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geobaseline.io import file_sha256,load_json,load_prepared


def main():
    labels,rows,support,summary=load_prepared(ROOT/'artifacts/streetclip_visual_split_20261110')
    counts=Counter(int(r['label_id']) for r in rows if r['split']=='train')
    config=load_json(ROOT/'configs/lt_soups_geolocation.json')
    out=ROOT/'artifacts/lt_soups_geolocation_20261201';out.mkdir(parents=True,exist_ok=True)
    official='6c028fdf249783590c10abe9158975743b56d20b'
    refs=[
        {'name':'LT-Soups v2, Algorithm 1, section 4, Appendix A/D','url':'https://arxiv.org/pdf/2511.10683v2'},
        {'name':'Official trainer, pinned commit','url':f'https://github.com/Masseeh/LT-Soups/blob/{official}/trainer.py'},
        {'name':'Official separate merger (opposite coefficient convention)','url':f'https://github.com/Masseeh/LT-Soups/blob/{official}/merge.py'},
        {'name':'Official LogitAdjustedLoss','url':f'https://github.com/Masseeh/LT-Soups/blob/{official}/utils/losses.py'},
        {'name':'Model Soups, ICML 2022','url':'https://arxiv.org/abs/2203.05482'},
        {'name':'Decoupling Representation and Classifier, ICLR 2020','url':'https://arxiv.org/abs/1910.09217'},
        {'name':'Logit Adjustment, ICLR 2021','url':'https://arxiv.org/abs/2007.07314'},
        {'name':'LoRA, effective weights W0 + alpha/r BA','url':'https://arxiv.org/abs/2106.09685'},
        {'name':'Core-set diversity context (not an implementation of k-center)','url':'https://arxiv.org/abs/1708.00489'},
        {'name':'scikit-learn KMeans implementation','url':'https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html'}]
    decisions=[
        ('Progressive subsampling','Paper Algorithm 1; official sample_balance_factor',
         'N=3 cap 64/256/1024. m_c=min(n_c,cap), using TRAIN counts only. Actual rho=max(m)/min(m).',
         'With min train count=1, the first ratios 1/2/4 give only 124/229/437 images. The chosen caps retain 14.22/34.56/65.08 percent of train.'),
        ('Diversity sampling','New GeoLocation component replacing random subset sampling',
         'Classwise KMeans on unit-normalized 768-D ORIGINAL pretrained StreetCLIP features. Closest real assigned image per cluster. No fitted PCA, no synthetic centroid images.',
         'MiniBatchKMeans for n>2048 and k>256 controls CPU cost; n_init=3, max_iter=100. Empty clusters use farthest remaining real-image fill, logged individually.'),
        ('Two members per cap','Paper M=2; official branch average',
         'Two distinct deterministic clustering seeds per cap, without replacement, shared across experiment seeds 406/407/408. Six member models per soup, 18 in total.',
         'This is diversity-aware resampling, not bootstrap-with-replacement. Official sample_loader also selects without replacement and receives the same iteration seed for both branches; this implementation intentionally separates branch seeds.'),
        ('Independent initialization','Common pretrained theta0; current baseline warm-up; LT-Soups Appendix A PEFT compatibility',
         'Every member loads pinned original StreetCLIP e3561ba2ad9b. Same seeded random cosine-head anchor within one experiment seed. Warm-up head uses only that member subset for 100 epochs, then LoRA for 6 epochs.',
         'No released GeoGuessr adapters or already-trained baseline head initialize the new members. Text-prompt initialization of the paper is replaced by subset-only cosine warm-up. Appendix A already tests LoRA-before-merge and reports little benefit on TinyImageNet-LT; LoRA plus soups alone is not a new contribution.'),
        ('EMA','Official get_ema_avg_fn(0.99), fast_adapt',
         'First successful optimizer step is copied. Later shadow=.99*old+.01*new; trainable A/B and classifier parameters only. Validation selects an EMA checkpoint by Macro-F1 then Top-1.',
         'The printed paper formula places .99 on current weights; follow the official PyTorch implementation. In PEFT, EMA is in A/B parameter space; it is not asserted to equal EMA of the full effective W matrices.'),
        ('Recursive averaging','Paper Algorithm 1; trainer.py and merge.py compared',
         'First form full effective deltas alpha/r*B@A for each member; uniformly average two members per cap; recursively combine increasing caps, starting from the pretrained anchor.',
         'old_weight in {.3,.7} means S=old_weight*S+(1-old_weight)*W_new. Official trainer merge_lm is 1-old_weight; separate merge.py uses the paper convention. Choose only on validation, before classifier re-training.'),
        ('Exact compact storage','Algebraic consequence of frozen baseline backbone',
         'Unmodified pretrained tensors are identical in every member. Store only dense Q/V deltas and reconstruct W0+delta. No SVD or rank truncation, no averaged A/B products.',
         'This is exactly full-weight averaging on the changed matrices. The final encoder contains ordinary dense linear layers and has no ensemble or LoRA branches at inference.'),
        ('Classifier re-training','Paper stage 2 and cRT literature',
         'Freeze the entire merged encoder. Fit cosine head on all 34997 original train images, 100 epochs, EMA .99, LA tau=1.',
         'Merged head initializes cRT. Keep baseline lr=.001, wd=.0001, scale25. Backbone remains frozen; full train priors are recomputed for this stage.'),
        ('Logit Adjustment','Official LogitAdjustedLoss',
         'CE(logits + tau*log(n_c/sum(n)), y), tau=1 for subset warm-up, LoRA and global cRT. Subset-specific counts for subset stages; full-train counts for cRT.',
         'The current released baseline uses tau=.5. This global loss change is explicit. The existing local reranker keeps tau=.5 and its entire 60-epoch configuration. Inference uses raw logits without another prior correction.'),
        ('Baseline protocol','Current Release v1 and existing metric/reranker functions',
         '124 outputs; fixed split 34997/7495/7504; original-frame UI masking; global672x294; 4 crops336, fraction.65; candidate-classwise log-mean-exp; seeds406/407/408.',
         'Macro-F1 on 111 supported test labels primary; Top-1 secondary; Top-5 and both rare-group F1 from full confusion matrices. The new soup generates its own global Top-5; reranking preserves that set.'),
        ('Selection and reporting','Validation-only model selection; stricter test sealing',
         'Seal member EMA epochs, merge coefficient, cRT head, local head and local lambda for ALL three seeds before test evaluation. Report mean and sample SD, five metrics, deltas against the released baseline.',
         'Also report baseline-global and soup-global to separate global changes from reranking. No test-based choice of cap, seed, lambda or epochs.'),
        ('Budget and ablations','Current single-MIG execution policy',
         'One H200 MIG35, four CPUs, 16GB host RAM. One new sequential job afterok:234058. CLAHE and other users jobs are untouched. Cache full float32 global/crops once per soup.',
         'Fine-tune lr1e-4, effective batch32, micro8, six epochs preserve baseline settings. Warmup/cosine step schedule follows official code (20-step minimum, whereas Appendix D says100). Random sampling is implemented as a matched future control; it is not silently included in the primary experiment.')]
    stat={'classes':len(labels),'train_images':sum(counts.values()),'min_train':min(counts.values()),
        'max_train':max(counts.values()),'imbalance_ratio':max(counts.values())/min(counts.values()),
        'singleton_classes':sum(n==1 for n in counts.values()),
        'head_classes_over100':sum(n>100 for n in counts.values()),
        'caps':[{'cap':cap,'images':sum(min(cap,n) for n in counts.values()),
                 'fraction':sum(min(cap,n) for n in counts.values())/sum(counts.values()),
                 'classes':len(counts),'actual_imbalance_ratio':min(cap,max(counts.values()))/min(counts.values())}
                for cap in config['caps']]}
    source=ROOT/'research/lt_soups_official_20261201'
    record={'official_commit':official,'paper_sha256':file_sha256(ROOT/'research/LT-Soups_2511.10683v2.pdf'),
        'official_files_sha256':{name:file_sha256(source/name) for name in ('trainer.py','merge.py','utils/losses.py',
                'utils/config.py','scripts/run_lt_soups.sh')},'config':config,'train_statistics':stat,
        'references':refs,'decisions':[dict(zip(('component','source','implementation','adaptation'),r)) for r in decisions],
        'baseline_modified':False,'training_results_available':False}
    audit_path=out/'sampling_audit.json'
    dependency_receipt=ROOT/'artifacts/lt_soups_hpc_dependencies_20261201.json'
    if dependency_receipt.exists():record['hpc_isolated_dependencies']=load_json(dependency_receipt)
    coverage_html=''
    if audit_path.exists():
        audit=load_json(audit_path)
        record['sampling_audit']=audit
        coverage_rows=''.join(f'<tr><td>{r["cap"]}</td><td>{r["kmeans_mean_nearest_cosine_distance"]:.6f}</td><td>{r["random_mean_nearest_cosine_distance"]:.6f}</td></tr>' for r in audit['by_cap'])
        coverage_html=f'<h2>Audit độ phủ trên train</h2><p>Khoảng cách cosine trung bình từ mỗi ảnh train tới ảnh đại diện gần nhất cùng lớp, trung bình hai lượt. Giá trị nhỏ hơn thể hiện độ phủ embedding tốt hơn. Đây là chỉ số hình học trên train, không phải Accuracy hay F1.</p><table><tr><th>Cap</th><th>K-Means</th><th>Random cùng ngân sách</th></tr>{coverage_rows}</table><p>Đã chuẩn bị ID và config Random tương ứng; chưa nộp huấn luyện đối chứng Random.</p>'
    (out/'implementation_decisions.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (out/'train_distribution.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['label_id','label','train',*[f'cap_{c}' for c in config['caps']]])
        writer.writerows([i,label,counts[i],*[min(c,counts[i]) for c in config['caps']]] for i,label in enumerate(labels))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ordered=np.array(sorted(counts.values(),reverse=True))
    figure,axis=plt.subplots(figsize=(10,4.5),layout='constrained')
    axis.semilogy(np.arange(1,125),ordered,color='#173e57',linewidth=2.6,label='Full train (34,997 images)')
    for cap,color in zip(config['caps'],('#16858b','#cf8b27','#b44755')):
        axis.semilogy(np.arange(1,125),np.minimum(ordered,cap),color=color,linewidth=1.6,
                      label=f'Cap {cap}: {sum(np.minimum(ordered,cap)):,} images')
    axis.set(xlabel='Class rank by training support',ylabel='Training images per class (log scale)',
             xlim=(1,124),ylim=(.8,12000),title='GeoGuessr train distribution and progressive caps')
    axis.grid(alpha=.18,which='both');axis.legend(frameon=False)
    figure.savefig(out/'train_distribution.png',dpi=160);plt.close(figure)
    budget=''.join(f'<tr><td>{x["cap"]}</td><td>{x["images"]:,}</td><td>{100*x["fraction"]:.2f}%</td><td>124</td></tr>' for x in stat['caps'])
    table=''.join('<tr>'+''.join('<td>'+html.escape(cell)+'</td>' for cell in row)+'</tr>' for row in decisions)
    links=''.join(f'<li><a href="{r["url"]}">{html.escape(r["name"])}</a></li>' for r in refs)
    body=f'''<!doctype html><html lang="vi"><meta charset="utf-8"><title>StreetCLIP LoRA LT-Soups cho GeoLocation</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#183040;max-width:1200px;margin:40px auto;padding:0 24px}}h1,h2{{color:#123c55}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{text-align:left;vertical-align:top;border:1px solid #c9d7e0;padding:12px}}th{{background:#e8f1f6}}code,pre{{background:#eef3f6;padding:4px}}li{{margin:8px 0}}.note{{border-left:4px solid #167b90;padding:12px 18px;background:#f0f7f9}}</style>
<h1>StreetCLIP LoRA LT-Soups cho phân loại quốc gia</h1>
<p>Thiết kế và quyết định triển khai ngày 01/12/2026. Đây là biến thể LT-Soups dùng LoRA và K-Means cho GeoGuessr, chưa có kết quả huấn luyện mới. Source và checkpoint baseline được giữ nguyên.</p>
<p class="note">CLAHE 234058 tiếp tục chờ như hiện tại. Job LT-Soups mới phụ thuộc <code>afterok:234058</code>, dùng một MIG35 và chạy tuần tự ba seed 406/407/408; không can thiệp job của người khác.</p>
<h2>Phân phối train và ba mức subsampling</h2><p>Train có 34.997 ảnh thuộc 124 lớp; nhỏ nhất {stat['min_train']}, lớn nhất {stat['max_train']:,} ảnh/lớp, IR={stat['imbalance_ratio']:,.0f}. Có {stat['singleton_classes']} lớp chỉ có một ảnh train. Mọi cap được tính từ train; validation và test giữ nguyên.</p>
<figure><img src="train_distribution.png" style="width:100%;height:auto" alt="Train distribution and the three progressive caps"></figure>
<table><tr><th>Cap ảnh mỗi lớp</th><th>Ảnh mỗi subset</th><th>Tỷ lệ train</th><th>Lớp được giữ</th></tr>{budget}</table>
<p>Mỗi cap có hai tập đại diện được tạo bằng seed K-Means khác nhau, mỗi tập không lặp ảnh. Mỗi seed thực nghiệm huấn luyện sáu member độc lập, tạo một soup cuối; tổng cộng 18 member và ba soup. Không trộn trọng số giữa ba seed báo cáo.</p>
{coverage_html}<h2>Luồng xử lý</h2><pre>Pretrained StreetCLIP -> train-only embeddings -> classwise K-Means (3 caps x 2 draws)
 -> independent subset head warmup + LoRA + EMA -> merge each BA into W0
 -> mean 2 members/cap -> recursive averaging -> validation selects retention
 -> freeze merged encoder -> classifier retraining on full train
 -> baseline candidate reranker -> seal all 3 seeds -> final held-out test</pre>
<h2>Đối chiếu paper, official code và điều chỉnh</h2><p>Official source được pin tại commit <code>{official}</code>. Các hàng dưới đây phân biệt rõ kế thừa và điều chỉnh; các chi tiết quan sát trong code không được gán thành công thức của paper.</p>
<table><tr><th>Thành phần</th><th>Nguồn</th><th>Triển khai</th><th>Điều chỉnh hoặc khác biệt</th></tr>{table}</table>
<h2>Đánh giá và giới hạn suy luận</h2><p>Báo cáo Top-1, Top-5, Macro-F1 supported, F1 nhóm 1-19 và F1 nhóm 20-99, theo đúng cohort gốc của baseline. Mean và sample SD được tính trên ba seed. Các điểm số của phương pháp mới chưa có; không suy luận cải thiện hay đóng góp riêng của K-Means trước khi có kết quả và đối chứng Random cùng ngân sách.</p>
<p>Phụ lục A của LT-Soups đã thử LoRA rồi merge vào backbone trước khi hợp nhất, nhưng kết quả trên TinyImageNet-LT gần như ngang LoRA end-to-end. Do đó, hướng cần kiểm chứng ở đây là lựa chọn ảnh theo đa dạng cảnh quan và hiệu quả trên GeoLocation; không nhận LoRA kết hợp LT-Soups là một đóng góp mới tự thân.</p>
<p>Pipeline giữ checkpoint optimizer/EMA ở ranh giới optimizer step và ghi checkpoint qua tệp tạm rồi atomic replace. Các ma trận Q/V hiệu dụng được lưu ở float32; tính tương đương merge được kiểm thử trên CLIP vision nhỏ thực tế. Khi job được cấp GPU, mỗi member kiểm tra preprocessing/cache, delta ban đầu bằng zero và gradient LoRA trước khi train.</p>
<h2>Tệp và cách chạy</h2><ul><li>Config: <code>configs/lt_soups_geolocation.json</code></li><li>Train: <code>python -m geofusion.lt_soups_suite --help</code></li><li>Inference: <code>python -m geofusion.lt_soups_predict --checkpoint inference.pt --models-root MODEL_DIR --image IMAGE</code></li><li>Subset IDs và class budgets nằm cạnh báo cáo, trong thư mục <code>subsets</code>.</li><li>Toàn bộ quyết định và checksum có trong <code>implementation_decisions.json</code>.</li></ul>
<p>HPC dùng dependency sidecar riêng <code>envs/lt_soups_deps_20261201</code> với scikit-learn1.8.0, scipy1.16.3, joblib1.5.2 và threadpoolctl3.6.0. Chỉ job LT-Soups thêm thư mục này vào PYTHONPATH; môi trường Python baseline không được cài đè hoặc nâng cấp.</p>
<h2>Tài liệu đã đối chiếu</h2><ul>{links}</ul></html>'''
    (out/'research_and_implementation.html').write_text(body,encoding='utf-8')
    print(json.dumps({'output':str(out),'statistics':stat},ensure_ascii=False))


if __name__=='__main__':main()
