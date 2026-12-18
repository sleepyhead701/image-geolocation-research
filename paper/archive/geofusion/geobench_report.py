"""Build an evidence-linked, self-contained report only after every run succeeds."""
from __future__ import annotations
import argparse
import base64
import csv
from datetime import datetime,timezone
import hashlib
import html
import io
import json
import math
from pathlib import Path
from statistics import mean,stdev
import textwrap

MANIFEST='ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
FIELDS=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')
FIELD_NAMES=('Top 1','Top 5','Macro F1','F1 nhóm 1–19','F1 nhóm 20–99')
NAMES={'qwen2':'Qwen3-VL-2B','qwen4':'Qwen3-VL-4B','qwen8':'Qwen3-VL-8B',
 'llava_mistral':'LLaVA-NeXT Mistral-7B','llava_vicuna':'LLaVA-NeXT Vicuna-7B',
 'llava_llama3':'LLaVA-NeXT Llama3-8B','internvl1':'InternVL2.5-1B',
 'internvl4':'InternVL2.5-4B','internvl8':'InternVL2.5-8B',
 'globe':'GLOBE Qwen2.5-VL-7B country prompt','gaea':'GAEA-7B country prompt',
 'geoclip':'GeoCLIP với adapter quốc gia','plonk':'PLONK OSV với adapter quốc gia',
 'streetclip':'StreetCLIP zero-shot quốc gia','siglip2':'SigLIP 2-B NaFlex với classifier',
 'dinov2':'DINOv2-B/14 với classifier','ours':'StreetCLIP LoRA 672 cosine LA và rerank'}


def load(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)


def validate_metrics(m):
    if (m.get('manifest_sha256')!=MANIFEST or m['samples']!=7504
        or m['num_output_labels']!=124 or m['evaluated_labels']!=111):
        raise ValueError('A benchmark uses a different dataset, split, or label coverage')
    if m.get('partial_evaluation') or m.get('smoke_run'):raise ValueError('Partial/smoke result is not a benchmark')
    values={k:m[k] for k in FIELDS[:3]}
    for group,n in (('1-19',36),('20-99',269)):
        cohort=m['cohorts_by_unique_image_count'][group]
        if cohort['samples']!=n:raise ValueError('Rarity cohort definition differs')
        values['macro_f1_'+group]=cohort['macro_f1_supported']
    if not all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1 for v in values.values()):
        raise ValueError('Invalid or missing benchmark metric')
    return values


def aggregate_metrics(metrics):
    values=[validate_metrics(m) for m in metrics]
    if len(values) not in (1,3):raise ValueError('Expected one deterministic evaluation or three independent training seeds')
    return {field:{'mean':mean(v[field] for v in values),
                   'std':stdev(v[field] for v in values) if len(values)==3 else None}
            for field in FIELDS}


def collect(campaign):
    root=Path(campaign['authorized_root']).resolve();records=[];missing=[];evidence=[]
    for entry in campaign['entries']:
        directory=Path(entry['output']).resolve()
        if not directory.is_relative_to(root):raise ValueError('Result path leaves authorized root')
        metrics=[];seed_dirs=[]
        try:
            if entry['key']=='ours':
                for seed in (406,407,408):
                    sd=directory/f'seed_{seed}';complete=load(sd/'complete.json')
                    if complete['plan']['seed']!=seed or not complete['metrics'].get('retrained'):
                        raise ValueError('Fresh-training provenance differs')
                    if sha(sd/'inference.pt')!=complete['inference_sha256']:
                        raise ValueError('Inference checkpoint changed')
                    metrics.append(load(sd/'test/metrics.json'));seed_dirs.append(sd/'test')
                    evidence.append({'path':str(sd/'test/metrics.json'),'sha256':sha(sd/'test/metrics.json')})
                    evidence.append({'path':str(sd/'complete.json'),'sha256':sha(sd/'complete.json')})
                    evidence.append({'path':str(sd/'inference.pt'),'sha256':sha(sd/'inference.pt')})
            elif entry['kind']=='foundation_supervised':
                complete=load(directory/'complete.json');metrics=complete['results']
                if len(metrics)!=3:raise ValueError('Missing a supervised training seed')
                seed_dirs=[directory/complete['chosen_head']/f'seed_{s}'/'test' for s in (406,407,408)]
            else:
                load(directory/'complete.json')
                metrics=[load(directory/'metrics.json')];seed_dirs=[directory]
                if entry['key']=='gaea':
                    proof=load(directory/'adapter_loading_proof.json')
                    if proof['released_tensor_count']!=392 or proof['loaded_tensor_count']!=392 or not proof['all_values_verified_after_loading']:
                        raise ValueError('GAEA adapter was not completely verified')
            if len(metrics)==3 and sorted(m.get('seed',-1) for m in metrics)!=[406,407,408]:
                raise ValueError('Missing, duplicated or substituted training seeds')
            stats=aggregate_metrics(metrics)
            # Verify on-disk per-class scores independently where available.
            per_class=[]
            for sd,m in zip(seed_dirs,metrics):
                with (sd/'per_class.csv').open(encoding='utf8',newline='') as f:pc=list(csv.DictReader(f))
                valid=[float(r['f1']) for r in pc if r['f1'] not in ('','None')]
                if len(valid)!=111 or not all(math.isfinite(v) for v in valid) or abs(mean(valid)-m['macro_f1_supported'])>1e-10:
                    raise ValueError('Per-class F1 does not reproduce reported Macro-F1')
                per_class.append(pc)
            # The three independent training jobs each commit seed_N/complete;
            # they do not create an aggregate ours/complete.json marker.
            if entry['key']!='ours':
                evidence.append({'path':str(directory/'complete.json'),'sha256':sha(directory/'complete.json')})
            records.append({'key':entry['key'],'name':NAMES[entry['key']],
                'kind':entry['kind'],'runs':len(metrics),'stats':stats,'metrics':metrics,
                'output':str(directory),'per_class':per_class})
        except FileNotFoundError as e:
            missing.append({'model':entry['key'],'missing':str(e.filename)})
    if missing:raise FileNotFoundError(json.dumps(missing,ensure_ascii=False))
    if len(records)!=17 or len({r['key'] for r in records})!=17:
        raise ValueError('The complete campaign requires the selected method and 16 benchmark baselines')
    return records,evidence


def figure_svg(fig):
    stream=io.StringIO();fig.savefig(stream,format='svg',bbox_inches='tight')
    text=stream.getvalue();return text[text.index('<svg'):]


def pipeline_figure(output):
    """Architecture diagram; the central encoder is shared by all five views."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(10,8.2));ax.set_xlim(0,10);ax.set_ylim(0,8.5);ax.axis('off')
    def box(x,y,w,h,text):
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='#ffffff',edgecolor='#345e7a',linewidth=1.4))
        ax.text(x,y,text,ha='center',va='center',fontsize=13,linespacing=1.4)
    def arrow(start,end):
        ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','lw':1.35,'color':'#345e7a',
            'shrinkA':3,'shrinkB':3})
    box(5,7.95,4,.65,'Ảnh RGB đã sửa EXIF và che giao diện')
    box(2.25,6.65,4,1,'Toàn ảnh giữ tỷ lệ\nCanvas 672 × 294')
    box(7.75,6.65,4,1,'Bốn crop góc, mỗi cạnh bằng 65% gốc\nCanvas 336 × 336 cho từng crop')
    arrow((4,7.625),(2.25,7.15));arrow((6,7.625),(7.75,7.15))
    box(5,5.05,7.5,1,'Một encoder StreetCLIP với LoRA dùng chung\nMỗi view → embedding 768 chiều chuẩn hóa L2')
    arrow((2.25,6.15),(3.0,5.55));arrow((7.75,6.15),(7.0,5.55))
    box(2.25,3.4,4,1.25,'Cosine head toàn ảnh\n124 logit z\nChọn tập C gồm Top 5 của z')
    box(7.75,3.4,4,1.25,'Cosine head cục bộ\nBốn vector logit cho 124 lớp\nLog-mean-exp theo lớp → l')
    arrow((3,4.55),(2.25,4.025));arrow((7,4.55),(7.75,4.025))
    box(5,1.7,7.5,1,'Chỉ với c thuộc C: điểm mới = z_c + lambda × l_c\nLambda và checkpoint được chọn bằng validation')
    arrow((2.25,2.775),(3.0,2.2));arrow((7.75,2.775),(7.0,2.2))
    box(5,.45,5.5,.6,'Xếp lại năm ứng viên, trả Top 1 và Top 5')
    arrow((5,1.2),(5,.75))
    fig.tight_layout(pad=.35)
    fig.savefig(output/'pipeline.png',dpi=180,bbox_inches='tight')
    svg=figure_svg(fig);(output/'pipeline.svg').write_text(svg,encoding='utf8');plt.close(fig)
    return svg


def plots(records,support,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'svg.fonttype':'none'})
    ordered=sorted(records,key=lambda r:r['stats']['macro_f1_supported']['mean'])
    labels=['\n'.join(textwrap.wrap(r['name'].replace(' với adapter quốc gia','').replace(' country prompt',''),26)) for r in ordered]
    y=np.arange(len(ordered));fig,ax=plt.subplots(figsize=(7.0,8.2))
    for shift,field,title,color in ((-.19,'top1_accuracy','Top 1','#8ba4b5'),(.19,'macro_f1_supported','Macro F1','#345e7a')):
        ax.barh(y+shift,[100*r['stats'][field]['mean'] for r in ordered],height=.36,color=color,label=title,
                xerr=[100*(r['stats'][field]['std'] or 0) for r in ordered],capsize=1.5)
    ax.set_xlim(0,100);ax.set_xlabel('%');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.set_yticks(y,labels);ax.legend(loc='lower right')
    for label,r in zip(ax.get_yticklabels(),ordered):
        if r['key']=='ours':label.set_color('#aa482f');label.set_weight('bold')
    fig.tight_layout();fig.savefig(output/'benchmark.png',dpi=180,bbox_inches='tight');a=figure_svg(fig);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.0,8.2))
    for shift,field,label,color in ((-.19,'macro_f1_1-19','Nhóm 1–19','#917b42'),(.19,'macro_f1_20-99','Nhóm 20–99','#345e7a')):
        ax.barh(y+shift,[100*r['stats'][field]['mean'] for r in ordered],height=.36,label=label,color=color)
    ax.set_yticks(y,labels);ax.set_xlim(0,100);ax.set_xlabel('Macro F1 (%)');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.legend()
    fig.tight_layout();fig.savefig(output/'rare_classes.png',dpi=180,bbox_inches='tight');b=figure_svg(fig);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.0,3.5))
    counts=sorted((int(r['unique_images']) for r in support),reverse=True)
    ax.bar(range(1,125),counts,color='#345e7a');ax.set_yscale('log')
    ax.set_xlabel('Thứ hạng lớp theo số ảnh');ax.set_ylabel('Số ảnh duy nhất ở mỗi lớp');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(output/'class_distribution.png',dpi=180,bbox_inches='tight');c=figure_svg(fig);plt.close(fig)
    for name,value in [('benchmark',a),('rare_classes',b),('class_distribution',c)]:
        (output/(name+'.svg')).write_text(value,encoding='utf8')
    return a,b,c


def result_table(records):
    def number(stat):
        value=f'{100*stat["mean"]:.2f}'
        return (value+(f' ± {100*stat["std"]:.2f}' if stat['std'] is not None else '')).replace('.',',')
    rows=[]
    regimes={'ours':'Có giám sát','foundation_supervised':'Encoder cố định và head có giám sát',
             'zero_shot':'Không fine-tune trên train đợt này','gps_adapter':'GPS chuyển sang quốc gia'}
    for r in sorted(records,key=lambda r:(r['key']!='ours',-r['stats']['macro_f1_supported']['mean'])):
        rows.append('<tr'+(' class="ours"' if r['key']=='ours' else '')+'><td>'+html.escape(r['name'])+
            '<small>'+regimes.get(r['kind'],r['kind'])+f'; {r["runs"]} lượt</small></td>'+
            ''.join('<td>'+number(r['stats'][field])+'</td>' for field in FIELDS)+'</tr>')
    return '<table><thead><tr><th>Phương pháp</th>'+''.join('<th>'+n+'</th>' for n in FIELD_NAMES)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table>'


def qualitative_cases(own,campaign,support,output):
    from PIL import Image,ImageOps
    from geobaseline.preprocessing import mask_interface
    root=Path(campaign['authorized_root'])
    with (Path(own['output'])/'seed_406/test/predictions.csv').open(encoding='utf8',newline='') as f:
        predictions=sorted(csv.DictReader(f),key=lambda r:r['relative_path'])
    counts={r['label']:int(r['unique_images']) for r in support}
    groups=[('Lớp 1–19 dự đoán đúng',lambda n,ok,hit:n<=19 and ok),
            ('Lớp 1–19 sai Top 1 nhưng có trong Top 5',lambda n,ok,hit:n<=19 and not ok and hit),
            ('Lớp 1–19 ngoài Top 5',lambda n,ok,hit:n<=19 and not hit),
            ('Lớp 20–99 dự đoán đúng',lambda n,ok,hit:20<=n<=99 and ok),
            ('Lớp nhiều ảnh sai Top 1 nhưng có trong Top 5',lambda n,ok,hit:n>=100 and not ok and hit),
            ('Lớp nhiều ảnh ngoài Top 5',lambda n,ok,hit:n>=100 and not hit)]
    used=set();chosen=[];html_parts=[]
    for title,condition in groups:
        matches=[r for r in predictions if r['relative_path'] not in used and condition(counts[r['true_label']],
            r['predicted_label']==r['true_label'],r['true_label'] in json.loads(r['top5_labels']))]
        if not matches:continue
        record=matches[0];used.add(record['relative_path'])
        path=(root/'data/compressed_dataset'/record['relative_path']).resolve()
        if not path.is_relative_to((root/'data/compressed_dataset').resolve()):raise ValueError('Unsafe qualitative image path')
        with Image.open(path) as raw:
            image=mask_interface(ImageOps.exif_transpose(raw).convert('RGB'))
            image.thumbnail((1008,450),Image.Resampling.BICUBIC)
        filename=f'case_{len(chosen)+1}.png';image.save(output/filename)
        encoded=base64.b64encode((output/filename).read_bytes()).decode()
        caption=(title+'. Nhãn thật: '+record['true_label']+'. Top 1: '+record['predicted_label']+
                 '. Top 5: '+', '.join(json.loads(record['top5_labels']))+'.')
        html_parts.append('<figure><img style="max-width:100%;height:auto" alt="Ví dụ dự đoán" src="data:image/png;base64,'+
                          encoded+'"><figcaption>'+html.escape(caption)+'</figcaption></figure>')
        chosen.append({'category':title,**record,'figure':filename,'raw_image_sha256':sha(path)})
    atomic(output/'qualitative_cases.json',{'seed':406,
        'selection':'First relative path in each predeclared correctness/rarity category; no confidence sorting',
        'cases':chosen})
    return '<h3>6.4 Ví dụ dự đoán trên test</h3><p>Các ví dụ dùng seed 406 đã định trước, chọn theo thứ tự đường dẫn trong từng nhóm đúng/sai và số ảnh của lớp. Không chỉ chọn ảnh dự đoán đúng hoặc có điểm cao. Hình đã che giao diện; đây là minh họa đầu ra phân loại, không phải bản đồ attribution XAI.</p>'+''.join(html_parts)


def diagnostics_table(records):
    rows=[]
    for r in records:
        m=r['metrics'][0]
        if 'invalid_schema_samples' not in m:continue
        secondary=load(Path(r['output'])/'paper_normalization_sensitivity.json')
        if secondary['samples']!=7504 or secondary['top5_accuracy']!=m['top5_accuracy']:
            raise ValueError('Parser sensitivity changed sample coverage or Top-5 membership')
        delta=100*(secondary['top1_accuracy']-m['top1_accuracy'])
        rows.append('<tr><td>'+html.escape(r['name'])+'</td><td>'+str(m['invalid_schema_samples'])+
            f' ({100*m["invalid_schema_samples"]/7504:.2f}%)</td><td>'+str(m['invalid_country_names'])+
            '</td><td>'+str(m['duplicate_names'])+f'</td><td>{delta:+.2f}</td></tr>')
    return ('<h3>6.5 Chẩn đoán đầu ra của các VLM</h3><table><thead><tr><th>Mô hình</th><th>Ảnh lỗi schema</th>'+
        '<th>Tên không hợp lệ</th><th>Tên lặp</th><th>Đổi Top 1 khi lọc tên sai</th></tr></thead><tbody>'+''.join(rows)+
        '</tbody></table><p>Cột cuối tính theo điểm phần trăm. Tên không hợp lệ và tên lặp là số mục đầu ra, không phải số ảnh. '
        'Biến thể lọc dùng cùng câu trả lời đã lưu, không hỏi lại mô hình và không sửa tên theo ground truth.</p>')


def comparative_summary(records):
    own=next(r for r in records if r['key']=='ours');others=[r for r in records if r['key']!='ours']
    parts=[]
    for field,title in zip(FIELDS,FIELD_NAMES):
        baseline=max(others,key=lambda r:(r['stats'][field]['mean'],r['name']))
        a=100*own['stats'][field]['mean'];b=100*baseline['stats'][field]['mean'];delta=a-b
        rank=1+sum(r['stats'][field]['mean']>own['stats'][field]['mean']+1e-12 for r in records)
        relation='cao hơn' if delta>=.005 else 'thấp hơn' if delta<=-.005 else 'bằng ở mức làm tròn với'
        change=(' '+f'{abs(delta):.2f}'.replace('.',',')+' điểm phần trăm' if abs(delta)>=.005 else '')
        text=(title+': phương pháp chính đạt '+f'{a:.2f}'.replace('.',',')+f'%, xếp hạng {rank} trong 17 cấu hình; '+
              relation+' đối chứng cao nhất '+baseline['name']+' ('+f'{b:.2f}'.replace('.',',')+'%)'+change+'.')
        parts.append('<li>'+html.escape(text)+'</li>')
    return ('<h3>6.1 Đối chiếu định lượng với các đối chứng</h3><ul>'+''.join(parts)+
        '</ul><p>Đây là thứ hạng trên đúng tập test và giao diện tác vụ trong bảng, không phải thứ hạng toàn bộ lĩnh vực. '
        'Độ chênh là số đo thực nghiệm; chưa phải kiểm định ý nghĩa thống kê hay chứng minh lợi thế của riêng một thành phần.</p>')


CSS='''body{font:12pt/1.55 "Segoe UI",Arial,sans-serif;color:#111;max-width:1080px;margin:48px auto;padding:0 36px;background:#fff}h1{font-size:26pt;line-height:1.2}h2{font-size:19pt;margin-top:36px}h3{font-size:14pt;margin-top:24px}h1,h2,h3{color:#000}p{text-align:justify}table{border-collapse:collapse;width:100%;font-size:10.5pt;margin:20px 0}th,td{border:1px solid #d6dadd;padding:9px 10px;vertical-align:top}th{background:#eef1f3;text-align:left}td:not(:first-child){font-variant-numeric:tabular-nums}.ours{font-weight:600;background:#f4f6f7}small{display:block;font-weight:400;color:#444}a{color:#254c6b;overflow-wrap:anywhere}code{font-size:.88em;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#f4f5f6;padding:16px;font-size:10pt}figure{margin:24px 0}figure svg{width:100%;height:auto}figcaption{font-size:10.5pt;color:#333}.meta{color:#444}.formula{font-family:"Cambria Math",serif;font-size:13pt;margin:16px 0}li{margin:.5em 0}.appendix{font-size:10.5pt}@media print{body{max-width:none;margin:0;padding:0;font-size:11.5pt}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}thead{display:table-header-group}a{color:#111;text-decoration:none}@page{size:A4;margin:20mm 17mm}}'''


def build_html(records,evidence,campaign,catalog,notes,support,output):
    benchmark,rare,distribution=plots(records,support,output)
    architecture=pipeline_figure(output)
    own=next(r for r in records if r['key']=='ours')
    score=lambda f:f'{100*own["stats"][f]["mean"]:.2f}%'.replace('.',',')
    historical=[87.07800284292821,97.87668798862829,64.31823491865656,41.21031746031746,61.32639724189239]
    delta=100*own['stats']['macro_f1_supported']['mean']-historical[2]
    body=[f'''<h1>Báo cáo nhận diện quốc gia từ ảnh GeoGuessr</h1>
<p class="meta">Phương pháp chính StreetCLIP LoRA 672 cosine logit adjustment và rerank theo ứng viên<br>Khảo sát tài liệu đến ngày 21 tháng 11 năm 2026<br>Thời điểm kết xuất {datetime.now(timezone.utc).isoformat()}</p>
<p>Báo cáo trình bày một phương pháp chính được người thực hiện lựa chọn từ bảng tổng hợp ngày 17/11, huấn luyện lại trên toàn bộ phần train của GeoGuessr và so sánh với 16 đối chứng trên cùng phần test. “Toàn bộ dữ liệu” được hiểu là sử dụng đầy đủ dữ liệu trong một phân hoạch train, validation và test riêng biệt. Không huấn luyện trên các ảnh đang dùng để báo cáo test.</p>
<p>Trong lần chạy lại này, phương pháp chính đạt Top 1 <strong>{score('top1_accuracy')}</strong>, Top 5 <strong>{score('top5_accuracy')}</strong> và Macro F1 <strong>{score('macro_f1_supported')}</strong>, trung bình ba seed. Macro F1 nhóm 1–19 ảnh là <strong>{score('macro_f1_1-19')}</strong>, nhóm 20–99 ảnh là <strong>{score('macro_f1_20-99')}</strong>. Đây là số đo thực đọc từ các run hoàn tất, không dùng số cũ thay cho lần huấn luyện mới.</p>
<h2>1 Bài toán và phạm vi so sánh</h2>
<p>Đầu vào là một ảnh đường phố dạng ảnh chụp giao diện trò chơi; đầu ra là xếp hạng trong 124 nhãn quốc gia hoặc vùng lãnh thổ. Phân loại quốc gia dựa trên tổng hợp nhiều manh mối như kiến trúc, mặt đường, cây cối, biển hiệu và cấu trúc cảnh. Một ảnh có thể thiếu dấu hiệu đặc trưng hoặc trông giống cảnh ở nhiều quốc gia, nên báo cáo cả Top 1 và Top 5.</p>
<p>Đây không phải bài toán dự đoán tọa độ hoặc thành phố. Các mức sai số 1, 25, 200, 750 và 2.500 km trong nhiều paper là ngưỡng khoảng cách, không tương đương nhãn quốc gia. Hai ảnh ở hai nước khác nhau có thể cách nhau rất gần, còn hai điểm trong một nước có thể cách nhau hàng nghìn kilomet. Vì vậy bảng benchmark phía dưới chỉ dùng dự đoán được chạy trên test GeoGuessr của đợt này.</p>
<h2>2 Bộ dữ liệu và cách chia</h2>
<p>Dữ liệu gốc có 49.997 ảnh và 124 nhãn. Loại một bản trùng byte, còn 49.996 ảnh duy nhất: 34.997 train, 7.495 validation và 7.504 test. Cả 124 nhãn có dữ liệu train; validation có 106 nhãn có mẫu, test có 111 nhãn có mẫu. Mô hình luôn cạnh tranh trên 124 đầu ra; không loại các đầu ra chỉ vì test không có ảnh của lớp đó.</p>
<p>Phân hoạch hiện tại gom ảnh gần trùng bằng nhóm ứng viên thị giác có độ tương đồng cao và cùng nhãn, bên cạnh SHA256 cho trùng byte. Tỷ lệ chia chỉ xấp xỉ 70/15/15 do đơn vị chia là nhóm. Chưa có GPS hay panorama ID đủ tin cậy để xác minh độc lập theo địa điểm. Báo cáo gọi đây là split theo nhóm ảnh thị giác, không khẳng định đó là geographic holdout hoàn toàn.</p>
<p>Định danh manifest là <code>{MANIFEST}</code>. Mọi job phải khớp định danh này, thứ tự nhãn, số lượng test và các nhóm ít ảnh trước khi được tổng hợp. Split 7.502 ảnh test cũ không được trộn vào bảng hiện tại.</p>
<figure data-raster="class_distribution.png">{distribution}<figcaption>Phân bố số ảnh duy nhất theo lớp trên thang log. Lớp ít ảnh cần được theo dõi bằng chỉ số theo lớp thay vì chỉ accuracy tổng thể.</figcaption></figure>
<p>Nhóm 1–19 và 20–99 được xác định theo số ảnh duy nhất của từng lớp trong toàn bộ bộ dữ liệu đã chuẩn bị, không phải số ảnh test và cũng không phải ngưỡng số ảnh train. Tập test của nhóm 1–19 chỉ có 36 ảnh thuộc 24 nhãn; nhóm 20–99 có 269 ảnh thuộc 31 nhãn. Tần suất dùng trong loss luôn chỉ được tính từ phần train.</p>
<h2>3 Phương pháp chính</h2>
<figure data-raster="pipeline.png">{architecture}<figcaption>Pipeline suy luận của phương pháp chính. Năm views dùng cùng một encoder LoRA, không phải năm backbone độc lập. Hai cosine head có trọng số riêng; reranker chỉ đổi thứ tự tập Top 5 từ nhánh toàn ảnh.</figcaption></figure>
<h3>3.1 Chuẩn hóa ảnh và giữ tỷ lệ</h3>
<p>Ảnh được kiểm tra SHA256, sửa hướng theo EXIF và chuyển RGB. Các vùng giao diện được che theo các hình chữ nhật chuẩn hóa, dùng hai bộ mask tùy tỷ lệ khung. Mask áp dụng trong hệ tọa độ ảnh gốc trước khi tạo crop. Đây là phép che gần đúng được xác lập từ ảnh đã kiểm tra, có thể che cả một phần cảnh thật; nó không bảo đảm đã loại mọi thông tin giao diện.</p>
<p>Nhánh toàn ảnh resize theo hệ số nhỏ nhất để nằm trong canvas 672 × 294, sau đó đệm phần còn lại bằng màu theo mean của processor. Ảnh được giữ tỷ lệ, không kéo giãn thành chữ nhật. Hai cạnh đều chia hết cho patch 14: 48 × 21 = 1.008 patch, cộng token CLS. Positional embedding được nội suy cho kích thước mới. Pixel được chuẩn hóa theo processor của checkpoint StreetCLIP.</p>
<h3>3.2 Backbone StreetCLIP và LoRA</h3>
<p>Backbone là vision encoder của StreetCLIP, dựa trên CLIP ViT-L/14. Mỗi ảnh hoặc crop cho một vector chiếu 768 chiều, được chuẩn hóa L2. StreetCLIP pretrained cung cấp biểu diễn theo miền ảnh đường phố; nhãn 124 quốc gia của đồ án được học trong các bước thích nghi sau đó.</p>
<p>LoRA được chèn vào các projection Q và V của hai transformer block cuối. Rank r = 8, alpha = 16; phần trọng số gốc được cố định. Nhánh cập nhật có dạng W′x = Wx + (alpha/r)BAx. Ma trận B khởi tạo bằng không để trước khi học, encoder có đầu ra giống backbone gốc. Chỉ tham số LoRA và head toàn ảnh được cập nhật trong giai đoạn thích nghi.</p>
<h3>3.3 Cosine classifier và logit adjustment</h3>
<p>Cosine head có 124 vector trọng số. Điểm của lớp c là 25 lần cosine giữa embedding ảnh và trọng số lớp, không có bias. Chuẩn hóa vector giảm ảnh hưởng của độ lớn norm; các vector trọng số vẫn được học từ nhãn train.</p>
<div class="formula">z_c(x) = 25 · ⟨f(x)/‖f(x)‖, w_c/‖w_c‖⟩</div>
<p>Loss sử dụng cross-entropy với logit adjustment lúc huấn luyện, tau = 0,5. Prior pi_c bằng số ảnh train của lớp c chia tổng số ảnh train. Lớp hiếm có log prior âm hơn, nên để tối ưu đúng nhãn hiếm, mô hình phải học điểm thô đủ mạnh vượt bất lợi trong loss.</p>
<div class="formula">L = −log [ exp(z_y + tau log pi_y) / Σ_c exp(z_c + tau log pi_c) ]</div>
<p>Khi suy luận, head trả về logit thô z, không trừ prior lần nữa. Cơ chế này tác động tới cách học ranh giới quyết định; nó không tạo thêm ảnh, không tự sinh manh mối và không bảo đảm mọi lớp hiếm đều tốt hơn. Không kết hợp thêm weighted loss hoặc lấy mẫu cân bằng trong cấu hình chính này.</p>
<h3>3.4 Bốn crop và điểm riêng theo ứng viên</h3>
<p>Từ ảnh đã che giao diện, tạo bốn crop cố định ở bốn góc. Mỗi crop chiếm 65% chiều rộng và 65% chiều cao, với điểm bắt đầu 0 hoặc 0,35 ở từng trục. Hai crop kề nhau giao nhau 30% chiều ảnh gốc. Crop được giữ tỷ lệ trong canvas 336 × 336 rồi mã hóa bằng chính encoder LoRA đã thích nghi của seed tương ứng.</p>
<p>Một cosine head cục bộ học từ bốn embedding. Với từng lớp c, điểm cục bộ là log-mean-exp trên bốn logit crop. Vì phép gộp được tính cho từng lớp, quốc gia này có thể được hỗ trợ nhiều bởi crop khác với quốc gia khác. Đây không phải lấy trung bình mọi embedding trước khi phân loại.</p>
<div class="formula">l_c(x) = log [ ¼ Σ_j exp(h_c(f(crop_j(x)))) ]</div>
<p>Nhánh toàn ảnh chọn tập ứng viên C gồm năm lớp có logit cao nhất. Reranker chỉ đổi thứ tự trong C theo z_c + lambda·l_c. Lambda được chọn từ 0; 0,125; 0,25; 0,5; 0,75; 1 và 1,5 bằng validation. Phương pháp không đưa một lớp ngoài C vào Top 5. Do đó Top 5 sau rerank phải bằng Top 5 của nhánh toàn ảnh cùng checkpoint; lợi ích được kỳ vọng ở Top 1 và F1.</p>
<h3>3.5 Trình tự huấn luyện và lựa chọn checkpoint</h3>
<p>Bước một trích embedding toàn ảnh 672 × 294 bằng StreetCLIP gốc cố định và học một cosine head mới trong tối đa 100 epoch. AdamW dùng learning rate 0,001, weight decay 0,0001, batch 512, cosine scheduler; chọn checkpoint bằng Macro F1 validation. Embedding cố định đã cache được kiểm tra hash và độ khớp tiền xử lý trước khi tái sử dụng; không nạp head đã học từ lần thử cũ.</p>
<p>Bước hai khởi tạo lại encoder từ StreetCLIP pretrained gốc, nạp head vừa học và huấn luyện LoRA trong 6 epoch. Learning rate của head và LoRA đều 0,0001; microbatch 8, batch hiệu dụng 32 qua tích lũy gradient. AdamW dùng weight decay 0,0001 cho head và 0 cho LoRA. Encoder ở chế độ eval để khớp hành vi trích đặc trưng nhưng gradient vẫn đi qua LoRA. Chọn checkpoint theo Macro F1 validation, có đối chứng epoch 0.</p>
<p>Bước ba cố định encoder LoRA và head toàn ảnh đã chọn, trích embedding toàn ảnh cùng bốn crop, rồi học head cục bộ 60 epoch. Loss dùng z + 0,5·l với LA tau = 0,5. Learning rate 0,001, batch 512, weight decay 0,0001 và cosine scheduler đến 0,00001. Chọn đồng thời epoch và lambda theo Macro F1 validation, tiếp đến Top 1; ưu tiên lambda nhỏ và epoch sớm khi hòa. Trường hợp lambda = 0 và epoch = 0 được giữ để có thể quay về nhánh toàn ảnh nếu crop không hữu ích.</p>
<p>Chạy ba seed 406, 407 và 408 trên một split cố định. Seed thay đổi khởi tạo và thứ tự huấn luyện, không tạo ba bộ test khác nhau. Trung bình ba seed là trung bình chỉ số của ba mô hình độc lập, không phải điểm của một ensemble. Các lựa chọn toàn ảnh và rerank được ghi vào file selection trước khi tính điểm test. Việc tính embedding test trước đó là phép biến đổi từng ảnh không dùng nhãn; không phải dùng test để học hoặc chọn checkpoint.</p>
<h2>4 Các đối chứng và điều kiện đánh giá</h2>
<p>Chín model từ paper EarthVision gồm InternVL2.5 1B/4B/8B, LLaVA-NeXT Mistral-7B, Vicuna-7B, Llama3-8B và Qwen3-VL 2B/4B/8B. Tất cả nhận ảnh test đã che cùng vùng giao diện và danh sách 124 nhãn; sinh đúng năm quốc gia theo JSON, greedy decoding. Qwen/LLaVA dùng native processor, FP16; InternVL dùng pipeline dynamic tiling tối đa 12 tile và thumbnail, BF16 trong môi trường Transformers riêng.</p>
<p>Các model thuộc Qwen được giới hạn diện tích ảnh sau resize ở 802.816 pixel, giữ ngưỡng tối thiểu của processor gốc. Kiểm tra trực tiếp image grid trước mỗi lần suy luận để xác nhận giới hạn được áp dụng. LLaVA giữ lưới ảnh của processor gốc, nên đây vẫn không phải đối chứng có ngân sách thị giác bằng nhau. Lượt Qwen ban đầu phát hiện không áp dụng đúng giới hạn đã được thay thế bằng một run riêng; dự đoán dở dang đó không được trộn vào bảng.</p>
<p>GLOBE và GAEA được chạy bằng checkpoint/adapter công khai, với cùng câu hỏi quốc gia. Đây là thích nghi giao diện đánh giá, không tái tạo benchmark tọa độ hoặc hỏi đáp nguyên bản của hai paper. Chênh lệch điểm cần đọc cùng tỷ lệ JSON lỗi và tên không hợp lệ. Các VLM có cùng ngân sách tối đa 128 token mới cho câu trả lời JSON gồm năm quốc gia. Ngân sách được xác lập trước khi đánh giá từng mô hình; không yêu cầu sinh chuỗi lý do dài.</p>
<p>Đặc biệt, prompt quốc gia và câu trả lời ngắn không kiểm tra đầy đủ chuỗi suy luận cùng giao diện tọa độ gốc của GLOBE hoặc GAEA. Một kết quả thấp trong bảng này không phủ nhận kết quả paper ở tác vụ gốc; nó chỉ đo khả năng đáp ứng giao diện phân loại quốc gia chung đang được yêu cầu.</p>
<p>GeoCLIP lấy điểm lớn nhất trong các tọa độ gallery thuộc từng quốc gia. PLONK dùng 64 mẫu tọa độ với 80 bước flow cho mỗi ảnh, rồi xếp hạng số mẫu theo quốc gia. Natural Earth map units được ghim hash dùng để chuyển tọa độ sang nhãn. Không ép điểm ngoài đất liền về quốc gia gần nhất; mẫu ngoài bản đồ hoặc ngoài 124 nhãn được ghi là không ánh xạ được. Đây là giới hạn của adapter và cách ước lượng phân bố, cần phân biệt với lỗi mô hình ảnh.</p>
<p>StreetCLIP zero-shot dùng một caption quốc gia cố định, không học nhãn GeoGuessr. SigLIP 2-B NaFlex và DINOv2-B/14 được cố định encoder, học hai lựa chọn head là linear CE và cosine LA tau = 0,5. Chọn loại head bằng Macro F1 validation trung bình ba seed, rồi đánh giá ba checkpoint tương ứng trên test. Đây là các country-classification adaptation, không phải điểm benchmark gốc của paper về backbone.</p>
<p>Chung tập test, cùng mask gốc và cùng nhãn giúp so sánh hệ thống trong tác vụ hiện tại, nhưng không làm mọi điều kiện huấn luyện bằng nhau. Phương pháp chính dùng nhãn train, LoRA và năm views; nhiều đối chứng là zero-shot với dữ liệu pretraining ngoài. Native processor, độ phân giải và ngân sách tính toán cũng khác. Không diễn giải chênh lệch này như một chứng minh backbone này tốt hơn backbone khác trong mọi thiết lập.</p>
<h2>5 Định nghĩa năm chỉ số</h2>
<p>Top 1 là tỷ lệ ảnh có lớp đầu tiên đúng; Top 5 là tỷ lệ ảnh có ground truth trong năm vị trí. F1 của lớp c bằng 2TP_c/(2TP_c + FP_c + FN_c). Macro F1 là trung bình F1 trên 111 lớp có ground truth trong test. Hai Macro F1 nhóm ít ảnh cũng lấy F1 tính từ toàn bộ tập test, nên false positive từ một nhóm khác vẫn được tính cho lớp bị dự đoán nhầm.</p>
<p>Không loại ảnh vì mô hình trả lời sai định dạng. Schema lỗi được tính là năm dự đoán không hợp lệ và Top 1 sai. Chuẩn hóa chính chỉ khớp tên chính xác, không phân biệt hoa thường, giữ vị trí không hợp lệ; không tự sửa tên theo alias hoặc fuzzy matching. Bản phân tích phụ lọc tên không hợp lệ giống paper EarthVision, vì cách lọc có thể đẩy dự đoán vị trí hai lên vị trí một. Các mẫu số vẫn là 7.504 cho mọi cấu hình.</p>
<p>Trước khi xuất báo cáo, cả năm chỉ số được tính lại từ file dự đoán từng ảnh, dùng nhãn thật lấy từ manifest đã khóa. Mỗi file phải phủ đủ 7.504 đường dẫn duy nhất, giữ nguyên vị trí dự đoán không hợp lệ và khớp các checksum được ghi nhận. Các giá trị tính lại phải khớp file metrics; không chỉ chép số từ log.</p>
<p>Ký hiệu ± là độ lệch chuẩn mẫu qua ba seed huấn luyện, tính theo điểm phần trăm. Model chạy một lượt không được gán độ lệch chuẩn bằng không và không được mô tả như đã chạy ba seed. Độ lệch chuẩn qua seed chưa đo bất định do cách chia địa điểm, số lượng ảnh hiếm hoặc trùng dữ liệu pretraining.</p>
<h2>6 Kết quả trên cùng tập test</h2>
{result_table(records)}
{comparative_summary(records)}
<figure data-raster="benchmark.png">{benchmark}<figcaption>Top 1 và Macro F1 trên cùng 7.504 ảnh. Nhãn màu nâu là phương pháp chính đã chọn trước đợt tái huấn luyện; không chọn lại phương pháp bằng điểm test của bảng này.</figcaption></figure>
<p>Mốc lịch sử của chính cấu hình này trong file 17/11 là 87,08% Top 1; 97,88% Top 5; 64,32% Macro F1; 41,21% F1 nhóm 1–19 và 61,33% F1 nhóm 20–99. Lần tái huấn luyện mới chênh {delta:+.2f} điểm phần trăm Macro F1 so với mốc đó. Báo cáo giữ nguyên phương pháp đã chọn dù số mới cao hơn hay thấp hơn; không lấy giá trị lớn hơn của hai lần chạy để thay số báo cáo.</p>
<h3>6.2 Các lớp ít ảnh</h3>
<figure data-raster="rare_classes.png">{rare}<figcaption>Macro F1 theo hai nhóm số ảnh duy nhất. Hai nhóm có số mẫu và số lớp khác nhau, vì vậy cần đọc riêng, không suy luận từ chiều cao cột rằng một nhóm có cùng độ chắc chắn thống kê với nhóm kia.</figcaption></figure>
<p>Macro F1 nhóm 1–19 của phương pháp chính là {score('macro_f1_1-19')}; nhóm 20–99 là {score('macro_f1_20-99')}. Một ảnh trong lớp có một hoặc hai mẫu test có thể làm F1 của cả lớp thay đổi mạnh. Vì thế không kết luận cơ chế xử lý đuôi dài đã giải quyết hoàn toàn các quốc gia hiếm chỉ từ mức trung bình; file per_class kèm theo cho phép kiểm tra lớp cụ thể.</p>
<h3>6.3 Cách giải thích chênh lệch giữa các hệ thống</h3>
<p>Nếu hệ thống có giám sát tốt hơn VLM zero-shot, các giải thích khả dĩ gồm được học đúng phân phối nhãn, giữ nhiều chi tiết cảnh hơn ở đầu vào chữ nhật và dùng head tối ưu cho 124 nhãn. Các lý do này là giả thuyết có cơ sở từ thiết kế, không phải quan hệ nhân quả được chứng minh bởi một bảng nhiều model khác nhau.</p>
<p>Với mô hình sinh ngôn ngữ, điểm thấp có thể gồm cả nhầm quốc gia và không tuân thủ giao diện JSON. Với mô hình tọa độ, country adapter có thể thiếu lớp trong gallery hoặc mất mẫu ở biển/ranh giới bản đồ. Phải kiểm tra các chẩn đoán này trước khi nói mô hình không hiểu địa lý. Với rerank, nếu quốc gia đúng không ở Top 5 của nhánh toàn ảnh thì bốn crop không thể sửa ca đó trong thiết kế hiện tại.</p>
{qualitative_cases(own,campaign,support,output)}
{diagnostics_table(records)}
<h2>7 Giới hạn và mức độ kết luận</h2>
<p>Tập test đã được tham khảo qua nhiều đợt phát triển trước đây, nên đây là benchmark cố định được tái sử dụng, chưa phải một tập kiểm chứng mù mới hoàn toàn. Ngay cả khi các tham số của đợt này được chọn bằng validation, quá trình chọn hướng nghiên cứu trước đó vẫn có thể chịu ảnh hưởng từ kết quả test.</p>
<p>Chưa xác minh hết trùng lặp với dữ liệu pretraining của StreetCLIP, các VLM hoặc kho tham chiếu GPS ngoài. Gom gần trùng trong GeoGuessr không giải quyết mọi nguồn nhiễm dữ liệu đó. Kết quả tốt trên bộ này chưa chứng minh khả năng tổng quát hóa sang ảnh tự chụp, quốc gia ngoài 124 nhãn hoặc ảnh khác miền.</p>
<p>Phiên bản chính dùng bốn crop hình học cố định. XAI hậu kiểm có thể giải thích hoặc kiểm tra hành vi, nhưng một heatmap không tự thay đổi dự đoán và không được ghi là nguyên nhân tạo ra điểm số hiện tại. Muốn dùng XAI để chọn vùng cần một thí nghiệm khác, so với crop ngẫu nhiên cùng diện tích/ngân sách và chọn cấu hình bằng validation.</p>
<p>Bảng hiện tại cung cấp bằng chứng thực nghiệm cho bài toán và thiết lập được mô tả. Nó không đủ để nhận là SOTA toàn bộ image geolocation, không thay thế benchmark tọa độ của các paper và không tự bảo đảm đóng góp mới ở mức một hội nghị hay tạp chí cụ thể.</p>
<h2>8 Hướng tiếp theo có cơ sở</h2>
<p>Ưu tiên một tập kiểm chứng mới có panorama/GPS để chia theo địa điểm và kiểm tra giao với dữ liệu đang có. Đây là điều kiện quan trọng hơn tiếp tục chọn thêm biến thể dựa vào cùng test. Nếu có dữ liệu nhiều cấp, các hướng geocell, hierarchy hoặc entity embedding từ GeoSURGE, GeoToken và HierLoc mới có thể được đánh giá đúng mục tiêu.</p>
<p>Để kiểm chứng cơ chế thị giác, dùng loại bỏ chữ, cây, trời hoặc từng vùng cảnh; thử blur, cạnh và xáo trộn patch với mức can thiệp được kiểm soát. Theo hướng XAI theo đối tượng, cần deletion/insertion và đối chứng crop ngẫu nhiên. Các phân tích này kiểm tra mô hình dựa vào bằng chứng gì, thay vì chỉ chọn vài heatmap dễ nhìn.</p>
<p>Đối với đuôi dài, nên bổ sung ảnh ở nhiều địa điểm của cùng quốc gia hiếm, đo F1 từng lớp và độ ổn định qua các split địa điểm. Điều chỉnh loss không thể bù hoàn toàn cho thiếu dữ liệu địa lý đa dạng. Với rerank, việc tăng chất lượng tập ứng viên cần đối chứng riêng vì giới hạn Top 5 hiện tại chặn khả năng sửa các ca không có ground truth trong tập ứng viên.</p>
<h2>9 Khảo sát các paper liên quan</h2>
<p>Phạm vi tìm kiếm tập trung image-based worldwide/street-view geolocation, ưu tiên 2023–2026, bổ sung các công trình nền tảng. Nguồn gồm arXiv, kỷ yếu chính thức, repository tác giả và model card. Danh mục lưu 50 paper geolocation, trong đó 29 công trình gần phương pháp được ghi chú cơ chế và điều kiện áp dụng bên dưới; các mục còn lại được lưu làm tham chiếu mở rộng. Không nhận danh mục này là mọi paper đã xuất hiện trên thế giới.</p>
<p>Loại khỏi benchmark chính các tác vụ yêu cầu video, di chuyển trong panorama, drone–satellite matching hoặc công cụ web có dữ kiện ngoài. Ví dụ GeoAoT và WanderBench ở CVPR Findings 2026 cho phép hành động khám phá; đây là hướng khác với suy luận từ một ảnh cố định. Khả năng tái lập được kiểm tra ở mức tài sản thực tế, không chỉ dựa vào câu “code available” trong abstract.</p>''']
    current_group=None
    for note in sorted(notes,key=lambda n:(n['group'],n['id'])):
        if note['group']!=current_group:
            current_group=note['group'];body.append('<h3>'+html.escape(current_group)+'</h3>')
        body.append('<p><strong>'+html.escape(note['name'])+'</strong> <a href="https://arxiv.org/abs/'+note['id']+'">['+note['id']+']</a>. '+html.escape(note['idea'])+'</p>')
        body.append('<p>'+html.escape(note['fit'])+' <em>'+html.escape(note['status'])+'</em></p>')
    body.append('''<h2>10 Cách tái lập và sử dụng mô hình</h2><p>Mã nguồn, model revision, SHA256 manifest, checkpoint và dự đoán từng ảnh được lưu riêng theo chiến dịch; không ghi đè các run trước. Mỗi seed của phương pháp chính có inference.pt chứa LoRA, hai head, thứ tự nhãn và lambda. File này cần backbone StreetCLIP gốc đã ghim revision, không phải checkpoint toàn bộ backbone.</p><p>Lệnh suy luận bên dưới dùng một checkpoint seed cụ thể. Con số trung bình ba seed trong báo cáo không phải điểm của riêng file này; không chọn seed triển khai bằng test.</p>
<pre>python -m geofusion.geobench_predict --checkpoint PATH/ours/seed_406/inference.pt --models-root PATH/models/foundation_v3 --image PATH/image.jpg</pre>
<p>Các job dùng account uit, partition normal, QoS mig2-35, một GPU MIG 2g.35gb. Job huấn luyện/suy luận xin RAM host 48 GB, số CPU theo script; các bước tải model dùng CPU riêng trước job GPU. Đây là dung lượng RAM host, khác với 35 GB VRAM. Môi trường cũ cho InternVL và overlay PEFT/GPS nằm trong thư mục của người dùng, không sửa môi trường đang chạy các thí nghiệm trước.</p>
<h2>11 Nguồn số liệu và tài liệu tham khảo</h2><p>Nguồn lựa chọn phương pháp: workbook Tong_hop_tat_ca_ket_qua_20261117.xlsx, cấu hình LoRA 672 + cosine LA + rerank, Macro F1 lịch sử 64,32%. Số liệu trong bảng chính được đọc lại từ các file metrics của chiến dịch mới. Danh mục dữ liệu bằng chứng có đường dẫn và SHA256, nằm trong report_data.json cùng thư mục.</p>
<p>Các tài liệu nền tảng bổ sung: <a href="https://arxiv.org/abs/2502.14786">Tschannen và cộng sự, SigLIP 2, 2025</a>; <a href="https://arxiv.org/abs/2304.07193">Oquab và cộng sự, DINOv2, 2023</a>; <a href="https://arxiv.org/abs/2106.09685">Hu và cộng sự, LoRA, 2021</a>; <a href="https://arxiv.org/abs/2007.07314">Menon và cộng sự, Long-tail learning via logit adjustment, ICLR 2021</a>. LoRA được đưa vào vision transformer theo triển khai của đồ án; không nhận bài LoRA gốc là một paper geolocation.</p>''')
    notes_by_id={n['id']:n for n in notes}
    body.append('<div class="appendix"><ol>')
    for paper in catalog:
        pid=paper['id']
        authors=', '.join(paper.get('authors',[])[:3])+(' và cộng sự' if len(paper.get('authors',[]))>3 else '')
        citation=(authors+'. ' if authors else '')+paper['title']+'. '+str(paper.get('publication_year',''))+'. '+paper.get('venue','Bản trên arXiv')+'. '
        version=paper.get('version',pid)
        body.append('<li>'+html.escape(citation)+'<a href="https://arxiv.org/abs/'+version+'">arXiv '+version+'</a>. '+
            ('Có ghi chú cơ chế và điều kiện áp dụng trong mục 9.' if pid in notes_by_id else 'Nguồn mở rộng trong danh mục khảo sát; không có dòng điểm chạy mới mang tên paper này.')+'</li>')
    body.append('</ol></div><p><a href="https://openaccess.thecvf.com/content/CVPR2026F/html/Zheng_Learning_to_Wander_Improving_the_Global_Image_Geolocation_Ability_of_CVPRF_2026_paper.html">Zheng và cộng sự. Learning to Wander. CVPR Findings 2026.</a> Tham khảo cho phạm vi khám phá có hành động, không dùng làm đối chứng một ảnh cố định.</p>')
    return '<!doctype html><html lang="vi"><meta charset="utf-8"><title>Báo cáo GeoGuessr benchmark</title><style>'+CSS+'</style><main>'+''.join(body)+'</main></html>'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','catalog','notes','support','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    campaign=load(a.campaign)
    try:
        records,evidence=collect(campaign)
        from .geobench_audit import audit_predictions
        audit=audit_predictions(records,a.support.parent)
        if audit['audited_results']!=23:raise ValueError('Expected 23 evaluated checkpoints across 17 configurations')
        atomic(a.output/'prediction_audit.json',audit)
        evidence.extend({'path':r['prediction_path'],'sha256':r['prediction_sha256']} for r in audit['results'])
    except Exception as e:
        atomic(a.output/'incomplete.json',{'status':'NOT_COMPLETE','reason':str(e),'final_report_created':False})
        raise
    with a.support.open(encoding='utf8',newline='') as f:support=list(csv.DictReader(f))
    catalog=load(a.catalog);notes=load(a.notes)
    text=build_html(records,evidence,campaign,catalog,notes,support,a.output)
    final=a.output/'Bao_cao_GeoGuessr_benchmark.html'
    final.write_text(text,encoding='utf8')
    prior_failure=a.output/'incomplete.json'
    if prior_failure.exists():
        prior_failure.rename(a.output/('incomplete_attempt_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')+'.json'))
    atomic(a.output/'report_data.json',{'campaign':campaign,'records':records,'evidence':evidence,
        'manifest_sha256':MANIFEST,'report_sha256':sha(final)})
    fields=['model','regime','runs']+[k+s for k in FIELDS for s in ('_mean','_std')]
    with (a.output/'benchmark.csv').open('w',encoding='utf8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in records:
            writer.writerow({'model':r['name'],'regime':r['kind'],'runs':r['runs'],
                **{k+s:r['stats'][k][s[1:]] for k in FIELDS for s in ('_mean','_std')}})
    atomic(a.output/'complete.json',{'status':'COMPLETE','models':len(records),
        'report':str(final),'report_sha256':sha(final),'manifest_sha256':MANIFEST,
        'prediction_audit_sha256':sha(a.output/'prediction_audit.json'),'audited_results':audit['audited_results']})
    print(json.dumps({'status':'COMPLETE','report':str(final),'models':len(records)}),flush=True)


if __name__=='__main__':main()
