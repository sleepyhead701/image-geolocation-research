"""Export a verified, concise Vietnamese report of completed HPC job 10312."""
from pathlib import Path
import csv
import hashlib
import json
import re
import subprocess
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'output/results/job_10312'
HPC = BASE/'HPC'
RUN = HPC/'runs/fusion_v1'
PDF = ROOT/'output/pdf/Ket_qua_GeoFusion_HPC_Job10312.pdf'
LOG = Path('C:/Users/RESEARCHER/.codex/attachments/dc3db7a2-42e1-464f-9d0a-5fc2b846bc92/Pasted text.txt')

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def baseline_metrics():
    cleaned='\n'.join(re.sub(r'^\d+(?:\.\d+)?s\s+\d+\s?', '', x)
                      for x in LOG.read_text(encoding='utf-8').splitlines())
    matches=[]
    decoder=json.JSONDecoder()
    for found in re.finditer(r'\{',cleaned):
        try:
            item,_=decoder.raw_decode(cleaned[found.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(item,dict) and item.get('split')=='test' and 'checkpoint_epoch' in item:
            matches.append(item)
    assert len(matches)==1, 'Baseline log must contain one full test evaluation'
    return matches[0]

def pct(x):
    return f'{100*x:.2f}%'.replace('.',',')

def num(x):
    return f'{x:.4f}'.replace('.',',')

def count(x):
    return f'{x:,}'.replace(',','.')

def main():
    metrics=load(RUN/'test/metrics.json')
    old=baseline_metrics()
    history=load(RUN/'history.json')
    config=load(RUN/'config.json')
    detector=load(HPC/'runs/sign_detector/complete.json')
    split=load(HPC/'projects/geoguessr/artifacts/baseline124/summary.json')
    verified=load(BASE/'download_verification.json')
    assert metrics['manifest_sha256']==old['manifest_sha256']==split['manifest_sha256']
    assert metrics['samples']==old['samples']==7502
    assert not metrics['partial_evaluation'] and not metrics['smoke_run']
    assert metrics['num_output_labels']==124 and metrics['evaluated_labels']==111
    assert len(history)==14 and metrics['checkpoint_epoch']==9 and history[-1]['bad_epochs']==5
    assert hashlib.file_digest((RUN/'best.pt').open('rb'),'sha256').hexdigest()==metrics['best_checkpoint_sha256']
    (BASE/'baseline_reference_metrics.json').write_text(json.dumps(old,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (BASE/'baseline_reference_source.json').write_text(json.dumps({
        'source':'User-provided Kaggle execution log', 'local_path':str(LOG),
        'sha256':hashlib.file_digest(LOG.open('rb'),'sha256').hexdigest(),
        'comparison':'Same fixed split; different training settings, not a matched ablation.'
    },ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fields=[('Top-1 accuracy','top1_accuracy',True),('Top-3 accuracy','top3_accuracy',True),
            ('Top-5 accuracy','top5_accuracy',True),('Macro-F1 (111 labels)','macro_f1_supported',False),
            ('Weighted-F1','weighted_f1',False),('NLL (lower is better)','unweighted_nll',False)]
    with (BASE/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['metric','efficientnet_b0_baseline','full_fusion','fusion_minus_baseline','difference_unit'])
        for label,key,is_pct in fields:
            writer.writerow([label,old[key],metrics[key],(metrics[key]-old[key])*(100 if is_pct else 1),
                             'percentage points' if is_pct else 'absolute score'])
    plot=BASE/'training_curves.png'
    plotting=r'''
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(sys.argv[1]); h=json.loads((base/'HPC/runs/fusion_v1/history.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(7.2,2.35),layout='constrained')
for ax,key,title,scale in [(axs[0],'val_macro_f1_supported','Validation Macro-F1',1),
                           (axs[1],'val_top1','Validation Top-1 (%)',100)]:
    ax.plot([x['epoch'] for x in h],[x[key]*scale for x in h],color='#18536b',marker='o',ms=3,lw=1.7)
    ax.axvline(9,color='#be6b20',ls='--',lw=1.2,label='Selected epoch 9')
    ax.set(title=title,xlabel='Epoch',xticks=[1,3,5,7,9,11,14]); ax.grid(alpha=.18)
axs[0].legend(loc='lower right',frameon=False,fontsize=8)
fig.savefig(base/'training_curves.png',dpi=220,facecolor='white'); plt.close(fig)
'''
    subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-X','utf8','-c',plotting,str(BASE)],check=True)
    for name,file in [('VN','times.ttf'),('VN-Bold','timesbd.ttf'),('VN-Italic','timesi.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/file)))
    pdfmetrics.registerFontFamily('VN',normal='VN',bold='VN-Bold',italic='VN-Italic',boldItalic='VN-Bold')
    navy=colors.HexColor('#142D3B'); accent=colors.HexColor('#18536B'); gray=colors.HexColor('#53636D')
    body=ParagraphStyle('body',fontName='VN',fontSize=10.6,leading=14,textColor=navy,spaceAfter=5)
    small=ParagraphStyle('small',parent=body,fontSize=9.2,leading=11.7,textColor=gray)
    heading=ParagraphStyle('heading',parent=body,fontName='VN-Bold',fontSize=12.1,leading=15,spaceBefore=7,spaceAfter=5,textColor=accent)
    title=ParagraphStyle('title',parent=body,fontName='VN-Bold',fontSize=17,leading=21,alignment=TA_CENTER,spaceAfter=5)
    subtitle=ParagraphStyle('subtitle',parent=small,alignment=TA_CENTER,spaceAfter=10)
    cell=ParagraphStyle('cell',parent=body,fontSize=10,leading=12.5,spaceAfter=0)
    def p(text,style=body):
        return Paragraph(text,style)
    def table(rows,widths):
        formatted=[[p(str(x),cell) for x in row] for row in rows]
        t=Table(formatted,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E9F1F5')),
            ('LINEBELOW',(0,0),(-1,0),.7,accent),
            ('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#D8E1E7')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),
            ('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),5),
            ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        return t
    width=A4[0]-36*mm
    gap=metrics['top1_accuracy']-old['top1_accuracy']
    rows=[['<b>Chỉ số trên test</b>','<b>Baseline B0</b>','<b>Fusion đầy đủ</b>']]
    for label,key,percentage in fields:
        display_label={'Macro-F1 (111 labels)':'Macro-F1 (111 nhãn)','NLL (lower is better)':'NLL (càng thấp càng tốt)'}.get(label,label)
        format_value=pct if percentage else num
        rows.append([display_label,format_value(old[key]),'<b>'+format_value(metrics[key])+'</b>'])
    selected=next(x for x in history if x['epoch']==9)
    story=[p('KẾT QUẢ HỆ THỐNG GEOLOCATION',title),
           p('CS406 - Xử lý ảnh và Ứng dụng | HPC UIT | Job 10312 | 05/11/2026',subtitle),
           p('<b>Đã hoàn tất.</b> Slurm ghi nhận COMPLETED, exit code 0:0. Chạy từ 15:57:01 đến 17:50:16 '
             '(UTC+7), tổng thời gian <b>1 giờ 53 phút 15 giây</b> trên 1 GPU NVIDIA H200 MIG 2g.35gb, 8 CPU và 32 GB RAM.'),
           p('1. Bài toán và dữ liệu',heading),
           p('Dự đoán một trong <b>124 nhãn quốc gia/vùng lãnh thổ</b> từ ảnh đường phố. Có 49.997 ảnh gốc; '
             'sau loại 1 ảnh trùng byte còn 49.996 ảnh: <b>34.997 train / 7.497 validation / 7.502 test</b>. '
             'Test có ground truth cho 111 nhãn; 13 nhãn không có ảnh test. Đầu ra vẫn cạnh tranh trên đủ 124 nhãn.'),
           p('2. Hệ thống đã chạy',heading),
           p('<b>Ngữ cảnh toàn ảnh:</b> EfficientNet-B0 pretrained ImageNet, ảnh 512 × 256, che giao diện trò chơi.<br/>'
             '<b>Biển báo:</b> YOLO11n fine-tune để phát hiện traffic_sign; tối đa 4 crop, mỗi crop 160 × 160, '
             'mã hóa bằng MobileNetV3-small và gộp có mask.<br/>'
             '<b>Vạch đường:</b> OpenCV trích 29 đặc trưng màu trắng/vàng, biên và đoạn thẳng trong ROI; chuẩn hóa bằng train.<br/>'
             '<b>Fusion:</b> ghép đặc trưng, thông tin hiện diện/độ tin cậy biển và cờ vạch đường thành vector 1.924 chiều; '
             'MLP 256 chiều, Dropout 0,4, phân loại 124 nhãn.'),
           p('3. Huấn luyện và kết quả test',heading),
           p('Weighted cross-entropy, AdamW, batch 24, AMP; LR head 5e-4, backbone 3e-5, cosine decay. '
             'Warm-up head 2 epoch; tối đa 30 epoch, early stopping patience 5 theo Macro-F1 validation. '
             f'<b>Dừng sau epoch 14, chọn epoch 9</b> (Macro-F1 validation {num(selected["val_macro_f1_supported"])}).'),
           table(rows,[width*.48,width*.26,width*.26]),Spacer(1,5),
           p(f'<b>Nhận xét:</b> Fusion hiện đạt {pct(metrics["top1_accuracy"])} Top-1, thấp hơn baseline '
             f'{abs(gap)*100:.2f} điểm phần trăm; Macro-F1 cũng thấp hơn. NLL giảm từ {num(old["unweighted_nll"])} '
             f'xuống {num(metrics["unweighted_nll"])}. Chưa có bằng chứng rằng thêm các nhánh đã cải thiện phân loại quốc gia.'),
           p('Hai run dùng cùng manifest/test. Đây là so sánh mô tả: batch size, lịch huấn luyện, kiến trúc head và phần dữ liệu '
             'phụ trợ khác nhau; chưa phải ablation được kiểm soát.',small),
           PageBreak(),p('PHÂN TÍCH VÀ CÁC FILE KẾT QUẢ',title),
           p('4. Diễn biến huấn luyện',heading),
           Image(str(plot),width=width,height=width*2.35/7.2),
           p('Epoch 10-14 không vượt Macro-F1 validation ở epoch 9 nên early stopping hoạt động đúng. '
             'Loss train tiếp tục giảm trong khi NLL validation tăng sau epoch 9, gợi ý xu hướng overfitting. '
             'Checkpoint được chọn theo validation; các số liệu test ở trang 1 được tính từ checkpoint này.',small),
           p('5. Ảnh hưởng của mất cân bằng lớp',heading)]
    cohort_rows=[['<b>Tổng ảnh/nhãn*</b>','<b>Số ảnh test</b>','<b>Top-1</b>','<b>Macro-F1</b>']]
    for key,c in metrics['cohorts_by_unique_image_count'].items():
        cohort_rows.append([key,count(c['samples']),pct(c['top1_accuracy']),num(c['macro_f1_supported'])])
    story += [table(cohort_rows,[width*.31,width*.23,width*.23,width*.23]),
              p('*Nhóm lớp theo tổng số ảnh duy nhất trong toàn dataset. Macro-F1 chỉ trung bình trên các nhãn có ảnh test; '
                'F1 từng lớp vẫn tính cả false positive đến từ các nhóm khác.',small),
              p('6. Nhánh biển báo và vạch đường',heading)]
    det=detector['validation_metrics']
    sign=metrics['cue_subsets']['with_sign']['samples']
    road=metrics['cue_subsets']['with_road_candidate']['samples']
    story += [p(f'YOLO11n đạt <b>mAP50 {pct(det["metrics/mAP50(B)"])}</b>, '
                f'<b>mAP50-95 {pct(det["metrics/mAP50-95(B)"])}</b> trên 120 ảnh validation GTSDB '
                '(480 ảnh train, biển báo Đức, gộp một lớp). Đây là validation dùng để chọn mô hình, '
                'không phải test detection độc lập hoặc kết quả trên toàn thế giới.'),
              p(f'Trong test quốc gia, detector tìm được biển ở {count(sign)}/7.502 ảnh ({pct(sign/7502)}); '
                f'nhánh OpenCV có ứng viên vạch ở {count(road)}/7.502 ảnh ({pct(road/7502)}). '
                'Mask vạch là heuristic, chưa có ground truth phân đoạn. Các nhóm có/không có tín hiệu khác nhau về ảnh; '
                'không dùng chênh lệch độ chính xác giữa các nhóm để suy ra mức cải thiện do từng nhánh.'),
              p('7. Bàn giao và giới hạn',heading),
              p('Gói ZIP gồm <b>best.pt</b> (suy luận, epoch 9), <b>last.pt</b> (trạng thái cuối, epoch 14), '
                'trọng số YOLO, cấu hình, labels, history, metrics, dự đoán 7.502 ảnh, confusion matrix, '
                'bảng theo lớp, cache đặc trưng, snapshot mã nguồn và log Slurm. Không kèm bộ ảnh gốc hoặc virtualenv; '
                'có danh sách phiên bản thư viện. Đã đối chiếu SHA-256 của file ZIP và toàn bộ file bên trong.'),
              p('Dữ liệu chỉ loại trùng byte, chưa kiểm chứng độc lập địa lý hoặc loại hết ảnh gần trùng. '
                'Các lớp ít ảnh vẫn yếu; chưa xác định chắc nguyên nhân Fusion giảm điểm nếu chưa có ablation cùng điều kiện. '
                'Job đã tự kết thúc và trả GPU về scheduler.'),
              p('Nguồn số liệu: runs/fusion_v1/test/metrics.json; history.csv; runs/sign_detector/complete.json; '
                'metadata/slurm_sacct.txt trong ZIP. Baseline lấy từ log Kaggle người dùng đã cung cấp, '
                'đối chiếu cùng manifest; bản trích xuất lưu tại baseline_reference_metrics.json.',small)]
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#D8E1E7')); canvas.setLineWidth(.5)
        canvas.line(18*mm,15*mm,A4[0]-18*mm,15*mm)
        canvas.setFont('VN',9); canvas.setFillColor(gray)
        canvas.drawString(18*mm,10.5*mm,'CS406 | GeoFusion | Job 10312 | Kết quả thực nghiệm')
        canvas.drawRightString(A4[0]-18*mm,10.5*mm,str(doc.page))
    PDF.parent.mkdir(parents=True,exist_ok=True)
    SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,
                      topMargin=16*mm,bottomMargin=20*mm,
                      title='Kết quả GeoFusion - HPC Job 10312',author='Nhóm đồ án CS406').build(story,onFirstPage=footer,onLaterPages=footer)
    pages=PdfReader(str(PDF)).pages
    assert len(pages)==2, f'Expected concise 2-page report, got {len(pages)}'
    extracted='\n'.join(x.extract_text() for x in pages)
    for expected in ['59,00%','0,2722','62,70%','COMPLETED','7.502']:
        assert expected in extracted,expected
    readme=f'''# Kết quả GeoFusion - HPC Job 10312

Đã hoàn tất lúc 17:50:16 ngày 05/11/2026 (UTC+7), Slurm COMPLETED, exit 0:0.
Tổng thời gian: 01:53:15; GPU NVIDIA H200 MIG 2g.35gb; job đã trả tài nguyên.

Fusion dừng ở epoch 14 theo early stopping patience 5. Best epoch: 9.
Test đủ 7.502 ảnh: Top-1 {pct(metrics['top1_accuracy'])}, Top-3 {pct(metrics['top3_accuracy'])},
Top-5 {pct(metrics['top5_accuracy'])}, Macro-F1 {num(metrics['macro_f1_supported'])},
Weighted-F1 {num(metrics['weighted_f1'])}, NLL {num(metrics['unweighted_nll'])}.
Macro-F1 trung bình trên 111 nhãn có ảnh test; mô hình xuất đủ 124 nhãn.

So với EfficientNet-B0 cũ: Top-1 62,70%, Macro-F1 0,3307. Fusion hiện thấp hơn.
Hai run cùng manifest/test nhưng khác cấu hình train, chưa phải ablation được kiểm soát.

## Các file chính

- `GeoFusion_Job10312_HPC_results.zip`: bản xuất trực tiếp từ server, đã kiểm tra SHA-256.
- `HPC/runs/fusion_v1/best.pt`: checkpoint dùng đánh giá/suy luận (epoch 9).
- `HPC/runs/fusion_v1/last.pt`: trạng thái optimizer/scheduler/model cuối (epoch 14).
- `HPC/runs/sign_detector/weights/best.pt`: detector đúng bản đã dùng trích đặc trưng.
- `HPC/runs/fusion_v1/features_provenance.json`: phải để cạnh checkpoint khi suy luận.
- `HPC/runs/fusion_v1/test/metrics.json`: số liệu test gốc.
- `HPC/runs/fusion_v1/test/predictions.csv`: dự đoán từng ảnh test.
- `HPC/runs/fusion_v1/test/per_class.csv`, `confused_pairs.csv`: phân tích theo lớp/cặp nhầm.
- `HPC/runs/fusion_v1/test/confusion_matrix.png`: ma trận nhầm lẫn 124 lớp.
- `HPC/runs/fusion_v1/history.csv`: lịch sử 14 epoch.
- `HPC/runs/fusion_v1/demo/`: ảnh minh họa và dự đoán thực; ví dụ này dự đoán sai ảnh Việt Nam thành Thái Lan.
- `HPC/data/fusion_features_v1/features.npz` và `features.json`: cache đặc trưng hoàn tất.
- `HPC/projects/geoguessr/`: snapshot code, cấu hình và split gốc; không chứa virtualenv hay ảnh gốc.
- `HPC/metadata/environment-freeze.txt`: phiên bản thư viện của môi trường huấn luyện.
- `HPC/metadata/slurm_sacct.txt`: trạng thái hoàn tất do Slurm ghi nhận.
- `HPC/logs/geofusion_10312.out`, `.err`: log đầy đủ.
- `comparison.csv`: so sánh số học với baseline; accuracy chênh lệch theo điểm phần trăm.
- `baseline_reference_metrics.json`, `baseline_reference_source.json`: số liệu baseline và nguồn log.
- `download_verification.json`: kiểm chứng tải xuống.
- Báo cáo PDF: `{PDF.as_posix()}`.

Server giữ nguyên tại `/datastore/binhvp/phucdt/runs/fusion_v1/`.
Bản ZIP server: `/datastore/binhvp/phucdt/exports/GeoFusion_Job10312_HPC_results.zip`.
SHA-256 ZIP: `{verified['sha256']}`.
Đã kiểm tra {verified['verified_files']} file theo manifest trong ZIP.

Ghi chú: log stderr có lỗi dọn thư mục tạm NFS `Errno 16` từ multiprocessing,
nhưng tất cả stage, test và demo hoàn tất, job exit 0:0. Không có thay đổi/retrain trong bước xuất kết quả.
Chạy lại cùng cấu hình sẽ vẫn thấy early stopping đã đạt; không tự tăng epoch để "resume" sau hội tụ.
YOLO chỉ validation trên biển báo Đức; OpenCV dùng heuristic vạch đường; split chưa kiểm chứng độc lập địa lý.
'''
    (BASE/'README_KET_QUA.md').write_text(readme,encoding='utf-8')
    print(json.dumps({'pdf':str(PDF),'pages':len(pages),'result_folder':str(BASE),
                      'top1':metrics['top1_accuracy'],'macro_f1':metrics['macro_f1_supported']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
