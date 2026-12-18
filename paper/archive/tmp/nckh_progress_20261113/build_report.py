from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path('F:/geoguessr')
WORK = ROOT / 'tmp/nckh_progress_20261113'
sys.path.insert(0, str(WORK / 'deps'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Cm, Pt, RGBColor


OUT = ROOT / 'output/nckh_tong_hop_20261113'
OUT.mkdir(parents=True, exist_ok=True)
FIG = WORK / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
EVIDENCE = WORK / 'evidence'
A = ROOT / 'output/analysis'


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def obj(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def pct(value, digits=2):
    return f'{100 * float(value):.{digits}f}'.replace('.', ',')


def pm(row, key):
    return pct(row[key + '_mean']) + ' ± ' + pct(row[key + '_std'])


def metric_table(data, name_key='variant', with_std=False):
    return [[NAMES.get(r[name_key], r[name_key]),
             pm(r, 'top1_accuracy') if with_std else pct(r['top1_accuracy_mean']),
             pm(r, 'macro_f1_supported') if with_std else pct(r['macro_f1_supported_mean']),
             pct(r['macro_f1_1-19_mean']), pct(r['macro_f1_20-99_mean'])] for r in data]


ablation = rows(A / 'streetclip_followup_20261110/ablation/test_mean_std.csv')
geometry = rows(A / 'streetclip_geometry_20261110/test_mean_std.csv')
rerank336 = rows(A / 'streetclip_rerank_20261110/test_mean_std.csv')
rerank504 = rows(A / 'streetclip_rerank_rectangular_20261111/test_mean_std.csv')
probe504 = rows(A / 'streetclip_extensions_20261112/classifier504/test_mean_std.csv')
probe672 = rows(A / 'streetclip_extensions_20261112/resolution672/test_mean_std.csv')
adapt504 = rows(A / 'streetclip_extensions_20261112/adapt504/test_mean_std.csv')
adapt672 = rows(A / 'streetclip_extensions_20261112/adapt_selected/test_mean_std.csv')
prototype = rows(EVIDENCE / 'prototype/test_mean_std.csv')
qwen = rows(EVIDENCE / 'qwen/comparison.csv')
audit = obj(A / 'near_duplicates_20261110_refined/summary.json')
split = obj(ROOT / 'artifacts/streetclip_visual_split_20261110/summary.json')
old_split = obj(ROOT / 'artifacts/baseline124/summary.json')
bench = obj(A / 'streetclip_extensions_20261112/resolution672/benchmark.json')
per_seed = rows(A / 'streetclip_extensions_20261112/lora_per_seed.csv')
NAMES = {
    'reference_la': 'Toàn ảnh 336 cosine LA 0,5', 'E1_linear': 'E1 global 336 linear CE',
    'E3_global_crt': 'E3 global linear cRT', 'E1_HR_linear': 'E1 HR vuông 504 linear CE',
    'E2_linear': 'E2 global và crop linear CE', 'E3_local_crt': 'E3 global và crop linear cRT',
    'rectangular_la': 'Chữ nhật 504 × 224 cosine LA', 'square_hr_la': 'Vuông 504 × 504 cosine LA',
    'global_local_la': 'Global và trung bình crop cosine LA',
    'cosine_ce': 'Cosine CE', 'cosine_la_tau025': 'Cosine LA τ = 0,25',
    'cosine_la_tau05': 'Cosine LA τ = 0,5', 'cosine_la_tau075': 'Cosine LA τ = 0,75',
    'cosine_la_tau1': 'Cosine LA τ = 1', 'linear_natural': 'Linear CE tự nhiên',
    'linear_crt': 'Linear CE lấy mẫu đều theo lớp', 'global': 'Toàn ảnh',
    'mean': 'Rerank trung bình crop', 'classwise': 'Rerank theo ứng viên',
    'baseline': 'Checkpoint trước adaptation', 'head_only': 'Huấn luyện tiếp head', 'lora': 'LoRA và head',
}


def by(data, key, value):
    return next(r for r in data if r[key] == value)


base = by(geometry, 'variant', 'reference_la')
rect = by(geometry, 'variant', 'rectangular_la')
rank = by(rerank504, 'method', 'classwise')
lora = by(adapt672, 'variant', 'lora')
assert len(probe504) == len(probe672) == 7
assert abs(float(lora['macro_f1_supported_mean']) - .620921307505529) < 1e-12
assert split['split_counts'] == {'train': 34997, 'val': 7495, 'test': 7504}

# Scientific figures use the data files above, with sample standard deviations.
font_manager.fontManager.addfont('C:/Windows/Fonts/arial.ttf')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.titleweight': 'bold',
                     'axes.labelcolor': '#222222', 'text.color': '#111111'})
COLORS = ['#7C8794', '#275D88', '#D18A32', '#388472']


def savefig(name):
    plt.savefig(FIG / name, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close()


milestones = [
    ('Global 336 + LA', base), ('Chữ nhật 504 + LA', rect),
    ('504 refit head 100 epoch', by(probe504, 'variant', 'cosine_la_tau05')),
    ('672 + LA', by(probe672, 'variant', 'cosine_la_tau05')),
    ('504 + rerank ứng viên', rank), ('504 + LoRA', by(adapt504, 'variant', 'lora')),
    ('672 + LoRA', lora),
]
fig, ax = plt.subplots(figsize=(8.1, 4.3))
ys = np.arange(len(milestones))
values = [100 * float(r['macro_f1_supported_mean']) for _, r in milestones]
errors = [100 * float(r['macro_f1_supported_std']) for _, r in milestones]
ax.barh(ys, values, xerr=errors, capsize=3, color=[COLORS[0], *[COLORS[1]]*3, COLORS[2], COLORS[3], COLORS[3]])
ax.set(yticks=ys, yticklabels=[n for n, _ in milestones], xlabel='Macro-F1 test (%)', xlim=(0, 72))
ax.invert_yaxis()
ax.grid(axis='x', alpha=.2)
ax.set_axisbelow(True)
for y, value, error in zip(ys, values, errors):
    ax.text(value + error + .7, y, f'{value:.2f}', va='center', fontsize=10)
fig.tight_layout()
savefig('macro_comparison.png')

fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
for ax, (width, height, scene_h) in zip(axes, [(336, 336, 145), (504, 224, 217)]):
    ax.add_patch(plt.Rectangle((0, 0), width, height, color='#DFE3E8'))
    ax.add_patch(plt.Rectangle((0, (height-scene_h)/2), width, scene_h, color='#729BB9'))
    ax.text(width/2, height/2, f'Ảnh thật\n{width} × {scene_h}', ha='center', va='center', fontsize=12)
    ax.set(xlim=(-5, width+5), ylim=(-5, 350), aspect='equal', title=f'Khung {width} × {height}')
    ax.axis('off')
fig.tight_layout()
savefig('letterbox.png')

fig, ax = plt.subplots(figsize=(8, 4.4))
groups = ['1–19 ảnh', '20–99 ảnh', '100–499 ảnh', '500+ ảnh']
keys = ['1-19', '20-99', '100-499', '500+']
series = [('504 gốc', rect), ('504 rerank', rank), ('504 LoRA', by(adapt504, 'variant', 'lora')), ('672 LoRA', lora)]
positions = np.arange(4)
for j, ((name, row), color) in enumerate(zip(series, COLORS)):
    vals = [100*float(row[f'macro_f1_{group}_mean']) for group in keys]
    bars = ax.bar(positions+(j-1.5)*.19, vals, .18, label=name, color=color)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+.7, f'{v:.1f}', ha='center', fontsize=8)
ax.set(xticks=positions, xticklabels=groups, ylabel='Macro-F1 test (%)', ylim=(0,100))
ax.legend(ncol=4, loc='upper center', fontsize=9)
ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
fig.tight_layout(); savefig('cohort_comparison.png')

fig, axes = plt.subplots(1, 2, figsize=(8, 4.5))
for ax, data, title in zip(axes, [probe504, probe672], ['504 × 224', '672 × 294']):
    matrix = np.array([[100*float(r['macro_f1_supported_mean']),100*float(r['macro_f1_1-19_mean'])] for r in data])
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=70, aspect='auto')
    ax.set(xticks=[0,1], xticklabels=['Toàn bộ', '1–19 ảnh'], yticks=range(7),
           yticklabels=['Cos CE','LA 0,25','LA 0,5','LA 0,75','LA 1','Linear CE','Linear cRT'], title=title)
    for i in range(7):
        for j in range(2):
            ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]>45 else 'black')
fig.tight_layout(); savefig('classifier_grid.png')

fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, stage, title in zip(axes, ['adapt504','adapt_selected'], ['LoRA 504 × 224','LoRA 672 × 294']):
    for seed, color in zip((406,407,408), COLORS[1:]):
        history = rows(EVIDENCE / stage / 'lora' / f'seed_{seed}' / 'history.csv')
        ax.plot([int(r['epoch']) for r in history], [100*float(r['val_macro_f1']) for r in history],
                marker='o', label=f'Seed {seed}', color=color)
    ax.set(title=title, xlabel='Epoch', xticks=range(1,7))
    ax.grid(alpha=.2); ax.legend(fontsize=8)
axes[0].set_ylabel('Macro-F1 validation (%)')
fig.tight_layout(); savefig('lora_learning.png')

fig, ax = plt.subplots(figsize=(8, 3.7))
labels_plot=['504 gốc','504 rerank','672 frozen','672 LoRA']
plot_rows=[rect,rank,by(probe672,'variant','cosine_la_tau05'),lora]
for name,row,color in zip(labels_plot,plot_rows,COLORS):
    ax.scatter(100*float(row['top1_accuracy_mean']),100*float(row['macro_f1_supported_mean']),s=75,color=color)
    ax.annotate(name,(100*float(row['top1_accuracy_mean']),100*float(row['macro_f1_supported_mean'])),
                xytext=(6,6),textcoords='offset points',fontsize=10)
ax.set(xlabel='Top-1 test (%)',ylabel='Macro-F1 test (%)',xlim=(84,87.5),ylim=(56.5,64))
ax.grid(alpha=.2)
fig.tight_layout();savefig('accuracy_f1.png')


doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Cm(21.59), Cm(27.94)
section.left_margin = section.right_margin = Cm(2)
section.top_margin = Cm(1.8); section.bottom_margin = Cm(1.8)
section.header_distance = section.footer_distance = Cm(.8)
for name in ('Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption'):
    style = doc.styles[name]
    style.font.name = 'Arial'; style.font.color.rgb = RGBColor(0,0,0)
    rpr=style.element.get_or_add_rPr()
    fonts=rpr.rFonts
    if fonts is None:
        fonts=OxmlElement('w:rFonts');rpr.insert(0,fonts)
    for key in ('ascii','hAnsi','eastAsia','cs'):
        fonts.set(qn('w:'+key),'Arial')
    for border in style.element.get_or_add_pPr().findall(qn('w:pBdr')):
        border.getparent().remove(border)
normal=doc.styles['Normal'];normal.font.size=Pt(11)
normal.paragraph_format.line_spacing=1.12
normal.paragraph_format.space_after=Pt(6)
normal.paragraph_format.widow_control=True
for name,size in [('Title',22),('Subtitle',12),('Heading 1',15),('Heading 2',12),('Heading 3',11)]:
    style=doc.styles[name];style.font.size=Pt(size)
    style.font.bold=name!='Subtitle'
    style.paragraph_format.space_before=Pt(10 if name.startswith('Heading') else 0)
    style.paragraph_format.space_after=Pt(6)
    style.paragraph_format.keep_with_next=True
doc.styles['Caption'].font.size=Pt(9)
doc.styles['Caption'].font.italic=False
doc.styles['Caption'].paragraph_format.space_after=Pt(7)
doc.styles['Caption'].paragraph_format.line_spacing=1.05
footer=section.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
footer.add_run('Trang ').font.size=Pt(9)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)


def p(text, bold=False):
    paragraph=doc.add_paragraph()
    run=paragraph.add_run(text);run.bold=bold
    return paragraph


def h(text, level=1, new_page=False):
    paragraph=doc.add_heading(text,level=level)
    if new_page: paragraph.paragraph_format.page_break_before=True
    return paragraph


def table(headers, body, widths=None, size=9.2, keep_together=False):
    t=doc.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    if widths is None: widths=[17/len(headers)]*len(headers)
    for column,width in zip(t.columns,widths):
        column.width=Cm(width)
    borders=OxmlElement('w:tblBorders')
    for side in ('top','left','bottom','right','insideH','insideV'):
        border=OxmlElement('w:'+side);border.set(qn('w:val'),'single');border.set(qn('w:sz'),'4');border.set(qn('w:color'),'D9D9D9');borders.append(border)
    t._tbl.tblPr.append(borders)
    margins=OxmlElement('w:tblCellMar')
    for side,value in [('top',85),('bottom',85),('left',100),('right',100)]:
        element=OxmlElement('w:'+side);element.set(qn('w:w'),str(value));element.set(qn('w:type'),'dxa');margins.append(element)
    t._tbl.tblPr.append(margins)
    for row_idx,values in enumerate([headers,*body]):
        row=t.rows[0] if row_idx==0 else t.add_row()
        trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
        if row_idx==0: trpr.append(OxmlElement('w:tblHeader'))
        for j,(cell,value,width) in enumerate(zip(row.cells,values,widths)):
            cell.width=Cm(width);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shading=OxmlElement('w:shd');shading.set(qn('w:fill'),'244A67' if row_idx==0 else ('F1F5F8' if row_idx%2==0 else 'FFFFFF'));cell._tc.get_or_add_tcPr().append(shading)
            para=cell.paragraphs[0];para.paragraph_format.space_after=Pt(0);para.paragraph_format.line_spacing=1.06
            if keep_together: para.paragraph_format.keep_with_next=(row_idx<len(body))
            if j>0: para.alignment=WD_ALIGN_PARAGRAPH.CENTER
            run=para.add_run(str(value));run.font.size=Pt(size);run.font.bold=row_idx==0
            run.font.color.rgb=RGBColor.from_string('FFFFFF' if row_idx==0 else '000000')
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    return t


def fig(name, caption, width=16.6):
    paragraph=doc.add_paragraph();paragraph.paragraph_format.keep_with_next=True
    paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(name if isinstance(name,Path) else FIG/name),width=Cm(width))
    doc.add_paragraph(caption,'Caption')


def formula(text):
    paragraph=p(text);paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_together=True
    return paragraph


def ref(number, text, url=None):
    paragraph=p(f'[{number}] {text}')
    paragraph.paragraph_format.keep_together=True
    for run in paragraph.runs: run.font.size=Pt(10)
    if url:
        paragraph.add_run(' ')
        link=OxmlElement('w:hyperlink')
        link.set(qn('r:id'),paragraph.part.relate_to(url,RELATIONSHIP_TYPE.HYPERLINK,is_external=True))
        run=OxmlElement('w:r');rpr=OxmlElement('w:rPr')
        color=OxmlElement('w:color');color.set(qn('w:val'),'255679');rpr.append(color)
        run.append(rpr);text=OxmlElement('w:t');text.text=url;run.append(text);link.append(run);paragraph._p.append(link)


doc.add_paragraph('Báo cáo NCKH','Title')
doc.add_paragraph('Cập nhật thực nghiệm phân loại quốc gia từ ảnh đường phố','Subtitle')
p('Giai đoạn cập nhật từ ngày 08 đến ngày 12 tháng 11 năm 2026\nNgày tổng hợp 13 tháng 11 năm 2026')
p('StreetCLIP chữ nhật 672 × 294 kết hợp classifier cosine, logit adjustment và LoRA đạt 86,48% Top-1 và 62,09 ± 0,26% Macro-F1 trên 7.504 ảnh test. Đây là Macro-F1 cao nhất trong các cấu hình đã hoàn tất ở giai đoạn này. Kết quả là trung bình ba seed 406, 407 và 408.',True)
p('Sau báo cáo gần nhất về job 10680, nhóm đã thử prototype, đánh giá Qwen3-VL-4B trên test có che giao diện, kiểm tra ảnh gần trùng, chia lại dữ liệu, giải thích dự đoán bằng XAI, thay đổi hình học đầu vào, kết hợp crop, rerank Top-5 và adaptation nhẹ của encoder. Báo cáo trình bày cả các cấu hình tăng điểm và các đối chứng có kết quả thấp hơn.')
table(['Mốc trên split mới','Top-1 (%)','Macro-F1 (%)'],[
    ['StreetCLIP toàn ảnh 336 × 336',pct(base['top1_accuracy_mean']),pct(base['macro_f1_supported_mean'])],
    ['StreetCLIP chữ nhật 504 × 224',pct(rect['top1_accuracy_mean']),pct(rect['macro_f1_supported_mean'])],
    ['Chữ nhật 504 và rerank theo ứng viên',pct(rank['top1_accuracy_mean']),pct(rank['macro_f1_supported_mean'])],
    ['Chữ nhật 672 và LoRA',pct(lora['top1_accuracy_mean']),pm(lora,'macro_f1_supported')]], [10,3.1,3.9],10)
p('So với đối chứng StreetCLIP 336 × 336 được huấn luyện lại trên cùng split mới, cấu hình LoRA 672 tăng 8,92 điểm phần trăm Top-1 và 13,75 điểm Macro-F1. So với rerank 504, mức tăng tương ứng là 0,96 và 0,99 điểm. Nhóm cực ít ảnh vẫn là phần khó nhất của bài toán.')
p('Các kết quả 7.502 ảnh test của split cũ được trình bày riêng với các kết quả 7.504 ảnh test của split mới. Ba seed đo biến động do huấn luyện trên cùng phân hoạch dữ liệu. Các giá trị ± là độ lệch chuẩn mẫu, không phải khoảng tin cậy.',False)

h('1 Mốc báo cáo và các câu hỏi nghiên cứu',new_page=True)
p('Báo cáo gần nhất là bản Bao_cao_NCKH trong thư mục nckh_cap_nhat, cập nhật ngày 08/11/2026. Mốc đó kết thúc ở job 10680, với 45 lượt thử ba encoder và năm classifier trên split cũ. StreetCLIP cosine với LA τ = 0,5 đạt 76,88% Top-1 và 48,19% Macro-F1. EfficientNet-B0 đạt 62,73% và 33,12% trên split đó.')
p('Giai đoạn tiếp theo tập trung vào bốn câu hỏi. Prototype toàn ảnh có cải thiện các lớp hiếm không? Hình ảnh đang mất thông tin do độ phân giải và padding đến mức nào? Crop cục bộ có giúp phân biệt những quốc gia đã nằm trong Top-5 không? Khi classifier đã được tối ưu, adaptation nhẹ của StreetCLIP có tăng chất lượng đặc trưng không?')
job_data=[]
descriptions={'11924':'Prototype và XAI trên ba encoder','11926':'Qwen3-VL-4B trên test che giao diện','12397':'XAI cho checkpoint StreetCLIP gốc','12398':'Global HR crop và cRT','12401':'Hình học đầu vào và đối chứng cùng head','12409':'Rerank trên global 336','12718':'Rerank trên global chữ nhật 504','13164':'Bảy classifier trên embedding 504','13165':'Độ phân giải 672 và bảy classifier','13166':'LoRA và tiếp tục head ở 504','13167':'LoRA trên cấu hình chọn theo validation'}
for line in (EVIDENCE/'jobs.txt').read_text().splitlines():
    cells=line.split('|')
    if len(cells)>=7:
        job_data.append([cells[0],descriptions[cells[0]],cells[3],cells[2]])
table(['Job','Nội dung','Thời gian GPU/job','Trạng thái'],job_data,[1.6,8.3,3.5,3.6],9.3)
p('Tất cả 11 job đã hoàn tất với mã thoát 0:0. Thời gian trong bảng là thời gian allocation của từng job, gồm các bước thực hiện trong job. Những job dùng cache có thể chỉ cần vài phút. Các con số này không đại diện cho thời gian suy luận một ảnh.')

h('2 Dữ liệu và giao thức đánh giá',new_page=True)
p('Bài toán nhận một ảnh đường phố và dự đoán một trong 124 nhãn quốc gia hoặc vùng lãnh thổ. Dataset có 49.997 ảnh hợp lệ. Sau khi bỏ một ảnh trùng byte bằng SHA256, mọi thí nghiệm đầy đủ dùng 49.996 ảnh duy nhất. Nhãn được cung cấp theo dữ liệu ban đầu; các nhãn được giữ thống nhất qua các giai đoạn.')
table(['Phân hoạch','Train','Validation','Test','Nhóm ảnh'],[
    ['Split cũ','34.997','7.497','7.502','SHA256'],
    ['Split mới','34.997','7.495','7.504','SHA256 và nhóm gần trùng']], [3.0,2.4,2.7,2.4,6.5],9.8)
p('Train có đủ 124 nhãn. Validation có 106 nhãn có ảnh thật, test có 111 nhãn. Mô hình luôn có 124 đầu ra. Macro-F1 toàn tập lấy trung bình trên các nhãn có ground truth trong split đánh giá; nhãn chưa có ảnh thật được ghi là chưa được đánh giá.')
p('Top-1 tính tỷ lệ ảnh có nhãn đứng đầu đúng; Top-5 tính tỷ lệ ảnh mà nhãn thật nằm trong năm dự đoán. Macro-F1 cho mỗi nhãn trọng số ngang nhau, vì vậy phản ánh chất lượng ở lớp ít ảnh rõ hơn accuracy toàn tập.')
p('Các nhóm 1–19, 20–99, 100–499 và 500+ được xác định bằng số ảnh duy nhất của mỗi nhãn trong toàn dataset. F1 mỗi lớp vẫn tính từ ma trận nhầm lẫn đủ 124 đầu ra, bao gồm false positive đến từ ảnh của các nhóm khác. Việc chỉ lọc ảnh trong nhóm trước khi tính F1 sẽ cho một phép đo khác.')
support=rows(ROOT/'artifacts/streetclip_visual_split_20261110/class_support.csv')
cohorts=[]
for name,lo,hi in [('1–19',1,19),('20–99',20,99),('100–499',100,499),('500+',500,10**8)]:
    selected=[r for r in support if lo<=int(r['unique_images'])<=hi]
    cohorts.append([name,str(len(selected)),str(sum(int(r['test'])>0 for r in selected)),str(sum(int(r['test']) for r in selected))])
table(['Ảnh duy nhất mỗi lớp','Số nhãn toàn dataset','Nhãn có test','Ảnh test'],cohorts,[5.3,4.5,3.5,3.7],10)
p('Nhóm 1–19 chỉ có 36 ảnh test thuộc 24 nhãn. Một ảnh tương đương 2,78 điểm phần trăm accuracy của nhóm; Macro-F1 còn phụ thuộc số dự đoán nhầm vào từng lớp. Vì vậy các khác biệt vài phần mười điểm ở nhóm này cần thêm dữ liệu để kiểm chứng.')
h('2 1 Kiểm tra ảnh gần trùng',2)
p('Nhóm quét pHash DCT trên thumbnail đã che giao diện. Ứng viên có khoảng cách Hamming không quá 7 được so thêm trên vùng cảnh ngoài giao diện. Một cặp được giữ khi MAE màu chuẩn hóa không quá 0,045, tương quan mức xám ít nhất 0,98 và độ lệch chuẩn mức xám của mỗi ảnh ít nhất 8. Điều kiện tương phản giúp giảm các cặp giống nhau chủ yếu vì ảnh tối hoặc vùng đệm.')
table(['Hạng mục','Kết quả'],[
    ['Ảnh đã quét','49.996'],['Ứng viên pHash','1.259 cặp'],['Cặp gần trùng được giữ','210'],
    ['Cặp nằm khác split cũ','87'],['Ảnh test có cặp gần trùng trong train cũ','36'],
    ['Nhóm gần trùng','208 nhóm gồm 417 ảnh'],['Metadata GPS panorama EXIF XMP','Chưa tìm thấy trong bộ ảnh và tệp đi kèm']], [11,6],10)
p('Split mới gom các cặp được giữ vào cùng một phân hoạch. Kiểm tra lại cho thấy cả 87 cặp từng nằm khác split đều đã ở chung split. Việc này kiểm soát các góc chụp gần như giống nhau; chưa xác minh được độc lập địa lý giữa các góc chụp khác nhau của cùng một địa điểm, cũng như mức trùng với dữ liệu tiền huấn luyện StreetCLIP.')
fig(A/'near_duplicates_20261110_refined/train_test_examples.jpg','Hình 1. Ba ví dụ gần trùng giữa train và test của split cũ. Việc gom nhóm sử dụng nội dung ngoài giao diện; các cặp này được đặt chung split trong phân hoạch mới.')
p('Kiểm tra độ nhạy trên dự đoán StreetCLIP cũ cho thấy bỏ riêng 36 ảnh test có cặp gần trùng trong train làm Top-1 trung bình đổi từ 76,88% xuống khoảng 76,84%. Đây là phép tính trên mô hình đã huấn luyện. Đối chứng chính thức của split mới được huấn luyện lại và đạt 77,56% Top-1, 48,34% Macro-F1; thay đổi thành phần test cũng góp phần làm các số đo khác split cũ.')

h('3 Prototype và đối chứng Qwen trên split cũ',new_page=True)
h('3 1 Prototype toàn ảnh',2)
p('Job 11924 dùng embedding toàn ảnh từ StreetCLIP, SigLIP 2 và DINOv2 đã cố định. Với mỗi nhãn, nhóm lấy trung bình các embedding train đã chuẩn hóa rồi chuẩn hóa tâm lớp. Điểm prototype là cosine giữa ảnh và tâm lớp, cùng thang điểm 25 với classifier. Tâm lớp chỉ dùng train. Trọng số phối hợp α được chọn trên validation qua lưới 0; 0,1; 0,2; 0,35; 0,5; 0,75; 1. [1, 11, 12]')
formula('Điểm phối hợp = (1 − α) × điểm classifier + α × điểm prototype')
proto_rows=[]
for r in prototype:
    names={'classifier_only':'Classifier','prototype_only':'Prototype đơn thuần','fusion':'Phối hợp α = 0,1'}
    proto_rows.append([r['encoder'],names[r['method']],r['runs'],pct(r['top1_accuracy_mean']),pct(r['macro_f1_supported_mean']),pct(r['macro_f1_1-19_mean'])])
table(['Encoder','Phương án','n','Top-1','Macro-F1','F1 1–19'],proto_rows,[2.3,4.7,1.0,2.5,3.3,3.2],9.1)
p('Classifier và phối hợp báo trung bình ba seed. Prototype đơn thuần được đánh giá một lần vì tâm lớp cố định theo cùng train split, nên bảng không gán độ lệch chuẩn ba seed cho phương án đó.')
p('StreetCLIP phối hợp prototype tăng Macro-F1 từ 48,19% lên 48,31%, trong khi Top-1 giảm từ 76,88% xuống 76,75%. F1 nhóm 1–19 tăng từ 21,42% lên 21,93%. Mức tăng nhỏ cho thấy tâm toàn lớp bổ sung ít thông tin sau classifier cosine đã học. Với SigLIP 2 và DINOv2, phương án classifier có điểm validation tốt hơn phối hợp; hàng phối hợp α = 0,1 được giữ làm đối chứng thử nghiệm.')
p('Một quốc gia có thể chứa nhiều kiểu cảnh khác nhau. Tâm embedding gộp các kiểu đường, đô thị, nông thôn và khí hậu vào một vector, có thể làm mất các mode riêng. Đây là giả thuyết giải thích kết quả và là cơ sở để cân nhắc prototype theo vùng trong tương lai; giai đoạn này đã thực hiện prototype toàn ảnh.')
h('3 2 Qwen3 VL 4B trên cùng test có che giao diện',2,new_page=True)
p('Job 11926 đánh giá Qwen3-VL-4B-Instruct theo zero-shot với danh sách 124 nhãn trong prompt, trên đúng 7.502 ảnh test của split cũ. Ảnh được che giao diện, letterbox 512 × 256 và qua native processor. Model chạy FP16, SDPA trên một MIG 35 GB, batch 4, tối đa 128 token sinh. StreetCLIP dùng head đã học trên train với letterbox 336 × 336. [9, 10]')
qwen_names={'zero_shot_label_list':'zero-shot danh sách 124 nhãn','linear_ce':'linear CE','cosine_la_tau05':'cosine LA 0,5'}
table(['Mô hình và thiết lập','n','Top-1 (%)','Top-5 (%)','Macro-F1 (%)'],[
    [r['model']+' '+qwen_names.get(r['classifier'],r['classifier']),r['runs'],pct(r['top1_accuracy']),pct(r['top5_accuracy']),pct(r['macro_f1_supported'])] for r in qwen], [8.3,1.0,2.5,2.5,2.7],9.4)
p('Qwen đạt 63,50% Top-1, 82,88% Top-5 và 23,27% Macro-F1. So với StreetCLIP cosine LA trên cùng split, mức chênh là −13,38; −11,99 và −24,93 điểm phần trăm. Phép so này cho biết hiệu quả hai hệ thống trong thiết lập đã chạy. StreetCLIP đã học nhãn của dataset, còn Qwen được hỏi zero-shot; đầu vào, tiền huấn luyện và cách sinh nhãn cũng khác.')
p('Log ghi nhận 0 mẫu sai schema và 148 tên quốc gia ngoài tập nhãn trong các câu trả lời; các tên không hợp lệ được xử lý theo bộ đánh giá. Sai số định dạng chỉ giải thích một phần hạn chế. Một diễn giải có thể là head học có giám sát thích nghi tốt hơn với 124 nhãn và phân bố ảnh của bộ dữ liệu, trong khi Qwen phải sinh danh sách dự đoán từ tri thức tổng quát. Chưa có đối chứng huấn luyện Qwen hoặc phân rã lỗi thị giác và lỗi sinh nhãn để xác định nguyên nhân nhân quả.')

h('4 Các đối chứng global crop và hình học đầu vào',new_page=True)
h('4 1 Chuyển ý tưởng từ tài liệu E1 E1 HR E2 E3',2)
p('Tài liệu ConvNeXt_tiny_report_revised.pdf cung cấp ý tưởng global, tăng độ phân giải, global kết hợp bốn crop và huấn luyện lại classifier cân bằng lớp. Kết quả trong tài liệu là validation của E1 và E1-HR; E2 và E3 ở phần thiết kế. Nhóm chuyển các ý tưởng này sang StreetCLIP với encoder cố định. [8]')
p('E1 dùng global 336 × 336. E1-HR tăng khung vuông lên 504 × 504. E2 ghép embedding global với trung bình bốn embedding crop 336 × 336, chuẩn hóa từng phần trước khi nối thành 1.536 chiều. Bốn crop là các vùng góc có kích thước 65% chiều rộng và chiều cao ảnh, chồng lấn 30% theo mỗi trục. Giao diện được che trên ảnh gốc trước khi cắt; local crop không bị áp lại mặt nạ theo tọa độ mới.')
p('E3 giữ đặc trưng cố định và so huấn luyện linear bằng phân bố tự nhiên với cRT. cRT chọn lớp đồng đều rồi chọn ảnh đồng đều trong lớp, được triển khai bằng lấy mẫu ảnh có trọng số nghịch số ảnh train của lớp. Hai cách lấy mẫu có cùng số lượt rút ảnh mỗi epoch, cùng khởi tạo và ngân sách. [3]')
table(['Cấu hình','Top-1','Macro-F1','F1 1–19','F1 20–99'],metric_table(ablation),[7.8,2.3,2.3,2.3,2.3],9.2)
p('E2 linear CE có Top-1 83,94% nhưng F1 nhóm 1–19 chỉ 9,68%. Chuyển sang E3 local cRT làm Top-1 còn 78,43%, đồng thời tăng Macro-F1 lên 53,03% và F1 nhóm hiếm lên 27,44%. Crop đem lại thông tin có ích, còn cách phân loại quyết định mô hình phân bổ khả năng nhận biết giữa các lớp như thế nào.')
p('Các hàng cosine LA và linear CE đồng thời khác loại head và loss, nên bảng E1–E3 mô tả hệ thống. Các đối chứng giữ cùng head ở phần tiếp theo giúp xác định tác động của đầu vào rõ hơn.')
h('4 2 Giữ cùng cosine LA để thay đổi đầu vào',2,new_page=True)
table(['Đầu vào và biểu diễn','Top-1','Macro-F1','F1 1–19','F1 20–99'],metric_table(geometry),[7.8,2.3,2.3,2.3,2.3],9.2)
p('Khi giữ cosine LA τ = 0,5, đổi từ global 336 vuông sang chữ nhật 504 × 224 tăng Top-1 từ 77,56% lên 84,50% và Macro-F1 từ 48,34% lên 57,98%. Global kết hợp trung bình crop đạt 81,66% và 53,54%. Bản chữ nhật sử dụng một lượt encoder, trong khi global và bốn crop cần năm lượt encoder.')
fig('letterbox.png','Hình 2. Minh họa hình học với ảnh ví dụ 1536 × 662. Phần cảnh được giữ tỷ lệ rồi đệm vào khung. Màu xanh là phần ảnh thật, màu xám là phần đệm; đây là sơ đồ kích thước, không phải ảnh dữ liệu.')
p('Ở ví dụ trên, khung 336 vuông có khoảng 57% diện tích đệm, còn khung chữ nhật 504 × 224 chỉ khoảng 3%. Cả hai có 576 patch 14 × 14, nhưng phần cảnh trong bản chữ nhật lớn hơn. Khung vuông 504 × 504 có 1.296 patch, giữ cảnh gần cùng độ phân giải với khung chữ nhật nhưng Macro-F1 chỉ 50,48%. Kết quả gợi ý cả padding, cách bố trí patch và nội suy positional embedding đều có thể ảnh hưởng; chưa tách riêng được phần đóng góp của mỗi cơ chế.')

h('5 XAI cho checkpoint StreetCLIP gốc',new_page=True)
p('Job 11924 có XAI cho phương án phối hợp prototype. Job 12397 bổ sung XAI trực tiếp cho checkpoint StreetCLIP cosine LA τ = 0,5 của seed 407, trên split cũ. Nhóm chọn 12 ảnh test theo bốn nhóm tần suất lớp, ba lớp khác nhau mỗi nhóm, bằng seed cố định trước khi đọc kết quả dự đoán.')
p('Phương pháp chia ảnh thành lưới 4 × 6, lần lượt che từng ô và đo thay đổi chênh lệch logit giữa nhãn dự đoán đứng đầu với nhãn thứ hai. Hai nhãn đích được cố định khi thực hiện các lần che. Màu đỏ biểu thị vùng mà che đi làm giảm lợi thế của nhãn đứng đầu; màu xanh biểu thị chiều ngược lại. [7]')
formula('Độ nhạy của vùng = chênh lệch logit ảnh gốc − chênh lệch logit sau khi che vùng')
p('Ngoài heatmap, nhóm truy hồi ảnh train gần nhất trong nhãn dự đoán và nhãn đứng thứ hai. Các ảnh truy hồi giúp người đọc đối chiếu hình thức cảnh. Ở checkpoint này, quyết định vẫn do classifier tính từ embedding ảnh; các ảnh minh họa được tìm sau dự đoán.')
fig(A/'streetclip_followup_20261110/xai/06_20_99/explanation.png',
    'Hình 3. Ảnh Slovenia được dự đoán đúng. Heatmap đo ảnh hưởng đến chênh lệch Slovenia so với Slovakia. Vùng đường cong và khu vực cánh đồng có độ nhạy đáng chú ý. Hai ảnh dưới là các ví dụ train được truy hồi theo embedding.')
p('Heatmap thể hiện độ nhạy với phép che đã chọn. Việc một vùng chứa đường hoặc cây có màu đỏ chưa đủ để gán ý nghĩa ngữ nghĩa chính xác cho mô hình. Kết luận về một vật thể cụ thể cần đối chiếu vùng nhỏ hơn hoặc annotation của người.')
fig(A/'streetclip_followup_20261110/xai/05_20_99/explanation.png',
    'Hình 4. Ảnh Iceland bị dự đoán thành Finland. Những vùng củng cố nhãn Finland cũng có thể xuất hiện trên ảnh của Iceland. XAI giúp khảo sát lý do mô hình ưu tiên một nhãn, kể cả khi dự đoán đó sai.')
xai=rows(A/'streetclip_followup_20261110/xai/summary.csv')
p('Trên 12 ca mô tả, che đồng thời ba ô có độ nhạy cao nhất làm giảm chênh lệch logit trung bình 1,382, còn che ba ô ngẫu nhiên có trung bình −0,007. Mỗi ảnh chỉ có tám phép rút ngẫu nhiên để đối chiếu. Do ba ô nổi bật được chọn từ chính kết quả occlusion, phép so này là kiểm tra độ nhạy mang tính mô tả; nó chưa phải đánh giá faithfulness độc lập trên toàn test.')
p('Giai đoạn hiện tại đã có XAI trực tiếp cho bản StreetCLIP gốc và bản prototype. Chưa xuất XAI tương ứng cho checkpoint LoRA 672, nên các hình trong phần này được gắn rõ với mô hình và split cũ.')

h('6 Rerank Top 5 bằng bốn crop E2',new_page=True)
p('Rerank dùng classifier toàn ảnh để tạo một danh sách năm ứng viên cố định cho mỗi ảnh. Một local classifier học trên bốn crop E2 và bổ sung điểm để đổi thứ tự trong danh sách đó. Nhóm so hai cách gộp local có cùng số crop, kích thước crop, số tham số head, khởi tạo và ngân sách huấn luyện.')
p('Ở cách trung bình, nhóm lấy trung bình bốn embedding đã chuẩn hóa rồi đưa qua cosine head. Ở cách theo ứng viên, cosine head chấm từng crop cho từng nhãn, sau đó gộp bốn điểm bằng log-mean-exp với temperature 1. Cách gộp sau cho phép các ứng viên được hỗ trợ bởi các crop khác nhau; đây là một phép gộp mềm, không phải chọn cứng duy nhất một crop.')
formula('l(c) = log[Σ exp(zᵢ(c)) / 4]       S(c) = g(c) + λ l(c)')
p('Local head được học tối đa 60 epoch, với điểm train g(c) + 0,5 l(c) trên đủ 124 lớp và LA τ = 0,5 trong loss. Hệ số suy luận λ được chọn trên validation từ 0; 0,125; 0,25; 0,5; 0,75; 1; 1,5, cùng với checkpoint epoch. Tại test, chỉ năm ứng viên từ global được xếp lại. Hai cách gộp có các head được huấn luyện riêng, nên kết quả so các hệ thống đã học tương ứng.')
rerank_body=[]
for size,data in [('336 × 336',rerank336),('504 × 224',rerank504)]:
    for row in data:
        rerank_body.append([size+' '+NAMES[row['method']],pct(row['top1_accuracy_mean']),pm(row,'macro_f1_supported'),pct(row['macro_f1_1-19_mean']),pct(row['macro_f1_20-99_mean'])])
table(['Global và cách rerank','Top-1','Macro-F1 ± std','F1 1–19','F1 20–99'],rerank_body,[7.3,2.1,3.4,2.1,2.1],9.1)
p('Ở global 336, rerank theo ứng viên đạt 55,22% Macro-F1, tăng 6,87 điểm so với global dùng riêng. Khi đổi global sang chữ nhật 504, phương án này đạt 61,10%, tăng 3,12 điểm so với global chữ nhật. Rerank trung bình crop đạt 60,05% Macro-F1 và Top-1 85,60%, nhỉnh hơn Top-1 85,51% của cách theo ứng viên.')
p('Với global chữ nhật, rerank theo ứng viên tăng F1 nhóm 1–19 từ 31,05% lên 37,49%, còn nhóm 20–99 tăng từ 55,07% lên 57,34%. Trung bình crop có F1 nhóm 20–99 cao hơn, đạt 57,78%, nhưng nhóm cực hiếm chỉ đạt 31,80%. Hai cách gộp tạo ra đánh đổi giữa các nhóm lớp.')
p('Top-5 giữ nguyên trong từng bộ đối chứng, lần lượt là 95,20% cho global 336 và 97,09% cho global chữ nhật 504. Khi nhãn thật nằm ngoài danh sách năm ứng viên, rerank không thể đưa nhãn đó trở lại. Các xác suất trong file dự đoán rerank được chuẩn hóa trong năm ứng viên, vì vậy không dùng trực tiếp như xác suất trên đủ 124 lớp để so calibration với một classifier thông thường.')
p('Job 12409 cần 46 phút 20 giây vì trích đủ embedding bốn crop trước khi train. Job 12718 chỉ cần 1 phút 2 giây vì tái sử dụng cache đã kiểm tra hash cho toàn bộ 49.996 ảnh và thay global bằng cache chữ nhật. Chênh lệch thời gian job chủ yếu do tái sử dụng đặc trưng.')

h('7 Tối ưu classifier và tăng độ phân giải chữ nhật',new_page=True)
p('Job 13164 dùng embedding 504 × 224 đã cache; job 13165 trích thêm embedding 672 × 294. Cả hai chạy bảy classifier, mỗi classifier ba seed, tổng cộng 42 lượt huấn luyện. Encoder StreetCLIP giữ cố định. Các classifier có ngân sách 100 epoch, chọn checkpoint theo Macro-F1 validation; patience được đặt 101 để các đối chứng có cùng ngân sách tối đa.')
p('Năm cấu hình cosine gồm CE và LA ở τ = 0,25; 0,5; 0,75; 1, cùng lấy mẫu shuffle. Hai cấu hình linear CE dùng lấy mẫu tự nhiên có hoàn lại và lấy mẫu đều theo lớp có hoàn lại. Mỗi cặp natural/cRT giữ cùng số lượt rút ảnh, cùng head ban đầu và số epoch. Tần suất cho LA chỉ lấy từ train. [2, 3]')
formula('Loss huấn luyện = CE(z + τ log π, y)       π(c) = số ảnh train lớp c / tổng ảnh train')
p('Khi đánh giá, classifier dùng logits gốc. Tăng τ làm prior correction mạnh hơn trong loss nhưng kết quả không tăng đơn điệu, vì mô hình có thể dự đoán quá nhiều ảnh vào một số lớp hiếm và làm giảm precision.')
h('7 1 Kết quả đầy đủ tại 504 nhân 224',2)
table(['Classifier','Top-1','Macro-F1','F1 1–19','F1 20–99'],metric_table(probe504),[7.2,2.45,2.45,2.45,2.45],9.3)
p('LA τ = 0,5 tiếp tục được chọn theo validation, đạt 58,97% Macro-F1 test. Đây là lần refit với ngân sách cố định 100 epoch. Checkpoint seed 406 được chọn ở epoch 26 thay cho epoch 13 của bản chữ nhật trước, trong khi hai seed còn lại vẫn ở epoch 25 và 24. Vì vậy mức tăng từ 57,98% lên 58,97% còn phản ánh thay đổi ngân sách và dừng sớm, cùng quy tắc lựa chọn checkpoint, dù loại head và τ giữ nguyên.')
h('7 2 Kết quả đầy đủ tại 672 nhân 294',2)
table(['Classifier','Top-1','Macro-F1','F1 1–19','F1 20–99'],metric_table(probe672),[7.2,2.45,2.45,2.45,2.45],9.3)
p('LA τ = 0,5 cũng được chọn ở 672 × 294, đạt 86,23% Top-1 và 59,79% Macro-F1. So với cùng classifier refit ở 504, Top-1 tăng 1,69 điểm, Macro-F1 tăng 0,82 điểm. Tuy nhiên F1 nhóm 1–19 giảm từ 33,17% xuống 29,72%. Tăng chi tiết giúp tổng thể nhưng vẫn cần theo dõi từng nhóm lớp.')
p('Linear CE tự nhiên ở 672 đạt Top-1 cao nhất trong nhóm thử nghiệm này, 86,82%, nhưng Macro-F1 chỉ 54,93% và F1 nhóm cực hiếm 16,63%. Nếu chọn theo accuracy chung, hệ thống có thể bỏ qua một phần năng lực nhận biết lớp hiếm mà mục tiêu nghiên cứu đang ưu tiên.')
fig('classifier_grid.png','Hình 5. Macro-F1 test của bảy classifier trên hai độ phân giải. Mỗi ô là trung bình ba seed; hai cột thể hiện toàn bộ nhãn có test và nhóm 1–19 ảnh. τ = 0,5 là điểm cân bằng tốt nhất trong lưới đã thử.')
h('7 3 Chi phí của độ phân giải lớn hơn',2)
table(['Kích thước','Patch','Ảnh mỗi giây','VRAM đỉnh GiB'],[
    [str(r['width'])+' × '+str(r['height']),r['patches'],f"{r['images_per_second']:.2f}".replace('.',','),f"{r['peak_allocated_gib']:.2f}".replace('.',',')] for r in bench['results']], [5,3,4.5,4.5],10)
p('Đo trên NVIDIA H200 MIG 2g.35gb, cùng 32 ảnh validation và batch 4, đầu vào 672 đạt khoảng 44,96 ảnh/giây so với 64,04 ảnh/giây của 504, tức throughput giảm khoảng 30%. Phép đo gồm resize, processor, chuyển tensor và forward encoder; đã bỏ thời gian đọc ảnh từ đĩa. Đây là một lần đo trong cùng allocation, áp dụng cho trích đặc trưng frozen, chưa đại diện chi phí toàn bộ train LoRA hoặc hệ thống triển khai.')

h('8 Adaptation nhẹ bằng LoRA',new_page=True)
p('Job 13166 bắt đầu từ các checkpoint chữ nhật 504 gốc. Job 13167 đợi 13164 và 13165 thành công, chọn kích thước và classifier theo Macro-F1 validation trung bình ba seed. Cấu hình được chọn là 672 × 294, cosine LA τ = 0,5. Trong mỗi job, nhóm so checkpoint trước adaptation, huấn luyện tiếp riêng head và LoRA kết hợp head.')
p('LoRA thêm một cập nhật ma trận hạng thấp vào Q và V của hai block cuối của StreetCLIP ViT-L/14. Ma trận B được khởi tạo bằng 0 để đầu ra lúc bắt đầu trùng với mô hình nền. Với rank 8, alpha 16 và hidden size 1.024, bốn lớp Q/V có tổng 65.536 tham số adapter; head cosine có 95.232 tham số. Trọng số pretrained còn lại cố định. Đây là cách triển khai LoRA trên encoder thị giác, dựa trên nguyên lý LoRA và hướng adaptation nhẹ cho long-tail trong LIFT. [4, 5]')
formula('W hiệu dụng = W cố định + (α / r) BA       r = 8       α = 16')
table(['Thiết lập adaptation','Giá trị'],[
    ['Epoch tối đa mỗi seed và phương án','6'],['Micro batch và effective batch','8 và 32 qua tích lũy gradient'],
    ['Optimizer','AdamW'],['LR head và LoRA','1e-4 cho mỗi nhóm'],['Weight decay','Head 1e-4, LoRA 0'],
    ['Loss và lấy mẫu của cấu hình được chọn','Cosine LA τ = 0,5, shuffle'],
    ['Tiền xử lý','Che giao diện, giữ tỷ lệ, letterbox đúng kích thước'],
    ['Lựa chọn checkpoint','Macro-F1 validation, gồm cả epoch 0'],
    ['Tiếp tục khi gián đoạn','last.pt chứa optimizer, scheduler, AMP scaler và epoch']], [7,10],9.8)
p('Head-only dùng embedding frozen đã cache. LoRA đọc ảnh gốc và trích embedding online để truyền gradient. Hai nhánh dùng cùng thứ tự rút mẫu theo seed, learning rate head, effective batch và ngân sách epoch; không thêm augmentation ngẫu nhiên vào riêng nhánh LoRA. So sánh head-only giúp khảo sát liệu cải thiện có chỉ đến từ việc cho classifier thêm lượt cập nhật hay không.')
h('8 1 Kiểm tra thực thi và tính lặp lại',2)
p('Trước khi nộp, nhóm kiểm tra LoRA cho cùng đầu ra ở khởi tạo, chỉ adapter nhận cập nhật, lựa chọn cấu hình dùng validation, tích lũy gradient ở batch cuối và resume optimizer/scheduler qua gián đoạn giả lập. Trong allocation, mỗi run kiểm tra backward FP16 trên batch 8 trước khi train đầy đủ.')
p('Cosine giữa embedding online ở khởi tạo và cache trên 16 ảnh train có giá trị nhỏ nhất trên 0,9999998 ở cả hai độ phân giải. Log xác nhận 65.536 tham số encoder được học. VRAM đỉnh ghi trong các epoch train lớn nhất khoảng 1,84 GiB ở 504 và 2,17 GiB ở 672, với phần lớn encoder cố định và micro batch 8.')
p('Qua 18 epoch của ba seed, GradScaler bỏ qua tổng cộng 6 bước cập nhật ở job 504 và 5 bước ở job 672 khi kiểm soát gradient FP16. Mỗi job có khoảng 19.692 nhóm cập nhật dự kiến, nên tỷ lệ này dưới 0,04%. Ngân sách epoch giống nhau nhưng số bước thực hiện của nhánh AMP có thể lệch nhẹ so với head-only. Các run cũng có cảnh báo FlashAttention backward mang yếu tố không deterministic; seed và hash được lưu để truy vết, còn khả năng lặp lại bit tuyệt đối cần một đối chứng deterministic riêng.').paragraph_format.keep_together=True
h('8 2 Kết quả adaptation trên ba seed',2)
adapt_body=[]
for size,data in [('504 × 224',adapt504),('672 × 294',adapt672)]:
    for row in data:
        adapt_body.append([size+' '+NAMES[row['variant']],pct(row['top1_accuracy_mean']),pm(row,'macro_f1_supported'),pct(row['macro_f1_1-19_mean']),pct(row['macro_f1_20-99_mean'])])
table(['Độ phân giải và phương án','Top-1','Macro-F1 ± std','F1 1–19','F1 20–99'],adapt_body,[7.2,2.2,3.4,2.1,2.1],9.2)
p('LoRA 504 tăng Macro-F1 từ 57,98% lên 60,50%, tăng 2,52 điểm, còn head-only đạt 57,93%. Nhóm 20–99 ảnh đạt 58,39%, cao hơn cả rerank 504 và LoRA 672 trong những cấu hình đối chiếu chính. Cấu hình 504 LoRA vẫn có Macro-F1 tổng thể thấp hơn rerank 504 theo ứng viên 0,60 điểm.')
p('LoRA 672 tăng Macro-F1 từ 59,79% lên 62,09%, tăng 2,31 điểm. Top-1 tăng từ 86,23% lên 86,48%. F1 nhóm 1–19 tăng mạnh từ 29,72% lên 37,63%; nhóm 20–99 tăng từ 57,26% lên 57,64%. Head-only ở 672 chọn epoch 0 cho cả ba seed, sau khi đã chạy đủ sáu epoch, nên giữ đúng kết quả checkpoint khởi đầu.')
fig('lora_learning.png','Hình 6. Đường học Macro-F1 trên validation của LoRA qua sáu epoch. Các đường là từng seed; hình này dùng validation, còn các bảng điểm chính dùng test sau lựa chọn checkpoint.')
seed_body=[]
for row in per_seed:
    if row['method']=='lora':
        seed_body.append(['504 × 224' if row['stage']=='adapt504' else '672 × 294',row['seed'],row['epoch'],pct(row['top1']),pct(row['macro_f1']),pct(row['rare_f1'])])
table(['Kích thước','Seed','Epoch chọn','Top-1','Macro-F1','F1 1–19'],seed_body,[3.4,1.6,2.4,3.0,3.3,3.3],9.6,keep_together=True)
p('Ba seed LoRA 672 đạt Macro-F1 61,82%; 62,33%; 62,13%, đều chọn epoch 6 theo validation. Kết quả cho thấy cải thiện ở cả ba lần huấn luyện trên cùng split. Việc checkpoint tốt nhất nằm ở epoch cuối tạo cơ sở để thử ngân sách dài hơn ở nghiên cứu tiếp theo, với lịch LR và đối chứng được chốt trước khi mở test.')
h('9 So sánh các phương pháp hoàn chỉnh')
main_rows=[['336 global cosine LA',base],['504 chữ nhật cosine LA',rect],
           ['504 rerank theo ứng viên',rank],['672 frozen cosine LA',by(probe672,'variant','cosine_la_tau05')],
           ['504 LoRA',by(adapt504,'variant','lora')],['672 LoRA',lora]]
table(['Phương pháp','Top-1','Top-5','Macro-F1 ± std'],[
    [name,pct(r['top1_accuracy_mean']),pct(r['top5_accuracy_mean']),pm(r,'macro_f1_supported')] for name,r in main_rows], [7.3,2.7,2.7,4.3],10)
fig('macro_comparison.png','Hình 7. Macro-F1 trên cùng test split mới của các nhánh đã hoàn thành. Thanh sai số là độ lệch chuẩn mẫu qua ba seed. Các hàng là những hệ thống đối chứng riêng; mức tăng của từng hàng không được cộng dồn thành hiệu quả của một mô hình đã ghép tất cả thành phần.')
p('LoRA 672 đạt Macro-F1 cao nhất trong tập thử nghiệm đã hoàn tất, hơn rerank theo ứng viên 0,99 điểm và hơn global 336 trên split mới 13,75 điểm. Top-1 của LoRA 672 là 86,48%, còn linear CE 672 có Top-1 86,82% với Macro-F1 54,93%. Do mục tiêu ưu tiên chất lượng cân bằng giữa các nhãn, LoRA 672 là cấu hình chính phù hợp nhất theo bằng chứng hiện có.')
fig('accuracy_f1.png','Hình 8. Đánh đổi giữa Top-1 và Macro-F1 của bốn cấu hình chính trên cùng test. Sự thay đổi của hai chỉ số được xem đồng thời khi đánh giá một hướng cải tiến.')
h('9 1 Các lớp ít ảnh',2)
fig('cohort_comparison.png','Hình 9. Macro-F1 theo bốn nhóm số ảnh duy nhất mỗi lớp. Nhóm 1–19 có 36 ảnh test, nhóm 20–99 có 269 ảnh test; hai nhóm còn lại có 1.040 và 6.159 ảnh test. F1 của mỗi lớp tính cả false positive từ những nhóm khác.')
p('So với rerank 504, LoRA 672 tăng F1 nhóm 1–19 từ 37,49% lên 37,63%, chỉ 0,14 điểm; nhóm 20–99 tăng từ 57,34% lên 57,64%, khoảng 0,31 điểm. Vì vậy chưa đủ cơ sở để nói LoRA đã vượt rerank rõ rệt ở nhóm cực hiếm. Lợi thế Macro-F1 toàn tập còn đến từ nhóm 100–499 và 500+ ảnh, vốn đạt lần lượt 67,10% và 86,42% ở LoRA 672.')
p('Paired comparison với checkpoint 672 trước adaptation cho thấy LoRA sửa thêm ròng 14, 25 và 18 dự đoán trên toàn test ở ba seed. Trong nhóm 1–19, các mức ròng là 5, 4 và 4 ảnh đúng thêm; ở nhóm 20–99 là 10, 12 và 11. Chênh lệch accuracy có thể nhỏ trong khi Macro-F1 tăng, vì số lỗi, false positive và true positive được phân bố lại giữa các nhãn.')

h('10 Những kết luận được hỗ trợ và giới hạn còn lại')
p('Kết quả hỗ trợ ba nhận định thực nghiệm. Thứ nhất, hình học đầu vào là một thành phần ảnh hưởng lớn đến chất lượng StreetCLIP trên ảnh đường phố rộng. Thứ hai, crop cung cấp tín hiệu bổ sung khi được gộp và phân loại phù hợp; rerank đặc biệt hữu ích khi nhãn đúng đã nằm trong Top-5. Thứ ba, LoRA trên Q/V hai block cuối giúp cải thiện hơn việc chỉ kéo dài huấn luyện head trong thiết lập đã thử.')
p('Các đối chứng cũng ghi nhận những hướng có lợi ích hạn chế. Prototype toàn ảnh chỉ tăng rất ít Macro-F1 của StreetCLIP và không tăng chất lượng hai encoder còn lại. Linear CE có thể đạt accuracy cao nhưng F1 nhóm cực hiếm thấp. Tăng τ lên 0,75 hoặc 1 làm giảm kết quả trong lưới hiện tại. cRT giúp một số nhóm ít ảnh nhưng chưa vượt cosine LA τ = 0,5 về Macro-F1 tổng thể trong các job classifier chữ nhật.')
p('Phân hoạch mới đã xử lý các cặp gần trùng phát hiện được, nhưng thiếu GPS và panorama ID nên chưa chứng minh độc lập địa lý. pHash và kiểm tra tương đồng đang ưu tiên những ảnh gần cùng góc nhìn. Dữ liệu StreetCLIP pretrained có thể giao nhau về vị trí hoặc nguồn ảnh với dataset; giai đoạn này chưa kiểm tra được giao nhau đó.')
p('Các mô hình có 124 đầu ra nhưng test chỉ có 111 nhãn có ảnh thật. Vì vậy phát biểu về năng lực trên đủ 124 nhãn cần thêm mẫu đánh giá cho các lớp chưa được phủ. Nhóm cực hiếm có số mẫu quá nhỏ để suy ra mức cải thiện ổn định theo từng quốc gia.')
p('Ba seed cùng một split phản ánh biến động từ huấn luyện, còn biến động khi lấy một tập ảnh hoặc nhóm địa điểm mới chưa được đo. Độ lệch chuẩn thấp của một head đã hội tụ không đồng nghĩa với độ bất định thống kê nhỏ trên ảnh mới. Nên bổ sung paired bootstrap theo nhóm ảnh và một tập kiểm chứng độc lập để lượng hóa độ chắc chắn của chênh lệch.')
p('Trong quá trình nghiên cứu, bảng test đã được xem nhiều lần để định hướng các thí nghiệm tiếp theo. Validation vẫn là nơi chọn checkpoint và tham số trong code, nhưng việc lựa chọn hướng nghiên cứu theo kết quả test khiến test hiện tại mang tính benchmark phát triển. Một tập kiểm chứng chưa dùng để chọn hướng sẽ cần thiết cho kết luận tổng quát và công bố khoa học.')
p('Qwen và StreetCLIP có mức giám sát, processor và cách đưa ra nhãn khác nhau. Các kết quả trong báo cáo mô tả hệ thống đã chạy trên cùng ảnh. Các số country-level theo ngưỡng khoảng cách trong paper tọa độ cũng có định nghĩa khác accuracy theo đúng nhãn quốc gia của nghiên cứu này. Báo cáo chưa có đối chứng đủ điều kiện để tuyên bố state of the art trên benchmark công bố.')

h('11 Các bước tiếp theo từ kết quả hiện có',new_page=True)
p('Ưu tiên đầu tiên là kết hợp encoder LoRA 672 với rerank đã có đối chứng. Cần trích lại embedding crop bằng encoder sau LoRA hoặc giữ crop encoder frozen như một nhánh riêng được khai báo rõ, sau đó so baseline LoRA, rerank trung bình và rerank theo ứng viên trên cùng danh sách ứng viên. Các crop, số lượt encoder và cách chọn λ phải được giữ tương ứng giữa các đối chứng.')
p('Ưu tiên thứ hai là kiểm tra ngân sách adaptation dài hơn. Cả ba seed 672 hiện chọn epoch 6, nên có thể thử tiếp một lịch 10–12 epoch hoặc một LR nhỏ hơn với head-only control tương ứng. Việc này cần xuất phát từ cùng checkpoint khởi tạo đã chốt và chọn số epoch bằng validation. Chưa có kết quả cho thử nghiệm này.')
p('Ưu tiên thứ ba là phân tích lỗi theo từng nhãn và bằng chứng cục bộ. Nhóm có thể xuất occlusion map trên đúng checkpoint LoRA, đối chiếu các cặp nhãn hay nhầm, rồi thử crop hướng theo bằng chứng hoặc pooling theo vùng đường, công trình, cây cối. Các cách chọn vùng cần đối chứng crop ngẫu nhiên và crop cố định có cùng diện tích và ngân sách để đo phần đóng góp của lựa chọn vùng. [7]')
p('Đối với các lớp 1–19 ảnh, tăng số ảnh độc lập theo địa điểm và nguồn có thể quan trọng hơn việc tăng số crop của cùng một ảnh. Kế hoạch dữ liệu cần giữ lại nhóm địa điểm hoặc nguồn ảnh làm kiểm chứng, kiểm tra gần trùng với train và báo đủ coverage từng lớp. Trong khi chưa có thêm ảnh, báo cáo nên giữ cả điểm từng lớp, confusion matrix và các ca sửa sai thay vì chỉ nêu trung bình nhóm.')
p('Các hướng ở phần này là đề xuất cho giai đoạn sau. Các job đã hoàn tất trong báo cáo kết thúc ở LoRA 672; hiện chưa có kết quả cho LoRA kết hợp rerank, crop theo XAI, prototype theo vùng, OCR hay semantic pooling trong pipeline StreetCLIP mới.')

h('12 Tài liệu tham khảo',new_page=True)
references=[
    (1,'Lukas Haas, Silas Alberti và Michal Skreta. Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization. 2023. Cơ sở của StreetCLIP.','https://arxiv.org/abs/2302.00275'),
    (2,'Aditya Krishna Menon và cộng sự. Long-tail learning via logit adjustment. ICLR 2021.','https://arxiv.org/abs/2007.07314'),
    (3,'Bingyi Kang và cộng sự. Decoupling Representation and Classifier for Long-Tailed Recognition. ICLR 2020. Cơ sở đối chứng cRT.','https://arxiv.org/abs/1910.09217'),
    (4,'Edward J. Hu và cộng sự. LoRA Low-Rank Adaptation of Large Language Models. ICLR 2022. Báo cáo tái sử dụng nguyên lý cập nhật hạng thấp cho encoder thị giác.','https://arxiv.org/abs/2106.09685'),
    (5,'Jiang-Xin Shi và cộng sự. Long-Tail Learning with Foundation Model Heavy Fine-Tuning Hurts. ICML 2024. Định hướng adaptation nhẹ cho long-tail.','https://proceedings.mlr.press/v235/shi24g.html'),
    (6,'Baifeng Shi và cộng sự. When Do We Not Need Larger Vision Models. ECCV 2024. Cơ sở nghiên cứu tăng thang ảnh với encoder cố định; các job hiện tại là đối chứng resize và crop riêng.','https://arxiv.org/abs/2403.13043'),
    (7,'Emilie Durrieu, Christophe Hurter, Philippe Muller và Victor Boutin. Object-Level Explanations for Image Geolocation Models a GeoGuessr use-case. Preprint 2026.','https://arxiv.org/abs/2605.00912'),
    (8,'ConvNeXt_tiny_report_revised.pdf. Tài liệu thực nghiệm nội bộ do thành viên cung cấp, gồm E1, E1-HR và thiết kế E2, E3. Kết quả trong tài liệu là validation; nghiên cứu này chuyển ý tưởng sang StreetCLIP.',None),
    (9,'Qwen Team. Qwen3-VL-4B-Instruct model card. Checkpoint được dùng cho đối chứng zero-shot, revision được cố định trong cấu hình job.','https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct'),
    (10,'Siddhant Bharadwaj và cộng sự. Where Do Vision-Language Models Fail World Scale Analysis for Image Geolocalization. Preprint 2026. Tài liệu tham khảo về đánh giá VLM country-level.','https://arxiv.org/abs/2604.16248'),
    (11,'Michael Tschannen và cộng sự. SigLIP 2 Multilingual Vision-Language Encoders with Improved Semantic Understanding Localization and Dense Features. 2025.','https://arxiv.org/abs/2502.14786'),
    (12,'Maxime Oquab và cộng sự. DINOv2 Learning Robust Visual Features without Supervision. TMLR 2024.','https://arxiv.org/abs/2304.07193'),
]
for number,text,url in references: ref(number,text,url)
p('Các số liệu thực nghiệm riêng của nhóm lấy từ các CSV, JSON, checkpoint metadata và log của các job nêu trong phụ lục. Bài báo tham khảo cung cấp cơ sở phương pháp; điểm của các paper không được thay thế cho kết quả chạy của nhóm.')

h('Phụ lục Nguồn số liệu và khả năng truy vết',new_page=True)
p('Mốc báo cáo trước là output/nckh_cap_nhat/Bao_cao_NCKH.docx ngày 08/11/2026. Các bảng test mới có cùng manifest SHA256 dưới đây; hai job prototype và Qwen dùng manifest cũ đã nêu ở phần dữ liệu.')
p('Manifest split mới\n'+split['manifest_sha256'])
p('Manifest split cũ\n'+old_split['manifest_sha256'])
sources=[
    ['11924','prototype_xai_20261108_193328/test_mean_std.csv'],
    ['11926','qwen_matched_20261108_195900/comparison.csv'],
    ['12397','streetclip_followup_20261110_183539/xai/summary.csv'],
    ['12398','streetclip_followup_20261110_183539/ablation/test_mean_std.csv'],
    ['12401','streetclip_geometry_20261110_185627/geometry/test_mean_std.csv'],
    ['12409','streetclip_rerank_20261110_191445/rerank/test_mean_std.csv'],
    ['12718','streetclip_rerank_rectangular_20261111_175051/rerank_rectangular/test_mean_std.csv'],
    ['13164 đến 13167','streetclip_extensions_20261112_141508/{stage}/test_mean_std.csv'],
]
table(['Job','Đường dẫn tương đối trong runs'],sources,[3.0,14.0],8.7)
p('Thư mục runs nằm trong /datastore/binhvp/DinhThienPhuc. Các stage của suite cuối gồm classifier504, resolution672, adapt504 và adapt_selected. Mỗi run có checkpoint, history, metric theo lớp và confusion matrix; các job adaptation có paired_changes.csv, job resolution có benchmark.json. Workspace trước đó dùng tên phucdt và đã được di chuyển sang DinhThienPhuc, vì vậy một số metadata lịch sử còn lưu tiền tố cũ.')
p('Code chính gồm geofusion/streetclip_ablation.py, streetclip_views.py, streetclip_geometry.py, streetclip_rerank.py, streetclip_extensions.py và streetclip_adapt.py. Cache có hash ảnh, thứ tự đường dẫn, model revision và hash trọng số. Các source snapshot và output của từng suite được lưu riêng để truy lại cấu hình đã thực thi.')
p('Đơn vị báo cáo trong các bảng là phần trăm; chênh lệch hai tỷ lệ được diễn đạt bằng điểm phần trăm. Số liệu được tính từ giá trị đầy đủ trước khi làm tròn. Tất cả biểu đồ được dựng từ bảng số liệu tương ứng, còn ảnh XAI và ảnh gần trùng được lấy từ output kiểm tra thực tế.')

doc.core_properties.title='Báo cáo NCKH cập nhật thực nghiệm phân loại quốc gia từ ảnh đường phố'
doc.core_properties.subject='Thực nghiệm sau báo cáo job 10680 đến LoRA 672 trên split đã gom ảnh gần trùng'
doc.core_properties.author='Nhóm nghiên cứu'
doc.core_properties.keywords='StreetCLIP, geolocation, long-tail, logit adjustment, reranking, LoRA, XAI'
doc.core_properties.comments=''
output=OUT/'Bao_cao_NCKH_cap_nhat_20261113.docx'
doc.save(output)
# Sanity checks catch truncated authoring, a missing appendix, or unsupported assertions in the tables.
check=Document(output)
text='\n'.join(p.text for p in check.paragraphs)+'\n'+'\n'.join(c.text for t in check.tables for r in t.rows for c in r.cells)
assert '62,09' in text and '61,10' in text and '6 bước' in text
assert 'CS406' not in text
assert len(check.tables)>=15 and len(check.inline_shapes)==9
assert 'Phụ lục Nguồn số liệu và khả năng truy vết' in text
(WORK/'report_text.txt').write_text(text,encoding='utf-8')
print(json.dumps({'output':str(output),'paragraphs':len(check.paragraphs),'tables':len(check.tables),
                  'figures':len(check.inline_shapes),'word_count':len(text.split())},ensure_ascii=False))
