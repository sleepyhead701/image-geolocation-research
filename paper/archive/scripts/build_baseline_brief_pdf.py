"""Produce a concise Vietnamese baseline report and a verified reference page."""
from pathlib import Path
import json
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Flowable, KeepTogether, PageBreak, Paragraph,
                               SimpleDocTemplate, Spacer, Table, TableStyle)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'output/pdf/Bao_cao_baseline_EfficientNet_B0_CS406.pdf'
LOG = Path(r'C:\Users\RESEARCHER\.codex\attachments\dc3db7a2-42e1-464f-9d0a-5fc2b846bc92\Pasted text.txt')

for name, filename in [('TimesVN', 'times.ttf'), ('TimesVN-Bold', 'timesbd.ttf'),
                       ('TimesVN-Italic', 'timesi.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(Path('C:/Windows/Fonts') / filename)))
pdfmetrics.registerFontFamily('TimesVN', normal='TimesVN', bold='TimesVN-Bold',
                              italic='TimesVN-Italic', boldItalic='TimesVN-Bold')

INK = colors.HexColor('#142D3B')
ACCENT = colors.HexColor('#18536B')
GRAY = colors.HexColor('#55636C')
LINE = colors.HexColor('#D7E0E5')
PALE = colors.HexColor('#EEF4F7')

BODY = ParagraphStyle('body', fontName='TimesVN', fontSize=11.3, leading=14.9,
                      textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6)
SMALL = ParagraphStyle('small', parent=BODY, fontSize=9.6, leading=12.1,
                       textColor=GRAY, spaceAfter=4, alignment=0)
CELL = ParagraphStyle('cell', parent=BODY, fontSize=10.8, leading=13.5, spaceAfter=0,
                      alignment=0)
SECTION = ParagraphStyle('section', parent=BODY, fontName='TimesVN-Bold',
                         fontSize=12.6, leading=16, textColor=ACCENT,
                         spaceBefore=7, spaceAfter=6, keepWithNext=True)
TITLE = ParagraphStyle('title', parent=BODY, fontName='TimesVN-Bold', fontSize=17,
                       leading=21, alignment=TA_CENTER, spaceAfter=3)
SUBTITLE = ParagraphStyle('subtitle', parent=BODY, fontSize=12, leading=15,
                          alignment=TA_CENTER, spaceAfter=11)
REFERENCE = ParagraphStyle('reference', parent=BODY, fontSize=10.2, leading=12.6,
                           alignment=0, leftIndent=23, firstLineIndent=-23,
                           spaceAfter=5)

TECH_REFERENCES = [
    ('M. Tan và Q. V. Le. <i>EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.</i> '
     'ICML, PMLR 97, tr. 6105-6114, 2019.', 'https://proceedings.mlr.press/v97/tan19a.html'),
    ('Torchvision. <i>EfficientNet-B0: kiến trúc, trọng số ImageNet và chuẩn hóa đầu vào.</i> '
     'Tài liệu trực tuyến, truy cập 24/10/2026.',
     'https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html'),
    ('I. Loshchilov và F. Hutter. <i>Decoupled Weight Decay Regularization.</i> ICLR, 2019 (AdamW).',
     'https://arxiv.org/abs/1711.05101'),
    ('PyTorch. <i>DistributedDataParallel.</i> Tài liệu trực tuyến, truy cập 24/10/2026.',
     'https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html'),
    ('PyTorch. <i>Automatic Mixed Precision package - torch.amp.</i> '
     'Tài liệu trực tuyến, truy cập 24/10/2026.',
     'https://docs.pytorch.org/docs/stable/amp.html'),
]

RELATED_PAPERS = [
    ('G. Luo, G. Biamby, T. Darrell, D. Fried và A. Rohrbach. '
     '<i>G³: Geolocation via Guidebook Grounding.</i> Findings EMNLP, 2022.',
     'https://aclanthology.org/2022.findings-emnlp.430/',
     'Phân loại quốc gia từ ảnh đường phố kết hợp dấu hiệu trong guidebook.'),
    ('L. Haas, S. Alberti và M. Skreta. <i>Learning Generalized Zero-Shot Learners for '
     'Open-Domain Image Geolocalization.</i> arXiv:2302.00275, 2023 (StreetCLIP, preprint).',
     'https://arxiv.org/abs/2302.00275',
     'Biểu diễn thị giác chuyên miền địa lý và đánh giá zero-shot.'),
    ('V. Vivanco Cepeda, G. K. Nayak và M. Shah. <i>GeoCLIP: Clip-Inspired Alignment between '
     'Locations and Images for Effective Worldwide Geo-localization.</i> NeurIPS, 2023.',
     'https://arxiv.org/abs/2309.16020',
     'Căn chỉnh đặc trưng ảnh với biểu diễn tọa độ địa lý.'),
    ('L. Haas, M. Skreta, S. Alberti và C. Finn. '
     '<i>PIGEON: Predicting Image Geolocations.</i> CVPR, 2024.',
     'https://arxiv.org/abs/2307.05845',
     'Định vị toàn cầu, phân vùng địa lý và khai thác dữ liệu GeoGuessr.'),
    ('G. Astruc và cộng sự. <i>OpenStreetView-5M: The Many Roads to Global Visual Geolocation.</i> '
     'CVPR, 2024.', 'https://arxiv.org/abs/2404.18873',
     'Benchmark ảnh đường phố và nguyên tắc tách train/test nghiêm ngặt.'),
    ('L. Li, Y. Ye, B. Jiang và W. Zeng. <i>GeoReasoner: Geo-localization with Reasoning in '
     'Street Views using a Large Vision-Language Model.</i> ICML, PMLR 235, 2024.',
     'https://proceedings.mlr.press/v235/li24ch.html',
     'Định vị ảnh đường phố bằng suy luận dựa trên dấu hiệu thị giác.'),
    ('E. Durrieu, C. Hurter, P. Muller và V. Boutin. <i>Object-Level Explanations for Image '
     'Geolocation Models: a GeoGuessr use-case.</i> arXiv:2605.00912, 2026 (preprint).',
     'https://arxiv.org/abs/2605.00912',
     'Kiểm tra vai trò vùng ảnh bằng phép thử deletion/insertion.'),
    ('S. Bharadwaj, A. Vashist, F. Aleem và S. Vyas. <i>Where Do Vision-Language Models Fail? '
     'World Scale Analysis for Image Geolocalization.</i> CVPR EarthVision Workshop, 2026.',
     'https://arxiv.org/abs/2604.16248',
     'Tham khảo protocol đánh giá cấp quốc gia và phân tích lỗi.'),
]


def p(text, style=BODY):
    return Paragraph(text, style)


def table(rows, widths, numeric_columns=(), emphasize_last=False):
    parsed = [[p(str(value), CELL) for value in row] for row in rows]
    result = Table(parsed, colWidths=widths, hAlign='LEFT', repeatRows=1)
    commands = [
        ('BACKGROUND', (0, 0), (-1, 0), PALE),
        ('LINEBELOW', (0, 0), (-1, 0), 0.7, ACCENT),
        ('LINEBELOW', (0, -1), (-1, -1), 0.5, LINE),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFB')]),
    ]
    if emphasize_last:
        commands.append(('BACKGROUND', (0, -1), (-1, -1), PALE))
    # Paragraph alignment is independent of Table's ALIGN command.
    for column in numeric_columns:
        for row in parsed:
            row[column].style = ParagraphStyle('numeric', parent=CELL, alignment=2)
    result.setStyle(TableStyle(commands))
    return result


class Pipeline(Flowable):
    def __init__(self, width):
        super().__init__()
        self.width, self.height = width, 45

    def draw(self):
        canvas = self.canv
        gap = 14
        width = (self.width - gap * 3) / 4
        labels = [('Ảnh đã xử lý', '512 × 256 × 3'),
                  ('EfficientNet-B0', 'Đặc trưng toàn ảnh'),
                  ('Pooling + Dropout', 'Vector 1.280 chiều'),
                  ('Linear + Softmax', '124 nhãn quốc gia')]
        for index, (first, second) in enumerate(labels):
            left = index * (width + gap)
            canvas.setFillColor(PALE)
            canvas.setStrokeColor(LINE)
            canvas.roundRect(left, 3, width, 38, 4, fill=1, stroke=1)
            canvas.setFillColor(INK)
            canvas.setFont('TimesVN-Bold', 9.6)
            canvas.drawCentredString(left + width / 2, 26, first)
            canvas.setFont('TimesVN', 9.3)
            canvas.drawCentredString(left + width / 2, 12, second)
            if index < 3:
                start, end, y = left + width + 2, left + width + gap - 2, 22
                canvas.setStrokeColor(ACCENT)
                canvas.setLineWidth(0.9)
                canvas.line(start, y, end, y)
                canvas.line(end - 3, y + 2.5, end, y)
                canvas.line(end - 3, y - 2.5, end, y)


def evidence():
    summary = json.loads((ROOT / 'artifacts/baseline124/summary.json').read_text())
    config = json.loads((ROOT / 'configs/t4x2.json').read_text())
    log = LOG.read_text(encoding='utf-8')
    cleaned = '\n'.join(re.sub(r'^\d+(?:\.\d+)?s\s+\d+\s?', '', line)
                        for line in log.splitlines())
    decoder, matches = json.JSONDecoder(), []
    for match in re.finditer(r'\{', cleaned):
        try:
            value, _ = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get('split') == 'test' and 'checkpoint_epoch' in value:
            matches.append(value)
    assert len(matches) == 1, 'Expected one complete test evaluation in the provided log.'
    metrics = matches[0]
    assert metrics['manifest_sha256'] == summary['manifest_sha256']
    assert metrics['samples'] == summary['split_counts']['test'] == 7502
    assert metrics['checkpoint_epoch'] == 14 and not metrics['partial_evaluation']
    assert metrics['num_output_labels'] == 124 and metrics['evaluated_labels'] == 111
    assert config['architecture'] == 'efficientnet_b0' and config['mask_ui']
    return summary, config, metrics


def number(value):
    return f'{value:,}'.replace(',', '.')


def percent(value):
    return f'{100 * value:.2f}'.replace('.', ',') + '%'


def decimal(value):
    return f'{value:.4f}'.replace('.', ',')


def footer(canvas, doc):
    width, _ = A4
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, 16 * mm, width - doc.rightMargin, 16 * mm)
    canvas.setFont('TimesVN', 9)
    canvas.setFillColor(GRAY)
    canvas.drawString(doc.leftMargin, 11 * mm, 'CS406 | Baseline EfficientNet-B0 pretrained ImageNet')
    canvas.drawRightString(width - doc.rightMargin, 11 * mm, f'{doc.page} / 3')
    canvas.restoreState()


def main():
    summary, config, metrics = evidence()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=19 * mm,
                            rightMargin=19 * mm, topMargin=16 * mm, bottomMargin=22 * mm,
                            title='Báo cáo baseline EfficientNet-B0 - Phân loại quốc gia từ ảnh đường phố',
                            author='', subject='CS406 - Xử lý ảnh và ứng dụng')
    width = doc.width
    story = [p('CS406 - XỬ LÝ ẢNH VÀ ỨNG DỤNG',
               ParagraphStyle('course', parent=SMALL, alignment=TA_CENTER, spaceAfter=6)),
             p('PHÂN LOẠI QUỐC GIA TỪ ẢNH ĐƯỜNG PHỐ', TITLE),
             p('Baseline EfficientNet-B0 pretrained ImageNet', SUBTITLE)]

    story += [p('1. Bài toán', SECTION),
              p('Xây dựng mô hình nhận một ảnh đường phố/phong cảnh và dự đoán quốc gia hoặc vùng lãnh thổ '
                'trong <b>124 nhãn</b> của dataset. Đây là bài toán phân loại ảnh đa lớp có giám sát: '
                'mỗi ảnh có một nhãn lấy từ thư mục chứa ảnh. Mạng chỉ nhận pixel ảnh khi dự đoán. '
                'Đầu ra gồm nhãn Top-1 và danh sách Top-5 cùng điểm softmax.')]

    story += [p('2. Bộ dữ liệu và cách chia tập', SECTION),
              p('Dataset gồm <b>49.997 ảnh</b> GeoGuessr, tổ chức thành 124 thư mục quốc gia/vùng lãnh thổ. '
                'Sau kiểm tra giải mã và SHA-256, không phát hiện ảnh lỗi, loại một bản sao trùng byte '
                'và giữ <b>49.996 ảnh</b>. Nhãn được ánh xạ sang ID 0-123 và cố định trong manifest.'),
              table([['<b>Tập dữ liệu</b>', '<b>Số ảnh</b>', '<b>Nhãn có mẫu</b>'],
                     ['Train', number(summary['split_counts']['train']), '124 / 124'],
                     ['Validation', number(summary['split_counts']['val']), '106 / 124'],
                     ['Test', number(summary['split_counts']['test']), '111 / 124']],
                    [width * 0.44, width * 0.27, width * 0.29], numeric_columns=(1, 2)),
              Spacer(1, 6),
              p('Chia theo từng lớp, mục tiêu gần 70/15/15, seed 406. Lớp có một nhóm ảnh chỉ vào train; '
                'hai nhóm chia train/test; từ ba nhóm có đủ train/val/test. Không đưa cùng nhóm vào nhiều tập. '
                'Bản chia hiện tại nhóm theo SHA-256, chưa xác minh độc lập về địa điểm.')]

    story += [p('3. Tiền xử lý và kiến trúc mô hình', SECTION),
              p('<b>Tiền xử lý:</b> sửa hướng EXIF, chuyển RGB; che bảng điểm, minimap, nút điều khiển và '
                'mũi tên giao diện bằng mask cố định. Resize giữ tỷ lệ, thêm đệm về <b>512 × 256</b> pixel. '
                'Đưa pixel về [0,1] và chuẩn hóa theo ImageNet: mean (0,485; 0,456; 0,406), '
                'std (0,229; 0,224; 0,225) [2].'),
              p('Train tăng cường nhẹ độ sáng và tương phản (mỗi tham số 0,1), không lật ảnh. '
                'Validation/test dùng cùng tiền xử lý nhưng không tăng cường dữ liệu.'),
              Pipeline(width), Spacer(1, 5),
              p('<b>Mô hình:</b> nạp EfficientNet-B0 với trọng số ImageNet-1K [1,2], giữ backbone và thay '
                'classifier bằng <b>Linear(1280,124)</b>. Global average pooling tạo vector 1.280 chiều, '
                'qua Dropout (p=0,2) và lớp tuyến tính để sinh 124 logits. Softmax được dùng khi xuất điểm '
                'dự đoán. Mô hình sau thay head có khoảng <b>4,17 triệu tham số</b>.')]

    story += [PageBreak(), p('4. Cách huấn luyện', SECTION),
              p('Hai epoch đầu đóng băng backbone và chỉ học classifier mới. Từ epoch 3, mở backbone để '
                'fine-tune cùng classifier; giữ running statistics của BatchNorm. Learning rate backbone '
                'thấp hơn head để điều chỉnh thận trọng trọng số pretrained.'),
              table([['<b>Thiết lập</b>', '<b>Giá trị sử dụng</b>'],
                     ['Phần cứng và batch', 'Kaggle T4 × 2, DDP [4]; 32 ảnh/GPU, batch toàn cục 64'],
                     ['Optimizer', 'AdamW [3]; weight decay = 1e-4'],
                     ['Learning rate ban đầu', 'Backbone: 1e-4; classifier: 1e-3; lịch cosine'],
                     ['Loss và cân bằng lớp', 'Cross-entropy có trọng số căn nghịch tần suất train;<br/>giới hạn tỷ lệ trọng số rare/common ở 10'],
                     ['Ổn định tính toán', 'AMP FP16 + GradScaler [5]; gradient clipping = 1,0'],
                     ['Chọn mô hình', 'Validation Macro-F1 cao nhất; early stopping patience = 5']],
                    [width * 0.34, width * 0.66]),
              Spacer(1, 6),
              p('Mỗi epoch gồm train, đánh giá validation rồi lưu checkpoint. <b>best.pt</b> lưu mô hình '
                'có validation Macro-F1 tốt nhất; <b>last.pt</b> lưu trạng thái để tiếp tục huấn luyện. '
                'Run ban đầu đặt tối đa 20 epoch, sau đó nối đến tối đa 30; dừng sau epoch 19 do đủ '
                'năm epoch không cải thiện. Checkpoint được chọn thuộc <b>epoch 14</b>. '
                'Test không tham gia cập nhật trọng số hay chọn checkpoint.')]

    story += [p('5. Kết quả đã chạy trên tập test', SECTION),
              p('Đánh giá <b>best.pt, epoch 14</b> trên đủ <b>7.502 ảnh test</b>, với 124 đầu ra và '
                '111 nhãn có ground truth. Số liệu lấy từ log thực thi Kaggle của run đầy đủ.'),
              table([['<b>Chỉ số</b>', '<b>Kết quả</b>'],
                     ['Top-1 accuracy', '<b>' + percent(metrics['top1_accuracy']) + '</b>'],
                     ['Top-3 accuracy', percent(metrics['top3_accuracy'])],
                     ['Top-5 accuracy', percent(metrics['top5_accuracy'])],
                     ['Macro-F1 (111 nhãn có mẫu)', decimal(metrics['macro_f1_supported'])],
                     ['Weighted-F1', decimal(metrics['weighted_f1'])]],
                    [width * 0.70, width * 0.30], numeric_columns=(1,)),
              Spacer(1, 6),
              p('Top-k đo tỷ lệ nhãn thật nằm trong k dự đoán đầu. Macro-F1 lấy trung bình F1 ngang nhau '
                'giữa các lớp có mẫu; Weighted-F1 tính theo số mẫu từng lớp. Các dự đoán vẫn cạnh tranh '
                'trên đủ 124 nhãn. Báo cáo đánh giá còn xuất kết quả từng lớp và ma trận nhầm lẫn.')]

    story += [p('6. Nhận xét và giới hạn', SECTION),
              p('Kết quả cho thấy mô hình học được thông tin phân biệt quốc gia từ ảnh. Tuy nhiên, '
                'Macro-F1 0,3307 cho thấy hiệu quả chưa đồng đều giữa các lớp; dữ liệu lệch mạnh '
                '(United States: 12.014 ảnh, Vietnam: 15 ảnh). <b>13 lớp không có ảnh test</b> chưa '
                'được kiểm chứng độc lập. Mask giao diện là xấp xỉ và việc loại trùng byte chưa loại hết '
                'khả năng ảnh gần trùng/cùng địa điểm xuất hiện ở các tập khác nhau.')]

    story += [PageBreak(), p('7. Tài liệu tham khảo cho baseline', SECTION)]
    for index, (citation, url) in enumerate(TECH_REFERENCES, 1):
        story.append(p(f'[{index}] {citation} '
                       f'<link href="{url}" color="#18536B">Nguồn</link>.', REFERENCE))
    story += [p('8. Bài báo tham khảo về định vị ảnh', SECTION),
              p('Các bài dưới đây được dùng để khảo sát bài toán và cách đánh giá. '
                'Kết quả tại Mục 5 chỉ thuộc baseline EfficientNet-B0, không phải kết quả tái lập các bài này.', SMALL)]
    for index, (citation, url, relevance) in enumerate(RELATED_PAPERS, len(TECH_REFERENCES) + 1):
        story.append(p(f'[{index}] {citation} '
                       f'<link href="{url}" color="#18536B">Nguồn</link>.<br/>'
                       f'<font color="#55636C">Liên quan: {relevance}</font>', REFERENCE))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == '__main__':
    main()
