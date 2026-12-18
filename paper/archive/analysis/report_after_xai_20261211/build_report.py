"""Build the editable Vietnamese progress report using bundled python-docx."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches,Pt,RGBColor
from PIL import Image

from report_model import HERE,ROOT,OUT,normalized_content

FONT='Times New Roman'


def shade(cell,color):
    p=cell._tc.get_or_add_tcPr();node=OxmlElement('w:shd');node.set(qn('w:fill'),color);p.append(node)


def font_style(style,size,bold=False):
    style.font.name=FONT;style.font.size=Pt(size);style.font.bold=bold
    style.font.color.rgb=RGBColor(0,0,0)
    rpr=style.element.get_or_add_rPr();fonts=rpr.find(qn('w:rFonts'))
    if fonts is None:fonts=OxmlElement('w:rFonts');rpr.insert(0,fonts)
    for name in ['ascii','hAnsi','eastAsia','cs']:fonts.set(qn('w:'+name),FONT)
    for key in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:fonts.attrib.pop(qn('w:'+key),None)


def field(paragraph,instruction):
    node=OxmlElement('w:fldSimple');node.set(qn('w:instr'),instruction);paragraph._p.append(node)


def hyperlink(p,text,url):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    rid=p.part.relate_to(url,RT.HYPERLINK,is_external=True)
    h=OxmlElement('w:hyperlink');h.set(qn('r:id'),rid)
    r=OxmlElement('w:r');pr=OxmlElement('w:rPr')
    color=OxmlElement('w:color');color.set(qn('w:val'),'28526C');pr.append(color)
    f=OxmlElement('w:rFonts');f.set(qn('w:ascii'),FONT);f.set(qn('w:hAnsi'),FONT);pr.append(f)
    r.append(pr);t=OxmlElement('w:t');t.text=text;r.append(t);h.append(r);p._p.append(h)


def printable(text):
    # Allow long technical paths/hashes to wrap without changing their source CSVs.
    text=str(text)
    if '/' in text and ('_' in text or text.startswith(('output','analysis','runs','artifacts'))):
        return text.replace('/','/\u200b').replace('_','_\u200b')
    return text


def add_table(doc,block):
    title=doc.add_paragraph(block['title'],'Caption');title.paragraph_format.keep_with_next=True
    count=len(block['headers']);widths=block.get('widths') or ([2.1]+[.88]*(count-1) if count==6 else [6.5/count]*count)
    widths=[w*6.5/sum(widths) for w in widths]
    table=doc.add_table(rows=1,cols=count);table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
    tblpr=table._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for name in ['top','left','bottom','right','insideH','insideV']:
        n=OxmlElement('w:'+name);n.set(qn('w:val'),'single');n.set(qn('w:sz'),'4');n.set(qn('w:color'),'D9D9D9');borders.append(n)
    tblpr.append(borders)
    margins=OxmlElement('w:tblCellMar')
    for name,value in [('top','65'),('bottom','65'),('left','65'),('right','65')]:
        n=OxmlElement('w:'+name);n.set(qn('w:w'),value);n.set(qn('w:type'),'dxa');margins.append(n)
    tblpr.append(margins)
    repeat=OxmlElement('w:tblHeader');repeat.set(qn('w:val'),'true');table.rows[0]._tr.get_or_add_trPr().append(repeat)
    for i,(cell,value) in enumerate(zip(table.rows[0].cells,block['headers'])):
        cell.width=Inches(widths[i]);cell.text=value;shade(cell,'E7EAED')
        for p in cell.paragraphs:
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_with_next=True
            for r in p.runs:r.font.bold=True;r.font.size=Pt(9.5)
    small=block['title'].startswith(('Bảng A1','Bảng B1','Bảng C1','Bảng D1'))
    for index,values in enumerate(block['rows']):
        assert len(values)==count,(block['title'],values)
        row=table.add_row();cant=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(cant)
        for i,(cell,value) in enumerate(zip(row.cells,values)):
            cell.width=Inches(widths[i]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
            cell.text=printable(value)
            if index%2:shade(cell,'F7F8F9')
            for p in cell.paragraphs:
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after=Pt(1);p.paragraph_format.space_before=Pt(0)
                p.paragraph_format.line_spacing=1.0;p.paragraph_format.keep_with_next=False
                if count==6 and i>0:p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
                for r in p.runs:r.font.size=Pt(9 if small else 10)
    for i,width in enumerate(widths):table.columns[i].width=Inches(width)
    if block.get('source_id'):
        p=doc.add_paragraph('Nguồn: '+block['source_id']+'.','Source Note')
    else:
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(3);p.paragraph_format.line_spacing=Pt(2)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    doc=Document()
    sec=doc.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
    sec.header_distance=sec.footer_distance=Inches(.45)
    for name,size,bold in [('Normal',12,False),('Title',18,True),('Subtitle',12,False),
                            ('Heading 1',15,True),('Heading 2',12,True),('Caption',10,False),
                            ('List Bullet',12,False),('Header',9,False),('Footer',9,False)]:
        font_style(doc.styles[name],size,bold)
    for name in ['Source Note','Equation Text']:
        if name not in doc.styles:doc.styles.add_style(name,1)
        font_style(doc.styles[name],9 if name=='Source Note' else 11)
    doc.styles['Source Note'].font.color.rgb=RGBColor.from_string('555555')
    doc.styles['Equation Text'].font.italic=True
    normal=doc.styles['Normal'].paragraph_format;normal.line_spacing=1.1;normal.space_after=Pt(6)
    for name in ['Heading 1','Heading 2']:
        f=doc.styles[name].paragraph_format;f.keep_with_next=True;f.space_before=Pt(14 if name=='Heading 1' else 9);f.space_after=Pt(6)
    doc.styles['Caption'].paragraph_format.space_after=Pt(4)
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):border.set(qn('w:val'),'nil')
    for p in [sec.header.paragraphs[0],sec.footer.paragraphs[0]]:p.paragraph_format.space_after=Pt(0)
    header=sec.header.paragraphs[0];header.text='GeoGuessr / StreetCLIP — Báo cáo bổ sung sau XAI'
    header.style='Header';header.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field(footer,'PAGE')
    doc.core_properties.title='Báo cáo NCKH bổ sung sau XAI — GeoGuessr / StreetCLIP'
    doc.core_properties.subject='Các thay đổi pipeline, benchmark và lịch sử thực nghiệm từ 13/11 đến 11/12/2026'
    doc.core_properties.author='';doc.core_properties.last_modified_by=''
    doc.core_properties.created=doc.core_properties.modified=datetime.now(timezone.utc)
    doc.core_properties.keywords='StreetCLIP, geolocation, XAI, LT-Soups, consistency, geographic cues, experiment audit'
    content=normalized_content()
    for b in content:
        kind=b['kind']
        if kind in ['title','subtitle']:
            p=doc.add_paragraph(b['text'],'Title' if kind=='title' else 'Subtitle')
            p.paragraph_format.keep_with_next=True
        elif kind=='heading':
            p=doc.add_heading(b['text'],level=b['level'])
            if b['text'].startswith('Phụ lục '):p.paragraph_format.page_break_before=True
        elif kind=='p':
            p=doc.add_paragraph(b['text'])
            if b.get('source_id'):
                r=p.add_run(' ['+b['source_id']+']');r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string('555555')
        elif kind=='bullet':doc.add_paragraph(b['text'],'List Bullet')
        elif kind=='equation':doc.add_paragraph(b['text'],'Equation Text')
        elif kind=='table':add_table(doc,b)
        elif kind=='figure':
            image=HERE/'figures'/b['filename'];assert image.exists()
            p=doc.add_paragraph();p.paragraph_format.keep_with_next=True
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(str(image),width=Inches(6.5))
            cap=doc.add_paragraph(b['caption'],'Caption');cap.paragraph_format.space_after=Pt(8)
        elif kind=='reference':
            p=doc.add_paragraph(b['text']);p.paragraph_format.space_after=Pt(4)
            p.paragraph_format.keep_with_next=True
            p=doc.add_paragraph();hyperlink(p,b['url'],b['url']);p.paragraph_format.space_after=Pt(8)
        else:raise ValueError(kind)
    path=OUT/'Bao_cao_NCKH_bo_sung_sau_XAI_20261211.docx'
    doc.save(path)
    (HERE/'report_content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    proof={'docx':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'paragraphs':len(doc.paragraphs),
           'tables':len(doc.tables),'figures':len(doc.inline_shapes),'content_blocks':len(content)}
    (HERE/'document_build.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(proof))


if __name__=='__main__':main()
