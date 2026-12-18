"""Convert the completed evidence-checked report to Word using the bundled runtime.

Run render_docx.py and inspect every rendered page before delivering the DOCX.
This builder refuses an incomplete benchmark or a modified source HTML file.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
from lxml import html as lxml_html
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches,Pt,RGBColor
from PIL import Image


class HtmlNode:
    """Small DOM adapter using lxml already bundled with python-docx."""
    def __init__(self,element):self.element=element
    @property
    def name(self):return self.element.tag
    @property
    def children(self):
        if self.element.text:yield self.element.text
        for element in self.element:
            if isinstance(element.tag,str):yield HtmlNode(element)
            if element.tail:yield element.tail
    def get(self,key,default=None):
        value=self.element.get(key)
        if value is None:return default
        return value.split() if key=='class' else value
    def __getitem__(self,key):return self.element.attrib[key]
    def get_text(self,separator='',strip=False):
        values=list(self.element.itertext())
        if strip:values=[v.strip() for v in values if v.strip()]
        return separator.join(values)
    def find(self,name):
        result=self.element.find('.//'+name)
        return HtmlNode(result) if result is not None else None
    def find_all(self,names,recursive=True):
        names={names} if isinstance(names,str) else set(names)
        elements=self.element.iterdescendants() if recursive else iter(self.element)
        return [HtmlNode(e) for e in elements if e.tag in names]


def hyperlink(paragraph,text,url):
    link=OxmlElement('w:hyperlink')
    link.set(qn('r:id'),paragraph.part.relate_to(url,
        'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True))
    run=OxmlElement('w:r');prop=OxmlElement('w:rPr')
    color=OxmlElement('w:color');color.set(qn('w:val'),'254C6B');prop.append(color)
    run.append(prop);value=OxmlElement('w:t');value.text=text;run.append(value);link.append(run);paragraph._p.append(link)


def inline(paragraph,node,bold=False,italic=False):
    for child in node.children:
        if isinstance(child,str):
            value=re.sub(r'\s+',' ',str(child))
            run=paragraph.add_run(value);run.bold=bold;run.italic=italic
        elif child.name=='br':paragraph.add_run().add_break()
        elif child.name=='a' and child.get('href'):hyperlink(paragraph,child.get_text(' ',strip=True),child['href'])
        elif child.name=='code':
            run=paragraph.add_run(child.get_text());run.font.name='Consolas';run.font.size=Pt(9)
        else:inline(paragraph,child,bold or child.name in ('strong','b'),italic or child.name in ('em','i'))


def make_table(doc,node):
    rows=node.find_all('tr',recursive=True);n=len(rows[0].find_all(['th','td'],recursive=False))
    table=doc.add_table(rows=0,cols=n);table.autofit=False
    widths=([2.25]+[.85]*5) if n==6 else ([2.3]+[(6.5-2.3)/(n-1)]*(n-1))
    for column,width in zip(table.columns,widths):column.width=Inches(width)
    props=table._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for name in ('top','left','bottom','right','insideH','insideV'):
        border=OxmlElement('w:'+name);border.set(qn('w:val'),'single');border.set(qn('w:sz'),'4');border.set(qn('w:color'),'D6DADD');borders.append(border)
    props.append(borders)
    for index,row in enumerate(rows):
        cells=table.add_row().cells;trpr=cells[0]._tc.getparent().get_or_add_trPr()
        trpr.append(OxmlElement('w:cantSplit'))
        if index==0:trpr.append(OxmlElement('w:tblHeader'))
        for col,(cell,source) in enumerate(zip(cells,row.find_all(['th','td'],recursive=False))):
            cell.width=Inches(widths[col]);p=cell.paragraphs[0]
            p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.06
            value=source.get_text('\n',strip=True)
            if col and ' ± ' in value:value=value.replace(' ± ','\n± ')
            run=p.add_run(value);run.font.size=Pt(10);run.bold=index==0 or 'ours' in row.get('class',[])
            tcpr=cell._tc.get_or_add_tcPr();margins=OxmlElement('w:tcMar')
            for side,size in [('top',85),('bottom',85),('left',90),('right',90)]:
                m=OxmlElement('w:'+side);m.set(qn('w:w'),str(size));m.set(qn('w:type'),'dxa');margins.append(m)
            tcpr.append(margins)
            if index==0:
                shading=OxmlElement('w:shd');shading.set(qn('w:fill'),'EEF1F3');tcpr.append(shading)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)


def build(source,destination):
    completed=json.loads((source/'complete.json').read_text(encoding='utf8'))
    html_path=source/'Bao_cao_GeoGuessr_benchmark.html'
    if completed.get('status')!='COMPLETE' or completed.get('models')!=17:
        raise ValueError('Do not create the final Word file before all benchmarks complete')
    audit=source/'prediction_audit.json'
    if (completed.get('audited_results')!=23 or not audit.exists()
            or hashlib.sha256(audit.read_bytes()).hexdigest()!=completed.get('prediction_audit_sha256')):
        raise ValueError('The five metrics have not been verified from all committed predictions')
    if hashlib.sha256(html_path.read_bytes()).hexdigest()!=completed['report_sha256']:
        raise ValueError('The source report was changed after verification')
    tree=lxml_html.fromstring(html_path.read_text(encoding='utf8'))
    main=HtmlNode(tree.find('.//main'))
    doc=Document();section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.top_margin=section.bottom_margin=Inches(.8)
    section.left_margin=section.right_margin=Inches(1)
    for name in ('Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption'):
        style=doc.styles[name];style.font.name='Arial';style.font.color.rgb=RGBColor(0,0,0)
        style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'Arial')
        ppr=style.element.find(qn('w:pPr'))
        if ppr is not None:
            for child in list(ppr):
                if child.tag==qn('w:pBdr'):ppr.remove(child)
    normal=doc.styles['Normal'];normal.font.size=Pt(11.5)
    normal.paragraph_format.line_spacing=1.12;normal.paragraph_format.space_after=Pt(7)
    doc.styles['Title'].font.size=Pt(24)
    for name,size in [('Heading 1',17),('Heading 2',13.5),('Heading 3',12)]:
        style=doc.styles[name];style.font.size=Pt(size);style.font.bold=True
        style.paragraph_format.keep_with_next=True;style.paragraph_format.space_before=Pt(14)
        style.paragraph_format.space_after=Pt(7)
    doc.styles['Caption'].font.size=Pt(9.5);doc.styles['Caption'].font.italic=True
    header=section.header.paragraphs[0];header.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    run=header.add_run('Nhận diện quốc gia từ ảnh');run.font.size=Pt(9)
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run('Trang ')
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    svg_images=iter(['class_distribution.png','benchmark.png','rare_classes.png'])
    def paragraph(node,style=None):
        p=doc.add_paragraph(style=style);inline(p,node);return p
    def figure(node):
        img=node.find('img')
        if img:
            data=base64.b64decode(img['src'].split(',',1)[1]);stream=io.BytesIO(data)
        else:
            # Named figures remain correct if the report inserts a new diagram
            # before its charts. Older verified reports keep their original order.
            raster=node.get('data-raster')
            if raster:
                path=(source/raster).resolve()
                if not path.is_relative_to(source.resolve()) or path.suffix.lower()!='.png':
                    raise ValueError('Unsafe raster path in verified report')
            else:path=source/next(svg_images)
            stream=io.BytesIO(path.read_bytes())
        with Image.open(stream) as im:w,h=im.size
        stream.seek(0);scale=min(6.5/w,7.3/h)
        p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(stream,width=Inches(w*scale),height=Inches(h*scale))
        if node.find('figcaption'):
            caption=paragraph(node.find('figcaption'),'Caption');caption.alignment=WD_ALIGN_PARAGRAPH.CENTER
    def block(node):
        if isinstance(node,str):return
        if node.name in ('h1','h2','h3'):
            style={'h1':'Title','h2':'Heading 1','h3':'Heading 2'}[node.name]
            heading=re.sub(r'(?<=\d)\.(?=\d)',' ',node.get_text(' ',strip=True))
            p=doc.add_paragraph(heading,style=style)
            p.paragraph_format.keep_with_next=True
        elif node.name=='p':paragraph(node)
        elif node.name=='table':make_table(doc,node)
        elif node.name=='figure':figure(node)
        elif node.name=='pre':
            p=doc.add_paragraph();run=p.add_run(node.get_text().replace(' --','\n  --'))
            run.font.name='Consolas';run.font.size=Pt(9)
        elif node.name=='div' and 'formula' in node.get('class',[]):
            p=doc.add_paragraph(node.get_text(' ',strip=True));p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:run.font.name='Cambria Math';run.font.size=Pt(12)
        elif node.name in ('ol','ul'):
            for item in node.find_all('li',recursive=False):paragraph(item,'List Number' if node.name=='ol' else 'List Bullet')
        else:
            for child in node.children:block(child)
    for node in main.children:block(node)
    doc.core_properties.title='Báo cáo nhận diện quốc gia từ ảnh GeoGuessr'
    doc.core_properties.subject='Huấn luyện lại và benchmark trên cùng split GeoGuessr'
    doc.core_properties.author=''
    destination.parent.mkdir(parents=True,exist_ok=True);doc.save(destination)
    print(json.dumps({'docx':str(destination),'status':'CREATED_PENDING_RENDER_AND_VISUAL_QA'},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-dir',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args();build(a.input_dir,a.output)
