"""重建周报 docx：给 11 个表格补上真正的边框和单元格留白，其余版式不动。"""
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

SRC = r"E:\工程实践\多跳Web搜索智能体系统-周报11.10.docx"
DST = r"E:\工程实践\_work\final.docx"


def el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn('w:' + k), str(v))
    return e


doc = Document(SRC)
before = [p.text for p in doc.paragraphs]
before_cells = [[[c.text for c in r.cells] for r in t.rows] for t in doc.tables]

for t in doc.tables:
    tblPr = t._tbl.tblPr
    # 1) 真正的可见边框
    old = tblPr.find(qn('w:tblBorders'))
    if old is not None:
        tblPr.remove(old)
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        borders.append(el('w:' + edge, val='single', sz=4, space=0, color='auto'))
    anchor = None
    for tag in ('w:shd', 'w:tblLayout', 'w:tblCellMar', 'w:tblLook'):
        anchor = tblPr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addprevious(borders)
    else:
        tblPr.append(borders)

    # 2) 单元格留白（原 tblCellMar 是空元素，等于没有边距，文字会贴着框线）
    mar = tblPr.find(qn('w:tblCellMar'))
    if mar is not None:
        tblPr.remove(mar)
    mar = OxmlElement('w:tblCellMar')
    for side, w in (('top', 0), ('left', 108), ('bottom', 0), ('right', 108)):
        mar.append(el('w:' + side, w=w, type='dxa'))
    anchor = None
    for tag in ('w:tblLook',):
        anchor = tblPr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addprevious(mar)
    else:
        tblPr.append(mar)

doc.save(DST)

check = Document(DST)
print('paragraphs identical:', before == [p.text for p in check.paragraphs])
print('table cells identical:', before_cells == [[[c.text for c in r.cells] for r in t.rows] for t in check.tables])
print('tables:', len(check.tables), '->', DST)
