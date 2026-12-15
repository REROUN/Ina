"""Build, read and edit Word, Hangul(hwpx), Excel, PowerPoint and text files.

Pure file work on bytes: no paths, programs, windows or network. Which files
may be touched, saving and backups belong to document_tools.
"""

import csv
from copy import copy, deepcopy
from datetime import date, datetime, time
import io
import logging
import math
import os
from pathlib import Path
import re
import zipfile

PART_CHARS = 12000          # one read_document answer; longer files continue with `start`
LINE_CHARS = 3000
MAX_UNPACKED = 300 * 1024 * 1024
MAX_WORKBOOK = 80 * 1024 * 1024      # openpyxl needs some twenty times this much memory
MAX_CELLS = 100_000
FONT = '맑은 고딕'
NAVY, INK = '1E3A5F', '1F2937'

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
P = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
HP = '{http://www.hancom.co.kr/hwpml/2011/paragraph}'
HH = '{http://www.hancom.co.kr/hwpml/2011/head}'
HC = '{http://www.hancom.co.kr/hwpml/2011/core}'


class OfficeError(RuntimeError):
    def __init__(self, code, detail=''):
        self.code, self.detail = code, detail
        super().__init__(code)


def _check_zip(payload, suffix=''):
    """Office files are zips: refuse ones that are locked, broken or unpack enormously."""
    if payload[:8] == b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1':
        raise OfficeError('document_locked')          # an encrypted file is an OLE container
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if sum(item.file_size for item in archive.infolist()) > (MAX_WORKBOOK if suffix == '.xlsx' else MAX_UNPACKED):
                raise OfficeError('document_too_large')
            return set(archive.namelist())
    except zipfile.BadZipFile:
        raise OfficeError('document_unreadable') from None


def _replace_runs(nodes, find, replacement):
    """Replace text that may be split over several runs; each run keeps its own style."""
    texts = [node.text or '' for node in nodes]
    joined, count, at = ''.join(texts), 0, 0
    spans = []
    while (at := joined.find(find, at)) >= 0:
        spans.append((at, at + len(find)))
        at += len(find)
    for begin, end in reversed(spans):
        offset, placed = 0, False
        lengths = [len(text) for text in texts]
        for index, length in enumerate(lengths):
            low, high = max(begin, offset), min(end, offset + length)
            if low < high:
                text = texts[index]
                texts[index] = text[:low - offset] + ('' if placed else replacement) + text[high - offset:]
                placed = True
            offset += length
        count += 1
    if count:
        for node, text in zip(nodes, texts):
            node.text = text
            if node.tag == W + 't':
                node.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    return count


def _nodes(paragraph, tag, owner):
    """This paragraph's own text nodes, not those of a text box or table nested in it."""
    return [node for node in paragraph.iter(tag) if next(node.iterancestors(owner), None) is paragraph]


def _set_runs(nodes, text):
    """All of the text in the run that held most of it, so a bold first word does not spread."""
    if not nodes:
        return False
    main = max(nodes, key=lambda node: len(node.text or ''))
    for node in nodes:
        node.text = text if node is main else ''
    if main.tag == W + 't':
        main.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    return True


def _plain(text):
    """Readable text of the small Markdown used inside one paragraph."""
    return ''.join(piece for piece, *_ in inline(text))


def inline(text):
    """(text, bold, colour, url) pieces of one Markdown paragraph."""
    from agents.document.document_tools import _INLINE, _STATUS, _public_link
    pieces, at = [], 0
    for token in _INLINE.finditer(text):
        if token.start() > at:
            pieces.append((text[at:token.start()], False, None, None))
        label, url, strong, code, status, verdict = token.groups()
        if label is not None:
            safe = _public_link(url)
            pieces.append((label if label == url else label + (' ' if safe else f' ({url})'), False, None, None)
                          if label != url or not safe else ('', False, None, None))
            if safe:
                pieces.append((url if label == url else f'({url})', False, '1D4ED8', url))
        elif strong is not None:
            pieces += [(piece, True, colour, link) for piece, _, colour, link in inline(strong)]
        elif code is not None:
            pieces.append((code, False, NAVY, None))
        else:
            pieces.append((verdict, True, _STATUS[status].lstrip('#').upper(), None))
        at = token.end()
    if at < len(text):
        pieces.append((text[at:], False, None, None))
    return [piece for piece in pieces if piece[0]]


def _blocks(content):
    from agents.document.document_tools import _report_blocks
    return _report_blocks(content)


def _added(content):
    """Blocks added to an existing document; unlike a whole one, a heading alone will do."""
    from agents.document.document_tools import _DASHES, _parse_blocks
    blocks = _parse_blocks(content.translate(_DASHES).splitlines())
    if not blocks:
        raise OfficeError('invalid_operation', '넣을 내용이 비어 있습니다.')
    return blocks


def _flat(blocks):
    """Callout boxes become a bold line and their contents where a format has no boxes."""
    for block in blocks:
        if block[0] == 'callout':
            if block[2]:
                yield ('strong', block[2])
            yield from block[3]
        else:
            yield block


# ---------------------------------------------------------------- Word

def _docx_write(document, blocks, before=None):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    def place(element):
        if before is not None:
            before.addprevious(element)

    def style_name(*names):
        available = {style.name for style in document.styles}
        return next((name for name in names if name in available), None)

    def fill(paragraph, text, bold=False):
        for piece, strong, colour, url in inline(text):
            run = paragraph.add_run(piece)
            run.bold = True if strong or bold else None
            if colour:
                run.font.color.rgb = RGBColor.from_string(colour)
            if url:
                run.font.underline = True
                link = OxmlElement('w:hyperlink')
                link.set(qn('r:id'), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
                run._r.addprevious(link)
                link.append(run._r)
        return paragraph

    def shade(element, colour):
        properties = element.get_or_add_tcPr() if hasattr(element, 'get_or_add_tcPr') else element.get_or_add_pPr()
        shading = OxmlElement('w:shd')
        for key, value in (('val', 'clear'), ('color', 'auto'), ('fill', colour)):
            shading.set(qn('w:' + key), value)
        properties.insert_element_before(shading, *('w:' + name for name in (
            'tabs', 'suppressAutoHyphens', 'kinsoku', 'wordWrap', 'overflowPunct', 'topLinePunct', 'autoSpaceDE', 'autoSpaceDN',
            'bidi', 'adjustRightInd', 'snapToGrid', 'spacing', 'ind', 'contextualSpacing', 'mirrorIndents', 'suppressOverlap', 'jc',
            'textDirection', 'textAlignment', 'outlineLvl', 'rPr', 'sectPr', 'noWrap', 'tcMar', 'tcFitText', 'vAlign', 'hideMark')))

    boxes = {'action': 'FFF8E1', 'result': 'ECFDF3', 'warning': 'FEF2F2', 'note': 'F1F5F9'}

    def write(block, fill_colour=None):
        kind = block[0]
        if kind == 'table':
            headers, rows, separators = block[1:]
            table = document.add_table(rows=0, cols=len(headers))
            table.style = style_name('Table Grid')
            for index, values in enumerate([headers] + rows):
                cells = table.add_row().cells
                for cell, value, separator in zip(cells, values, separators):
                    paragraph = fill(cell.paragraphs[0], value, bold=index == 0)
                    paragraph.paragraph_format.space_after = Pt(2)
                    if index and separator.endswith(':'):
                        paragraph.alignment = (WD_ALIGN_PARAGRAPH.CENTER if separator.startswith(':')
                                               else WD_ALIGN_PARAGRAPH.RIGHT)
                    if index == 0:
                        shade(cell._tc, 'E8EDF4')
            repeat = OxmlElement('w:tblHeader')
            table.rows[0]._tr.get_or_add_trPr().append(repeat)
            place(table._tbl)
            place(document.add_paragraph()._p)
            return
        if kind == 'callout':
            if block[2]:
                write(('strong', block[2]), boxes[block[1]])
            for child in block[3]:
                write(child, boxes[block[1]])
            return
        if kind == 'heading':
            paragraph = fill(document.add_paragraph(style=style_name(f'Heading {min(block[1], 4)}')), block[2])
        elif kind == 'list':
            _, indent, marker, text = block
            name = style_name('List Bullet') if marker == '-' else None
            paragraph = document.add_paragraph(style=name)
            fill(paragraph, text if name else (('• ' if marker == '-' else marker + ' ') + text))
            if not name:
                paragraph.paragraph_format.first_line_indent = Pt(-16)
            if not name or indent:
                paragraph.paragraph_format.left_indent = Pt(18 + 16 * indent)
            paragraph.paragraph_format.space_after = Pt(3)
        elif kind == 'code':
            paragraph = document.add_paragraph()
            paragraph.add_run(block[1]).font.size = Pt(9)
            fill_colour = 'F3F5F7'
        else:
            paragraph = fill(document.add_paragraph(), block[1], bold=kind == 'strong')
            if kind == 'note':
                for run in paragraph.runs:
                    run.font.size, run.font.color.rgb = Pt(9), RGBColor(0x6B, 0x72, 0x80)
        if fill_colour:
            shade(paragraph._p, fill_colour)
        place(paragraph._p)

    for block in blocks:
        write(block)


def build_docx(title, content):
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin = section.right_margin = Mm(22)
    section.top_margin = section.bottom_margin = Mm(20)
    for name, size, colour in (('Normal', 10.5, INK), ('Title', 22, '111827'), ('Heading 1', 16, '111827'),
                               ('Heading 2', 13, NAVY), ('Heading 3', 11.5, INK), ('Heading 4', 10.5, INK)):
        style = document.styles[name]
        style.font.name, style.font.size = FONT, Pt(size)
        style.font.color.rgb = RGBColor.from_string(colour)
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for key in list(fonts.attrib):          # theme fonts would win over the named one
            if key.endswith('Theme'):
                del fonts.attrib[key]
        for key in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
            fonts.set(qn('w:' + key), FONT)
    document.styles['Normal'].paragraph_format.space_after = Pt(7)
    document.styles['Normal'].paragraph_format.line_spacing = 1.25
    document.core_properties.title, document.core_properties.author = title, 'Ina'
    document.core_properties.comments = ''
    document.add_paragraph(title, style='Title')
    _docx_write(document, _blocks(content))
    return _saved(document)


def _saved(document):
    stream = io.BytesIO()
    document.save(stream)
    return stream.getvalue()


def _open_docx(payload):
    from docx import Document
    return Document(io.BytesIO(payload))


def _docx_text(paragraph):
    """What the paragraph shows, also in tracked insertions and content controls."""
    shown = {W + 'tab': '\t', W + 'br': '\n', W + 'cr': '\n', W + 'noBreakHyphen': '-'}
    return ''.join((node.text or '') if node.tag == W + 't' else shown[node.tag]
                   for tag in [(W + 't', *shown)] for node in paragraph.iter(*tag)
                   if node.getparent().tag == W + 'r' and next(node.iterancestors(W + 'p')) is paragraph
                   and next(node.iterancestors(W + 'moveFrom'), None) is None)


def _docx_cell(cell):
    return ' / '.join(_docx_text(paragraph._p) for paragraph in cell.paragraphs).replace('\n', ' / ')


def _docx_margins(document):
    """(label, part) of every header and footer the document really has."""
    for section in document.sections:
        for label, part in (('머리글', section.header), ('바닥글', section.footer),
                            ('첫 쪽 머리글', section.first_page_header), ('첫 쪽 바닥글', section.first_page_footer),
                            ('짝수 쪽 머리글', section.even_page_header), ('짝수 쪽 바닥글', section.even_page_footer)):
            if not part.is_linked_to_previous:
                yield label, part


def _break_lines(node):
    """Word shows a newline inside a text run as a space, so make it a real line break."""
    first, *rest = (node.text or '').split('\n')
    node.text = first
    for line in rest:
        mark, following = node.makeelement(W + 'br', {}), node.makeelement(W + 't', {})
        following.text = line
        following.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        node.addnext(mark)
        mark.addnext(following)
        node = following


def _write_word(paragraphs, text):
    """Replace what these paragraphs say; the look of their main text stays."""
    nodes = [node for paragraph in paragraphs for node in _nodes(paragraph._p, W + 't', W + 'p')]
    for paragraph in paragraphs:
        for mark in list(paragraph._p.iter(W + 'tab', W + 'br', W + 'cr')):
            if (mark.getparent().tag == W + 'r' and mark.get(W + 'type') not in ('page', 'column')
                    and next(mark.iterancestors(W + 'p')) is paragraph._p):
                mark.getparent().remove(mark)
    # A sentence must not become a link because its first word was one.
    plain = [node for node in nodes if next(node.iterancestors(W + 'hyperlink'), None) is None] or nodes
    for node in nodes:
        if node not in plain:
            node.text = ''
    if not _set_runs(plain, text):
        if text:
            paragraphs[0].add_run(text)
        return
    for node in plain:
        if '\n' in (node.text or ''):
            _break_lines(node)


def read_docx(payload):
    from docx.table import Table
    document = _open_docx(payload)
    lines, paragraph_index, table_index = [], 0, 0
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            for number, row in enumerate(item.rows):
                lines.append(f'[표{table_index} 행{number}] ' + ' | '.join(map(_docx_cell, row.cells)))
            table_index += 1
        else:
            text = _docx_text(item._p)
            if text.strip():
                name = item.style.name if item.style is not None else ''
                lines.append(f'[문단{paragraph_index}{" " + name if name.startswith(("Heading", "Title")) else ""}] {text}')
            paragraph_index += 1
    # Text that has no number: it can be found and replaced, but not addressed.
    body, tables = document.element.body, [table._tbl for table in document.tables]
    for paragraph in body.iter(W + 'p'):
        parent, text = paragraph.getparent(), _docx_text(paragraph)
        if (not text.strip() or parent is body or parent.tag == W + 'tc' and parent.getparent().getparent() in tables
                or next(paragraph.iterancestors('{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback'), None) is not None):
            continue
        boxed = next(paragraph.iterancestors(W + 'txbxContent'), None) is not None
        lines.append(f'[{"글상자" if boxed else "그 밖의 글"}] {text}')
    for label, part in _docx_margins(document):
        if text := ' / '.join(filter(str.strip, (_docx_text(p._p) for p in part.paragraphs))):
            lines.append(f'[{label}] {text}')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name, label in (('word/footnotes.xml', '각주'), ('word/endnotes.xml', '미주'), ('word/comments.xml', '메모')):
            if name in archive.namelist():
                lines += [f'[{label}] {text}' for p in _xml(archive.read(name)).iter(W + 'p') if (text := _docx_text(p)).strip()]
    return lines


_GONE = '같은 요청에서 먼저 삭제한 문단입니다. 문단을 바꾸려면 set_paragraph를 쓰거나, 넣기를 삭제보다 먼저 적으세요.'


def edit_docx(payload, operations):
    from docx.table import _Cell
    document = _open_docx(payload)
    # Numbers refer to the document as it was read, also after earlier operations.
    paragraphs, tables = list(document.paragraphs), list(document.tables)
    roots = [document.element.body] + [part._element for _, part in _docx_margins(document)]

    def pick(items, index):
        if type(index) is not int or not 0 <= index < len(items):
            raise OfficeError('invalid_operation', '없는 번호입니다.')
        return items[index]

    done = []
    for operation in operations:
        action = operation['action']
        if action == 'replace_text':
            count = 0
            for p in [p for root in roots for p in root.iter(W + 'p')]:
                nodes = _nodes(p, W + 't', W + 'p')
                found = _replace_runs(nodes, operation['find'], operation['text'])
                count += found
                for node in nodes if found and '\n' in operation['text'] else ():
                    _break_lines(node)
            done.append(_replaced(count, operation))
        elif action == 'append':
            sections = document.element.body.findall(W + 'sectPr')
            _docx_write(document, _added(operation['text']), before=sections[-1] if sections else None)
            done.append('끝에 내용 추가')
        elif action == 'insert_before':
            target = pick(paragraphs, operation.get('index'))._p
            if target.getparent() is None:
                raise OfficeError('invalid_operation', _GONE)
            _docx_write(document, _added(operation['text']), before=target)
            done.append(f'문단{operation["index"]} 앞에 내용 추가')
        elif action == 'set_paragraph':
            paragraph = pick(paragraphs, operation.get('index'))
            if paragraph._p.getparent() is None:
                raise OfficeError('invalid_operation', _GONE)
            _write_word([paragraph], operation['text'])
            done.append(f'문단{operation["index"]} 변경')
        elif action == 'delete_paragraph':
            element = pick(paragraphs, operation.get('index'))._p
            if element.getparent() is None:
                raise OfficeError('invalid_operation', '이미 삭제한 문단입니다.')
            if next(element.iter(W + 'sectPr'), None) is not None:
                raise OfficeError('invalid_operation', '구역 설정(쪽 방향·여백)이 든 문단이라 삭제하면 문서 모양이 바뀝니다. 글만 지우려면 set_paragraph로 비우세요.')
            if next(element.iter(W + 'drawing', W + 'pict', W + 'object'), None) is not None:
                raise OfficeError('needs_program', '그림이나 도형이 든 문단의 삭제')
            element.getparent().remove(element)
            done.append(f'문단{operation["index"]} 삭제')
        elif action == 'set_table_cell':
            table = pick(tables, operation.get('table'))
            row = pick(list(table.rows), operation.get('row'))
            cell = pick(list(row.cells), operation.get('column'))
            _write_word(cell.paragraphs, operation['text'])
            done.append(f'표{operation["table"]} 행{operation["row"]} 열{operation["column"]} 변경')
        elif action == 'add_table_row':
            table = pick(tables, operation.get('table'))
            values = _row(operation)
            if not table.rows:
                raise OfficeError('invalid_operation', '행이 없는 표입니다.')
            added = deepcopy(table.rows[-1]._tr)                  # keeps borders, fonts and alignment
            cells = added.findall(W + 'tc')
            if len(values) > len(cells):
                raise OfficeError('invalid_operation', f'마지막 행의 칸은 {len(cells)}개인데 값이 더 많습니다.')
            table._tbl.append(added)
            for index, element in enumerate(cells):
                # The new row stands alone: still merged with the cell above, it
                # would write over that one.
                for merged in list(element.iter(W + 'vMerge')):
                    merged.getparent().remove(merged)
                _write_word(_Cell(element, table).paragraphs, _text(values[index]) if index < len(values) else '')
            done.append(f'표{operation["table"]}에 행 추가')
        else:
            raise OfficeError('unsupported_operation', action)
    return _saved(document), done


def _replaced(count, operation):
    if not count:
        raise OfficeError('text_not_found', operation['find'][:80])
    return f'{count}곳 바꿈'


def _row(operation):
    rows = operation.get('rows')
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], list):
        raise OfficeError('invalid_operation', 'rows에 추가할 행 하나가 필요합니다.')
    return rows[0]


def _text(value):
    return '' if value is None else str(value)


# ---------------------------------------------------------------- Hangul (hwpx)

def _hangul_template():
    """Hancom's own blank document, from the copy of Hangul installed on this PC."""
    for variable in ('ProgramFiles(x86)', 'ProgramFiles'):
        root = os.environ.get(variable)
        if root:
            found = sorted(Path(root).glob('H[Nn][Cc]/Office*/HOffice*/Bin/Shared/HwpTemplate/Doc/ko-KR/Normal.hwtx'))
            if found:
                return found[-1].read_bytes()
    raise OfficeError('hangul_not_installed')


def _xml(data):
    from lxml import etree
    return etree.fromstring(data, etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True))


def _rezip(payload, changed):
    """The same archive with some parts replaced; mimetype stays first and uncompressed."""
    from lxml import etree
    stream = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(payload)) as source, zipfile.ZipFile(stream, 'w') as target:
        for item in source.infolist():
            data = changed.get(item.filename)
            if data is None:
                data = source.read(item.filename)
            elif not isinstance(data, bytes):
                data = etree.tostring(data, xml_declaration=True, encoding='UTF-8', standalone=True)
            target.writestr(item, data, compress_type=item.compress_type)
    return stream.getvalue()


def _hwpx_sections(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [name for name in archive.namelist() if re.fullmatch(r'Contents/section\d+\.xml', name)]
        if not names:
            raise OfficeError('document_unreadable')
        names.sort(key=lambda name: int(re.search(r'\d+', name)[0]))
        return {name: _xml(archive.read(name)) for name in names}


class _HwpxWriter:
    """Adds paragraphs and tables; character and paragraph shapes are cloned from shape 0."""

    def __init__(self, header, sections):
        self.header = header
        used = [int(node.get('id')) for root in sections.values() for node in root.iter(HP + 'p', HP + 'tbl')
                if (node.get('id') or '').isdigit()]
        self.serial = max([1_000_000] + [value for value in used if value < 2_000_000_000])
        self.cache = {}

    def _clone(self, group, item, change):
        parent = next(self.header.iter(HH + group))
        ids = [int(node.get('id')) for node in parent if node.tag == HH + item]
        base = next(node for node in parent if node.tag == HH + item and node.get('id') == str(min(ids)))
        node = deepcopy(base)
        node.set('id', str(max(ids) + 1))
        change(node)
        parent.append(node)
        parent.set('itemCnt', str(len(ids) + 1))
        return node.get('id')

    def character(self, size=1000, bold=False, colour=None):
        key = ('char', size, bold, colour)
        if key not in self.cache:
            def change(node):
                node.set('height', str(size))
                node.set('textColor', '#' + (colour or '000000'))
                fonts = node.find(HH + 'fontRef')
                for name in fonts.attrib:
                    fonts.set(name, '0')
                for old in node.findall(HH + 'bold'):
                    node.remove(old)
                if bold:
                    node.find(HH + 'offset').addnext(node.makeelement(HH + 'bold', {}))
            self.cache[key] = self._clone('charProperties', 'charPr', change)
        return self.cache[key]

    def border(self, fill=None):
        key = ('border', fill)
        if key not in self.cache:
            def change(node):
                for side in ('left', 'right', 'top', 'bottom'):
                    line = node.find(HH + side + 'Border')
                    line.set('type', 'SOLID')
                    line.set('width', '0.12 mm')
                    line.set('color', '#AAB4C0')
                for old in node.findall(HC + 'fillBrush'):
                    node.remove(old)
                if fill:
                    brush = node.makeelement(HC + 'fillBrush', {})
                    brush.append(brush.makeelement(HC + 'winBrush', {'faceColor': '#' + fill, 'hatchColor': '#999999', 'alpha': '0'}))
                    node.append(brush)
            self.cache[key] = self._clone('borderFills', 'borderFill', change)
        return self.cache[key]

    def element(self, root, name, attributes=None, *children):
        node = root.makeelement(HP + name, {key: str(value) for key, value in (attributes or {}).items()})
        for child in children:
            node.append(child)
        return node

    def paragraph(self, root, pieces, size=1000, bold=False):
        self.serial += 1
        node = self.element(root, 'p', {'id': self.serial, 'paraPrIDRef': 0, 'styleIDRef': 0,
                                        'pageBreak': 0, 'columnBreak': 0, 'merged': 0})
        for text, strong, colour, _ in pieces or [('', False, None, None)]:
            body = self.element(root, 't')
            body.text = text
            node.append(self.element(root, 'run', {'charPrIDRef': self.character(size, bold or strong, colour)}, body))
        return node

    def table(self, root, rows, width=42520):
        self.serial += 1
        columns = len(rows[0])
        widths = [width // columns] * columns
        widths[-1] += width - sum(widths)
        height = 1700
        table = self.element(root, 'tbl', {
            'id': self.serial, 'zOrder': 0, 'numberingType': 'TABLE', 'textWrap': 'TOP_AND_BOTTOM', 'textFlow': 'BOTH_SIDES',
            'lock': 0, 'dropcapstyle': 'None', 'pageBreak': 'CELL', 'repeatHeader': 1, 'rowCnt': len(rows), 'colCnt': columns,
            'cellSpacing': 0, 'borderFillIDRef': self.border(), 'noAdjust': 0},
            self.element(root, 'sz', {'width': width, 'widthRelTo': 'ABSOLUTE', 'height': height * len(rows), 'heightRelTo': 'ABSOLUTE', 'protect': 0}),
            self.element(root, 'pos', {'treatAsChar': 1, 'affectLSpacing': 0, 'flowWithText': 1, 'allowOverlap': 0, 'holdAnchorAndSO': 0,
                                       'vertRelTo': 'PARA', 'horzRelTo': 'PARA', 'vertAlign': 'TOP', 'horzAlign': 'LEFT', 'vertOffset': 0, 'horzOffset': 0}),
            self.element(root, 'outMargin', dict.fromkeys(('left', 'right', 'top', 'bottom'), 0)),
            self.element(root, 'inMargin', {'left': 510, 'right': 510, 'top': 200, 'bottom': 200}))
        for y, row in enumerate(rows):
            line = self.element(root, 'tr')
            for x, value in enumerate(row):
                line.append(self.element(
                    root, 'tc', {'name': '', 'header': int(y == 0), 'hasMargin': 0, 'protect': 0, 'editable': 0, 'dirty': 0,
                                 'borderFillIDRef': self.border('E8EDF4' if y == 0 else None)},
                    self.element(root, 'subList', {'id': '', 'textDirection': 'HORIZONTAL', 'lineWrap': 'BREAK', 'vertAlign': 'CENTER',
                                                   'linkListIDRef': 0, 'linkListNextIDRef': 0, 'textWidth': 0, 'textHeight': 0,
                                                   'hasTextRef': 0, 'hasNumRef': 0},
                                 self.paragraph(root, inline(value), 950, y == 0)),
                    self.element(root, 'cellAddr', {'colAddr': x, 'rowAddr': y}),
                    self.element(root, 'cellSpan', {'colSpan': 1, 'rowSpan': 1}),
                    self.element(root, 'cellSz', {'width': widths[x], 'height': height}),
                    self.element(root, 'cellMargin', {'left': 510, 'right': 510, 'top': 200, 'bottom': 200})))
            table.append(line)
        holder = self.paragraph(root, [])
        holder[0].insert(0, table)
        return holder

    def write(self, root, blocks):
        for block in _flat(blocks):
            kind = block[0]
            if kind == 'heading':
                yield self.paragraph(root, [])
                yield self.paragraph(root, inline(block[2]), {1: 1500, 2: 1300}.get(block[1], 1150), True)
            elif kind == 'table':
                yield self.table(root, [block[1]] + block[2])
                yield self.paragraph(root, [])
            elif kind == 'list':
                _, indent, marker, text = block
                lead = '  ' * (indent + 1) + ('• ' if marker == '-' else marker + ' ')
                yield self.paragraph(root, [(lead, False, None, None)] + inline(text))
            elif kind == 'code':
                for line in block[1].splitlines():
                    yield self.paragraph(root, [(line, False, NAVY, None)], 900)
            else:
                yield self.paragraph(root, inline(block[1]), 900 if kind == 'note' else 1000, kind == 'strong')


def _hwpx_finish(payload, sections, header):
    """Drop the stored line layout and preview: Hangul recalculates both when it opens the file."""
    for root in sections.values():
        for layout in list(root.iter(HP + 'linesegarray')):
            layout.getparent().remove(layout)
    text = '\r\n'.join(line.split('] ', 1)[-1] for line in _hwpx_lines(sections))[:1000]
    changed = {**sections, 'Preview/PrvText.txt': text.encode('utf-16-le')}
    if header is not None:
        changed['Contents/header.xml'] = header
    return _rezip(payload, changed)


def build_hwpx(title, content):
    blocks = _blocks(content)
    payload = _hangul_template()
    sections = _hwpx_sections(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        header = _xml(archive.read('Contents/header.xml'))
    root = next(iter(sections.values()))
    writer = _HwpxWriter(header, sections)
    root.append(writer.paragraph(root, [(title, False, None, None)], 2000, True))
    root.append(writer.paragraph(root, []))
    for node in writer.write(root, blocks):
        root.append(node)
    return _hwpx_finish(payload, sections, header)


def _hwpx_body(sections):
    return [node for root in sections.values() for node in root if node.tag == HP + 'p']


class _Slot:
    """One stretch of text in an hp:t: before its first child, or after a tab, line break or highlight."""
    tag = None

    def __init__(self, node, name):
        self.node, self.name = node, name

    text = property(lambda self: getattr(self.node, self.name), lambda self, value: setattr(self.node, self.name, value))


def _hwpx_slots(nodes):
    return [slot for node in nodes for slot in [_Slot(node, 'text')] + [_Slot(child, 'tail') for child in node]]


def _hwpx_joined(nodes):
    shown = {HP + 'tab': '\t', HP + 'lineBreak': ' / ', HP + 'nbSpace': ' ', HP + 'fwSpace': ' ', HP + 'hyphen': '-'}
    return ''.join((node.text or '') + ''.join(shown.get(child.tag, '') + (child.tail or '') for child in node) for node in nodes)


def _hwpx_text(paragraph):
    return _hwpx_joined(_nodes(paragraph, HP + 't', HP + 'p'))


def _hwpx_tables(sections):
    return [table for root in sections.values() for table in root.iter(HP + 'tbl')]


def _hwpx_cell_nodes(cell):
    return [node for p in cell.iter(HP + 'p') if next(p.iterancestors(HP + 'tc')) is cell for node in _nodes(p, HP + 't', HP + 'p')]


def _hwpx_lines(sections):
    lines, tables = [], _hwpx_tables(sections)
    for index, paragraph in enumerate(_hwpx_body(sections)):
        if _hwpx_text(paragraph).strip():
            lines.append(f'[문단{index}] {_hwpx_text(paragraph)}')
        for table in paragraph.iter(HP + 'tbl'):
            for number, row in enumerate(table.findall(HP + 'tr')):
                lines.append(f'[표{tables.index(table)} 행{number}] ' + ' | '.join(
                    _hwpx_joined(_hwpx_cell_nodes(cell)) for cell in row.findall(HP + 'tc')))
        # Text boxes, footnotes and the like: they can be replaced, but have no number.
        for inner in paragraph.iter(HP + 'p'):
            if inner is not paragraph and next(inner.iterancestors(HP + 'tc', HP + 'drawText', HP + 'subList')).getparent().tag != HP + 'tc' \
                    and _hwpx_text(inner).strip():
                lines.append(f'[그 밖의 글] {_hwpx_text(inner)}')
    return lines


def read_hwpx(payload):
    return _hwpx_lines(_hwpx_sections(payload))


def edit_hwpx(payload, operations):
    sections = _hwpx_sections(payload)
    paragraphs, tables = _hwpx_body(sections), _hwpx_tables(sections)
    header = writer = None

    def pick(items, index):
        if type(index) is not int or not 0 <= index < len(items):
            raise OfficeError('invalid_operation', '없는 번호입니다.')
        return items[index]

    def write_text(nodes, parent, text):
        if not nodes:
            run = next(parent.iter(HP + 'run'), None)
            if run is None:
                raise OfficeError('invalid_operation', '글자를 넣을 수 없는 칸입니다.')
            nodes = [run.makeelement(HP + 't', {})]
            run.append(nodes[0])
        for node in nodes:
            for child in list(node):        # old tabs and line breaks, with the text after them
                node.remove(child)
        _set_runs(nodes, text)
        for node in nodes:
            first, *rest = (node.text or '').split('\n')
            node.text = first
            for line in rest:
                mark = node.makeelement(HP + 'lineBreak', {})
                mark.tail = line
                node.append(mark)

    done = []
    for operation in operations:
        action = operation['action']
        if action == 'replace_text':
            count = sum(_replace_runs(_hwpx_slots(_nodes(p, HP + 't', HP + 'p')), operation['find'], operation['text'])
                        for root in sections.values() for p in root.iter(HP + 'p'))
            done.append(_replaced(count, operation))
        elif action in ('append', 'insert_before'):
            if header is None:
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    header = _xml(archive.read('Contents/header.xml'))
                writer = _HwpxWriter(header, sections)
            root = list(sections.values())[-1]
            target = pick(paragraphs, operation.get('index')) if action == 'insert_before' else None
            if target is not None and target.getparent() is None:
                raise OfficeError('invalid_operation', _GONE)
            if target is not None and next(target.iter(HP + 'secPr'), None) is not None:
                raise OfficeError('invalid_operation', '첫 문단 앞에는 넣을 수 없습니다. 다음 문단 번호를 쓰세요.')
            for node in writer.write(root, _added(operation['text'])):
                target.addprevious(node) if target is not None else root.append(node)
            done.append('끝에 내용 추가' if target is None else f'문단{operation["index"]} 앞에 내용 추가')
        elif action == 'set_paragraph':
            paragraph = pick(paragraphs, operation.get('index'))
            if paragraph.getparent() is None:
                raise OfficeError('invalid_operation', _GONE)
            write_text(_nodes(paragraph, HP + 't', HP + 'p'), paragraph, operation['text'])
            done.append(f'문단{operation["index"]} 변경')
        elif action == 'delete_paragraph':
            paragraph = pick(paragraphs, operation.get('index'))
            if paragraph.getparent() is None or next(paragraph.iter(HP + 'secPr'), None) is not None:
                raise OfficeError('invalid_operation', '쪽 설정이 든 문단이거나 이미 삭제한 문단입니다.')
            if next(paragraph.iter(HP + 'tbl', HP + 'pic', HP + 'container', HP + 'rect', HP + 'ole'), None) is not None:
                raise OfficeError('needs_program', '표나 그림이 든 문단의 삭제')
            paragraph.getparent().remove(paragraph)
            done.append(f'문단{operation["index"]} 삭제')
        elif action == 'set_table_cell':
            row = pick(pick(tables, operation.get('table')).findall(HP + 'tr'), operation.get('row'))
            cell = pick(row.findall(HP + 'tc'), operation.get('column'))
            write_text(_hwpx_cell_nodes(cell), cell, operation['text'])
            done.append(f'표{operation["table"]} 행{operation["row"]} 열{operation["column"]} 변경')
        else:
            raise OfficeError('unsupported_operation', action)
    return _hwpx_finish(payload, sections, header), done


# ---------------------------------------------------------------- Excel and CSV

# Formulas that reach outside the workbook; text from the web must not become one.
_OUTSIDE = re.compile(r'(?i)\b(?:WEBSERVICE|IMAGE|FILTERXML|IMPORTDATA|IMPORTXML|IMPORTHTML|RTD|DDE|CALL|EXEC|REGISTER(?:\.ID)?)\s*\(|\||\[\s*[^\]#@]*\.\w{2,5}\s*\]')
# Excel stores functions added after 2007 with a prefix; without it they show #NAME?.
_LATER = re.compile(r'''(?i)"[^"]*"|(?<![\w.])(XLOOKUP|XMATCH|IFS|SWITCH|MAXIFS|MINIFS|TEXTJOIN|CONCAT|TEXTBEFORE|TEXTAFTER|IFNA|XOR|DAYS|'''
                    r'''ISOWEEKNUM|NUMBERVALUE|FORMULATEXT|ISFORMULA|AGGREGATE|STDEV\.[SP]|VAR\.[SP]|MODE\.(?:SNGL|MULT)|RANK\.(?:EQ|AVG)|'''
                    r'''(?:PERCENTILE|QUARTILE|PERCENTRANK)\.(?:INC|EXC)|(?:CEILING|FLOOR)\.MATH|FORECAST\.LINEAR|COVARIANCE\.[SP]|'''
                    r'''NORM\.(?:S\.)?(?:DIST|INV)|UNICHAR|UNICODE)(?=\s*\()''')
# These fill several cells, which needs data openpyxl cannot write.
_SPILLING = re.compile(r'(?i)(?<![\w.])(?:FILTER|SORT|SORTBY|UNIQUE|SEQUENCE|RANDARRAY|VSTACK|HSTACK|TEXTSPLIT|LET|LAMBDA)\s*\(')
_DATE = re.compile(r'\d{4}-\d{2}-\d{2}$')


def _cell_value(value):
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if not isinstance(value, str) or len(value) > 32000 or any(ord(char) < 32 and char not in '\n\t' for char in value):
        raise OfficeError('invalid_operation', '셀에 넣을 수 없는 값입니다.')
    if value.startswith('=') and len(value) > 1:
        outside_quotes = re.sub(r'"[^"]*"', '""', value)
        if _OUTSIDE.search(outside_quotes):
            raise OfficeError('unsafe_formula')
        if _SPILLING.search(outside_quotes):
            raise OfficeError('invalid_operation', 'FILTER·SORT·UNIQUE·LET처럼 여러 칸에 펼쳐지는 새 함수는 넣을 수 없습니다. SUMIFS·INDEX·MATCH 같은 함수를 쓰세요.')
        return _LATER.sub(lambda found: '_xlfn.' + found[1].upper() if found[1] else found[0], value)
    if _DATE.match(value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    return value


def _put(sheet, row, column, value):
    value = _cell_value(value)
    cell = sheet.cell(row, column)
    if type(cell).__name__ == 'MergedCell':
        raise OfficeError('invalid_operation', f'{cell.coordinate}는 병합된 칸의 일부입니다. 병합된 범위의 첫 칸을 쓰세요.')
    cell.value = value
    if isinstance(value, date) and cell.number_format == 'General':
        cell.number_format = 'yyyy-mm-dd'
    return cell


def _rows(value):
    if (not isinstance(value, list) or not 1 <= len(value) <= 5000 or not any(value)
            or any(not isinstance(row, list) or len(row) > 200 for row in value) or sum(map(len, value)) > MAX_CELLS):
        raise OfficeError('invalid_operation', '행 목록의 형식이 올바르지 않습니다.')
    return value


def _sheet_name(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 31 or re.search(r'[\[\]:*?/\\]', value):
        raise OfficeError('invalid_operation', '시트 이름은 31자 이하이며 [ ] : * ? / \\ 를 쓸 수 없습니다.')
    return value.strip()


def _width(value):
    text = _text(value)
    return max((sum(2 if ord(char) > 0x1100 else 1 for char in line) for line in text.splitlines()), default=0)


def _fill_sheet(sheet, rows, formats=None):
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    line = Side(style='thin', color='CFD6DF')
    for y, row in enumerate(_rows(rows), 1):
        for x, value in enumerate(row, 1):
            cell = _put(sheet, y, x, value)
            cell.font = Font(name=FONT, size=10, bold=y == 1)
            cell.border = Border(left=line, right=line, top=line, bottom=line)
            cell.alignment = Alignment(vertical='center', wrap_text=isinstance(value, str) and _width(value) > 50,
                                       horizontal='center' if y == 1 else None)
            if y == 1:
                cell.fill = PatternFill('solid', start_color='E8EDF4')
    columns = max(map(len, rows))
    # Printing: A4 landscape, one page wide.
    sheet.page_setup.orientation, sheet.page_setup.paperSize = 'landscape', 9
    sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = 1, 0
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    for x in range(1, columns + 1):
        width = max(_width(row[x - 1]) if len(row) >= x and not _text(row[x - 1]).startswith('=') else 10 for row in rows)
        sheet.column_dimensions[get_column_letter(x)].width = max(9, min(52, width + 4))
    for item in formats or []:
        letter, pattern = item.get('column'), item.get('format')
        if not isinstance(letter, str) or not re.fullmatch('[A-Za-z]{1,3}', letter) or not isinstance(pattern, str) or not 1 <= len(pattern) <= 60:
            raise OfficeError('invalid_operation', '열 표시 형식이 올바르지 않습니다.')
        for y in range(2, len(rows) + 1):
            sheet[f'{letter.upper()}{y}'].number_format = pattern
    if len(rows) > 1:
        sheet.freeze_panes = 'A2'
        sheet.auto_filter.ref = f'A1:{get_column_letter(columns)}{len(rows)}'


def _add_chart(book, item):
    from openpyxl.chart import BarChart, LineChart, PieChart, Reference
    from openpyxl.utils.cell import coordinate_from_string, range_boundaries
    sheet = _sheet(book, item.get('sheet'))
    kind = {'bar': BarChart, 'line': LineChart, 'pie': PieChart}.get(item.get('type'))
    values, labels = item.get('values'), item.get('categories')
    try:
        low_x, low_y, high_x, high_y = range_boundaries(values)
        label_box = range_boundaries(labels) if labels else None
        coordinate_from_string(item.get('position') or 'H2')
        if kind is None or None in (low_x, low_y, high_x, high_y) or (label_box and None in label_box):
            raise ValueError()
    except Exception:
        raise OfficeError('invalid_operation', '차트의 종류나 범위가 올바르지 않습니다.') from None
    chart = kind()
    chart.title = _text(item.get('title')) or None
    chart.height, chart.width = 8.5, 16
    # openpyxl hides both axes unless told otherwise.
    for axis in ('x_axis', 'y_axis'):
        if hasattr(chart, axis):
            getattr(chart, axis).delete = False
    chart.add_data(Reference(sheet, low_x, low_y, high_x, high_y), titles_from_data=True)
    chart.varyColors = kind is PieChart
    if len(chart.series) == 1 and kind is not PieChart:
        chart.legend = None
    else:
        chart.legend.overlay = False
    if chart.title is not None:
        chart.title.overlay = False
    if label_box:
        chart.set_categories(Reference(sheet, *label_box))
    sheet.add_chart(chart, item.get('position') or 'H2')


def build_xlsx(sheets, charts=None):
    from openpyxl import Workbook
    if not isinstance(sheets, list) or not 1 <= len(sheets) <= 30:
        raise OfficeError('invalid_operation', '시트가 필요합니다.')
    book = Workbook()
    book.remove(book.active)
    for number, item in enumerate(sheets, 1):
        if not isinstance(item, dict):
            raise OfficeError('invalid_operation')
        name = _sheet_name(item.get('name') or f'Sheet{number}')
        if name.casefold() in [existing.casefold() for existing in book.sheetnames]:
            raise OfficeError('invalid_operation', '시트 이름이 겹칩니다.')
        _fill_sheet(book.create_sheet(name), item.get('rows'), item.get('formats'))
    for item in charts or []:
        _add_chart(book, item)
    book.properties.creator = 'Ina'
    return _saved(book)


def build_csv(sheets):
    if not isinstance(sheets, list) or len(sheets) != 1 or not isinstance(sheets[0], dict):
        raise OfficeError('invalid_operation', 'csv는 시트 하나만 담을 수 있습니다.')
    return _csv_bytes([[_csv_value(value) for value in row] for row in _rows(sheets[0].get('rows'))], 'utf-8-sig')


def _csv_value(value):
    value = _cell_value(value)
    text = _text(value)
    # A spreadsheet program would run this text as a formula when it opens the file.
    runs = text[:1] in ('=', '@') or (text[:1] in ('+', '-') and '|' in text)
    return "'" + text if isinstance(value, str) and runs and len(text) > 1 else text


def _csv_bytes(rows, encoding, dialect=csv.excel):
    stream = io.StringIO(newline='')
    csv.writer(stream, dialect).writerows(rows)
    try:
        return stream.getvalue().encode(encoding)
    except UnicodeEncodeError:
        return stream.getvalue().encode('utf-8-sig')


def decode(payload):
    for encoding in (('utf-16',) if payload[:2] in (b'\xff\xfe', b'\xfe\xff') else ('utf-8-sig', 'cp949')):
        try:
            return payload.decode(encoding), ('utf-8' if encoding == 'utf-8-sig' and not payload.startswith(b'\xef\xbb\xbf') else encoding)
        except UnicodeDecodeError:
            pass
    raise OfficeError('document_unreadable')


def _csv_rows(payload):
    text, encoding = decode(payload)
    try:
        separator = csv.Sniffer().sniff(text[:8000], ',;\t|').delimiter
    except csv.Error:
        separator = ','

    class dialect(csv.excel):       # the sniffer's guesses about quotes and spaces change other rows
        delimiter = separator
        lineterminator = '\r\n' if '\r\n' in text else '\n'
    return list(csv.reader(io.StringIO(text, newline=''), dialect)), encoding, dialect


def read_csv(payload):
    from openpyxl.utils import get_column_letter
    rows = _csv_rows(payload)[0]
    return [f'[행{y}] ' + ' | '.join(f'{get_column_letter(x)}={value}' for x, value in enumerate(row, 1) if value != '')
            for y, row in enumerate(rows, 1) if any(row)]


def _open_xlsx(payload, values=False, rich=False):
    from openpyxl import load_workbook
    return load_workbook(io.BytesIO(payload), data_only=values, rich_text=rich)


def _sheet(book, name):
    if name is None and len(book.worksheets) == 1:
        return book.worksheets[0]
    for sheet in book.worksheets:
        if isinstance(name, str) and sheet.title.casefold() == name.strip().casefold():
            return sheet
    raise OfficeError('invalid_operation', '시트를 찾지 못했습니다. 있는 시트: ' + ', '.join(sheet.title for sheet in book.worksheets)[:300])


def _shown(value):
    if isinstance(value, datetime):
        return value.isoformat(' ', 'minutes') if value.time() != time() else value.date().isoformat()
    if type(value) is float:
        return f'{value:.10g}'
    return _text(value).replace('\n', ' / ')


def read_xlsx(payload):
    book, results, lines, cells = _open_xlsx(payload), _open_xlsx(payload, True), [], 0
    for sheet in book.worksheets:
        lines.append(f'[시트 {sheet.title}] 범위 {sheet.dimensions}' + ('' if sheet.sheet_state == 'visible' else ' (숨김)')
                     + (f', 차트 {len(sheet._charts)}개' if sheet._charts else ''))
        calculated = results[sheet.title]
        rows = {}
        for (y, x), cell in sheet._cells.items():       # only cells that exist, however large the used range claims to be
            if cell.value is not None:
                rows.setdefault(y, []).append((x, cell))
        for y in sorted(rows):
            shown = []
            for x, cell in sorted(rows[y], key=lambda item: item[0]):
                text = _shown(cell.value)
                if cell.data_type == 'f':
                    text = _text(getattr(cell.value, 'text', cell.value)).replace('_xlfn.', '')
                    result = calculated.cell(y, x).value
                    text += f' → {_shown(result)}' if result is not None else ' → (프로그램에서 열면 계산됨)'
                shown.append(f'{cell.coordinate}={text}')
                cells += 1
            lines.append('  ' + ' | '.join(shown))
            if cells > MAX_CELLS:
                return lines + ['(셀이 너무 많아 이후는 생략)']
    return lines


def _drawn(payload):
    """What openpyxl might not carry over: shapes, controls, slicers, comments threads and the like."""
    kept = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in archive.namelist():
            folder = re.match(r'xl/(charts|media|drawings|ctrlProps|activeX|embeddings|slicers|timelines|threadedComments|model|diagrams|queries)/[^/]+$', name)
            if folder and not name.endswith(('.rels', '.vml')) and not re.search(r'/(?:style|colors)\d*\.xml$', name):
                kept[folder[1]] = kept.get(folder[1], 0) + 1
            if folder and folder[1] == 'drawings' and name.endswith('.xml'):
                data = archive.read(name)
                kept['shape'] = kept.get('shape', 0) + sum(data.count(tag) for tag in (b'<xdr:sp ', b'<xdr:sp>', b'<xdr:cxnSp', b'<xdr:grpSp>'))
            if re.fullmatch(r'xl/worksheets/[^/]+\.xml', name):
                # Lists from another sheet, sparklines and newer conditional formats.
                with archive.open(name) as stream:
                    tail = b''
                    while chunk := stream.read(1 << 20):
                        kept['extension'] = kept.get('extension', 0) + (tail + chunk).count(b'<ext ')
                        tail = chunk[-4:]
    return kept


def _points_at(book, title, skip=None):
    """Whether a formula, chart, name, list or rule of the workbook refers to this sheet."""
    from openpyxl.xml.functions import tostring
    others = [sheet for sheet in book.worksheets if sheet is not skip]
    texts = [getattr(cell.value, 'text', cell.value) for sheet in others for cell in sheet._cells.values() if cell.data_type == 'f']
    texts += [name.attr_text for scope in [book, *others] for name in scope.defined_names.values()]
    texts += [formula for sheet in others for rule in sheet.data_validations.dataValidation for formula in (rule.formula1, rule.formula2)]
    texts += [formula for sheet in others for area in sheet.conditional_formatting for rule in area.rules for formula in rule.formula or ()]
    texts += [tostring(chart._write()).decode('utf-8') for sheet in others for chart in sheet._charts]
    return any(title in _text(text) for text in texts)


def _drop_rows(sheet, first, count):
    """Delete rows together with their own height and hidden state, which openpyxl leaves behind."""
    sheet.delete_rows(first, count)
    kept = []
    for index, row in sorted(sheet.row_dimensions.items()):
        if not first <= index < first + count:
            row.index = index - count if index >= first + count else index
            kept.append(row)
    sheet.row_dimensions.clear()
    for row in kept:
        sheet.row_dimensions[row.index] = row
    if sheet.auto_filter.ref:
        head, _, tail = sheet.auto_filter.ref.partition(':')
        last = int(re.search(r'\d+$', tail)[0]) if tail else 0
        gone = max(0, min(last, first + count - 1) - first + 1)
        if gone:
            sheet.auto_filter.ref = head + ':' + re.sub(r'\d+$', str(last - gone), tail)


class _Piece:
    """One differently formatted part of a cell's text, as _replace_runs expects it."""
    tag = None

    def __init__(self, value, index):
        self.value, self.index = value, index

    @property
    def text(self):
        part = self.value[self.index]
        return part if isinstance(part, str) else part.text

    @text.setter
    def text(self, text):
        if isinstance(self.value[self.index], str):
            self.value[self.index] = text
        else:
            self.value[self.index].text = text


def _last_row(sheet):
    return max((y for (y, _), cell in sheet._cells.items() if cell.value is not None), default=0)


def edit_xlsx(payload, operations):
    from openpyxl.cell.rich_text import CellRichText
    from openpyxl.utils.cell import coordinate_to_tuple, range_boundaries
    book, done = _open_xlsx(payload, rich=True), []
    for operation in operations:
        action = operation['action']
        if action == 'add_sheet':
            name = _sheet_name(operation.get('sheet'))
            if name.casefold() in [existing.casefold() for existing in book.sheetnames]:
                raise OfficeError('invalid_operation', '같은 이름의 시트가 있습니다.')
            _fill_sheet(book.create_sheet(name), operation.get('rows'))
            done.append(f'시트 {name} 추가')
            continue
        if action == 'add_chart':
            _add_chart(book, operation)
            done.append('차트 추가')
            continue
        if action == 'replace_text':
            count = 0
            for sheet in book.worksheets:
                for cell in sheet._cells.values():
                    if isinstance(cell.value, CellRichText):
                        count += _replace_runs([_Piece(cell.value, index) for index in range(len(cell.value))],
                                               operation['find'], operation['text'])
                    elif cell.data_type == 's' and isinstance(cell.value, str) and operation['find'] in cell.value:
                        count += cell.value.count(operation['find'])
                        cell.value = _cell_value(cell.value.replace(operation['find'], operation['text']))
            done.append(_replaced(count, operation))
            continue
        sheet = _sheet(book, operation.get('sheet'))
        if action == 'set_cells':
            cells = operation.get('cells')
            if not isinstance(cells, list) or not 1 <= len(cells) <= 5000:
                raise OfficeError('invalid_operation', '바꿀 셀이 필요합니다.')
            for item in cells:
                try:
                    row, column = coordinate_to_tuple(item['cell'].upper())
                except Exception:
                    raise OfficeError('invalid_operation', '셀 주소가 올바르지 않습니다.') from None
                _put(sheet, row, column, item.get('value'))
            done.append(f'{sheet.title}: 셀 {len(cells)}개 변경')
        elif action == 'append_rows':
            rows, last = _rows(operation.get('rows')), _last_row(sheet)
            for y, row in enumerate(rows, last + 1):
                for x, value in enumerate(row, 1):
                    cell = _put(sheet, y, x, value)
                    if last > 1:                      # look like the row above
                        above = sheet.cell(last, x)
                        cell.font, cell.border, cell.alignment = (copy(part) for part in (above.font, above.border, above.alignment))
                        cell.fill, cell.number_format = copy(above.fill), above.number_format
            for table in sheet.tables.values():
                if last and range_boundaries(table.ref)[3] == last and not table.totalsRowCount:
                    table.ref = re.sub(r'\d+$', str(last + len(rows)), table.ref)
                    if table.autoFilter is not None:
                        table.autoFilter.ref = table.ref
            if sheet.auto_filter.ref and last:
                sheet.auto_filter.ref = re.sub(r'\d+$', str(last + len(rows)), sheet.auto_filter.ref)
            done.append(f'{sheet.title}: {last + 1}행부터 {len(rows)}행 추가')
        elif action == 'delete_rows':
            first, count = operation.get('index'), operation.get('count', 1)
            if type(first) is not int or type(count) is not int or not 1 <= first <= _last_row(sheet) or not 1 <= count <= 5000:
                raise OfficeError('invalid_operation', '삭제할 행 번호가 올바르지 않습니다.')
            # openpyxl moves cells but not the formulas, merges and charts that point at them.
            if (any(cell.data_type == 'f' for cell in sheet._cells.values()) or _points_at(book, sheet.title, skip=sheet)
                    or sheet.merged_cells.ranges or sheet._charts or sheet.conditional_formatting or sheet.tables
                    or sheet._images or sheet.data_validations.dataValidation
                    or any(cell.hyperlink for cell in sheet._cells.values() if type(cell).__name__ != 'MergedCell')
                    or sheet.auto_filter.ref and first <= range_boundaries(sheet.auto_filter.ref)[1]):
                raise OfficeError('needs_program', '수식·병합·차트·그림·링크·목록이 있는 시트의 행 삭제')
            _drop_rows(sheet, first, count)
            done.append(f'{sheet.title}: {first}행부터 {count}행 삭제')
        elif action == 'rename_sheet':
            if _points_at(book, sheet.title):
                raise OfficeError('needs_program', '수식이나 차트가 가리키는 시트의 이름 변경')
            sheet.title = _sheet_name(operation.get('text'))
            done.append(f'시트 이름을 {sheet.title}(으)로 변경')
        elif action == 'delete_sheet':
            if len(book.worksheets) < 2:
                raise OfficeError('invalid_operation', '마지막 시트는 삭제할 수 없습니다.')
            if _points_at(book, sheet.title, skip=sheet):
                raise OfficeError('needs_program', '다른 시트의 수식이나 차트가 쓰는 시트 삭제')
            book.remove(sheet)
            done.append(f'시트 {sheet.title} 삭제')
        else:
            raise OfficeError('unsupported_operation', action)
    saved = _saved(book)
    before, after = _drawn(payload), _drawn(saved)
    # Only what can really leave with a deleted sheet may be missing afterwards.
    leaves = ('charts', 'media', 'drawings') if any(item['action'] == 'delete_sheet' for item in operations) else ()
    if any(after.get(key, 0) < count for key, count in before.items() if key not in leaves):
        raise OfficeError('needs_program', '도형·컨트롤·확장 서식 등이 들어 있는 통합 문서')
    if before.get('charts'):
        done.append('참고: 원래 있던 차트의 글꼴 같은 세부 모양은 기본값으로 바뀔 수 있음')
    return saved, done


def edit_csv(payload, operations):
    from openpyxl.utils.cell import coordinate_to_tuple
    rows, encoding, dialect = _csv_rows(payload)
    done = []
    for operation in operations:
        action = operation['action']
        if action == 'replace_text':
            count = sum(value.count(operation['find']) for row in rows for value in row)
            done.append(_replaced(count, operation))
            rows = [[value.replace(operation['find'], operation['text']) for value in row] for row in rows]
        elif action == 'append_rows':
            rows += [[_csv_value(value) for value in row] for row in _rows(operation.get('rows'))]
            done.append('행 추가')
        elif action == 'set_cells':
            cells = operation.get('cells')
            if not isinstance(cells, list) or not cells:
                raise OfficeError('invalid_operation', '바꿀 셀이 필요합니다.')
            for item in cells:
                try:
                    y, x = coordinate_to_tuple(item['cell'].upper())
                    if y > len(rows) + 5000 or x > 1000:
                        raise ValueError()
                except Exception:
                    raise OfficeError('invalid_operation', '셀 주소가 올바르지 않습니다.') from None
                rows += [[] for _ in range(y - len(rows))]
                rows[y - 1] += [''] * (x - len(rows[y - 1]))
                rows[y - 1][x - 1] = _csv_value(item.get('value'))
            done.append(f'셀 {len(cells)}개 변경')
        elif action == 'delete_rows':
            first, count = operation.get('index'), operation.get('count', 1)
            if type(first) is not int or type(count) is not int or count < 1 or not 1 <= first <= len(rows):
                raise OfficeError('invalid_operation', '삭제할 행 번호가 올바르지 않습니다.')
            del rows[first - 1:first - 1 + count]
            done.append('행 삭제')
        else:
            raise OfficeError('unsupported_operation', action)
    return _csv_bytes(rows, encoding, dialect), done


# ---------------------------------------------------------------- PowerPoint

def _slide_size(text_length):
    return 20 if text_length < 260 else 18 if text_length < 420 else 16 if text_length < 620 else 14


def _add_slide(deck, item):
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import PP_PLACEHOLDER
    from pptx.enum.text import MSO_ANCHOR
    from pptx.util import Emu, Pt
    if not isinstance(item, dict) or not isinstance(item.get('title'), str) or not item['title'].strip():
        raise OfficeError('invalid_operation', '슬라이드 제목이 필요합니다.')
    bullets, rows, notes = item.get('bullets') or [], item.get('table') or [], item.get('notes') or ''
    if (not isinstance(bullets, list) or len(bullets) > 14 or any(not isinstance(text, str) for text in bullets)
            or not isinstance(notes, str) or not isinstance(rows, list) or len(rows) > 16
            or any(not isinstance(row, list) or not 1 <= len(row) <= 8 or len(row) != len(rows[0]) for row in rows)):
        raise OfficeError('invalid_operation', '한 장에는 항목 14개, 표 16행 8열까지 담을 수 있습니다. 여러 장으로 나누세요.')
    layouts = list(deck.slide_layouts)

    def kinds(layout):
        return [shape.placeholder_format.type for shape in layout.placeholders]
    body_kinds = (PP_PLACEHOLDER.OBJECT, PP_PLACEHOLDER.BODY)
    titled = [layout for layout in layouts if PP_PLACEHOLDER.TITLE in kinds(layout)]
    wanted = [layout for layout in titled if sum(kind in body_kinds for kind in kinds(layout)) == (1 if bullets else 0)]
    if not titled:
        raise OfficeError('needs_program', '제목 자리가 없는 서식의 파일')
    slide = deck.slides.add_slide((wanted or titled)[0])
    width, height = deck.slide_width, deck.slide_height
    margin, top = int(width * .055), int(height * .23)
    slide.shapes.title.text = _plain(item['title'].strip())
    available = height - top - int(height * .08)
    body = next((shape for shape in slide.placeholders if shape.placeholder_format.type in body_kinds), None)
    if bullets:
        if body is None:
            body = slide.shapes.add_textbox(margin, top, width - 2 * margin, available)
        share = .42 if rows else 1
        if rows:
            body.left, body.top, body.width, body.height = margin, top, width - 2 * margin, int(available * share)
        frame = body.text_frame
        frame.word_wrap = True
        size = _slide_size(int(sum(len(text) + 12 for text in bullets) / share))
        for index, text in enumerate(bullets):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            level = min(2, (len(text) - len(text.lstrip(' '))) // 2)
            paragraph.level = level
            for piece, strong, colour, _ in inline(text.strip()):
                run = paragraph.add_run()
                run.text, run.font.size = piece, Pt(size - 2 * level)
                run.font.bold = True if strong else None
                if colour:
                    run.font.color.rgb = RGBColor.from_string(colour)
            paragraph.space_after = Pt(8)
    elif body is not None:
        body._element.getparent().remove(body._element)
    if rows:
        place = top + (int(available * .45) if bullets else 0)
        room = height - place - int(height * .08)
        row_height = min(int(room / len(rows)), int(height * .085))
        table = slide.shapes.add_table(len(rows), len(rows[0]), margin, place, width - 2 * margin, row_height * len(rows)).table
        weights = [max(6, min(30, max(_width(row[x]) for row in rows))) for x in range(len(rows[0]))]
        for column, weight in zip(table.columns, weights):
            column.width = Emu(int((width - 2 * margin) * weight / sum(weights)))
        size = 14 if len(rows) <= 8 else 12 if len(rows) <= 12 else 10
        for y, row in enumerate(rows):
            for x, value in enumerate(row):
                cell = table.cell(y, x)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor.from_string(NAVY if y == 0 else 'FFFFFF' if y % 2 else 'F4F6F9')
                run = cell.text_frame.paragraphs[0].add_run()
                run.text, run.font.size, run.font.bold = _plain(_text(value)), Pt(size), y == 0
                run.font.color.rgb = RGBColor.from_string('FFFFFF' if y == 0 else INK)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def build_pptx(title, subtitle, slides):
    from lxml import etree
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.opc.constants import RELATIONSHIP_TYPE
    from pptx.util import Inches, Pt
    if not isinstance(slides, list) or not 1 <= len(slides) <= 60:
        raise OfficeError('invalid_operation', '슬라이드가 필요합니다.')
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    theme = deck.slide_master.part.part_related_by(RELATIONSHIP_TYPE.THEME)
    root = _xml(theme.blob)
    for group in root.iter(A + 'majorFont', A + 'minorFont'):
        for name in ('latin', 'ea'):
            group.find(A + name).set('typeface', FONT)
    theme._blob = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)

    # The bundled template is 4:3: lay the master and its layouts out for a wide slide.
    def place(shape, left, top, width, height):
        shape.left, shape.top, shape.width, shape.height = (Inches(value) for value in (left, top, width, height))
    for layout in (deck.slide_layouts[1], deck.slide_layouts[5]):
        for shape in layout.placeholders:
            kind = shape.placeholder_format.idx
            if kind == 0:
                place(shape, .73, .45, 11.87, .95)
                frame = shape.text_frame
                frame.vertical_anchor = MSO_ANCHOR.MIDDLE
                style = frame._txBody.find(A + 'lstStyle')
                style.clear()
                level = etree.SubElement(style, A + 'lvl1pPr', algn='l')
                fill = etree.SubElement(etree.SubElement(level, A + 'defRPr', sz='2800', b='1'), A + 'solidFill')
                etree.SubElement(fill, A + 'srgbClr', val=NAVY)
            elif kind == 1:
                place(shape, .73, 1.72, 11.87, 5.18)
    cover = deck.slides.add_slide(deck.slide_layouts[0])
    cover.background.fill.solid()
    cover.background.fill.fore_color.rgb = RGBColor.from_string(NAVY)
    for shape, text, box, size in ((cover.shapes.title, title, (.95, 2.3, 11.4, 1.7), 38),
                                   (cover.placeholders[1], subtitle or date.today().strftime('%Y. %m. %d.'), (.95, 4.15, 11.4, 1.0), 18)):
        place(shape, *box)
        shape.text = text
        shape.text_frame.word_wrap = True
        paragraph = shape.text_frame.paragraphs[0]
        paragraph.alignment = PP_ALIGN.LEFT
        paragraph.font.size, paragraph.font.bold = Pt(size), size > 20
        paragraph.font.color.rgb = RGBColor.from_string('FFFFFF' if size > 20 else 'D5DEEA')
    rule = cover.shapes.add_connector(1, Inches(.73), Inches(1.45), Inches(12.6), Inches(1.45))
    rule.line.color.rgb, rule.line.width = RGBColor.from_string('C9D3E0'), Pt(1.25)
    rule._element.remove(rule._element.find(P + 'style'))        # the theme style would add a shadow
    rule._element.getparent().remove(rule._element)
    for layout in (deck.slide_layouts[1], deck.slide_layouts[5]):
        line = deepcopy(rule._element)
        line.nvCxnSpPr.cNvPr.set('id', str(max(shape.shape_id for shape in layout.shapes) + 1))
        layout.shapes._spTree.append(line)
    for item in slides:
        slide = _add_slide(deck, item)
        if _width(item['title']) > 44:
            slide.shapes.title.text_frame.paragraphs[0].font.size = Pt(22)
    deck.core_properties.title, deck.core_properties.author = title, 'Ina'
    return _saved(deck)


def _shapes(shapes):
    for shape in shapes:
        yield shape
        if hasattr(shape, 'shapes'):
            yield from _shapes(shape.shapes)


def _open_pptx(payload):
    from pptx import Presentation
    return Presentation(io.BytesIO(payload))


def read_pptx(payload):
    lines = []
    for number, slide in enumerate(_open_pptx(payload).slides, 1):
        lines.append(f'[슬라이드{number}]')
        for shape in _shapes(slide.shapes):
            if shape.has_text_frame and shape.text_frame.text.strip():
                lines.append(f'  [도형{shape.shape_id}] ' + shape.text_frame.text.replace('\n', ' / ').replace('\x0b', ' '))
            elif getattr(shape, 'has_table', False) and shape.has_table:
                for y, row in enumerate(shape.table.rows):
                    lines.append(f'  [표{shape.shape_id} 행{y}] ' + ' | '.join(cell.text.replace('\n', ' / ') for cell in row.cells))
            elif getattr(shape, 'has_chart', False) and shape.has_chart:
                lines.append(f'  [차트{shape.shape_id}]')
            elif shape._element.tag == P + 'pic':
                lines.append(f'  [그림{shape.shape_id}]')
            elif shape._element.tag == P + 'graphicFrame':
                lines.append(f'  [그래픽{shape.shape_id}] (SmartArt 등: 내용을 읽지 못함)')
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None and slide.notes_slide.notes_text_frame.text.strip():
            lines.append('  [발표 메모] ' + slide.notes_slide.notes_text_frame.text.replace('\n', ' / '))
    return lines


def edit_pptx(payload, operations):
    deck = _open_pptx(payload)
    slides, done = list(deck.slides), []

    def slide_of(operation):
        number = operation.get('slide')
        if type(number) is not int or not 1 <= number <= len(slides):
            raise OfficeError('invalid_operation', '없는 슬라이드 번호입니다.')
        return slides[number - 1]

    def shape_of(operation):
        for shape in _shapes(slide_of(operation).shapes):
            if shape.shape_id == operation.get('shape'):
                return shape
        raise OfficeError('invalid_operation', '그 슬라이드에 없는 도형 번호입니다.')

    def write_frame(frame, text):
        """New text in the look of the first paragraph; one paragraph per line."""
        lines = text.split('\n')
        paragraphs = list(frame.paragraphs)
        first = paragraphs[0]
        for extra in paragraphs[len(lines):]:
            extra._p.getparent().remove(extra._p)
        for index, line in enumerate(lines):
            if index < len(paragraphs):
                paragraph = paragraphs[index]
            else:
                element = deepcopy(paragraphs[-1]._p)
                frame.paragraphs[-1]._p.addnext(element)
                paragraph = frame.paragraphs[-1]
            for mark in list(paragraph._p.iter(A + 'br')):
                mark.getparent().remove(mark)
            if not _set_runs([node for node in paragraph._p.iter(A + 't')], line):
                (paragraph if line else first).add_run().text = line

    for operation in operations:
        action = operation['action']
        if action == 'replace_text':
            roots = [slide._element for slide in deck.slides]
            roots += [slide.notes_slide._element for slide in deck.slides if slide.has_notes_slide]
            count = sum(_replace_runs(_nodes(p, A + 't', A + 'p'), operation['find'], operation['text'])
                        for root in roots for p in root.iter(A + 'p'))
            done.append(_replaced(count, operation))
        elif action == 'set_shape_text':
            shape = shape_of(operation)
            if not shape.has_text_frame:
                raise OfficeError('invalid_operation', '글자를 넣을 수 없는 도형입니다.')
            write_frame(shape.text_frame, operation['text'])
            done.append(f'슬라이드{operation["slide"]} 글 변경')
        elif action == 'set_table_cell':
            shape = shape_of(dict(operation, shape=operation.get('table')))
            try:
                if min(operation.get('row'), operation.get('column')) < 0:
                    raise IndexError()
                cell = shape.table.cell(operation['row'], operation['column'])
            except Exception:
                raise OfficeError('invalid_operation', '없는 표 칸입니다.') from None
            write_frame(cell.text_frame, operation['text'])
            done.append(f'슬라이드{operation["slide"]} 표 변경')
        elif action == 'set_notes':
            slide_of(operation).notes_slide.notes_text_frame.text = operation['text']
            done.append(f'슬라이드{operation["slide"]} 발표 메모 변경')
        elif action == 'add_slide':
            _add_slide(deck, {key: operation.get(key) for key in ('title', 'bullets', 'table_rows', 'notes')}
                       | {'table': operation.get('table_rows')})
            order = deck.slides._sldIdLst
            before = operation.get('slide')
            if before is not None:
                target = next((node for node in order if deck.part.related_part(node.rId).slide == slide_of(operation)), None)
                if target is None:
                    raise OfficeError('invalid_operation', '같은 요청에서 먼저 삭제한 슬라이드 앞에는 넣을 수 없습니다.')
                target.addprevious(order[-1])
            done.append('슬라이드 추가')
        elif action == 'delete_slide':
            slide = slide_of(operation)
            order = deck.slides._sldIdLst
            node = next((node for node in order if deck.part.related_part(node.rId).slide == slide), None)
            if node is None or len(order) < 2:
                raise OfficeError('invalid_operation', '삭제할 수 없는 슬라이드입니다.')
            deck.part.drop_rel(node.rId)
            order.remove(node)
            # File names follow the count of slides, so a gap would let the next
            # added slide overwrite the last one.
            deck.part.rename_slide_parts([item.rId for item in order])
            done.append(f'슬라이드{operation["slide"]} 삭제')
        else:
            raise OfficeError('unsupported_operation', action)
    return _saved(deck), done


# ---------------------------------------------------------------- Text and PDF

def read_text(payload):
    return [f'[줄{number}] {line}' for number, line in enumerate(decode(payload)[0].splitlines(), 1)]


def edit_text(payload, operations):
    text, encoding = decode(payload)
    ending = '\r\n' if '\r\n' in text else '\n'
    text, done = text.replace('\r\n', '\n'), []
    for operation in operations:
        if operation['action'] == 'replace_text':
            done.append(_replaced(text.count(operation['find']), operation))
            text = text.replace(operation['find'], operation['text'].replace('\r\n', '\n'))
        elif operation['action'] == 'append':
            text += ('' if not text or text.endswith('\n') else '\n') + operation['text'].replace('\r\n', '\n') + '\n'
            done.append('끝에 내용 추가')
        else:
            raise OfficeError('unsupported_operation', operation['action'])
    text = text.replace('\n', ending)
    try:
        return text.encode(encoding), done
    except UnicodeEncodeError:
        return text.encode('utf-8-sig'), done


def _open_pdf(payload):
    from pypdf import PdfReader
    from pypdf.errors import DependencyError
    try:
        reader = PdfReader(io.BytesIO(payload))
        if reader.is_encrypted and not reader.decrypt(''):
            raise OfficeError('document_locked')
    except DependencyError:
        raise OfficeError('encryption_unsupported') from None
    return reader


def read_pdf(payload):
    reader = _open_pdf(payload)
    if len(reader.pages) > 2000:
        raise OfficeError('document_too_large')
    lines = []
    for number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or '').strip()
        lines.append(f'[{number}쪽]' + ('' if text else ' (글자 없음: 그림이나 스캔)'))
        lines += text.splitlines()
    return lines


def arrange_pdf(sources):
    """A new PDF from chosen pages of others: joining, extracting, reordering, rotating."""
    from pypdf import PdfWriter
    writer = PdfWriter()
    for payload, pages, rotate in sources:
        reader = _open_pdf(payload)
        total, chosen = len(reader.pages), []
        for part in (pages or f'1-{total}').replace(' ', '').split(','):
            match = re.fullmatch(r'(\d{1,5})(?:-(\d{1,5})?)?', part)
            if not match:
                raise OfficeError('invalid_operation', '쪽 번호는 1-3,5처럼 적습니다.')
            first = int(match[1])
            last = first if '-' not in part else int(match[2] or total)
            if not 1 <= first <= total or not 1 <= last <= total:
                raise OfficeError('invalid_operation', f'{total}쪽까지 있는 PDF입니다.')
            chosen += range(first, last + 1) if first <= last else range(first, last - 1, -1)
        if len(chosen) + len(writer.pages) > 2000:
            raise OfficeError('document_too_large')
        for number in chosen:
            page = writer.add_page(reader.pages[number - 1])
            if rotate:
                page.rotate(rotate)
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue(), len(writer.pages)


# ---------------------------------------------------------------- by extension

READERS = {'.docx': read_docx, '.hwpx': read_hwpx, '.xlsx': read_xlsx, '.pptx': read_pptx,
           '.csv': read_csv, '.txt': read_text, '.md': read_text, '.pdf': read_pdf}
EDITORS = {'.docx': edit_docx, '.hwpx': edit_hwpx, '.xlsx': edit_xlsx, '.pptx': edit_pptx,
           '.csv': edit_csv, '.txt': edit_text, '.md': edit_text}
BUILDERS = {'.docx': build_docx, '.hwpx': build_hwpx, '.xlsx': build_xlsx, '.pptx': build_pptx, '.csv': build_csv}
PACKED = ('.docx', '.hwpx', '.xlsx', '.pptx')


def _guarded(call, *arguments, code='document_unreadable'):
    try:
        return call(*arguments)
    except OfficeError:
        raise
    except ImportError:
        raise
    except Exception as error:
        if type(error).__name__ == 'DocumentError':
            raise
        logging.getLogger('ina').warning('Document step %s failed (%s)', call.__name__, type(error).__name__)
        raise OfficeError(code) from None


def build(suffix, *arguments):
    return _guarded(BUILDERS[suffix], *arguments, code='edit_failed')


def read(suffix, payload):
    """Every line of the document, each led by the number edit operations use."""
    if suffix in PACKED:
        _check_zip(payload, suffix)
    return _guarded(READERS[suffix], payload)


def edit(suffix, payload, operations):
    """(new bytes, what was done). All operations apply, or none."""
    if suffix in PACKED:
        _check_zip(payload, suffix)
    for operation in operations:
        if not isinstance(operation, dict) or not isinstance(operation.get('action'), str):
            raise OfficeError('invalid_operation')
        if operation['action'] == 'replace_text' and (not isinstance(operation.get('find'), str) or not operation['find']):
            raise OfficeError('invalid_operation', '찾을 글이 필요합니다.')
        if 'text' in operation and not isinstance(operation['text'], str):
            raise OfficeError('invalid_operation')
        if operation['action'] in ('replace_text', 'append', 'insert_before', 'set_paragraph', 'set_table_cell', 'set_shape_text',
                                   'set_notes', 'rename_sheet') and 'text' not in operation:
            raise OfficeError('invalid_operation', '넣을 글(text)이 필요합니다.')
    return _guarded(EDITORS[suffix], payload, operations, code='edit_failed')


def part(lines, start=0):
    """One bounded piece of a long document and where the next one begins."""
    taken, size, index = [], 0, start
    while index < len(lines):
        line = lines[index] if len(lines[index]) <= LINE_CHARS else lines[index][:LINE_CHARS] + ' …(줄임)'
        if taken and size + len(line) > PART_CHARS:
            break
        taken.append(line)
        size += len(line) + 1
        index += 1
    return '\n'.join(taken), (index if index < len(lines) else None)
