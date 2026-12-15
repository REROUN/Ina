"""Edits must never lose, misplace or silently change what they were not asked to touch."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from agents.document import document_store as store
from agents.document import document_tools as documents
from agents.document import office_convert
from agents.document import office_files as office


def saved(document):
    stream = io.BytesIO()
    document.save(stream)
    return stream.getvalue()


def text_of(suffix, payload):
    return '\n'.join(office.read(suffix, payload))


class Case(unittest.TestCase):
    def refused(self, suffix, payload, operations, code):
        with self.assertRaises(office.OfficeError) as caught:
            office.edit(suffix, payload, operations)
        self.assertEqual(caught.exception.code, code, caught.exception.detail)


class WordTests(Case):
    def document(self, *texts):
        import docx
        document = docx.Document()
        for text in texts:
            document.add_paragraph(text)
        return document

    def test_row_added_below_merged_cells_leaves_them_alone(self):
        document = self.document()
        table = document.add_table(rows=3, cols=2)
        table.cell(1, 0).merge(table.cell(2, 0)).text = '부서'
        table.cell(1, 1).text, table.cell(2, 1).text = '가', '나'
        payload = saved(document)
        changed, _ = office.edit('.docx', payload, [{'action': 'add_table_row', 'table': 0, 'rows': [['새 부서', '다']]}])
        text = text_of('.docx', changed)
        self.assertIn('행1] 부서 | 가', text)
        self.assertIn('행3] 새 부서 | 다', text)
        self.refused('.docx', payload, [{'action': 'add_table_row', 'table': 0, 'rows': [['1', '2', '3']]}], 'invalid_operation')

    def test_text_is_not_put_before_a_paragraph_deleted_in_the_same_request(self):
        payload = saved(self.document('하나', '둘', '셋'))
        for action in ('insert_before', 'set_paragraph'):
            with self.subTest(action=action):
                self.refused('.docx', payload, [{'action': 'delete_paragraph', 'index': 1},
                                                {'action': action, 'index': 1, 'text': '새 글'}], 'invalid_operation')
        changed, _ = office.edit('.docx', payload, [{'action': 'insert_before', 'index': 1, 'text': '새 글'},
                                                    {'action': 'delete_paragraph', 'index': 1}])
        self.assertIn('새 글', text_of('.docx', changed))

    def test_paragraph_that_holds_the_page_setup_is_kept(self):
        from docx.enum.section import WD_ORIENT
        document = self.document('앞')
        document.add_section().orientation = WD_ORIENT.LANDSCAPE
        document.add_paragraph('뒤')
        index = next(n for n, p in enumerate(document.paragraphs) if p._p.pPr is not None and p._p.pPr.sectPr is not None)
        self.refused('.docx', saved(document), [{'action': 'delete_paragraph', 'index': index}], 'invalid_operation')

    def test_heading_alone_can_be_added(self):
        changed, _ = office.edit('.docx', saved(self.document('본문')), [{'action': 'append', 'text': '## 다음 단계'}])
        self.assertIn('다음 단계', text_of('.docx', changed))

    def test_new_text_keeps_the_main_look_and_its_line_breaks(self):
        import docx
        document = self.document()
        paragraph = document.add_paragraph()
        paragraph.add_run('주의').bold = True
        paragraph.add_run(': 여기부터는 보통 글씨로 된 긴 설명입니다.\t탭')
        changed, _ = office.edit('.docx', saved(document), [{'action': 'set_paragraph', 'index': 0, 'text': '첫 줄\n둘째 줄'}])
        result = docx.Document(io.BytesIO(changed)).paragraphs[0]
        self.assertEqual(result.text, '첫 줄\n둘째 줄')
        self.assertFalse(any(run.bold for run in result.runs if run.text))

    def test_tracked_and_unnumbered_text_is_read(self):
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls
        document = self.document('처음')
        document.paragraphs[0]._p.append(parse_xml(f'<w:ins {nsdecls("w")} w:id="1" w:author="a"><w:r><w:t> 삽입됨</w:t></w:r></w:ins>'))
        document.element.body.insert(1, parse_xml(
            f'<w:sdt {nsdecls("w")}><w:sdtContent><w:p><w:r><w:t>양식 칸</w:t></w:r></w:p></w:sdtContent></w:sdt>'))
        section = document.sections[0]
        section.different_first_page_header_footer = True
        section.first_page_header.paragraphs[0].text = '표지 머리글'
        text = text_of('.docx', saved(document))
        for expected in ('처음 삽입됨', '[그 밖의 글] 양식 칸', '[첫 쪽 머리글] 표지 머리글'):
            self.assertIn(expected, text)


class WorkbookTests(Case):
    def book(self, rows=(('이름', '값'), ('가', 1), ('나', 2))):
        from openpyxl import Workbook
        book = Workbook()
        book.active.title = '표'
        for row in rows:
            book.active.append(list(row))
        return book

    def load(self, payload):
        from openpyxl import load_workbook
        return load_workbook(io.BytesIO(payload), rich_text=True)

    def test_rows_are_appended_in_the_look_of_the_last_one_and_join_the_table(self):
        from openpyxl.styles import Font, PatternFill
        from openpyxl.worksheet.table import Table
        book = self.book()
        for cell in book.active[3]:
            cell.font, cell.fill = Font(bold=True, color='FF0000'), PatternFill('solid', start_color='EEEEEE')
        book.active.add_table(Table(displayName='목록', ref='A1:B3'))
        changed, _ = office.edit('.xlsx', saved(book), [{'action': 'append_rows', 'rows': [['다', 3], ['라', 4]]}])
        sheet = self.load(changed)['표']
        self.assertEqual([cell.value for cell in sheet[5]], ['라', 4])
        self.assertTrue(sheet['A4'].font.bold)
        self.assertEqual(sheet['B5'].fill.start_color.rgb[-6:], 'EEEEEE')
        self.assertEqual(sheet.tables['목록'].ref, 'A1:B5')

    def test_partly_formatted_text_survives_and_can_be_replaced(self):
        from openpyxl.cell.rich_text import CellRichText, TextBlock
        from openpyxl.cell.text import InlineFont
        book = self.book()
        book.active['A4'] = CellRichText('보통 ', TextBlock(InlineFont(b=True), '굵게'), ' 끝')
        changed, _ = office.edit('.xlsx', saved(book), [{'action': 'set_cells', 'cells': [{'cell': 'B2', 'value': 9}]},
                                                        {'action': 'replace_text', 'find': '통 굵', 'text': '통 아주 굵'}])
        value = self.load(changed)['표']['A4'].value
        self.assertIsInstance(value, CellRichText)
        self.assertEqual(str(value), '보통 아주 굵게 끝')
        self.assertTrue(any(isinstance(part, TextBlock) and part.font.b for part in value))

    def test_what_openpyxl_cannot_carry_is_left_for_excel_also_when_a_sheet_is_deleted(self):
        book = self.book()
        book.create_sheet('지울 것')
        stream = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(saved(book))) as source, zipfile.ZipFile(stream, 'w') as target:
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename == 'xl/worksheets/sheet1.xml':
                    data = data.replace(b'</worksheet>', b'<extLst><ext uri="{CCE6A557-97BC-4b89-ADB6-D9C93CAAB3DF}"/></extLst></worksheet>')
                target.writestr(item, data)
            target.writestr('xl/slicers/slicer1.xml', '<slicers/>')
        for operations in ([{'action': 'delete_sheet', 'sheet': '지울 것'}], [{'action': 'set_cells', 'sheet': '표', 'cells': [{'cell': 'A2', 'value': 1}]}]):
            with self.subTest(operations=operations):
                self.refused('.xlsx', stream.getvalue(), operations, 'needs_program')

    def test_sheet_that_a_chart_name_or_list_uses_is_not_renamed_or_deleted(self):
        from openpyxl.chart import BarChart, Reference
        from openpyxl.workbook.defined_name import DefinedName
        from openpyxl.worksheet.datavalidation import DataValidation
        for kind in ('chart', 'name', 'list'):
            book = self.book()
            other = book.create_sheet('요약')
            if kind == 'chart':
                chart = BarChart()
                chart.add_data(Reference(book['표'], min_col=2, min_row=1, max_row=3), titles_from_data=True)
                other.add_chart(chart, 'A1')
            elif kind == 'name':
                book.defined_names['범위'] = DefinedName('범위', attr_text="'표'!$A$1:$B$3")
            else:
                rule = DataValidation('list', formula1="'표'!$A$2:$A$3")
                rule.add('A1')
                other.add_data_validation(rule)
            for operation in ({'action': 'rename_sheet', 'sheet': '표', 'text': '새 이름'}, {'action': 'delete_sheet', 'sheet': '표'}):
                with self.subTest(kind=kind, action=operation['action']):
                    self.refused('.xlsx', saved(book), [operation], 'needs_program')
        changed, _ = office.edit('.xlsx', saved(self.book()), [{'action': 'rename_sheet', 'sheet': '표', 'text': '새 이름'}])
        self.assertEqual(self.load(changed).sheetnames, ['새 이름'])

    def test_deleted_rows_take_their_height_along_and_missing_ones_are_refused(self):
        book = self.book((('이름',), ('가',), ('나',), ('다',)))
        book.active.row_dimensions[2].height, book.active.row_dimensions[4].height = 50, 80
        book.active.auto_filter.ref = 'A1:A4'
        payload = saved(book)
        changed, _ = office.edit('.xlsx', payload, [{'action': 'delete_rows', 'index': 2}])
        sheet = self.load(changed)['표']
        self.assertEqual([cell.value for cell in sheet['A']], ['이름', '나', '다'])
        self.assertEqual((sheet.row_dimensions[2].height, sheet.row_dimensions[3].height, sheet.auto_filter.ref), (None, 80, 'A1:A3'))
        self.refused('.xlsx', payload, [{'action': 'delete_rows', 'index': 99}], 'invalid_operation')
        other = book.create_sheet('계산')
        other['A1'] = '=1+1'            # has nothing to do with the rows
        office.edit('.xlsx', saved(book), [{'action': 'delete_rows', 'sheet': '표', 'index': 2}])
        other['A1'] = '=COUNTA(표!A2:A4)'
        self.refused('.xlsx', saved(book), [{'action': 'delete_rows', 'sheet': '표', 'index': 2}], 'needs_program')
        del book['계산']
        book.active['A3'].hyperlink = 'https://example.com'
        self.refused('.xlsx', saved(book), [{'action': 'delete_rows', 'index': 2}], 'needs_program')

    def test_formulas_are_judged_outside_quotes_and_newer_ones_are_stored_as_excel_expects(self):
        payload = office.build_xlsx([{'name': 'a', 'rows': [['x'], ['=A1&"|"&B1'], ['=IFS(A1>1,"IFS(",TRUE,"b")'], ['=SUM(표1[@값])']]}])
        sheet = self.load(payload)['a']
        self.assertEqual([sheet[f'A{n}'].value for n in (2, 3, 4)],
                         ['=A1&"|"&B1', '=_xlfn.IFS(A1>1,"IFS(",TRUE,"b")', '=SUM(표1[@값])'])
        self.assertIn('=IFS(', text_of('.xlsx', payload))
        for formula, code in (('=IMAGE("https://a.example/x.png")', 'unsafe_formula'), ("='C:\\a\\[b.csv]s'!A1", 'unsafe_formula'),
                              ('=UNIQUE(A1:A3)', 'invalid_operation')):
            with self.subTest(formula=formula), self.assertRaises(office.OfficeError) as caught:
                office.build_xlsx([{'name': 'a', 'rows': [['x'], [formula]]}])
            self.assertEqual(caught.exception.code, code)

    def test_untouched_formula_rows_are_not_reported_as_changed(self):
        before = ['[시트 표] 범위 A1:B3', '  A1=이름 | B1=값', '  A2=가 | B2==1+1 → 2 | C2=끝', '  A3=나 | B3=5']
        after = ['[시트 표] 범위 A1:B3', '  A1=이름 | B1=값', '  A2=가 | B2==1+1 → (프로그램에서 열면 계산됨) | C2=끝', '  A3=나 | B3=6']
        self.assertEqual(store._difference(before, after), '  A3=나 | B3=6')

    def test_csv_rows_that_were_not_edited_stay_as_they_were(self):
        import csv
        ending = csv.excel.lineterminator
        original = 'a;b\n"x; y";1\n\'q\'; 2\n'
        changed, _ = office.edit('.csv', original.encode(), [{'action': 'append_rows', 'rows': [['z', 3]]}])
        self.assertEqual(changed.decode(), original + 'z;3\n')
        self.assertEqual(csv.excel.lineterminator, ending)


class PresentationTests(Case):
    def test_slide_added_after_a_deletion_does_not_replace_another(self):
        payload = office.build_pptx('표지', '부제', [{'title': name, 'bullets': [name + ' 내용']} for name in ('하나', '둘', '셋')])
        changed, _ = office.edit('.pptx', payload, [{'action': 'delete_slide', 'slide': 2},
                                                    {'action': 'add_slide', 'title': '넷', 'bullets': ['새 내용']}])
        with zipfile.ZipFile(io.BytesIO(changed)) as archive:
            self.assertEqual(len(archive.namelist()), len(set(archive.namelist())))
        text = text_of('.pptx', changed)
        self.assertNotIn('하나', text)
        for expected in ('표지', '둘 내용', '셋 내용', '새 내용'):
            self.assertIn(expected, text)
        self.refused('.pptx', payload, [{'action': 'delete_slide', 'slide': 2},
                                        {'action': 'add_slide', 'slide': 2, 'title': '넷', 'bullets': ['x']}], 'invalid_operation')


class HangulTests(Case):
    def payload(self):
        """A minimal section: tabs, line breaks and highlights live inside hp:t."""
        stream = io.BytesIO()
        body = ('<?xml version="1.0"?><hs:sec xmlns:hs="http://www.hancom.co.kr/hwpml/2011/section" xmlns:hp="%s">'
                '<hp:p id="1"><hp:run><hp:secPr/></hp:run></hp:p>'
                '<hp:p id="2"><hp:run><hp:t>이름<hp:tab/>홍길동<hp:lineBreak/>서울</hp:t></hp:run></hp:p>'
                '<hp:p id="3"><hp:run><hp:tbl><hp:tr><hp:tc><hp:subList><hp:p id="4"><hp:run><hp:t>칸</hp:t></hp:run></hp:p>'
                '</hp:subList></hp:tc></hp:tr></hp:tbl></hp:run></hp:p></hs:sec>' % office.HP.strip('{}'))
        with zipfile.ZipFile(stream, 'w') as archive:
            archive.writestr('mimetype', 'application/hwp+zip')
            archive.writestr('Contents/section0.xml', body)
        return stream.getvalue()

    def test_text_after_tabs_and_line_breaks_is_read_and_replaced(self):
        self.assertIn('이름\t홍길동 / 서울', text_of('.hwpx', self.payload()))
        changed, _ = office.edit('.hwpx', self.payload(), [{'action': 'replace_text', 'find': '홍길동', 'text': '김하나'}])
        self.assertIn('이름\t김하나 / 서울', text_of('.hwpx', changed))
        changed, _ = office.edit('.hwpx', self.payload(), [{'action': 'set_paragraph', 'index': 1, 'text': '위\n아래'}])
        text = text_of('.hwpx', changed)
        self.assertIn('위 / 아래', text)
        self.assertNotIn('서울', text)

    def test_paragraph_holding_a_table_is_not_deleted(self):
        self.refused('.hwpx', self.payload(), [{'action': 'delete_paragraph', 'index': 2}], 'needs_program')


class ToolTests(Case):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temporary.cleanup)
        self.desktop = Path(temporary.name).resolve() / 'Desktop'
        self.desktop.mkdir()
        for target, name, value in ((store, 'desktop_directory', Mock(return_value=self.desktop)),
                                    (documents, 'desktop_directory', Mock(return_value=self.desktop)),
                                    (store, 'folders', Mock(return_value=[self.desktop])),
                                    (store, 'ROOT', self.desktop.parent / 'Ina'), (store, 'BACKUPS', self.desktop.parent / 'backups')):
            self.enterContext(patch.object(target, name, value))
        self.convert = self.enterContext(patch.object(office_convert, 'convert', side_effect=AssertionError('No real program')))

    def run_tool(self, name, **arguments):
        return json.loads(documents.DocumentTools().execute(name, json.dumps(arguments, ensure_ascii=False)))

    def test_old_file_with_macros_is_left_alone(self):
        path = self.desktop / '장부.xls'
        path.write_bytes(b'\xd0\xcf\x11\xe0' + '_VBA_PROJECT'.encode('utf-16-le'))
        result = self.run_tool('edit_document', path='장부.xls', operations=[{'action': 'append_rows', 'rows': [['x']]}])
        self.assertEqual(result['reason'], 'needs_program')
        self.convert.assert_not_called()

    def test_read_only_file_is_not_called_open_elsewhere(self):
        path = self.desktop / '메모.txt'
        path.write_text('하나', encoding='utf-8')
        path.chmod(0o444)
        try:
            result = self.run_tool('edit_document', path='메모.txt', operations=[{'action': 'append', 'text': '둘'}])
            self.assertEqual(result['reason'], 'file_read_only')
            self.assertIn('new_filename', result['message'])
        finally:
            path.chmod(0o666)

    def test_null_fields_of_an_operation_are_ignored(self):
        path = self.desktop / '메모.txt'
        path.write_text('하나', encoding='utf-8')
        result = self.run_tool('edit_document', path='메모.txt', operations=[{'action': 'append', 'text': '둘', 'index': None, 'find': None}])
        self.assertEqual(result['status'], 'saved', result)

    def test_next_part_of_an_old_document_is_not_converted_again(self):
        path = self.desktop / '긴 글.doc'
        path.write_bytes(b'old')

        def convert(_source, target, _cancelled):
            target.write_bytes(b'new')
            return True
        self.convert.side_effect = convert
        with patch.object(office, 'read', return_value=['가' * 2000] * 20):
            first = self.run_tool('read_document', path='긴 글.doc')
            second = self.run_tool('read_document', path='긴 글.doc', start=first['next_start'])
            self.assertEqual((second['ok'], self.convert.call_count), (True, 1))
            path.write_bytes(b'changed')
            self.run_tool('read_document', path='긴 글.doc', start=first['next_start'])
        self.assertEqual(self.convert.call_count, 2)

    def test_full_width_names_can_be_converted(self):
        (self.desktop / '회의록：1차？.docx').write_bytes(b'x')

        def convert(_source, target, _cancelled):
            target.write_bytes(office.build_docx('제목', '내용'))
            return True
        self.convert.side_effect = convert
        with patch.object(office, 'read', return_value=['내용']):
            result = self.run_tool('convert_document', path='회의록：1차？.docx', target='doc')
        self.assertEqual((result.get('status'), result.get('filename')), ('saved', '회의록_1차_.doc'), result)

    def test_internal_fault_is_not_reported_as_a_damaged_file(self):
        (self.desktop / 'a.docx').write_bytes(office.build_docx('제목', '내용'))
        with patch.dict(office.EDITORS, {'.docx': Mock(side_effect=RecursionError, __name__='edit')}):
            result = self.run_tool('edit_document', path='a.docx', operations=[{'action': 'append', 'text': 'x'}])
        self.assertEqual(result['reason'], 'edit_failed')

    def test_every_reason_is_explained(self):
        for name, arguments in (('read_document', {}), ('read_document', {'path': '..\\a.docx'}),
                                ('create_text_document', {'format': 'txt', 'title': 'a' * 200, 'content': 'b'}),
                                ('create_text_document', {'format': 'txt', 'title': 'a', 'content': 'b', 'filename': 'a?b'}),
                                ('create_spreadsheet', {'format': 'csv', 'sheets': [{'name': 'a', 'rows': [[1]]}], 'charts': [{}]}),
                                ('find_documents', {'kind': 'movie'})):
            with self.subTest(name=name, arguments=arguments):
                result = self.run_tool(name, **arguments)
                self.assertFalse(result['ok'])
                self.assertNotIn('원인 코드를', result['message'])


if __name__ == '__main__':
    unittest.main()
