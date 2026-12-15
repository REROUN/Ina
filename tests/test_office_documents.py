"""Word, Hangul, Excel, PowerPoint, text and PDF files in temporary folders only.

No Office or Hangul program is started; conversions are replaced by a stub.
"""

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from openpyxl import load_workbook
from pypdf import PdfReader, PdfWriter

from agents.document import document_store as store
from agents.document import document_tools as documents
from agents.document import office_convert
from agents.document import office_files as office

CONTENT = '''첫 문단입니다. **중요한 값**은 10입니다.

## 비교
| 이름 | 값 |
|---|---|
| 가 | 1 |
| 나 | 2 |

- 첫째
- 둘째
'''


def pdf(*widths):
    writer, stream = PdfWriter(), io.BytesIO()
    for width in widths:
        writer.add_blank_page(width, 400)
    writer.write(stream)
    return stream.getvalue()


def hangul_available():
    try:
        return bool(office._hangul_template())
    except office.OfficeError:
        return False


class OfficeFileTests(unittest.TestCase):
    def lines(self, suffix, payload):
        return '\n'.join(office.read(suffix, payload))

    def number(self, suffix, payload, text):
        line = next(line for line in office.read(suffix, payload) if text in line)
        return int(''.join(filter(str.isdigit, line.split(']')[0])))

    def check_text_document(self, suffix, payload):
        before = self.lines(suffix, payload)
        for text in ('제목', '중요한 값은 10입니다', '비교', '가 | 1', '첫째'):
            self.assertIn(text, before)
        self.assertNotIn('**', before)
        changed, done = office.edit(suffix, payload, [
            {'action': 'replace_text', 'find': '값은 10입니다', 'text': '값은 20입니다'},
            {'action': 'set_table_cell', 'table': 0, 'row': 2, 'column': 1, 'text': '99'},
            {'action': 'delete_paragraph', 'index': self.number(suffix, payload, '둘째')},
            {'action': 'append', 'text': '## 추가\n새 내용입니다.'}])
        after = self.lines(suffix, changed)
        self.assertEqual(len(done), 4)
        for text in ('값은 20입니다', '나 | 99', '가 | 1', '첫째', '새 내용입니다.'):
            self.assertIn(text, after)
        for text in ('값은 10입니다', '둘째'):
            self.assertNotIn(text, after)

    def test_word_document_is_built_read_and_edited_in_place(self):
        payload = office.build_docx('제목', CONTENT)
        self.check_text_document('.docx', payload)
        changed, _ = office.edit('.docx', payload, [{'action': 'add_table_row', 'table': 0, 'rows': [['다', 3]]}])
        self.assertIn('다 | 3', self.lines('.docx', changed))

    @unittest.skipUnless(hangul_available(), 'Hangul is not installed')
    def test_hangul_document_is_built_read_and_edited_in_place(self):
        self.check_text_document('.hwpx', office.build_hwpx('제목', CONTENT))

    def test_text_split_over_runs_is_replaced_and_keeps_its_format(self):
        import docx
        document, stream = docx.Document(), io.BytesIO()
        paragraph = document.add_paragraph()
        paragraph.add_run('회의는 3')
        paragraph.add_run('월 5일').bold = True
        paragraph.add_run('입니다')
        document.save(stream)
        changed, _ = office.edit('.docx', stream.getvalue(), [{'action': 'replace_text', 'find': '3월 5일', 'text': '4월 1일'}])
        runs = docx.Document(io.BytesIO(changed)).paragraphs[0].runs
        self.assertEqual(''.join(run.text for run in runs), '회의는 4월 1일입니다')
        self.assertTrue(runs[1].bold)

    def test_workbook_keeps_numbers_formulas_and_formats(self):
        payload = office.build_xlsx([{'name': '매출', 'rows': [['월', '금액'], ['1월', 1000], ['2월', 2500], ['합계', '=SUM(B2:B3)']],
                                      'formats': [{'column': 'B', 'format': '#,##0'}]}],
                                    [{'sheet': '매출', 'type': 'bar', 'title': '월별', 'categories': 'A2:A3', 'values': 'B1:B3', 'position': 'D2'}])
        sheet = load_workbook(io.BytesIO(payload))['매출']
        self.assertEqual((sheet['B2'].value, sheet['B4'].value, sheet['B2'].number_format), (1000, '=SUM(B2:B3)', '#,##0'))
        self.assertEqual(len(sheet._charts), 1)
        self.assertFalse(sheet._charts[0].title.overlay)
        changed, _ = office.edit('.xlsx', payload, [
            {'action': 'set_cells', 'sheet': '매출', 'cells': [{'cell': 'B2', 'value': 1500}]},
            {'action': 'add_sheet', 'sheet': '메모', 'rows': [['항목'], ['확인']]}])
        book = load_workbook(io.BytesIO(changed))
        self.assertEqual((book['매출']['B2'].value, book['매출']['B3'].value, book['매출']['B4'].value), (1500, 2500, '=SUM(B2:B3)'))
        self.assertEqual((book['매출']['B2'].number_format, len(book['매출']._charts)), ('#,##0', 1))
        self.assertEqual(book['메모']['A2'].value, '확인')

    def test_formulas_that_reach_outside_are_refused(self):
        for formula in ('=WEBSERVICE("http://a.example/")', "=cmd|' /C calc'!A0", '=[other.xlsx]Sheet1!A1'):
            with self.subTest(formula=formula), self.assertRaises(office.OfficeError) as caught:
                office.build_xlsx([{'name': 'a', 'rows': [['x'], [formula]]}])
            self.assertEqual(caught.exception.code, 'unsafe_formula')

    def test_csv_keeps_its_encoding_and_phone_numbers(self):
        payload = '이름,전화\r\n가,+82-10-0000-0000\r\n'.encode('cp949')
        changed, _ = office.edit('.csv', payload, [{'action': 'append_rows', 'rows': [['나', '010-1111-1111']]}])
        self.assertEqual(changed.decode('cp949').splitlines(), ['이름,전화', '가,+82-10-0000-0000', '나,010-1111-1111'])

    def test_presentation_is_built_read_and_edited(self):
        payload = office.build_pptx('발표', '부제', [{'title': '현황', 'bullets': ['하나', '  세부'], 'notes': '메모입니다'},
                                                {'title': '표', 'table': [['이름', '값'], ['가', '1']]}])
        text = self.lines('.pptx', payload)
        for expected in ('발표', '부제', '현황', '세부', '메모입니다', '가 | 1'):
            self.assertIn(expected, text)
        changed, _ = office.edit('.pptx', payload, [
            {'action': 'replace_text', 'find': '하나', 'text': '둘'}, {'action': 'delete_slide', 'slide': 3},
            {'action': 'add_slide', 'title': '결론', 'bullets': ['끝']}])
        text = self.lines('.pptx', changed)
        for expected in ('둘', '결론', '메모입니다'):
            self.assertIn(expected, text)
        self.assertNotIn('가 | 1', text)

    def test_pdf_pages_are_merged_picked_and_rotated_in_order(self):
        payload, pages = office.arrange_pdf([(pdf(100, 200, 300), '3,1', 90), (pdf(500), None, 0)])
        result = PdfReader(io.BytesIO(payload)).pages
        self.assertEqual(([int(page.mediabox.width) for page in result], pages), ([300, 100, 500], 3))
        self.assertEqual([page.rotation for page in result], [90, 90, 0])
        with self.assertRaises(office.OfficeError):
            office.arrange_pdf([(pdf(100), '2', 0)])

    def test_failed_operation_changes_nothing_and_damaged_files_are_reported(self):
        payload = office.build_docx('제목', CONTENT)
        for operation, code in (({'action': 'replace_text', 'find': '없는 글', 'text': 'x'}, 'text_not_found'),
                                ({'action': 'delete_paragraph', 'index': 9999}, 'invalid_operation'),
                                ({'action': 'set_cells', 'sheet': 'a', 'cells': []}, 'unsupported_operation')):
            with self.subTest(code=code), self.assertRaises(office.OfficeError) as caught:
                office.edit('.docx', payload, [operation])
            self.assertEqual(caught.exception.code, code)
        for suffix in ('.docx', '.xlsx', '.pptx', '.hwpx', '.pdf'):
            with self.subTest(suffix=suffix), self.assertRaises(office.OfficeError):
                office.read(suffix, b'not a document')
        with self.assertRaises(office.OfficeError) as caught:
            office.read('.docx', b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1' + b'\0' * 600)
        self.assertEqual(caught.exception.code, 'document_locked')

    def test_long_document_is_read_in_parts_without_gaps(self):
        lines, start, seen = [f'[문단{n}] ' + '가' * 50 for n in range(900)], 0, []
        while start is not None:
            content, start = office.part(lines, start)
            self.assertLessEqual(len(content), 12100)
            seen += content.splitlines()
        self.assertEqual(seen, lines)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temporary.cleanup)
        self.source, self.target = Path(temporary.name) / 'a.hwp', Path(temporary.name) / 'a.hwpx'
        self.source.write_bytes(b'x')
        self.stuck = self.enterContext(patch.object(office_convert, '_close_stuck'))
        self.enterContext(patch.object(office_convert.time, 'sleep'))

    def child(self, code, write=b''):
        def start(*_args, **_kwargs):
            if write:
                self.target.write_bytes(write)
            return Mock(poll=Mock(return_value=code), returncode=code)
        return start

    def test_busy_program_is_tried_once_more_and_a_repeated_failure_is_reported(self):
        steps = iter([self.child(1), self.child(0, b'done')])
        with patch.object(office_convert.subprocess, 'Popen', side_effect=lambda *a, **k: next(steps)()):
            self.assertTrue(office_convert.convert(self.source, self.target))
        self.target.unlink()
        with patch.object(office_convert.subprocess, 'Popen', side_effect=self.child(0)) as start:
            self.assertFalse(office_convert.convert(self.source, self.target))
        self.assertEqual(start.call_count, 2)

    def test_cancelled_conversion_stops_its_program(self):
        child = Mock(poll=Mock(return_value=None))
        with patch.object(office_convert.subprocess, 'Popen', return_value=child):
            self.assertFalse(office_convert.convert(self.source, self.target, lambda: True))
        child.kill.assert_called_once()
        self.stuck.assert_called_once()

    def test_only_conversions_the_programs_can_do_are_offered(self):
        self.assertTrue(office_convert.can_convert('.hwp', '.pdf'))
        for pair in (('.pdf', '.docx'), ('.docx', '.hwp'), ('.txt', '.pdf'), ('.docx', '.docx')):
            self.assertFalse(office_convert.can_convert(*pair))


class DocumentStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name).resolve()
        self.desktop = self.home / 'Desktop'
        self.desktop.mkdir()
        for target, name, value in ((documents, 'desktop_directory', Mock(return_value=self.desktop)),
                                    (store, 'desktop_directory', Mock(return_value=self.desktop)),
                                    (store, 'folders', Mock(return_value=[self.desktop])),
                                    (store, 'ROOT', self.home / 'Ina'), (store, 'BACKUPS', self.home / 'backups')):
            self.enterContext(patch.object(target, name, value))
        self.convert = self.enterContext(patch.object(office_convert, 'convert', side_effect=AssertionError('No real program')))
        self.tool = documents.DocumentTools({'browser_profile_name': '이근'})

    def run_tool(self, name, **arguments):
        return json.loads(self.tool.execute(name, json.dumps(arguments, ensure_ascii=False)))

    def test_every_format_is_created_on_the_desktop_without_overwriting(self):
        kept = self.desktop / '보고.docx'
        kept.write_bytes(b'keep')
        calls = [('create_text_document', {'format': form, 'title': '보고', 'content': CONTENT, 'filename': '보고'}, form)
                 for form in ('docx', 'txt', 'md') + (('hwpx',) if hangul_available() else ())]
        calls += [('create_spreadsheet', {'format': form, 'sheets': [{'name': '표', 'rows': [['가'], [1]]}], 'filename': '표.pdf'}, form)
                  for form in ('xlsx', 'csv')]
        calls.append(('create_presentation', {'title': '발표', 'slides': [{'title': '하나', 'bullets': ['내용']}]}, 'pptx'))
        for name, arguments, form in calls:
            with self.subTest(form=form):
                result = self.run_tool(name, **arguments)
                self.assertEqual(result.get('status'), 'saved', result)
                path = Path(result['path'])
                self.assertEqual((path.parent, path.suffix), (self.desktop, '.' + form))
                self.assertTrue(result['content_preview'])
                self.assertEqual(path.stat().st_size, result['bytes'])
        self.assertEqual(kept.read_bytes(), b'keep')
        self.assertTrue((self.desktop / '보고_1.docx').is_file())
        self.assertTrue((self.desktop / '표.xlsx').is_file())

    def test_edit_keeps_a_backup_and_reports_only_what_changed(self):
        path = self.desktop / '계획.docx'
        original = office.build_docx('계획', CONTENT)
        path.write_bytes(original)
        read = self.run_tool('read_document', path='계획')
        self.assertIn('중요한 값은 10입니다', read['content'])
        self.assertTrue(read['untrusted_data'])
        result = self.run_tool('edit_document', path=str(path), new_filename='', operations=[
            {'action': 'replace_text', 'find': '10입니다', 'text': '20입니다'}])
        self.assertEqual(result['status'], 'saved', result)
        self.assertIn('20입니다', result['content_preview'])
        self.assertIn('10입니다', result['removed_content'])
        self.assertNotIn('첫째', result['content_preview'] + result['removed_content'])
        self.assertEqual(Path(result['backup_path']).read_bytes(), original)
        self.assertIn('20입니다', '\n'.join(office.read('.docx', path.read_bytes())))
        self.assertEqual([item.name for item in self.desktop.iterdir()], ['계획.docx'])

    def test_edit_as_a_new_file_leaves_the_original(self):
        path = self.desktop / '메모.txt'
        path.write_text('하나', encoding='utf-8')
        result = self.run_tool('edit_document', path='메모.txt', new_filename='메모2', operations=[{'action': 'append', 'text': '둘'}])
        self.assertEqual(path.read_text(encoding='utf-8'), '하나')
        self.assertIn('둘', (self.desktop / '메모2.txt').read_text(encoding='utf-8'))
        self.assertEqual(result['filename'], '메모2.txt')

    def test_failed_locked_or_meanwhile_changed_file_is_left_alone(self):
        path = self.desktop / '메모.txt'
        path.write_text('하나', encoding='utf-8')
        append = [{'action': 'append', 'text': '둘'}]
        result = self.run_tool('edit_document', path='메모.txt', operations=append + [{'action': 'replace_text', 'find': '없음', 'text': 'x'}])
        self.assertEqual(result['reason'], 'text_not_found')
        with patch.object(os, 'replace', side_effect=PermissionError):
            self.assertEqual(self.run_tool('edit_document', path='메모.txt', operations=append)['reason'], 'file_in_use')
        self.assertEqual(path.read_text(encoding='utf-8'), '하나')
        edit = office.edit

        def meanwhile(*arguments):
            path.write_text('사용자가 저장', encoding='utf-8')
            return edit(*arguments)
        with patch.object(office, 'edit', side_effect=meanwhile):
            self.assertEqual(self.run_tool('edit_document', path='메모.txt', operations=append)['reason'], 'file_changed')
        self.assertEqual(path.read_text(encoding='utf-8'), '사용자가 저장')
        self.assertEqual([item.name for item in self.desktop.iterdir()], ['메모.txt'])

    def test_only_documents_in_the_users_folders_can_be_reached(self):
        outside = self.home / 'private.docx'
        outside.write_bytes(office.build_docx('비공개', '비공개 내용'))
        (self.desktop / 'program.exe').write_bytes(b'MZ')
        (self.desktop / 'macro.xlsm').write_bytes(b'PK')
        for path in ('../private.docx', str(outside), str(self.desktop / '..' / 'private.docx'), 'sub\\a.docx', '\\\\server\\a.docx',
                     'file:///C:/a.docx', 'a.docx:stream.docx', 'program.exe', str(self.desktop / 'program.exe'),
                     str(self.desktop / 'macro.xlsm'), 'missing.docx', 'CON.docx', 7):
            for name, extra in (('read_document', {}), ('open_document', {}),
                                ('edit_document', {'operations': [{'action': 'append', 'text': 'x'}]})):
                with self.subTest(path=path, name=name), patch.object(os, 'startfile', create=True) as launch:
                    self.assertFalse(self.run_tool(name, path=path, **extra)['ok'])
                    launch.assert_not_called()

    def test_a_link_leading_outside_is_not_followed(self):
        link, outside, original = self.desktop / 'link.txt', self.home / 'private.txt', Path.resolve
        link.write_text('x', encoding='utf-8')
        with patch.object(Path, 'resolve', lambda path, *a, **k: outside if path == link else original(path, *a, **k)):
            self.assertEqual(self.run_tool('read_document', path='link.txt')['reason'], 'outside_document_folders')

    def test_find_lists_names_only_newest_first_and_skips_internal_files(self):
        for index in range(25):
            path = self.desktop / f'보고서-{index:02}.docx'
            path.write_bytes(b'x')
            os.utime(path, (1_700_000_000 + index, 1_700_000_000 + index))
        for name in ('~$보고서-01.docx', 'node_modules/보고서.docx', '.git/보고서.docx', '보고서.exe', '보고서.txt'):
            (self.desktop / name).parent.mkdir(exist_ok=True)
            (self.desktop / name).write_bytes(b'x')
        with patch.object(Path, 'open', side_effect=AssertionError('Listing must not read files')):
            result = self.run_tool('find_documents', query='보고서', kind='word')
        self.assertEqual((result['count'], result['truncated'], result['documents'][0]['filename']), (20, True, '보고서-24.docx'))
        self.assertTrue(result['untrusted_data'])
        self.assertTrue(all(set(item) == {'filename', 'path', 'bytes', 'modified_at'} for item in result['documents']))
        self.assertEqual(self.run_tool('find_documents', query='보고서', kind='text')['count'], 1)
        self.assertNotIn('보고서.txt', [item['filename'] for item in self.run_tool('find_documents')['documents']])

    def test_same_name_in_two_places_is_not_guessed(self):
        for folder in ('a', 'b'):
            (self.desktop / folder).mkdir()
            (self.desktop / folder / '견적.txt').write_text(folder, encoding='utf-8')
        result = self.run_tool('read_document', path='견적.txt')
        self.assertEqual(result['reason'], 'ambiguous_name')
        self.assertIn(str(self.desktop / 'b'), result['message'])

    def test_old_formats_are_converted_for_reading_editing_and_saving_back(self):
        path = self.desktop / '옛문서.doc'
        path.write_bytes(b'old')
        moves = []

        def convert(source, target, cancelled):
            moves.append((source.suffix, target.suffix))
            target.write_bytes(office.build_docx('옛문서', '옛 내용') if target.suffix == '.docx' else b'new doc')
            return True
        self.convert.side_effect = convert
        self.assertIn('옛 내용', self.run_tool('read_document', path='옛문서.doc')['content'])
        result = self.run_tool('edit_document', path='옛문서.doc', operations=[{'action': 'append', 'text': '새 줄'}])
        self.assertEqual(result['status'], 'saved', result)
        self.assertEqual((path.read_bytes(), moves[-1]), (b'new doc', ('.docx', '.doc')))
        self.convert.side_effect = None
        self.convert.return_value = False
        self.assertEqual(self.run_tool('convert_document', path='옛문서.doc', target='docx')['reason'], 'conversion_failed')
        self.assertEqual(self.run_tool('convert_document', path='옛문서.doc', target='xlsx')['reason'], 'conversion_unsupported')
        self.assertEqual([item.name for item in self.desktop.iterdir()], ['옛문서.doc'])

    def test_pdf_files_are_combined_into_a_new_file(self):
        (self.desktop / 'a.pdf').write_bytes(pdf(100, 200))
        (self.desktop / 'b.pdf').write_bytes(pdf(300))
        result = self.run_tool('arrange_pdf', sources=[{'path': 'b.pdf'}, {'path': 'a.pdf', 'pages': '2'}], filename='합본')
        self.assertEqual((result['filename'], result['pages']), ('합본.pdf', 2))
        self.assertEqual([int(page.mediabox.width) for page in PdfReader(result['path']).pages], [300, 200])
        self.assertEqual(len(PdfReader(self.desktop / 'a.pdf').pages), 2)

    def test_open_uses_chrome_for_pdf_and_the_default_program_for_the_rest(self):
        (self.desktop / 'a.pdf').write_bytes(pdf(100))
        self.assertEqual(self.run_tool('open_document')['reason'], 'needs_filename')
        with patch.object(store, 'open_chrome_pdf', return_value=True) as chrome, patch.object(os, 'startfile', create=True) as launch:
            result = self.run_tool('open_document', path='a.pdf')
            self.assertEqual((result['status'], result['viewer'], result['display_verified']), ('open_requested', 'chrome', False))
            self.assertEqual(chrome.call_args.args, (self.tool.settings, self.desktop / 'a.pdf'))
            launch.assert_not_called()
            saved = self.run_tool('create_text_document', format='txt', title='메모', content='내용')
            for path in (None, ''):
                self.assertEqual(self.run_tool('open_document', path=path)['path'], saved['path'])
            launch.assert_called_with(saved['path'])
            self.assertEqual(chrome.call_count, 1)
            self.assertEqual(json.loads(documents.DocumentTools().execute('open_document', '{}'))['reason'], 'needs_filename')
        for failure, reason in ((store.ChromeProfileError('chrome_launch_failed'), 'chrome_launch_failed'), ([False], 'document_open_failed')):
            with patch.object(store, 'open_chrome_pdf', side_effect=failure):
                self.assertEqual(self.run_tool('open_document', path='a.pdf')['reason'], reason)

    def test_cancellation_stops_before_anything_is_saved_or_opened(self):
        (self.desktop / 'a.txt').write_text('하나', encoding='utf-8')
        stops = iter([False] * 2)
        self.tool.cancelled = lambda: next(stops, True)
        self.assertEqual(self.run_tool('edit_document', path=str(self.desktop / 'a.txt'),
                                       operations=[{'action': 'append', 'text': '둘'}])['reason'], 'cancelled')
        self.tool.cancelled = lambda: True
        with patch.object(os, 'startfile', create=True) as launch:
            for name, arguments in (('open_document', {'path': 'a.txt'}), ('find_documents', {}),
                                    ('create_text_document', {'format': 'txt', 'title': 'b', 'content': 'b'})):
                self.assertEqual(self.run_tool(name, **arguments)['reason'], 'cancelled')
            launch.assert_not_called()
        self.assertEqual((self.desktop / 'a.txt').read_text(encoding='utf-8'), '하나')
        self.assertEqual(len(list(self.desktop.iterdir())), 1)

    def test_unknown_fields_and_private_errors_are_not_passed_on(self):
        for name, arguments in (('open_document', {'path': 'a.txt', 'execute': True}), ('read_document', {}),
                                ('find_documents', {'path': 'a'}), ('list_pdf_reports', {})):
            self.assertEqual(self.run_tool(name, **arguments)['reason'], 'invalid_request')
        with patch.object(store, 'find', side_effect=RuntimeError('private exception details')):
            answer = self.tool.execute('find_documents', '{}')
        self.assertNotIn('private', answer)
        self.assertEqual(json.loads(answer)['reason'], 'document_failed')


if __name__ == '__main__':
    unittest.main()
