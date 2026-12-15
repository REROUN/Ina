"""PDF creation checks using temporary destinations, never the real Desktop."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfReader

from agents.document import document_tools as documents


class DocumentToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload, cls.page_count = documents._pdf_bytes(
            '한글 PDF 검증', '# 요약\n안녕하세요. 날씨와 일정 보고서입니다.\n中文 日本語 English', lambda: False)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.desktop = Path(self.temporary.name)
        self.desktop_lookup = self.enterContext(patch.object(documents, 'desktop_directory', return_value=self.desktop))

    def cached_pdf(self):
        return patch.object(documents, '_pdf_bytes', return_value=(self.payload, self.page_count))

    def test_real_korean_pdf_reopens_with_text_and_embedded_regular_and_bold_fonts(self):
        result = documents.save_pdf_report('한글 PDF 검증', '# 요약\n안녕하세요. 날씨와 일정 보고서입니다.', '한글 보고서')
        destination = Path(result['path'])
        self.assertEqual(destination.parent, self.desktop)
        self.assertEqual(destination.name, '한글 보고서.pdf')
        self.assertTrue(result['ok'])
        with destination.open('rb') as stream:
            reader = PdfReader(stream, strict=True)
            text = '\n'.join(page.extract_text() for page in reader.pages)
            self.assertIn('한글 PDF 검증', text)
            self.assertIn('안녕하세요. 날씨와 일정 보고서입니다.', text)
            fonts = [reference.get_object() for page in reader.pages
                     for reference in page['/Resources']['/Font'].values()]
            embedded = [font for font in fonts if '/FontDescriptor' in font
                        and '/FontFile2' in font['/FontDescriptor']]
            self.assertGreaterEqual(len(embedded), 2)
            self.assertTrue(all(font['/FontDescriptor']['/FontFile2'].get_data() for font in embedded))
            self.assertEqual(result['pages'], len(reader.pages))
        self.assertEqual(result['bytes'], destination.stat().st_size)
        saved_text = '\n\n'.join(page.extract_text() for page in PdfReader(result['path']).pages)
        self.assertEqual(result['content_preview'], saved_text[:6000])
        self.assertFalse(result['content_truncated'])
        self.assertEqual(result['validation'], {'saved_bytes_verified': True, 'pdf_reopened': True, 'text_extracted': True})

    def test_existing_files_are_never_overwritten_and_collision_uses_suffix(self):
        original = self.desktop / '보고서.pdf'
        second = self.desktop / '보고서_1.pdf'
        original.write_bytes(b'existing original')
        second.write_bytes(b'existing second')
        with self.cached_pdf():
            result = documents.save_pdf_report('보고서', '내용', '보고서.pdf')
        self.assertEqual(result['filename'], '보고서_2.pdf')
        self.assertEqual(original.read_bytes(), b'existing original')
        self.assertEqual(second.read_bytes(), b'existing second')
        self.assertEqual((self.desktop / '보고서_2.pdf').read_bytes(), self.payload)

    def test_invalid_filenames_cannot_traverse_or_use_windows_reserved_names(self):
        names = ('../outside.pdf', '..\\outside.pdf', 'C:\\private.pdf', '\\server\\share\\file.pdf',
                 'report.pdf:stream', 'report/other', 'CON.pdf', 'nul', 'LPT9.txt', 'COM¹',
                 '.env', '.', 'report.pdf ', 'report.', 'report\x00.pdf', 'ｆｏｏ／bar.pdf', '', 5)
        with patch.object(documents, '_pdf_bytes') as create:
            for filename in names:
                with self.subTest(filename=filename), self.assertRaises(documents.DocumentError) as caught:
                    documents.save_pdf_report('제목', '내용', filename)
                self.assertEqual(caught.exception.code, 'invalid_filename')
            create.assert_not_called()
        self.desktop_lookup.assert_not_called()
        self.assertEqual(list(self.desktop.iterdir()), [])

    def test_empty_oversized_and_control_character_content_is_rejected_before_creation(self):
        for title, content in (('', '내용'), ('제목', ''), ('   ', '내용'), ('제목', ' \t\n'),
                               ('a'*161, '내용'), ('제목', 'a'*35001), (' '*161+'제목', '내용'),
                               ('제목', ' '*35001+'내용'), ('제\x00목', '내용'), ('제목', 'x\x01y'),
                               (None, '내용'), ('제목', ['내용'])):
            with self.subTest(title=str(title)[:15], content=str(content)[:15]):
                with self.assertRaises(documents.DocumentError) as caught:
                    documents.save_pdf_report(title, content)
                self.assertEqual(caught.exception.code, 'invalid_report')
        self.desktop_lookup.assert_not_called()

    def test_cancel_before_or_after_generation_writes_nothing(self):
        with patch.object(documents, '_pdf_bytes') as create:
            with self.assertRaises(documents.DocumentError) as caught:
                documents.save_pdf_report('제목', '내용', cancelled=lambda: True)
            self.assertEqual(caught.exception.code, 'cancelled')
            create.assert_not_called()
        cancelled = [False]
        def rendered(*args):
            cancelled[0] = True
            return self.payload, self.page_count
        with patch.object(documents, '_pdf_bytes', side_effect=rendered):
            with self.assertRaises(documents.DocumentError) as caught:
                documents.save_pdf_report('제목', '내용', cancelled=lambda: cancelled[0])
            self.assertEqual(caught.exception.code, 'cancelled')
        self.assertEqual(list(self.desktop.iterdir()), [])

    def test_failed_save_removes_only_its_own_new_file(self):
        original = self.desktop / 'report.pdf'
        original.write_bytes(b'keep original')
        with self.cached_pdf(), patch.object(documents.os, 'fsync', side_effect=OSError('synthetic write failure')):
            with self.assertRaises(OSError):
                documents.save_pdf_report('제목', '내용', 'report.pdf')
        self.assertEqual(list(self.desktop.iterdir()), [original])
        self.assertEqual(original.read_bytes(), b'keep original')

    def test_cancellation_during_write_rolls_back_only_the_new_pdf(self):
        original = self.desktop / 'report.pdf'
        original.write_bytes(b'keep original')
        cancelled = [False]

        def interrupted_flush(fd):
            self.assertTrue((self.desktop / 'report_1.pdf').exists())
            cancelled[0] = True

        with self.cached_pdf(), patch.object(documents.os, 'fsync', side_effect=interrupted_flush):
            with self.assertRaises(documents.DocumentError) as caught:
                documents.save_pdf_report('제목', '내용', 'report.pdf', cancelled=lambda: cancelled[0])
        self.assertEqual(caught.exception.code, 'cancelled')
        self.assertEqual(list(self.desktop.iterdir()), [original])
        self.assertEqual(original.read_bytes(), b'keep original')

    def test_mismatched_saved_bytes_fail_and_remove_new_file(self):
        with self.cached_pdf(), patch.object(Path, 'read_bytes', return_value=b'corrupted'):
            with self.assertRaises(documents.DocumentError) as caught:
                documents.save_pdf_report('제목', '내용', 'bad.pdf')
            self.assertEqual(caught.exception.code, 'save_verification_failed')
        self.assertEqual(list(self.desktop.iterdir()), [])

    def test_reportlab_markup_is_literal_text_and_cannot_load_local_image(self):
        content = '<img src="file:///private.png"/>\n<b>안녕하세요</b> & <script>text</script>'
        with patch('reportlab.lib.utils.ImageReader', side_effect=AssertionError('No external image')):
            result = documents.save_pdf_report('일반 텍스트', content, 'literal.pdf')
        text = PdfReader(result['path']).pages[0].extract_text()
        self.assertIn('<img src="file:///private.png"/>', text)
        self.assertIn('<b>안녕하세요</b>', text)

    def test_rich_korean_fixture_preserves_structure_text_and_visible_source_url(self):
        source = (Path(__file__).parent / 'fixtures' / 'report_layout_ko.txt').read_text(encoding='utf-8')
        result = documents.save_pdf_report('Ina 한글 보고서 형식 검증', source, 'rich-korean.pdf')
        reader = PdfReader(result['path'], strict=True)
        text = '\n'.join(page.extract_text() for page in reader.pages)
        for phrase in ('검증 목적', '검증 항목', '2026-11-28', '12.5', 'A & B', 'result.status',
                       '<b>태그</b>', '확인하지 않은 정보', '상태: 검증용 예시',
                       'https://example.com/research?lang=ko&part=1'):
            self.assertIn(phrase, text)
        self.assertNotIn('**', text)
        self.assertNotIn('| :---', text)
        self.assertNotIn('```', text)
        uris = [str(annotation.get_object().get('/A', {}).get('/URI', ''))
                for page in reader.pages for annotation in page.get('/Annots', [])]
        self.assertEqual(set(uris), {'https://example.com/research?lang=ko&part=1'})
        blocks = documents._report_blocks(source)
        self.assertTrue({'heading', 'paragraph', 'table', 'list', 'code'} <= {block[0] for block in blocks})
        self.assertEqual([block[2] for block in blocks if block[0] == 'list' and block[2][0].isdigit()], ['1.', '2.', '3.'])
        self.assertTrue(any(block[0] == 'list' and block[1] > 0 for block in blocks))

    def test_boxes_verdict_words_and_small_notes_are_parsed_and_rendered(self):
        source = '''확인한 날: 2026년 12월 15일.

> [!ACTION] 지금 할 일
> 1. **12월 18일까지** 날짜를 정합니다.
> 2. 예매합니다.

| 방법 | 판정 |
|---|---|
| 열차 | {+추천+} |
| 버스 | {~조건부~} |
| 항공 | {-비추천-} |

*요금은 날짜에 따라 달라집니다.*

# 열차

> [!RESULT] 결론: 추천
> 가장 빠릅니다.

> [!주의] 환불
> 수수료를 확인하세요.

> 그냥 인용한 문장입니다.
'''
        blocks = documents._report_blocks(source)
        self.assertEqual([block[0] for block in blocks],
                         ['paragraph', 'callout', 'table', 'note', 'heading', 'callout', 'callout', 'callout'])
        self.assertEqual(blocks[1][1:3], ('action', '지금 할 일'))
        self.assertEqual([child[0] for child in blocks[1][3]], ['list', 'list'])
        self.assertEqual(blocks[3], ('note', '요금은 날짜에 따라 달라집니다.'))
        self.assertEqual([block[1] for block in blocks if block[0] == 'callout'], ['action', 'result', 'warning', 'note'])
        markup = documents._inline_markup('{+추천+} {~조건부~} {-비추천-} {=그대로=}')
        self.assertEqual(markup.count('<b>'), 3)
        for colour in ('#15803d', '#c2410c', '#b91c1c'):
            self.assertIn(colour, markup)
        self.assertIn('{=그대로=}', markup)                     # unknown marks stay literal text
        payload, pages = documents._pdf_bytes('양식 확인', source, lambda: False)
        text = ' '.join(page.extract_text() for page in PdfReader(io.BytesIO(payload)).pages)
        for expected in ('지금 할 일', '12월 18일까지', '추천', '조건부', '비추천', '결론: 추천', '수수료를 확인하세요',
                         '그냥 인용한 문장입니다', '요금은 날짜에 따라 달라집니다'):
            self.assertIn(expected, text)
        for syntax in ('[!ACTION]', '{+', '+}', '> '):
            self.assertNotIn(syntax, text)

    def test_table_inside_a_box_follows_it_and_a_long_box_continues_on_the_next_page(self):
        blocks = documents._report_blocks('> [!NOTE] 표가 있는 상자\n> 설명입니다.\n>\n> | 가 | 나 |\n> |---|---|\n> | 1 | 2 |\n')
        self.assertEqual([block[0] for block in blocks], ['callout', 'table'])
        long_box = '> [!WARNING] 긴 상자\n' + ''.join(f'> - 확인할 항목 {number}번입니다.\n' for number in range(1, 121))
        payload, pages = documents._pdf_bytes('긴 상자', long_box, lambda: False)
        self.assertGreater(pages, 1)
        text = ' '.join(page.extract_text() for page in PdfReader(io.BytesIO(payload)).pages)
        self.assertIn('확인할 항목 1번', text)
        self.assertIn('확인할 항목 120번', text)

    def test_box_or_note_alone_counts_as_a_body_but_an_empty_box_does_not(self):
        self.assertEqual(documents._report_blocks('> [!RESULT] 결론\n> 가능합니다.')[0][0], 'callout')
        with self.assertRaises(documents.DocumentError) as raised:
            documents._report_blocks('# 제목\n> [!NOTE]\n')
        self.assertEqual(raised.exception.code, 'report_body_missing')

    def test_report_tool_is_described_for_any_topic_with_the_record_everything_outline(self):
        description = documents.DocumentTools.specs[0]['description']
        for expected in ('주제와 관계없이', '적용한 조건과 변수', '제외한 항목과 그 이유', '확인하지 못한 것', '[!ACTION]', '{+가능+}'):
            self.assertIn(expected, description)
        self.assertNotIn('weather', description)

    def test_table_repeats_headers_and_preserves_last_rows_across_pages(self):
        rows = ['| 항목 이름 | 확인 내용 |', '| --- | --- |']
        rows += [f'| 표본 {index:03} | 한글 설명과 숫자 {index:03}을 보존합니다. 셀 안에서 자연스럽게 줄바꿈합니다. |'
                 for index in range(1, 81)]
        payload, pages = documents._pdf_bytes('여러 페이지 표 검증', '\n'.join(rows), lambda: False)
        reader = PdfReader(io.BytesIO(payload), strict=True)
        self.assertGreater(pages, 2)
        for page in reader.pages:
            self.assertIn('항목 이름', page.extract_text())
            self.assertIn('확인 내용', page.extract_text())
        text = '\n'.join(page.extract_text() for page in reader.pages)
        for index in range(1, 81):
            self.assertIn(f'표본 {index:03}', text)

    def test_oversized_table_cell_splits_without_dropping_text(self):
        content = '| 항목 | 설명 |\n| --- | --- |\n| 긴 셀 | ' + ('한글 본문은 빠짐없이 이어집니다. ' * 160) + '마지막 확인 문구 |'
        payload, pages = documents._pdf_bytes('긴 표 셀', content, lambda: False)
        reader = PdfReader(io.BytesIO(payload), strict=True)
        self.assertGreater(pages, 1)
        # Line breaks fall between words, so compare the words themselves.
        words = ' '.join(page.extract_text() for page in reader.pages).split()
        self.assertEqual(words.count('이어집니다.'), 160)
        self.assertIn('마지막 확인 문구', ' '.join(words))

    def test_heading_placeholder_and_separator_only_reports_are_rejected_without_writes(self):
        for content in ('# 제목만 있습니다', '# 제목\n## 소제목\n---', '---\n***\n___',
                        'TODO', '본문을 입력하세요', '| 항목 | 값 |\n| --- | --- |'):
            with self.subTest(content=content), self.assertRaises(documents.DocumentError) as caught:
                documents.save_pdf_report('본문 없는 보고서', content)
            self.assertEqual(caught.exception.code, 'report_body_missing')
        self.desktop_lookup.assert_not_called()
        self.assertEqual(list(self.desktop.iterdir()), [])
        # A legitimately short provided fact is retained, never padded.
        payload, _ = documents._pdf_bytes('짧은 메모', '값: 5', lambda: False)
        self.assertIn('값: 5', PdfReader(io.BytesIO(payload)).pages[0].extract_text())

    def test_malformed_or_too_wide_table_does_not_silently_drop_cells(self):
        cases = [('| 가 | 나 |\n| --- | --- |\n| 하나 | 둘 | 셋 |', 'invalid_report_table'),
                 ('| ' + ' | '.join(['열']*9) + ' |\n| ' + ' | '.join(['---']*9) + ' |\n| '
                  + ' | '.join(['값']*9) + ' |', 'report_table_too_wide')]
        for content, code in cases:
            with self.subTest(code=code), self.assertRaises(documents.DocumentError) as caught:
                documents.save_pdf_report('표 검증', content)
            self.assertEqual(caught.exception.code, code)
        self.desktop_lookup.assert_not_called()

    def test_untrusted_links_and_images_are_text_only_and_never_fetch_resources(self):
        content = ('[로컬](file:///C:/private.txt)\n\n[내부](http://127.0.0.1/secret)\n\n'
                   '[인증](https://user:pass@example.com/private)\n\n'
                   '![이미지](https://example.com/not-fetched.png)\n\n'
                   '<img src="file:///private.png"/>')
        with patch('reportlab.lib.utils.ImageReader', side_effect=AssertionError('No image fetch')):
            payload, _ = documents._pdf_bytes('링크와 이미지 처리', content, lambda: False)
        reader = PdfReader(io.BytesIO(payload))
        text = '\n'.join(page.extract_text() for page in reader.pages)
        self.assertIn('file:///C:/private.txt', text)
        self.assertIn('http://127.0.0.1/secret', text)
        uris = [str(annotation.get_object().get('/A', {}).get('/URI', ''))
                for page in reader.pages for annotation in page.get('/Annots', [])]
        self.assertTrue(all(uri == 'https://example.com/not-fetched.png' for uri in uris))
        for url in ('http://127.1/', 'http://0177.0.0.1/', 'http://printer.local/',
                    'javascript:alert(1)', 'https://bad\".example/', 'https://a.example:99999/'):
            self.assertFalse(documents._public_link(url))

    def test_report_missing_body_returns_actionable_safe_tool_message(self):
        result = json.loads(documents.DocumentTools().execute('create_pdf_report', json.dumps({
            'title': '비어 있는 보고서', 'content': '# 제목만 있습니다'})))
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'report_body_missing')
        self.assertIn('실제 본문', result['message'])

    def test_completion_preview_comes_from_saved_pdf_not_unverified_input_and_is_bounded(self):
        with self.cached_pdf():
            result = documents.save_pdf_report('입력 제목', '입력에만 있는 미확인 주장', 'verified.pdf')
        self.assertIn('한글 PDF 검증', result['content_preview'])
        self.assertNotIn('미확인 주장', result['content_preview'])
        long_body = '\n\n'.join(f'문단 {index:03}: ' + '검증한 본문을 보존합니다. '*6 for index in range(75))
        long_result = documents.save_pdf_report('긴 보고서', long_body, 'bounded.pdf')
        actual = '\n\n'.join(page.extract_text() for page in PdfReader(long_result['path']).pages)
        self.assertGreater(len(actual), 6000)
        self.assertEqual(long_result['content_preview'], actual[:6000])
        self.assertEqual(len(long_result['content_preview']), 6000)
        self.assertTrue(long_result['content_truncated'])
        self.assertLess(len(json.dumps(long_result, ensure_ascii=False).encode('utf-8')), 22000)

    def test_exhausted_names_fail_without_replacing_any_existing_file(self):
        for number in range(100):
            name = 'report.pdf' if not number else f'report_{number}.pdf'
            (self.desktop / name).write_bytes(b'keep')
        with self.cached_pdf():
            with self.assertRaises(documents.DocumentError) as caught:
                documents.save_pdf_report('제목', '내용', 'report.pdf')
            self.assertEqual(caught.exception.code, 'filename_conflict')
        self.assertEqual(len(list(self.desktop.iterdir())), 100)
        self.assertTrue(all(path.read_bytes() == b'keep' for path in self.desktop.iterdir()))

    def test_tool_dispatch_validates_structure_and_safe_error_codes(self):
        tool = documents.DocumentTools()
        for name, arguments in (('unknown', '{}'), ('create_pdf_report', '[]'), ('create_pdf_report', '{'),
                                ('create_pdf_report', '{}'), ('create_pdf_report', '{"title":"x","content":"y","path":"outside"}')):
            with self.subTest(name=name, arguments=arguments):
                self.assertFalse(json.loads(tool.execute(name, arguments))['ok'])
        with patch.object(documents, 'save_pdf_report', side_effect=RuntimeError('private exception details')):
            result = tool.execute('create_pdf_report', '{"title":"제목","content":"내용"}')
        self.assertEqual(json.loads(result)['reason'], 'pdf_creation_failed')
        self.assertNotIn('private', result)
        self.desktop_lookup.assert_not_called()

    def test_successful_tool_result_contains_verified_actual_path(self):
        with self.cached_pdf():
            result = json.loads(documents.DocumentTools().execute('create_pdf_report', json.dumps({
                'title': '한글 보고서', 'content': '확인된 내용입니다.', 'filename': 'tool-report.pdf'})))
        self.assertTrue(result['ok'])
        self.assertEqual(Path(result['path']), self.desktop / 'tool-report.pdf')
        self.assertEqual(Path(result['path']).read_bytes(), self.payload)


if __name__ == '__main__':
    unittest.main()
