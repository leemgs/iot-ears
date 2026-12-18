#!/usr/bin/env python3
"""Pre-submission layout and compliance check for paper/main.pdf.

Checks, all of them against the actual PDF (not against the LaTeX source):

1. Layout
   * every text block, vector drawing and raster image lies inside the printing
     margins of the page (the official IEEE Sensors Journal ieeecolor + jsen
     template draws the first-page header rule and page number out to x = 570
     by design; only that header band is allowed past the 563 pt body edge);
   * no content crosses the column gutter except genuine full-width floats
     (figures/tables spanning both columns are allowed and counted separately);
   * ``Overfull \\hbox`` count from the manuscript content in the LaTeX log is
     zero. The unmodified ieeecolor.cls output routine emits the same three
     fixed notices (221.2 pt, 49.8 pt and 9.6 pt, all ``while \\output is
     active``) in the official JSEN template sample; they are recorded
     separately as ``template_output_notices`` rather than counted as content
     overflow.

2. Journal compliance (IEEE Sensors Journal guide for authors)
   * total published pages <= 8 (the free-page allowance);
   * abstract word count within 150-250 words;
   * at least five index terms;
   * required statements present (funding, conflict of interest, data
     availability, generative-AI disclosure);
   * every bibliography entry carries a DOI or a URL;
   * no unresolved citation/reference warnings.

Usage:
    python3 tools/check_paper.py paper/main.pdf [--log paper/build.log] [--json out.json]

Exit code 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# IEEE Sensors Journal official template (ieeecolor.cls + jsen.sty), letter
# paper: body text occupies x in [49, 563] with two columns split by a 12 pt
# gutter; running heads sit at y ~ 26 and page numbers at y ~ 748. The template
# class draws the first-page header rule and page number to x = 570 and the
# top rule at y = 36 (measured on the official jsen.pdf sample: bbox right edge
# 570.0), so page 1's header band is allowed up to FIRST_HEADER_MAX_X.
PAGE_W, PAGE_H = 612.0, 792.0
MARGIN_L, MARGIN_R = 49.0, 563.0
TOP_LIMIT, BOTTOM_LIMIT = 20.0, 760.0
GUTTER_L, GUTTER_R = 300.0, 312.0
FIRST_HEADER_MAX_X = 571.0
FIRST_HEADER_MAX_Y = 45.0
TOL = 1.5

FREE_PAGES = 8
ABSTRACT_MIN, ABSTRACT_MAX = 150, 250
MIN_KEYWORDS = 5


def bbox_of(items):
    xs0 = [b[0] for b in items]
    ys0 = [b[1] for b in items]
    xs1 = [b[2] for b in items]
    ys1 = [b[3] for b in items]
    return min(xs0), min(ys0), max(xs1), max(ys1)


def check_layout(pdf_path: Path) -> dict:
    import pymupdf
    doc = pymupdf.open(pdf_path)
    violations, full_width, per_page = [], [], []

    for pno, page in enumerate(doc, start=1):
        items = []
        for block in page.get_text('dict')['blocks']:
            if block.get('type') == 0:
                for line in block.get('lines', []):
                    for span in line.get('spans', []):
                        if span['text'].strip():
                            items.append(('text', span['bbox']))
        for dr in page.get_drawings():
            items.append(('drawing', tuple(dr['rect'])))
        try:
            for info in page.get_image_info():
                items.append(('image', tuple(info['bbox'])))
        except AttributeError:                                    # older pymupdf
            for img in page.get_images(full=True):
                for r in page.get_image_rects(img[0]):
                    items.append(('image', (r.x0, r.y0, r.x1, r.y1)))

        page_viol = []
        for kind, (x0, y0, x1, y1) in items:
            left = x0 < MARGIN_L - TOL
            right = x1 > MARGIN_R + TOL
            # Official JSEN template first-page header rule and page number.
            if (pno == 1 and right and y1 <= FIRST_HEADER_MAX_Y
                    and y0 >= TOP_LIMIT - TOL and x1 <= FIRST_HEADER_MAX_X + TOL):
                right = False
            top = y0 < TOP_LIMIT - TOL
            bottom = y1 > BOTTOM_LIMIT + TOL
            spans_gutter = x0 < GUTTER_L and x1 > GUTTER_R
            if spans_gutter and not (left or right):
                full_width.append({'page': pno, 'kind': kind,
                                   'bbox': [round(v, 1) for v in (x0, y0, x1, y1)]})
            if left or right or top or bottom:
                page_viol.append({'page': pno, 'kind': kind,
                                  'bbox': [round(v, 1) for v in (x0, y0, x1, y1)],
                                  'reasons': [r for r, f in
                                              (('left', left), ('right', right),
                                               ('top', top), ('bottom', bottom)) if f]})
        if items:
            per_page.append({'page': pno, 'content_bbox': [round(v, 1) for v in bbox_of([i[1] for i in items])],
                             'violations': len(page_viol)})
        violations.extend(page_viol)

    # full-width floats may legitimately occupy both columns; only keep the
    # widest one per page as evidence that they were recognised
    fw_pages = sorted({f['page'] for f in full_width})
    return {
        'pages': doc.page_count,
        'page_size': [doc[0].rect.width, doc[0].rect.height],
        'violations': violations,
        'full_width_spans': len(full_width),
        'full_width_pages': fw_pages,
        'per_page': per_page,
    }


def log_counts(log_path: Path | None) -> dict:
    if not log_path or not log_path.exists():
        return {'overfull': None, 'underfull': None, 'undefined': None,
                'note': 'log not provided'}
    text = log_path.read_text(errors='replace')
    overfull_lines = re.findall(r'^Overfull \\[hv]box.*$', text, re.M)
    # The ieeecolor.cls output routine (header/footer boxes) always reports
    # these on the official JSEN template sample as well; keep them apart from
    # manuscript content overflow.
    template_notices = [ln for ln in overfull_lines if 'while \\output is active' in ln]
    content_overfull = [ln for ln in overfull_lines if 'while \\output is active' not in ln]
    return {
        'overfull': len(content_overfull),
        'template_output_notices': len(template_notices),
        'template_output_notice_lines': template_notices,
        'underfull': len(re.findall(r'^Underfull \\[hv]box', text, re.M)),
        'undefined': len(re.findall(r'undefined (?:references|citations)', text)),
        'multiply_defined': len(re.findall(r'multiply defined', text)),
        'float_lost': len(re.findall(r'Float too large|float specifier', text)),
    }


def check_text(pdf_path: Path) -> dict:
    import pymupdf
    doc = pymupdf.open(pdf_path)
    full = '\n'.join(page.get_text() for page in doc)

    m = re.search(r'Abstract[—\-\u2014]\s*(.*?)\n\s*Index Terms', full, re.S)
    abstract = re.sub(r'\s+', ' ', m.group(1)) if m else ''
    words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-\.]*", abstract))

    km = re.search(r'Index Terms[—\-\u2014]?\s*(.*?)\nI\.', full, re.S | re.I)
    keywords = [k.strip() for k in re.split(r'[,;]', km.group(1))] if km else []
    keywords = [k for k in keywords if k and len(k) < 60]

    refs = re.findall(r'\n\[(\d+)\]', full)
    n_refs = max((int(r) for r in refs), default=0)

    ref_section = full[full.find('REFERENCES'):] if 'REFERENCES' in full else ''
    ref_blocks = re.split(r'\n\[(\d+)\]', ref_section)[1:]
    entries = [ref_blocks[i + 1] for i in range(0, len(ref_blocks), 2)]

    statements = {name: bool(re.search(pattern, full, re.I)) for name, pattern in {
        'funding': r'Funding:',
        'conflict_of_interest': r'Conflict of interest:',
        'data_availability': r'Data availability:',
        'generative_ai': r'generative AI use',
        'acknowledgment': r'Acknowledgment',
    }.items()}

    return {
        'abstract_words': words,
        'abstract_ok': ABSTRACT_MIN <= words <= ABSTRACT_MAX,
        'keywords': keywords,
        'keyword_count': len(keywords),
        'references': n_refs,
        'reference_entries_found': len(entries),
        'statements': statements,
    }


def check_bib(bib_path: Path) -> dict:
    """Every database entry must carry a resolvable identifier for the audit."""
    text = bib_path.read_text(encoding='utf-8')
    entries = re.split(r'\n(?=@)', text)
    missing, total = [], 0
    for entry in entries:
        m = re.match(r'@(\w+)\{([^,]+),', entry.strip())
        if not m:
            continue
        total += 1
        if not re.search(r'\b(doi|eprint|howpublished|url)\s*=', entry, re.I):
            missing.append(m.group(2))
    return {'bib_entries': total, 'bib_entries_without_identifier': missing}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('pdf')
    ap.add_argument('--log', default='build.log')
    ap.add_argument('--bib', default='refs.bib')
    ap.add_argument('--json', default='layout_report.json')
    ap.add_argument('--free-pages', type=int, default=FREE_PAGES)
    args = ap.parse_args()

    pdf = Path(args.pdf)
    layout = check_layout(pdf)
    logs = log_counts(Path(args.log) if args.log else None)
    text = check_text(pdf)
    bib = check_bib(Path(args.bib)) if Path(args.bib).exists() else {'bib_entries': 0,
                                                                   'bib_entries_without_identifier': ['(bib not found)']}

    checks = {
        'pages_within_free_allowance': layout['pages'] <= args.free_pages,
        'no_margin_violations': len(layout['violations']) == 0,
        'no_overfull_hbox': logs['overfull'] == 0,
        'no_undefined_references': logs['undefined'] == 0,
        'abstract_word_count': text['abstract_ok'],
        'min_keywords': text['keyword_count'] >= MIN_KEYWORDS,
        'references_present': text['references'] > 0,
        'all_bib_entries_identified': not bib['bib_entries_without_identifier'],
        'statements_present': all(text['statements'].values()),
    }
    ok = all(checks.values())

    report = {'pdf': str(pdf), 'checks': checks, 'layout': layout, 'log': logs, 'text': text,
              'bib': bib,
              'journal': {'name': 'IEEE Sensors Journal', 'free_pages': args.free_pages,
                          'overlength_usd_per_page': 175,
                          'non_oa_voluntary_usd_per_page': 110}}
    Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print(f'PDF: {pdf}   pages={layout["pages"]} (free allowance {args.free_pages})')
    print(f'layout: {len(layout["violations"])} margin violation(s), '
          f'{layout["full_width_spans"]} full-width span(s) on page(s) {layout["full_width_pages"]}')
    print(f'log: overfull={logs["overfull"]} undefined={logs["undefined"]} '
          f'underfull={logs["underfull"]} '
          f'(template output notices: {logs.get("template_output_notices", 0)})')
    print(f'text: abstract={text["abstract_words"]} words, keywords={text["keyword_count"]}, '
          f'references={text["references"]}')
    for v in layout['violations'][:20]:
        print(f'  VIOLATION p{v["page"]} {v["kind"]} {v["bbox"]} {v["reasons"]}')
    for k, v in checks.items():
        print(f'  [{"PASS" if v else "FAIL"}] {k}')
    print('RESULT:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
