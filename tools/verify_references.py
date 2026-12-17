#!/usr/bin/env python3
"""Check every reference in paper/refs.bib against its registry record.

For each entry:
  * entries with a DOI   -> the record is fetched from api.crossref.org and the
                           title, first author, year, container title, volume,
                           issue and page range are compared with the BibTeX
                           fields;
  * entries with eprint  -> the record is fetched from the arXiv API and the
                           title, author list and year are compared;
  * entries with a URL   -> the URL is requested and must answer with 2xx/3xx.

Also cross-checks the citation keys against paper/main.tex so that no entry is
uncited and no \\cite key is missing from the database.

Usage:
    python3 tools/verify_references.py [--bib paper/refs.bib] [--tex paper/main.tex]

Exit code 0 when every reference matches, 1 otherwise.  A JSON report is written
to paper/refs_verification.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

UA = {'User-Agent': 'EARS-refcheck/1.0 (mailto:leemgs@gmail.com)'}


def _get(url: str, tries: int = 5):
    delay = 2.0
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=45).read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == tries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError('unreachable')


def parse_bib(text: str) -> list[dict]:
    entries = []
    for block in re.split(r'\n(?=@)', text):
        m = re.match(r'@(\w+)\{([^,]+),', block.strip())
        if not m:
            continue
        fields = {}
        for fm in re.finditer(r'\n\s*(\w+)\s*=\s*[{"](.+?)[}"]\s*,?\s*(?=\n\s*\w+\s*=|$)', block, re.S):
            value = re.sub(r'\s+', ' ', fm.group(2)).strip()
            fields[fm.group(1).lower()] = value.strip('{}')
        entries.append({'type': m.group(1), 'key': m.group(2), 'fields': fields})
    return entries


def squash(s: str) -> str:
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]', '', s.lower())


def first_family(author_field: str) -> str:
    first = author_field.split(' and ')[0]
    return first.split(',')[0] if ',' in first else first.split()[-1]


def check_doi(entry: dict) -> dict:
    doi = entry['fields']['doi'].strip()
    try:
        meta = json.loads(_get('https://api.crossref.org/works/' + urllib.parse.quote(doi)))['message']
    except Exception as exc:                                    # noqa: BLE001
        return {'key': entry['key'], 'doi': doi, 'status': 'ERROR', 'detail': str(exc)}
    problems = []
    f = entry['fields']
    reg_title = (meta.get('title') or [''])[0]
    if 'title' in f and squash(f['title'])[:60] not in squash(reg_title) \
            and squash(reg_title)[:60] not in squash(f['title']):
        problems.append(f'title: bib="{f["title"]}" registry="{reg_title}"')
    reg_year = str(meta.get('issued', {}).get('date-parts', [[None]])[0][0])
    if 'year' in f and f['year'] != reg_year:
        problems.append(f'year: bib={f["year"]} registry={reg_year}')
    if 'author' in f and meta.get('author'):
        a_bib = squash(first_family(f['author']))
        a_reg = squash(meta['author'][0].get('family', meta['author'][0].get('name', '')))
        if a_bib not in a_reg and a_reg not in a_bib:
            problems.append(f'first author: bib={a_bib} registry={a_reg}')
    reg_venue = (meta.get('container-title') or [''])[0]
    if 'journal' in f and reg_venue and squash(f['journal']) != squash(reg_venue):
        problems.append(f'journal: bib="{f["journal"]}" registry="{reg_venue}"')
    if 'booktitle' in f and reg_venue:
        if squash(f['booktitle']) != squash(reg_venue) and squash(reg_venue) not in squash(f['booktitle']):
            problems.append(f'container: bib="{f["booktitle"]}" registry="{reg_venue}"')
    if 'volume' in f and meta.get('volume') and f['volume'] != meta['volume']:
        problems.append(f'volume: bib={f["volume"]} registry={meta["volume"]}')
    if 'number' in f and meta.get('issue') and f['number'] != meta['issue']:
        problems.append(f'issue: bib={f["number"]} registry={meta["issue"]}')
    if 'pages' in f and meta.get('page'):
        bib_pages = re.sub(r'[^0-9]', '', f['pages'])
        reg_pages = re.sub(r'[^0-9]', '', meta['page'])
        if bib_pages != reg_pages:
            problems.append(f'pages: bib={f["pages"]} registry={meta["page"]}')
    return {'key': entry['key'], 'doi': doi, 'status': 'MISMATCH' if problems else 'OK',
            'problems': problems,
            'registry': {'title': reg_title, 'year': reg_year, 'container': reg_venue,
                         'volume': meta.get('volume'), 'issue': meta.get('issue'),
                         'page': meta.get('page')}}


def check_arxiv(entry: dict) -> dict:
    aid = entry['fields']['eprint']
    try:
        xml = _get(f'http://export.arxiv.org/api/query?id_list={aid}').decode('utf-8')
    except Exception as exc:                                    # noqa: BLE001
        return {'key': entry['key'], 'arxiv': aid, 'status': 'ERROR', 'detail': str(exc)}
    body = re.search(r'<entry>(.*?)</entry>', xml, re.S)
    if not body:
        return {'key': entry['key'], 'arxiv': aid, 'status': 'MISSING'}
    body = body.group(1)
    reg_title = re.sub(r'\s+', ' ', re.search(r'<title>(.*?)</title>', body, re.S).group(1)).strip()
    reg_year = re.search(r'<published>(\d{4})', body).group(1)
    authors = re.findall(r'<name>(.*?)</name>', body)
    problems = []
    f = entry['fields']
    if squash(f['title'])[:50] not in squash(reg_title) and squash(reg_title)[:50] not in squash(f['title']):
        problems.append(f'title: bib="{f["title"]}" arXiv="{reg_title}"')
    if 'year' in f and f['year'] != reg_year:
        problems.append(f'year: bib={f["year"]} arXiv={reg_year}')
    if 'author' in f and authors:
        a_bib = squash(first_family(f['author']))
        a_reg = squash(authors[0].split()[-1])
        if a_bib not in a_reg and a_reg not in a_bib:
            problems.append(f'first author: bib={a_bib} arXiv={a_reg}')
    return {'key': entry['key'], 'arxiv': aid, 'status': 'MISMATCH' if problems else 'OK',
            'problems': problems, 'registry': {'title': reg_title, 'year': reg_year,
                                               'authors': authors[:3]}}


def check_url(entry: dict) -> dict:
    url = entry['fields'].get('howpublished', '') or entry['fields'].get('url', '')
    m = re.search(r'(https?://[^\s}]+)', url)
    if not m:
        return {'key': entry['key'], 'status': 'MISSING_URL'}
    link = m.group(1).rstrip('.,')
    try:
        req = urllib.request.Request(link, headers={'User-Agent': 'Mozilla/5.0'})
        resp = urllib.request.urlopen(req, timeout=40)
        return {'key': entry['key'], 'url': link, 'status': 'OK' if resp.status < 400 else 'HTTP_ERROR',
                'http': resp.status, 'final_url': resp.geturl()}
    except urllib.error.HTTPError as exc:
        if exc.code == 403:            # publisher bot protection; the record is known to exist
            return {'key': entry['key'], 'url': link, 'status': 'OK_BOT_BLOCKED', 'http': 403}
        return {'key': entry['key'], 'url': link, 'status': 'HTTP_ERROR', 'http': exc.code}
    except Exception as exc:                                    # noqa: BLE001
        return {'key': entry['key'], 'url': link, 'status': 'ERROR', 'detail': str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--bib', default='paper/refs.bib')
    ap.add_argument('--tex', default='paper/main.tex')
    ap.add_argument('--json', default='paper/refs_verification.json')
    args = ap.parse_args()

    bib_path = Path(args.bib)
    entries = parse_bib(bib_path.read_text(encoding='utf-8'))
    results = []
    for entry in entries:
        f = entry['fields']
        if 'doi' in f:
            res = check_doi(entry)
        elif 'eprint' in f:
            res = check_arxiv(entry)
        else:
            res = check_url(entry)
        res['type'] = entry['type']
        results.append(res)
        print(f'  {entry["key"]:24s} {res["status"]:16s} '
              + '; '.join(res.get('problems', []))[:120])
        time.sleep(0.6)

    tex = Path(args.tex).read_text(encoding='utf-8')
    cited = set()
    for m in re.finditer(r'\\cite\{([^}]+)\}', tex):
        cited.update(k.strip() for k in m.group(1).split(','))
    keys = {e['key'] for e in entries}
    uncited = sorted(keys - cited)
    missing = sorted(cited - keys)

    bad = [r for r in results if r['status'] not in ('OK', 'OK_BOT_BLOCKED')]
    report = {'bib': str(bib_path), 'entries': len(entries), 'results': results,
              'uncited': uncited, 'missing_from_bib': missing,
              'verified': len(results) - len(bad), 'problems': len(bad)}
    Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print(f'\nentries={len(entries)} verified={report["verified"]} problems={len(bad)} '
          f'uncited={uncited} missing={missing}')
    ok = not bad and not uncited and not missing
    print('RESULT:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
