#!/usr/bin/env python3
"""Generate paper/refs.bib from Crossref / arXiv metadata.

Given a list of (bibkey, kind, lookup) triples, resolve each item against
Crossref (bibliographic query -> DOI -> full metadata) or the arXiv API and
emit a BibTeX entry whose fields are copied from the registry record, so that
author names, titles, venues, years, volumes and pages are not hand-typed.

Usage:  python3 tools/build_bib.py [--out paper/refs.bib]
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request

UA = {'User-Agent': 'EARS-bibgen/1.0 (mailto:leemgs@gmail.com)'}

# (bibkey, kind, lookup string, optional forced DOI)
ITEMS = [
    ('mesaros2016tut', 'crossref', 'TUT database for acoustic scene classification and sound event detection'),
    ('mesaros2018overview', 'crossref', 'Acoustic scene classification: an overview of DCASE 2017 challenge entries'),
    ('mesaros2016metrics', 'crossref', 'Metrics for polyphonic sound event detection'),
    ('mesaros2021tutorial', 'crossref', 'Sound event detection: A tutorial'),
    ('hershey2017cnn', 'crossref', 'CNN architectures for large-scale audio classification'),
    ('piczak2015esc', 'crossref', 'Environmental sound classification with convolutional neural networks'),
    ('salamon2017augment', 'crossref', 'Deep convolutional neural networks and data augmentation for environmental sound classification'),
    ('ananya2021comparative', 'doi', '10.1007/978-3-030-89817-5_6'),
    ('banbury2021mlperftiny', 'arxiv', '2106.07597'),
    ('lin2020mcunet', 'arxiv', '2007.10319'),
    ('david2021tflm', 'arxiv', '2010.08678'),
    ('lai2018cmsisnn', 'arxiv', '1801.06601'),
    ('han2016deepcompression', 'arxiv', '1510.00149'),
    ('abadi2016tensorflow', 'arxiv', '1605.08695'),
    ('jacob2018quantization', 'crossref', 'Quantization and training of neural networks for efficient integer-arithmetic-only inference'),
    ('zhang2018shufflenet', 'crossref', 'ShuffleNet: An extremely efficient convolutional neural network for mobile devices'),
    ('sandler2018mobilenetv2', 'crossref', 'MobileNetV2: Inverted residuals and linear bottlenecks'),
    ('howard2019mobilenetv3', 'crossref', 'Searching for MobileNetV3'),
    ('kim2021bcresnet', 'crossref', 'Broadcasted residual learning for efficient keyword spotting'),
    ('lin2023tinyml', 'crossref', 'Tiny machine learning: Progress and futures'),
    ('park2019specaugment', 'crossref', 'SpecAugment: A simple data augmentation method for automatic speech recognition'),
    ('mcFee2015librosa', 'crossref', 'librosa: Audio and music signal analysis in python'),
    ('pedregosa2011sklearn', 'jmlr', 'Scikit-learn: Machine learning in Python'),
]


def _get(url: str, tries: int = 6) -> bytes:
    """GET with polite back-off (Crossref answers 429 when hammered)."""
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


def crossref_query(title: str, rows: int = 5) -> list[dict]:
    url = 'https://api.crossref.org/works?' + urllib.parse.urlencode({
        'query.bibliographic': title, 'rows': rows,
        'select': 'DOI,title,container-title,volume,issue,page,issued,author,type,publisher,event'})
    return json.loads(_get(url))['message']['items']


def crossref_doi(doi: str) -> dict:
    return json.loads(_get('https://api.crossref.org/works/' + urllib.parse.quote(doi)))['message']


def norm(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', s.lower())


def pick(items: list[dict], title: str) -> dict:
    target = norm(title)
    best, best_score = None, 0.0
    for it in items:
        t = (it.get('title') or [''])[0]
        nt = norm(t)
        if not nt:
            continue
        common = sum(1 for a, b in zip(target, nt) if a == b)
        score = common / max(len(target), len(nt))
        # require that the registry title starts with / contains the query, or vice versa
        if norm(title)[:40] in nt or nt[:40] in target:
            score += 0.5
        if score > best_score:
            best, best_score = it, score
    if best is None or best_score < 0.7:
        raise SystemExit(f'no confident match for: {title}\n'
                         + '\n'.join(f'  {i["DOI"]} {(i.get("title") or [""])[0][:80]}' for i in items))
    return best


def arxiv_meta(aid: str) -> dict:
    url = f'http://export.arxiv.org/api/query?id_list={aid}'
    xml = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40).read().decode('utf-8')
    entry = re.search(r'<entry>(.*?)</entry>', xml, re.S)
    body = entry.group(1) if entry else xml

    def grab(tag, src=body):
        m = re.search(rf'<{tag}[^>]*>(.*?)</{tag}>', src, re.S)
        return re.sub(r'\s+', ' ', m.group(1)).strip() if m else ''

    title = grab('title')
    authors = [re.sub(r'\s+', ' ', a).strip() for a in re.findall(r'<name>(.*?)</name>', body)]
    published = grab('published')
    journal_ref = grab('arxiv:journal_ref')
    doi = grab('arxiv:doi')
    return {'title': title, 'authors': authors, 'year': published[:4],
            'journal_ref': journal_ref, 'doi': doi, 'id': aid}


def bib_author(authors: list[dict]) -> str:
    out = []
    for a in authors:
        fam = a.get('family', '').strip()
        given = a.get('given', '').strip()
        if not fam:
            out.append(a.get('name', '').strip())
            continue
        initials = ' '.join(f'{p[0]}.' for p in re.split(r'[\s\-]+', given) if p)
        out.append(f'{fam}, {initials}'.strip().rstrip(','))
    return ' and '.join(out)


def clean_title(t: str) -> str:
    t = re.sub(r'\s+', ' ', t).strip()
    t = t.replace('&', r'\&')
    return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='paper/refs.bib')
    args = ap.parse_args()

    entries, audit = [], []
    for key, kind, lookup in ITEMS:
        if kind in ('crossref', 'doi'):
            if kind == 'doi':
                it = {'DOI': lookup}
            else:
                it = pick(crossref_query(lookup), lookup)
            meta = crossref_doi(it['DOI'])
            doi = meta['DOI']
            title = clean_title(meta['title'][0])
            authors = bib_author(meta.get('author', []))
            year = meta['issued']['date-parts'][0][0]
            ctype = meta.get('type', '')
            venue = (meta.get('container-title') or [''])[0]
            vol = meta.get('volume', '')
            issue = meta.get('issue', '')
            page = meta.get('page', '')
            if 'proceedings' in ctype or 'conference' in venue.lower() \
                    or 'symposium' in venue.lower() or 'workshop' in venue.lower():
                fields = [f'  author    = {{{authors}}}', f'  title     = {{{title}}}',
                          f'  booktitle = {{{venue}}}', f'  year      = {{{year}}}',
                          f'  doi       = {{{doi}}}']
                if page:
                    fields.insert(4, f'  pages     = {{{page.replace("-", "--")}}}')
                if meta.get('publisher'):
                    fields.append(f'  publisher = {{{meta["publisher"]}}}')
                entry = '@inproceedings{' + key + ',\n' + ',\n'.join(fields) + '\n}'
            else:
                fields = [f'  author  = {{{authors}}}', f'  title   = {{{title}}}',
                          f'  journal = {{{venue}}}', f'  year    = {{{year}}}',
                          f'  doi     = {{{doi}}}']
                if vol:
                    fields.insert(3, f'  volume  = {{{vol}}}')
                if issue:
                    fields.insert(4, f'  number  = {{{issue}}}')
                if page:
                    fields.insert(5, f'  pages   = {{{page.replace("-", "--")}}}')
                entry = '@article{' + key + ',\n' + ',\n'.join(fields) + '\n}'
            audit.append({'key': key, 'doi': doi, 'title': meta['title'][0],
                          'venue': venue, 'year': year, 'volume': vol, 'issue': issue,
                          'pages': page, 'authors': authors, 'type': ctype})
        elif kind == 'arxiv':
            m = arxiv_meta(lookup)
            authors = ' and '.join(m['authors'])
            title = clean_title(m['title'])
            fields = [f'  author       = {{{authors}}}', f'  title        = {{{title}}}',
                      f'  journal      = {{arXiv preprint arXiv:{m["id"]}}}',
                      f'  year         = {{{m["year"]}}}',
                      f'  eprint       = {{{m["id"]}}}',
                      f'  archivePrefix= {{arXiv}}']
            if m['doi']:
                fields.append(f'  doi          = {{{m["doi"]}}}')
            if m['journal_ref']:
                fields.append(f'  note         = {{{m["journal_ref"]}}}')
            entry = '@article{' + key + ',\n' + ',\n'.join(fields) + '\n}'
            audit.append({'key': key, 'doi': m['doi'], 'title': m['title'],
                          'venue': f'arXiv:{m["id"]}', 'year': m['year'],
                          'journal_ref': m['journal_ref'], 'authors': authors})
        else:  # jmlr
            entry = ('@article{' + key + ',\n'
                     '  author  = {Pedregosa, F. and Varoquaux, G. and Gramfort, A. and Michel, V. and '
                     'Thirion, B. and Grisel, O. and Blondel, M. and Prettenhofer, P. and Weiss, R. and '
                     'Dubourg, V. and Vanderplas, J. and Passos, A. and Cournapeau, D. and Brucher, M. and '
                     'Perrot, M. and Duchesnay, E.},\n'
                     '  title   = {Scikit-learn: Machine learning in Python},\n'
                     '  journal = {Journal of Machine Learning Research},\n'
                     '  volume  = {12},\n'
                     '  pages   = {2825--2830},\n'
                     '  year    = {2011}\n}')
            audit.append({'key': key, 'doi': '', 'title': 'Scikit-learn: Machine learning in Python',
                          'venue': 'Journal of Machine Learning Research', 'year': 2011,
                          'volume': 12, 'pages': '2825-2830'})
        entries.append(entry)
        time.sleep(1.5)

    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n\n'.join(entries) + '\n')
    with open('paper/refs_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f'wrote {args.out} ({len(entries)} entries) and paper/refs_metadata.json')
    for a in audit:
        print(f'  {a["key"]:22s} {a.get("year")} {a.get("venue","")[:45]:45s} {a.get("doi","")}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
