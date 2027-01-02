# Reference Audit — `leemgs/iot-ears` manuscript (2026-12-31)

> **What this page gives you:** a live, field-by-field check of all 27 references in the EARS manuscript (`paper/refs.bib` → `paper/main.pdf`) — all real and verified, one entry corrected, and eight notes for the author.

## At a glance

| Metric | Value | Source |
|---|---|---|
| 📚 Bib entries checked | **27** (27 distinct cited keys, 0 uncited, 0 missing) | §1 Audit summary |
| ✅ Verified as real, existing works | **27 / 27** | §1 |
| ✅ OK (incl. 1 bot-blocked URL confirmed manually) | **21** (산출) | counted from §3 rows |
| 🟦 OK* — match plus a note | **5** (산출) | counted from §3 rows |
| 🛠️ Fixed | **1** (`ananya2021comparative`) | §1, §2.1 |
| ❌ Fabricated · retracted | **0 · 0** | §1 |
| 🔗 Identifier types | 16 DOI · 6 arXiv eprint · 5 URL | §1 |
| 📄 Rebuilt PDF | **6** pages (allowance 8), `build.sh --check` PASS | §5 |
| ⚠️ Author-decision notes | **8** (산출) | counted from §4 list |

> [!NOTE]
> Values marked (산출) were counted directly from this file's own rows (§3 table, §4 list); every other value is quoted from §1 or §5. Audit date 2026-12-31 (KST).

### Verification outcome by category

```mermaid
pie showData title Outcome of the 27 references (counted from §3 rows)
    "OK" : 20
    "OK - bot-blocked URL, confirmed manually" : 1
    "OK* - match plus a note" : 5
    "FIXED" : 1
```

### Identifier mix

```mermaid
pie showData title How the 27 entries are identified (from §1)
    "DOI" : 16
    "arXiv eprint" : 6
    "URL" : 5
```

### How the audit was run

```mermaid
flowchart LR
    A["27 entries<br/>paper/refs.bib"] --> B["Crossref REST<br/>by DOI"]
    B --> C["OpenAlex<br/>is_retracted"]
    C --> D["arXiv API<br/>6 preprints"]
    D --> E["doi.org resolution<br/>+ publisher / project pages"]
    E --> F["tools/verify_references.py<br/>27 / 27 pass"]
    F --> G{"Field mismatch?"}
    G -- "1 entry" --> H["Fix ananya2021comparative<br/>+ stale key in tooling"]
    G -- "26 entries" --> I["OK / OK* with note"]
    H --> J["paper/build.sh --check<br/>6 pages, 0 undefined"]
    I --> J
```

> [!TIP]
> The full 27-row verification table in §3 is folded — expand it, or search for the bib key.

---


Scope: `paper/refs.bib`, `paper/main.tex` (`\cite` keys), `paper/main.bbl`, `paper/main.pdf`.
Baseline commit: `41936482b152d70d06115241e0483b93e986a8a4` (main).

Every one of the 27 bibliography entries was checked live on 2026-12-31 (KST) against
Crossref REST (`api.crossref.org/works/{DOI}`), OpenAlex (`api.openalex.org`), the
arXiv API (`export.arxiv.org/api/query`), `doi.org` resolution, and the publisher /
project pages (Springer Nature Link, Zenodo API, JMLR, ISCA Archive via DOI redirect,
Google AI Edge, STMicroelectronics). The repository check
`python3 tools/verify_references.py` was also re-run and passes 27/27.

## 1. Audit summary

| Item | Count |
|---|---:|
| Bibliography entries in `paper/refs.bib` | 27 |
| Citations in `paper/main.tex` (distinct keys) | 27 |
| Uncited entries | 0 |
| Cited keys missing from the bibliography | 0 |
| Duplicate keys / duplicate entries | 0 |
| Entries verified as real, existing works | 27 |
| Fabricated / hallucinated entries | 0 |
| Retracted entries | 0 |
| Entries with bibliographic errors fixed | 1 (`ananya2021comparative`) |
| DOI / URL newly added | 0 (all 27 entries already carried a DOI, arXiv eprint, or URL; all verified live) |
| Identifier breakdown | 16 DOI + 6 arXiv eprint + 5 URL |

Other checks: titles, author lists (names, spelling, order), year, venue, volume,
issue, pages/article number, and DOI/URL target were compared field by field with the
registry records; no other mismatch was found. No retraction/correction notice was
found (OpenAlex `is_retracted = false` for all 16 DOI records; Crossref `update-to` /
`relation` carries no retraction or correction for any entry).

## 2. Modified entries (before / after)

### 2.1 `ananya2021comparative`

The chapter was recorded as an `@article` whose "journal" was the book series
(`Lecture Notes in Computer Science`), omitting the actual proceedings book, the
volume, and the publisher. Springer and Crossref both identify it as a conference
paper in *Advances in Computational Intelligence* (MICAI 2021), Lecture Notes in
Computer Science (LNAI), vol. 13067, Springer, Cham, pp. 81–91.

| Field | Before | After | Evidence |
|---|---|---|---|
| Entry type | `@article` | `@inproceedings` | Crossref record type `book-chapter`; Springer page labels it "Conference paper", "Advances in Computational Intelligence (MICAI 2021)" |
| `journal` / `booktitle` | `journal = {Lecture Notes in Computer Science}` | `booktitle = {{Advances in Computational Intelligence (MICAI 2021), Lecture Notes in Computer Science}}` | <https://link.springer.com/chapter/10.1007/978-3-030-89817-5_6> ("Part of the book series: Lecture Notes in Computer Science ((LNAI, volume 13067))") |
| Volume | — (missing) | `volume = {13067}` | Springer page; Springer "Cite this paper" (LNCS vol 13067) |
| Publisher | — (missing) | `publisher = {Springer}` | Springer page (Springer, Cham); Crossref publisher `Springer International Publishing` |
| Pages | `81--91` | `81--91` (unchanged) | Crossref `page: 81-91`; Springer pp. 81–91 |
| Year | `2021` | `2021` (unchanged) | Springer "First Online: 21 October 2021"; Crossref issued 2021 |
| DOI | `10.1007/978-3-030-89817-5_6` | unchanged | doi.org → Springer chapter, HTTP 200 |
| Authors / title | unchanged | unchanged | Crossref and Springer list Ishrat Jahan Ananya, Sarah Suad, Shadab Hafiz Choudhury, Mohammad Ashrafuzzaman Khan |

Rendered reference after the fix (from `paper/main.bbl`):

> I. J. Ananya, S. Suad, S. H. Choudhury, and M. A. Khan, “A Comparative Study on Approaches to Acoustic Scene Classification Using CNNs,” in *Advances in Computational Intelligence (MICAI 2021), Lecture Notes in Computer Science*, vol. 13067. Springer, 2021, pp. 81–91.

### 2.2 Consistency-only fixes in reference tooling (not citations in the PDF)

| File | Before | After | Basis |
|---|---|---|---|
| `paper/refs_metadata.json` | key `choi2022comparative`, venue `Lecture Notes in Computer Science`, volume `""` | key `ananya2021comparative`, venue `Advances in Computational Intelligence (MICAI 2021), Lecture Notes in Computer Science`, volume `"13067"` | Stale key typo: the DOI `10.1007/978-3-030-89817-5_6` is the Ananya et al. chapter, and the entry key in `refs.bib`/`main.tex` is `ananya2021comparative` |
| `tools/build_bib.py` (`ITEMS`) | `('choi2022comparative', 'doi', '10.1007/978-3-030-89817-5_6')` | `('ananya2021comparative', 'doi', '10.1007/978-3-030-89817-5_6')` | Same stale key typo; DOI itself was correct |

## 3. Complete verification table (all 27 references)

<details>
<summary>Full verification table — all 27 references, one row per reference</summary>


`OK` = title, authors, year, venue, volume/issue, pages and identifier all match the
live registry record. `OK*` = match plus a note. `FIXED` = verified and corrected as
described in §2.

| # | Key | Authors, year | Title | Bib venue / pages | Identifier | Live verification evidence | Status |
|---:|---|---|---|---|---|---|---|
| 1 | `mesaros2016tut` | Mesaros, Heittola, Virtanen, 2016 | TUT database for acoustic scene classification and sound event detection | EUSIPCO 2016, pp. 1128–1132 | DOI 10.1109/eusipco.2016.7760424 | doi.org → IEEE Xplore 7760424; Crossref 200 (proceedings-article, pages 1128-1132); OpenAlex [W2566935005](https://openalex.org/W2566935005) | OK |
| 2 | `mesaros2018overview` | Mesaros, Heittola, Virtanen, 2018 | Acoustic Scene Classification: An Overview of DCASE 2017 Challenge Entries | IWAENC 2018, pp. 411–415 | DOI 10.1109/iwaenc.2018.8521242 | doi.org → IEEE Xplore 8521242; Crossref 200 (pages 411-415); OpenAlex [W2900315145](https://openalex.org/W2900315145) | OK* (Crossref spells "Dcase"; IEEE title uses "DCASE") |
| 3 | `mesaros2016metrics` | Mesaros, Heittola, Virtanen, 2016 | Metrics for Polyphonic Sound Event Detection | Applied Sciences 6(6), art. 162 | DOI 10.3390/app6060162 | doi.org → mdpi.com/2076-3417/6/6/162; Crossref 200 (vol 6, issue 6, page 162); OpenAlex [W2408239454](https://openalex.org/W2408239454) | OK |
| 4 | `mesaros2021tutorial` | Mesaros, Heittola, Virtanen, Plumbley, 2021 | Sound Event Detection: A tutorial | IEEE Signal Processing Magazine 38(5), pp. 67–83 | DOI 10.1109/msp.2021.3090678 | doi.org → IEEE Xplore 9524590; Crossref 200; OpenAlex [W3178592608](https://openalex.org/W3178592608) | OK |
| 5 | `hershey2017cnn` | Hershey et al. (13 authors), 2017 | CNN architectures for large-scale audio classification | ICASSP 2017, pp. 131–135 | DOI 10.1109/icassp.2017.7952132 | doi.org → IEEE Xplore 7952132; Crossref 200 (13 authors, pages 131-135); OpenAlex [W2526050071](https://openalex.org/W2526050071) | OK |
| 6 | `piczak2015esc` | Piczak, 2015 | Environmental sound classification with convolutional neural networks | MLSP 2015, pp. 1–6 | DOI 10.1109/mlsp.2015.7324337 | doi.org → IEEE Xplore 7324337; Crossref 200; OpenAlex [W1972567154](https://openalex.org/W1972567154) | OK |
| 7 | `salamon2017augment` | Salamon, Bello, 2017 | Deep Convolutional Neural Networks and Data Augmentation for Environmental Sound Classification | IEEE Signal Processing Letters 24(3), pp. 279–283 | DOI 10.1109/lsp.2017.2657381 | doi.org → IEEE Xplore 7829341; Crossref 200; OpenAlex [W2509065397](https://openalex.org/W2509065397) | OK |
| 8 | `ananya2021comparative` | Ananya, Suad, Choudhury, Khan, 2021 | A Comparative Study on Approaches to Acoustic Scene Classification Using CNNs | MICAI 2021, Advances in Computational Intelligence, LNCS 13067, pp. 81–91, Springer | DOI 10.1007/978-3-030-89817-5_6 | doi.org → link.springer.com chapter (HTTP 200); Crossref 200 (book-chapter, pages 81-91, authors match); OpenAlex [W3209019709](https://openalex.org/W3209019709); Springer page confirms MICAI 2021 / LNCS vol 13067 | FIXED (§2.1) |
| 9 | `banbury2021mlperftiny` | Banbury et al. (22 authors), 2021 | MLPerf Tiny Benchmark | arXiv preprint arXiv:2106.07597 | arXiv:2106.07597 | arXiv API 200 (published 2021-06-14; 22 authors match); OpenAlex [W3174684282](https://openalex.org/W3174684282) | OK |
| 10 | `lin2020mcunet` | Lin, Chen, Lin, Cohn, Gan, Han, 2020 | MCUNet: Tiny Deep Learning on IoT Devices | arXiv preprint arXiv:2007.10319 | arXiv:2007.10319 | arXiv API 200 (published 2020-07-20; authors match); OpenAlex [W3044604993](https://openalex.org/W3044604993) | OK |
| 11 | `david2021tflm` | David et al. (13 authors), 2020 | TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems | arXiv preprint arXiv:2010.08678 | arXiv:2010.08678 | arXiv API 200 (published 2020-10-17; 13 authors match); OpenAlex [W3093348380](https://openalex.org/W3093348380) | OK* (key says 2021; `year` = 2020 matches arXiv v1) |
| 12 | `lai2018cmsisnn` | Lai, Suda, Chandra, 2018 | CMSIS-NN: Efficient Neural Network Kernels for Arm Cortex-M CPUs | arXiv preprint arXiv:1801.06601 | arXiv:1801.06601 | arXiv API 200 (published 2018-01-19; authors match); OpenAlex [W2784372305](https://openalex.org/W2784372305) | OK |
| 13 | `han2016deepcompression` | Han, Mao, Dally, 2015 | Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding | arXiv preprint arXiv:1510.00149 | arXiv:1510.00149 | arXiv API 200 (published 2015-10-01; authors match; arXiv comment: ICLR 2016 oral); OpenAlex [W2119144962](https://openalex.org/W2119144962) | OK* (key says 2016; `year` = 2015 matches arXiv v1) |
| 14 | `abadi2016tensorflow` | Abadi et al. (22 authors), 2016 | TensorFlow: A system for large-scale machine learning | arXiv preprint arXiv:1605.08695 | arXiv:1605.08695 | arXiv API 200 (published 2016-05-27; 22 authors match); OpenAlex [W2402144811](https://openalex.org/W2402144811) | OK |
| 15 | `jacob2018quantization` | Jacob et al. (8 authors), 2018 | Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | CVPR 2018, pp. 2704–2713 | DOI 10.1109/cvpr.2018.00286 | doi.org → IEEE Xplore 8578384; Crossref 200; OpenAlex [W2777406049](https://openalex.org/W2777406049) | OK |
| 16 | `zhang2018shufflenet` | Zhang, Zhou, Lin, Sun, 2018 | ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices | CVPR 2018, pp. 6848–6856 | DOI 10.1109/cvpr.2018.00716 | doi.org → IEEE Xplore 8578814; Crossref 200; OpenAlex [W2963125010](https://openalex.org/W2963125010) | OK |
| 17 | `sandler2018mobilenetv2` | Sandler, Howard, Zhu, Zhmoginov, Chen, 2018 | MobileNetV2: Inverted Residuals and Linear Bottlenecks | CVPR 2018, pp. 4510–4520 | DOI 10.1109/cvpr.2018.00474 | doi.org → IEEE Xplore 8578572; Crossref 200; OpenAlex [W2963163009](https://openalex.org/W2963163009) | OK |
| 18 | `howard2019mobilenetv3` | Howard et al. (12 authors), 2019 | Searching for MobileNetV3 | ICCV 2019, pp. 1314–1324 | DOI 10.1109/iccv.2019.00140 | doi.org → IEEE Xplore 9008835; Crossref 200; OpenAlex [W2944779197](https://openalex.org/W2944779197) | OK |
| 19 | `kim2021bcresnet` | Kim, Chang, Lee, Sung, 2021 | Broadcasted Residual Learning for Efficient Keyword Spotting | Interspeech 2021, pp. 4538–4542 | DOI 10.21437/interspeech.2021-383 | doi.org → isca-archive.org/interspeech_2021/kim21l_interspeech.html; Crossref 200; OpenAlex [W3196496149](https://openalex.org/W3196496149) | OK |
| 20 | `lin2023tinyml` | Lin, Zhu, Chen, Wang, Han, 2023 | Tiny Machine Learning: Progress and Futures [Feature] | IEEE Circuits and Systems Magazine 23(3), pp. 8–34 | DOI 10.1109/mcas.2023.3302182 | doi.org → IEEE Xplore 10284551; Crossref 200; OpenAlex [W4387609230](https://openalex.org/W4387609230) | OK |
| 21 | `park2019specaugment` | Park et al. (7 authors), 2019 | SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition | Interspeech 2019, pp. 2613–2617 | DOI 10.21437/interspeech.2019-2680 | doi.org → isca-archive.org/interspeech_2019/park19e_interspeech.html; Crossref 200; OpenAlex [W2936774411](https://openalex.org/W2936774411) | OK |
| 22 | `mcFee2015librosa` | McFee et al. (7 authors), 2015 | librosa: Audio and Music Signal Analysis in Python | Proc. Python in Science Conference (SciPy), pp. 18–24 | DOI 10.25080/majora-7b98e3ed-003 | doi.org → proceedings.scipy.org/articles/Majora-7b98e3ed-003; Crossref 200; OpenAlex [W2191779130](https://openalex.org/W2191779130) | OK |
| 23 | `pedregosa2011sklearn` | Pedregosa et al. (16 authors), 2011 | Scikit-learn: Machine learning in Python | Journal of Machine Learning Research 12, pp. 2825–2830 | URL https://jmlr.org/papers/v12/pedregosa11a.html | HTTP 200; JMLR page title "Scikit-learn: Machine Learning in Python", vol. 12 (2011), pp. 2825−2830, authors match | OK |
| 24 | `stxcubeai` | STMicroelectronics, 2022 | X-CUBE-AI: AI expansion pack for STM32CubeMX | ST product page | URL https://www.st.com/en/embedded-software/x-cube-ai.html | HTTP 200 (curl with browser UA; page fetched 2026-12-31); title "X-CUBE-AI \| Product - STMicroelectronics"; descriptor "AI expansion pack for STM32CubeMX" | OK* (year not stated on page; see §4) |
| 25 | `stiotnode` | STMicroelectronics, 2022 | B-L475E-IOT01A: Discovery kit for IoT node with STM32L4 IoT connectivity | ST product page | URL https://www.st.com/en/evaluation-tools/b-l475e-iot01a.html | HTTP 200; page title "B-L475E-IOT01A \| Product - STMicroelectronics"; product is the STM32L4 Discovery kit IoT node | OK* (title is a paraphrase of ST's descriptor; year not stated on page) |
| 26 | `tflitequant` | Google AI Edge, 2026 | Post-training quantization | Google AI Edge documentation | URL https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_quantization | HTTP 200; page title "Post-training quantization \| Google AI Edge \| Google for Developers"; body is the LiteRT/TFLite post-training quantization guide | OK |
| 27 | `tutzenodo` | Mesaros, Heittola, Virtanen, 2016 | TUT Acoustic scenes 2016, Development dataset | Zenodo dataset | URL https://zenodo.org/records/45739; DOI 10.5281/zenodo.45739 | HTTP 200 (page); Zenodo API record 45739: title match, publication_date 2016-02-08, creators Annamaria Mesaros / Toni Heittola / Tuomas Virtanen, DOI 10.5281/zenodo.45739 | OK (repo script marks `OK_BOT_BLOCKED` for scripted GET; confirmed via Zenodo API and page fetch) |

</details>


## 4. Conflicts and author-decision notes

1. **Ananya entry venue (fixed).** The old `@article` form printed only the series name
   "Lecture Notes in Computer Science" without the proceedings book, volume or
   publisher. It was changed to `@inproceedings` with the MICAI 2021 book title,
   LNCS/LNAI vol. 13067 and Springer publisher. Title, authors, year, pages and DOI
   were already correct and are unchanged. No other reference needed a content change.
2. **arXiv preprints vs. later proceedings versions.** Six entries cite arXiv
   preprints and match their arXiv records exactly. Two arXiv records note later
   conference publication: `han2016deepcompression` (arXiv comment: ICLR 2016 oral)
   and `lin2020mcunet` (arXiv comment: NeurIPS 2020 spotlight). They were left as
   arXiv citations because the fields were verified against the cited arXiv record;
   the author may switch to the proceedings versions if preferred.
3. **Undated vendor web pages.** `stxcubeai` and `stiotnode` carry `year = {2022}`,
   while the live ST pages show no publication year (only a 2026 copyright footer)
   and the entry notes "Accessed 18 Dec. 2026". No publication date exists on the
   page to verify or contradict 2022, so the year was left unchanged; the author may
   prefer to use the access year 2026 (as `tflitequant` does) for consistency.
4. **`stxcubeai` product status (information only).** The live ST X-CUBE-AI page now
   shows an "NRND — Not recommended for New Design" banner. This does not affect the
   citation's accuracy, but the author may want to know for the deployment section.
5. **`stiotnode` title.** The BibTeX title is a paraphrase ("Discovery kit for IoT
   node with STM32L4 IoT connectivity") rather than ST's exact descriptor ("STM32L4
   Discovery kit IoT node, low-power wireless, BLE, NFC, SubGHz, Wi-Fi"). The product
   ID and description are correct, so it was left unchanged.
6. **Key-name year vs. year field.** `david2021tflm` has `year = {2020}` (matching
   arXiv 2010.08678, first posted 2020-10-17) and `han2016deepcompression` has
   `year = {2015}` (matching arXiv 1510.00149, first posted 2015-10-01); the BibTeX
   keys contain 2021/2016. Keys are identifiers, not printed metadata; no change.
7. **Stale generator key.** `tools/build_bib.py` and `paper/refs_metadata.json`
   referred to the Ananya chapter as `choi2022comparative` (same DOI, wrong key).
   Both were corrected to `ananya2021comparative` so regenerated metadata matches the
   cited key; `refs_metadata.json` also now lists the MICAI 2021 venue and vol. 13067.
8. **`tutzenodo` URL.** The repository script reports `OK_BOT_BLOCKED` because Zenodo
   answers scripted requests with its bot wall; the record, DOI, title, creators and
   publication date were verified through the Zenodo API (`zenodo.org/api/records/45739`)
   and the public record page (HTTP 200).

## 5. Build verification

- Toolchain: the repo's own `paper/build.sh` (pdflatex → bibtex → pdflatex ×2) with
  pdfTeX 3.141592653-2.6-1.40.29 (TeX Live 2026) and IEEEtran.bst 1.14.
  (Tectonic 0.15.0/XeTeX cannot include the template's `LOGO-jsen-web.eps` and
  substitutes Times metrics, which changes the page count; the pdflatex path
  reproduces the committed artifact's text and 6-page layout exactly before the
  edit — only the PDF creation timestamp differs.)
- `./build.sh --check`: **PASS** — 6 pages (free allowance 8), 0 margin violations,
  0 content overfull boxes, 0 undefined citations/references, 27 references,
  abstract 249 words, 9 keywords.
- `python3 tools/verify_references.py`: **PASS** — `entries=27 verified=27 problems=0
  uncited=[] missing=[]` (1 `OK_BOT_BLOCKED` for `tutzenodo`, manually confirmed).
- `paper/main.pdf` after the fix: 6 pages, 409,302 bytes,
  SHA-256 `abbad077e02d11dc1954022bbf325314eca8933c04b43d644dbbc79247f5ebcb`,
  0 occurrences of `??` in the extracted text.
- `paper/main.bbl` was regenerated from the corrected `paper/refs.bib`; only the
  Ananya bibitem changed. `paper/refs_verification.json` was refreshed
  (only the `type` of the Ananya entry changed to `inproceedings`).
