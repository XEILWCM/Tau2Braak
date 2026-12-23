# Tau2Braak project page

Static site in the design of the IntelX page (https://irvlutd.github.io/IntelX/): same layout, fonts (Newsreader,
IBM Plex Sans, JetBrains Mono), generic CSS rules and script behaviour, with the Tau2Braak palette.

Address scheme, as IntelX (repo IRVLUTD/IntelX -> https://irvlutd.github.io/IntelX/):
repo **XEILWCM/Tau2Braak** -> **https://xeilwcm.github.io/Tau2Braak/** (the path is case-sensitive).

Layout: `index.html`, `static/css/site.css`, `static/js/site.js`, `static/img/` (figures, author photos, icons,
social preview), `static/video/` (teaser, main video, method/result loops and posters), `.nojekyll`.
Preview locally: `python -m http.server 8765` in this folder.

Content: the arXiv version of the paper (main2.tex): title, author block with the ADNI by-line, abstract, Fig. 1 and
Fig. 2 with their captions, Table 3 (7-stage accuracy, five-fold means), Table 4's sampling time, and the
acknowledgements (NIH, ADNI, NACC/SCAN). The loops are cut from the narrated main video (caption band cropped,
silent); the qualitative loop shows internal held-out scans only.

Placeholders (search index.html for data-placeholder):
- ARXIV_LINK: the arXiv button ("Coming Soon").
- BIBTEX: the BibTeX entry ("Coming soon" note).
- Author photos (21 Dec): all five in static/img/authors/, square crops of each author's official portrait; names link
  to those pages: Saurav Dosi (IntelX page photo, sauravdosi.com), Wanbin Tan (UF Medical Physics resident page),
  Hassan Rivaz (users.encs.concordia.ca/~hrivaz), Gloria Chiang and Amir H. Goldan (their Weill Cornell Radiology
  lab pages). If a photo is ever missing, the initials show.

Deploy: put this folder in the XEILWCM/Tau2Braak repo (repo root or /docs) and enable GitHub Pages for that
branch/folder. Largest file: static/video/tau2braak_video.mp4, 42 MB (under GitHub's 50 MB warning size).
