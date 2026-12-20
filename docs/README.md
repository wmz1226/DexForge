# DexForge project website

Static project page for DexForge (ICLR 2027). The header shows the authors, the venue and the links to the paper (arXiv PDF), its arXiv page and the code. Retargeting Result contains ContactAware and ForceAware, followed by a separate real-world demonstration section and the BibTeX entry (Citation; its Copy button is `assets/citation.js`). The code link points to the retargeting implementation in this repository.

The author header includes numbered affiliations (1: Tongji University; 2: Shanghai Research Institute for Intelligent Autonomous Systems; 3: Purdue University; 4: Nanyang Technological University, Singapore) and identifies Kun Cao as the corresponding author. Logos in `assets/affiliations/` come from the official [Tongji University](https://xxgk.tongji.edu.cn/index.php?classid=3080&newsid=6829&t=show), [SRIAS](https://srias.tongji.edu.cn/), [Purdue University](https://www.purdue.edu/brand-studio/brand/logos-usage/), and [NTU Singapore](https://www.ntu.edu.sg/) websites and retain their respective owners' rights; the ICLR mark (`assets/iclr.svg`) is the conference's own, from [iclr.cc](https://iclr.cc/), and the arXiv and GitHub button icons are from [Simple Icons](https://simpleicons.org/) (CC0). The SRIAS image is displayed without its website decoration using CSS; the source image is unchanged.

No build step or external dependencies are required. Preview from the repository root with `python -m http.server 8000`, then open `http://localhost:8000/docs/`.

To publish, open repository **Settings → Pages**, select **Deploy from a branch**, choose **main** and **/docs**, and save. The site address is https://wmz1226.github.io/DexForge/.

Select a hand to browse results. Click a video for the high-resolution view; press Escape to close it. Expand opens a panorama with pan and zoom. Playback respects reduced-motion preferences.

The ContactAware and ForceAware galleries are curated independently. These qualitative examples are not an aggregate success-rate evaluation. Videos retain their source timing; the panoramas use 15 fps and loop shorter clips at their original speed. Real-world previews use 720p and enlarged views use 1080p.
