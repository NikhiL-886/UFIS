# Attribution & Licenses

> **Disclaimer:** Models and training code are by the original authors. This project integrates and evaluates them.

## Integrated Repositories

### 1. BiRefNet
- **Repository:** https://github.com/ZhengPeng7/BiRefNet
- **Commit Hash:** `7982911c8eaf343995f73bf7d73f48a9a0e4fef6`
- **Paper:** Peng Zheng, Dehong Gao, Deng-Ping Fan, Li Liu, Jorma Laaksonen, Wanli Ouyang, and Nicu Sebe. *Bilateral Reference for High-Resolution Dichotomous Image Segmentation.* CAAI Artificial Intelligence Research, 3:9150038, 2024. (`arXiv:2401.03407`)
- **License:** MIT License (`third_party/BiRefNet/LICENSE`)

```text
MIT License

Copyright (c) 2024 ZhengPeng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

**Citation:**
```bibtex
@article{zheng2024birefnet,
  title={Bilateral Reference for High-Resolution Dichotomous Image Segmentation},
  author={Zheng, Peng and Gao, Dehong and Fan, Deng-Ping and Liu, Li and Laaksonen, Jorma and Ouyang, Wanli and Sebe, Nicu},
  journal={CAAI Artificial Intelligence Research},
  volume={3},
  pages={9150038},
  year={2024}
}
```

### 2. HQ-SAM (`sam-hq`)
- **Repository:** https://github.com/SysCV/sam-hq
- **Commit Hash:** `e696978d60352dc9a26b12631cd91781502c6546`
- **Paper:** Lei Ke, Mingqiao Ye, Martin Danelljan, Yifan Liu, Yu-Wing Tai, Chi-Keung Tang, and Fisher Yu. *Segment Anything in High Quality.* NeurIPS, 2023. (`arXiv:2306.01567`)
- **License:** Apache License, Version 2.0 (`third_party/sam-hq/LICENSE`)

```text
Apache License, Version 2.0, January 2004
http://www.apache.org/licenses/
(Full license text preserved in third_party/sam-hq/LICENSE)
```

**Citation:**
```bibtex
@inproceedings{sam_hq,
  title={Segment Anything in High Quality},
  author={Ke, Lei and Ye, Mingqiao and Danelljan, Martin and Liu, Yifan and Tai, Yu-Wing and Tang, Chi-Keung and Yu, Fisher},
  booktitle={NeurIPS},
  year={2023}
}
```

### 3. Segment Anything (Plain SAM Baseline)
- **Repository:** https://github.com/facebookresearch/segment-anything
- **Commit Hash:** `dca509fe793f601edb92606367a655c15ac00fdf`
- **Paper:** Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, and Ross Girshick. *Segment Anything.* `arXiv:2304.02643`, 2023.
- **License:** Apache License, Version 2.0 (`third_party/segment-anything/LICENSE`)

```text
Apache License, Version 2.0, January 2004
http://www.apache.org/licenses/
(Full license text preserved in third_party/segment-anything/LICENSE)
```

**Citation:**
```bibtex
@article{kirillov2023segany,
  title={Segment Anything},
  author={Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  journal={arXiv:2304.02643},
  year={2023}
}
```

## Datasets & Sample Media
- **Sample images & video clip:** Verified freely licensed media (`CC0`, `CC BY`, `CC BY-SA`, `Public Domain`) downloaded via the Wikimedia Commons API. Full titles, authors, licenses, and source URLs are recorded in `data/samples/SOURCES.md`.
- **DIS5K (`DIS_VD` validation subset via `nobg/DIS5K`):** Xuebin Qin et al., *Highly Accurate Dichotomous Image Segmentation*, ECCV 2022 (`https://huggingface.co/datasets/nobg/DIS5K`).
- **NC4K (`test` subset via `nobg/NC4K`):** Yunqiu Lv et al., *Simultaneously Localize, Segment and Rank the Camouflaged Objects*, CVPR 2021 (`https://huggingface.co/datasets/nobg/NC4K`).
- **P3M-10K (`P3M_500_NP` subset via `nobg/P3M-10K`):** Jizhizi Li et al., *Privacy-Preserving Portrait Matting*, ACM MM 2021 (`https://huggingface.co/datasets/nobg/P3M-10K`).
- **DUTS (`test` subset via `nobg/DUTS`):** Lijun Wang et al., *Learning to Detect Salient Objects with Image-Level Supervision*, CVPR 2017 (`https://huggingface.co/datasets/nobg/DUTS`).
- **DAVIS 2017 (`val` 480p 6-sequence subset via `yinloonga/DAVIS_2017`):** Jordi Pont-Tuset et al., *The 2017 DAVIS Challenge on Video Object Segmentation*, `arXiv:1704.00675` (`https://huggingface.co/datasets/yinloonga/DAVIS_2017`).

---

## Text-Prompted Video Segmentation Models & Repositories

> **Models are by the original authors; this project integrates and evaluates them.**

| Repository | Upstream URL | Pinned Commit (`third_party/`) | License Header (`LICENSE`) |
|---|---|---|---|
| **Grounded-SAM-2** | `https://github.com/IDEA-Research/Grounded-SAM-2` | `b7a9c29f196edff0eb54dbe14588d7ae5e3dde28` | `Apache License, Version 2.0, January 2004 (http://www.apache.org/licenses/)` |
| **GroundingDINO** | `https://github.com/IDEA-Research/GroundingDINO` | `856dde20aee659246248e20734ef9ba5214f5e44` | `Apache License, Version 2.0, January 2004 (http://www.apache.org/licenses/)` |
| **SAM 2 (sam2)** | `https://github.com/facebookresearch/sam2` | `2b90b9f5ceec907a1c18123530e92e794ad901a4` | `Apache License, Version 2.0, January 2004 (http://www.apache.org/licenses/)` |

- **Weights cached / used:**
  - `IDEA-Research/grounding-dino-tiny` (`model.safetensors`, Hugging Face Hub cache in `weights/hf_cache/`).
  - `sam2.1_hiera_tiny.pt` (`weights/sam2.1_hiera_tiny.pt`, Apache-2.0 via Meta AI SAM 2.1 release).
- **Optional SAM 3 backend (`facebookresearch/sam3`):** Skipped (gated weights under custom SAM License and GPU/VRAM requirements exceed the local 6 GB RTX 3050 / storage budget).

### Additional Citations

```bibtex
@article{liu2023grounding,
  title={Grounding dino: Marrying dino with grounded pre-training for open-set object detection},
  author={Liu, Shilong and Zeng, Zhaoyang and Ren, Tianhe and Li, Feng and Zhang, Hao and Yang, Jie and Li, Chunyuan and Yang, Jianwei and Su, Hang and Zhu, Jun and others},
  journal={arXiv preprint arXiv:2303.05499},
  year={2023}
}

@article{ravi2024sam2,
  title={SAM 2: Segment Anything in Images and Videos},
  author={Ravi, Nikhila and Gabeur, Valentin and Hu, Yuan-Ting and Hu, Ronghang and Ryali, Chaitanya and Ma, Tengyu and Khedr, Haitham and R{\"a}dle, Roman and Rolland, Chloe and Gustafson, Laura and Mintun, Eric and Pan, Junting and Alwala, Kalyan Vasudev and Carion, Nicolas and Wu, Chao-Yuan and Girshick, Ross and Doll{\'a}r, Piotr and Feichtenhofer, Christoph},
  journal={arXiv preprint arXiv:2408.00714},
  url={https://arxiv.org/abs/2408.00714},
  year={2024}
}

@misc{ren2024grounded,
  title={Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks},
  author={Tianhe Ren and Shilong Liu and Ailing Zeng and Jing Lin and Kunchang Li and He Cao and Jiayu Chen and Xinyu Huang and Yukang Chen and Feng Yan and Zhaoyang Zeng and Hao Zhang and Feng Li and Jie Yang and Hongyang Li and Qing Jiang and Lei Zhang},
  year={2024},
  eprint={2401.14159},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```
