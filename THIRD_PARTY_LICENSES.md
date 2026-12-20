# Third-Party Licenses and Citations

This repository embeds optional pre-trained neural network weights behind the
opt-in `upscale-x4` Cargo feature (`crates/zensr/weights/dscf26_x4_f16.raw`).

## DSCF26 ×4 Super-Resolution Weights (`upscale-x4`)

- **Upstream repository:** https://github.com/Yaozzz666/DSCF-SR
- **Upstream commit:** `ef4a32d01b792120707d4cfd64f3993789a84d53`
- **Upstream checkpoint:** `model_zoo/team23_DSCF.pth`
  (SHA-256 `239e76bc4e4e738491c3963805c0a79f524400acf5fbde34b2cb1a855dd62cb1`)
- **Converted f16 artifact:** `crates/zensr/weights/dscf26_x4_f16.raw`
  (261,656 bytes, 130,828 parameters, SHA-256
  `40451edb327deab28e736c4a204cd879b982d30477795e91d26a1171c3348616`)
- **License:** MIT License (verbatim text below, also retained in
  `crates/zensr/weights/LICENSE-DSCF26-MIT`)

### Citation

```bibtex
@inproceedings{Chai2025DistillationSupervisedCL,
  title={Distillation-Supervised Convolutional Low-Rank Adaptation for Efficient Image Super-Resolution},
  author={Xinning Chai and Yao Zhang and Yuxuan Zhang and Zhengxue Cheng and Yingsheng Qin and Yucai Yang and Li Song},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops (NTIRE 2025)},
  year={2025},
  eprint={2504.11271},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2504.11271}
}
```

### License Text (MIT)

```text
MIT License

Copyright (c) 2025 BinRen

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
