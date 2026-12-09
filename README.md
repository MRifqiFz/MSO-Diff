<div align="center">

# MSO-Diff: Tuning-Free Controlled Multi-Subject and Multi-Object Personalization in Text-to-Image Diffusion Models

**[Muhammad Rifqi Fauzi](https://orcid.org/0009-0004-5391-185X)<sup>1</sup>, [Novanto Yudistira](https://orcid.org/0000-0001-5330-5930)<sup>1</sup>, [Gembong Edhi Setyawan](https://orcid.org/0000-0003-4989-8272)<sup>1</sup>, [Yuta Nakashima](https://orcid.org/0000-0001-8000-3567)<sup>2</sup>**

<sup>1</sup>Universitas Brawijaya, Malang, Indonesia &nbsp;&nbsp; <sup>2</sup>University of Osaka, Osaka, Japan

**Accepted at ACCV 2026**

[![Project Page](https://img.shields.io/badge/Project-Page-2563eb?style=for-the-badge&logo=githubpages&logoColor=white)](https://mrifqifz.github.io/MSO-Diff/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.01052-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.01052)
[![Venue](https://img.shields.io/badge/Venue-ACCV%202026-0f172a?style=for-the-badge)](https://arxiv.org/abs/2612.01052)
[![Code](https://img.shields.io/badge/Code-Coming%20Soon-64748b?style=for-the-badge&logo=github&logoColor=white)](#release-status)

</div>

---

## Teaser

<table align="center">
  <tr>
    <td align="center" width="33%">
      <img src="docs/assets/figs/ref_3.png" alt="Reference Concepts" width="100%" />
      <br />
      <b>Reference Concepts</b>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/figs/ablation_msmo_vanilla.png" alt="Vanilla MRSA" width="100%" />
      <br />
      <b>Vanilla MRSA (Identity Bleeding)</b>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/figs/ablation_msmo_full.png" alt="MSO-Diff (Ours)" width="100%" />
      <br />
      <b>MSO-Diff (Ours)</b>
    </td>
  </tr>
</table>

<p align="center">
  <i>Target Prompt: “A man wearing a scarf, a woman wearing a hat.”</i>
</p>

---

## News

- **[2026-12]** Our paper is now available on [arXiv (`2612.01052`)](https://arxiv.org/abs/2612.01052).
- **[2026-11]** Our [Project Page](https://mrifqifz.github.io/MSO-Diff/) is live.
- **[2026]** **MSO-Diff** has been accepted to **ACCV 2026**!

---

## Abstract

Text-to-image diffusion models can personalize a single subject with high fidelity, but they remain unreliable when several reference subjects and wearable objects must coexist in one image. The main failure modes are **identity bleeding**, where visual features of different references mix through self-attention, and **attribute leakage**, where accessories or attributes are attached to the wrong subject through unconstrained cross-attention.

We present **MSO-Diff**, a tuning-free attention-routing framework that jointly separates reference identity flow and subject-object token binding with **zero additional trainable parameters**. Its **Multi-Object-Subject Attention Module (MOSAM)** combines two inference-time interventions applied exclusively in the six deepest U-Net decoder blocks ($\Psi = \{10..15\}$):

1. **Multi-Object-Subject Self-Attention (MOSSA):** Routes reference key-value features only to their assigned target bounding boxes via a pre-Softmax hard spatial logit penalty ($\gamma_{\text{hard}} = -10^9$) while discarding reference queries and applying soft context blending ($\alpha = 0.85$).
2. **Token Group Cross-Attention (TGCA):** Binds subject nouns and wearable accessory token groups $\mathcal{G} = \{(g_j, B_{k_j})\}$ to the owner's spatial region through local boosting ($+\beta_j$) and out-of-region suppression ($\gamma_{\text{hard}} = -10^9$), while leaving global prompt tokens unconstrained.

---

## Method Overview

<p align="center">
  <img src="docs/assets/figs/MSO-Diff-Architecture.png" alt="MSO-Diff Architecture" width="100%" />
</p>

- **MOSSA (Self-Attention Identity Router):**

$$\text{Attn}(Q_{\text{tgt}}, K_{\text{cat}}, V_{\text{cat}}) = \text{Softmax}\!\left(M_w \odot \frac{Q_{\text{tgt}} K_{\text{cat}}^T}{\sqrt{d}} + P\right) V_{\text{cat}}$$

where $P(x, y) = 0$ if $x \in \tilde{B}_i, y \in \mathcal{K}_{\text{ref},i}$ (or $y \in \mathcal{K}_{\text{target}}$) and $P(x, y) = \gamma_{\text{hard}} = -10^9$ otherwise.

- **TGCA (Cross-Attention Token Router):**

$$\text{CrossAttn}(Q, K_{\text{text}}, V_{\text{text}}) = \text{Softmax}\!\left(\frac{Q K_{\text{text}}^T}{\sqrt{d}} + P_{\text{text}}\right) V_{\text{text}}$$

where $P_{\text{text}}(x, t) = +\beta_j$ for $(x \in \tilde{B}_{k_j}, t \in g_j)$, $\gamma_{\text{hard}} = -10^9$ for $(x \notin \tilde{B}_{k_j}, t \in g_j)$, and $0$ for global prompt tokens.

---

## Key Empirical Results

Evaluated across **40 controlled scenarios × 5 shared seeds** covering Single-Subject Single-Object (**SSSO**), Multi-Subject (**MS**), and Multi-Subject Multi-Object (**MSMO**, including 10 counterfactual accessory swaps). **Bold** = best, <u>underline</u> = second best.

### Multi-Subject Multi-Object (MSMO)

| Method | CLIP-I ↑ | DINOv2 ↑ | CLIP-T ↑ | IoU<sub>tgt</sub> ↑ | ArcFace ↑ | FDF ↓ | LBS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MSO-Diff (Ours)** | <u>0.649</u> | **0.471** | <u>0.234</u> | **0.944** | **0.477** | **0.010** | **0.176** |
| FreeCustom | 0.588 | 0.332 | 0.202 | 0.000 | <u>0.162</u> | 0.050 | 0.000 |
| FastComposer | 0.634 | 0.303 | 0.224 | 0.190 | 0.165 | <u>0.060</u> | 0.047 |
| MS-Diffusion | **0.659** | <u>0.343</u> | **0.257** | <u>0.260</u> | 0.078 | 0.194 | <u>0.078</u> |

### Multi-Subject Only (MS)

| Method | CLIP-I ↑ | DINOv2 ↑ | CLIP-T ↑ | IoU<sub>tgt</sub> ↑ | ArcFace ↑ | FDF ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MSO-Diff (Ours)** | 0.725 | **0.716** | **0.230** | **0.659** | **0.519** | **0.000** |
| FreeCustom | 0.585 | 0.448 | 0.214 | 0.253 | 0.122 | 0.040 |
| FastComposer | 0.716 | 0.518 | 0.214 | 0.447 | <u>0.246</u> | **0.000** |
| MIP-Adapter | <u>0.730</u> | 0.505 | 0.163 | 0.178 | 0.087 | 0.594 |
| MS-Diffusion | **0.746** | <u>0.590</u> | <u>0.225</u> | <u>0.622</u> | 0.204 | 0.078 |

### Single-Subject Single-Object (SSSO)

| Method | CLIP-I ↑ | DINOv2 ↑ | CLIP-T ↑ | IoU<sub>tgt</sub> ↑ | ArcFace ↑ | FDF ↓ | LBS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MSO-Diff (Ours)** | **0.702** | **0.488** | 0.222 | **0.403** | **0.451** | 0.040 | <u>0.992</u> |
| FreeCustom | 0.702 | 0.458 | 0.211 | 0.370 | <u>0.382</u> | **0.000** | 0.986 |
| FastComposer | 0.695 | 0.408 | 0.199 | 0.255 | 0.261 | **0.000** | 0.935 |
| MIP-Adapter | 0.701 | <u>0.468</u> | <u>0.219</u> | 0.330 | 0.126 | **0.000** | **0.996** |
| MS-Diffusion | 0.684 | 0.451 | **0.242** | <u>0.372</u> | 0.116 | 0.156 | 0.991 |

### Diagnostic Component Ablation (MSMO)

| Configuration | DINOv2 ↑ | CLIP-I ↑ | LBS ↑ | IoU<sub>tgt</sub> ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Vanilla (Both Off) | 0.332 | 0.588 | 0.000 | 0.000 |
| MOSSA Only (w/o TGCA) | 0.442 | 0.641 | 0.048 | 0.902 |
| TGCA Only (w/o MOSSA) | 0.336 | 0.591 | 0.154 | 0.684 |
| **Full MSO-Diff (Ours)** | **0.471** | **0.649** | **0.176** | **0.944** |

> **Orthogonal Roles:** Removing **MOSSA** causes severe identity bleeding (DINOv2 drops from `0.471` → `0.336`), while removing **TGCA** collapses localized accessory binding (LBS drops from `0.176` → `0.048`). See more qualitative examples on the [Project Page](https://mrifqifz.github.io/MSO-Diff/).

---

## Release Status

- [x] Publish paper on [arXiv (`2612.01052`)](https://arxiv.org/abs/2612.01052)
- [x] Launch [Project Page](https://mrifqifz.github.io/MSO-Diff/)
- [ ] Release official inference code and evaluation scripts

---

## Citation

If you find **MSO-Diff** useful in your research, please consider citing our paper:

```bibtex
@inproceedings{fauzi2026msodiff,
  title={MSO-Diff: Tuning-Free Controlled Multi-Subject and Multi-Object Personalization in Text-to-Image Diffusion Models},
  author={Fauzi, Muhammad Rifqi and Yudistira, Novanto and Setyawan, Gembong Edhi and Nakashima, Yuta},
  booktitle={Proceedings of the Asian Conference on Computer Vision (ACCV)},
  year={2026},
  eprint={2612.01052},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.01052}
}
```

---

## Acknowledgements

This project builds upon insights and open-source foundations from [FreeCustom](https://aim-uofa.github.io/FreeCustom/), [ToMe](https://github.com/hutaiHang/ToMe), [Stable Diffusion](https://github.com/CompVis/stable-diffusion), and the project page template from [Nerfies](https://github.com/nerfies/nerfies.github.io).
