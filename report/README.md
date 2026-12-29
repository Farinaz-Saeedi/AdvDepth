# Adversarial Attacks on Monocular Depth Estimation

Research repository for studying physical adversarial attacks against autonomous vehicle perception, with a focus on monocular depth estimation (MDE).

**Authors:** Fatemeh Saeidi, Pouya Tavakoli  
**Affiliation:** Bu-Ali Sina University

## Project Status

- [x] Phase 1: Literature review of 13 papers (completed; report written in Persian).
- [ ] Phase 2: Experimental setup and implementation.
- [ ] Further phases: To be planned.

## Repository Structure

The repository is organized into two main parts:

- `report/`: LaTeX source files, figures, references, and documentation for the literature review.
- Future implementation components (e.g., source code, experiments, and notebooks) will be added as the research progresses.

## Getting Started

1. Clone the repository:

   ```bash
   git clone https://github.com/Farinaz-Saeedi/AdvDepth.git
   cd AdvDepth
   ```

2. Install LaTeX and the required fonts, B Nazanin and Times New Roman. See [Install](report/docs/GUIDE.md#1-install) for instructions.

3. Build the report:

   ```bash
   cd report
   make
   ```

   The generated PDF will be available at `report/build/main.pdf` relative to the repository root.

4. To work without the required fonts locally, remove `strictfonts` from `report/main.tex` temporarily. Do not commit this local change.


## Report Structure

| To change | Edit |
|---|---|
| A paper's review | Its file in `report/chapters/` |
| The abstract | `report/frontmatter/abstract-fa.tex` |
| References | `report/references.bib` |
| Images | `report/figures/` |
| Title, authors, and date | `report/config/metadata.tex` |
| Colour, fonts, and chapter styling | `report/config/theme.tex` |
| Chapter order or a new chapter | `report/main.tex` |

Additional documentation:

- [Cheat Sheet](report/docs/CHEATSHEET.md)
- [Full Guide](report/docs/GUIDE.md)

## Adding a Paper

1. Add its entry to `report/references.bib` with a key such as `zheng2024physical` (first author, year, first word).
2. Create the next numbered file in `report/chapters/`, using an existing chapter as a model.
3. Add its `\include{...}` line to `report/main.tex`.
4. Put its images in `report/figures/`, using descriptive filenames.
5. Add a row to the Papers Reviewed table below.

Keep paper PDFs in a local `report/papers/` directory. This directory is ignored by Git because the papers may be subject to publisher copyright.

## Papers Reviewed

"Ch." refers to the chapter number in the report.

### Surveys

| Ch. | Paper | Venue | Link |
|---|---|---|---|
| 2 | Attacks in Adversarial Machine Learning: A Systematic Survey from the Life-cycle Perspective | arXiv, 2024 | [arXiv:2302.09457](https://arxiv.org/abs/2302.09457) |
| 3 | Toward Robust 3D Perception for Autonomous Vehicles: A Review of Adversarial Attacks and Countermeasures | IEEE T-ITS, 2024 | [DOI](https://doi.org/10.1109/TITS.2024.3456293) |
| 4 | Adversarial and Backdoor Threats in Autonomous-Vehicle and Embodied-AI Systems | IEEE SOCC, 2025 | [DOI](https://doi.org/10.1109/SOCC66126.2025.11235443) |

### Attacks on Vehicle Detectors

| Ch. | Paper | Venue | Link |
|---|---|---|---|
| 5 | ACTIVE: Towards Highly Transferable 3D Physical Camouflage for Universal and Robust Vehicle Evasion | ICCV, 2023 | [arXiv:2308.07009](https://arxiv.org/abs/2308.07009) |
| 6 | CNCA: Toward Customizable and Natural Generation of Adversarial Camouflage for Vehicle Detectors | arXiv, 2024 | [arXiv:2409.17963](https://arxiv.org/abs/2409.17963) |
| 7 | RAUCA: A Novel Physical Adversarial Attack on Vehicle Detectors via Robust and Accurate Camouflage Generation | ICML, 2024 | [arXiv:2402.15853](https://arxiv.org/abs/2402.15853) |

### Defence for Depth Estimation

| Ch. | Paper | Venue | Link |
|---|---|---|---|
| 8 | Self-supervised Adversarial Training of Monocular Depth Estimation against Physical-World Attacks | IEEE TPAMI, 2024 | [arXiv:2406.05857](https://arxiv.org/abs/2406.05857) |

### Attacks on Depth Estimation

| Ch. | Paper | Venue | Link |
|---|---|---|---|
| 9 | Beware of Road Markings: A New Adversarial Patch Attack to Monocular Depth Estimation (AdvRM) | NeurIPS, 2024 | [DOI](https://doi.org/10.52202/079017-2162) |
| 10 | Physical Attack on Monocular Depth Estimation with Optimal Adversarial Patches | ECCV, 2022 | [arXiv:2207.04718](https://arxiv.org/abs/2207.04718) |
| 11 | Physical Adversarial Attack on Monocular Depth Estimation via Shape-Varying Patches (ASP) | arXiv, 2024 | [arXiv:2407.17312](https://arxiv.org/abs/2407.17312) |
| 12 | DepthCloak: Projecting Optical Camouflage Patches for Erroneous Monocular Depth Estimation of Vehicles | ACM MM, 2024 | [DOI](https://doi.org/10.1145/3664647.3681474) |
| 13 | Cheating Stereo Matching in Full-scale: Physical Adversarial Attack against Binocular Depth Estimation in Autonomous Driving | AAAI, 2026 | [DOI](https://doi.org/10.1609/aaai.v40i16.38320) |
| 14 | Physical 3D Adversarial Attacks against Monocular Depth Estimation in Autonomous Driving (3D²Fool) | CVPR, 2024 | [DOI](https://doi.org/10.1109/CVPR52733.2024.02308) |

## Before Sharing or Publishing

Many figures in `report/figures/` are sourced from the reviewed papers. Check their copyright and reuse permissions before making the repository public or distributing the report.

## Report Template

The report is built using [research-report-template](https://github.com/pouyatavakoli/research-report-template). For future design updates, see [Updating the Design](report/docs/GUIDE.md#11-updating-the-design).

The licence in `report/template/LICENSE` applies to the template design files only, not to the report content.