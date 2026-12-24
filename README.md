# SurvMamba

SurvMamba is a multi-grained multimodal state-space model for discrete-time survival prediction from whole-slide-image patch features and RNA expression.

## Requirements

The bundled Mamba implementation requires Linux, an NVIDIA GPU, CUDA, and a CUDA-enabled PyTorch installation. Create a Conda environment, then install the PyTorch build appropriate for the target CUDA version before installing the remaining packages.

```bash
conda create -n survmamba python=3.10 -y
conda activate survmamba
conda install pytorch pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
pip install -e third_party/causal_conv1d --no-build-isolation
pip install -e third_party/mamba --no-build-isolation
```

## Required data inputs

No patient data are distributed with this repository. Supply the following files when training:

- A slide manifest CSV. By default, the first data column after the CSV index must contain a patch-feature filename. Use `--slide-column` to select a different column.
- A survival CSV indexed by patient ID with the columns `label`, `OS_time`, and `status`. `label` is a zero-based discrete-time-bin index; `status=1` denotes censoring and `status=0` denotes an observed event.
- An RNA-expression CSV indexed by patient ID with nonnegative HGNC-symbol columns. The loader applies `log2(x + 1)`.
- A directory containing one patch-feature CSV per slide. Each file must contain an `img_path` column and exactly `feature_dim` numeric feature columns. The filename encoded in `img_path` must end in `region_x_region_y_patch_x_patch_y`.
- A tab-separated pathway map. Each row must contain a pathway name, a functional category, then one or more gene symbols. The project pathway map is included at `resources/KEGG352.txt`; a compatible user-provided map can also be supplied.

Unless `--patient-id-column` is supplied, the loader follows the original data convention and derives a patient ID from the first 15 characters of the feature filename.

## Training

Run patient-level five-fold cross-validation as follows:

```bash
python train.py \
  --slide-manifest /path/to/slide_info.csv \
  --status-csv /path/to/status_info_discretization.csv \
  --rnaseq-csv /path/to/RNAseq_info.csv \
  --feature-dir /path/to/patch_features \
  --pathway-file resources/KEGG352.txt \
  --output-dir outputs/tcga_example
```

Use `--fold 0` through `--fold 4` to run one fold at a time. Each fold writes `best.pt`, `last.pt`, and `metrics.jsonl` to a separate directory. Splits are patient-level to avoid placing slides from the same patient in both training and validation sets.

## Citation

```bibtex
@inproceedings{chen2025survmamba,
  title={Survmamba: State space model with multi-grained multi-modal interaction for survival prediction},
  author={Chen, Ying and Xie, Jiajing and Lin, Yuxiang and Song, Yuhang and Zhang, Chen and Yang, Wenxian and Yu, Rongshan},
  booktitle={2025 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  pages={3464--3469},
  year={2025},
  organization={IEEE}
}
```
