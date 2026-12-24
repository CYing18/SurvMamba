# Third-Party Notices

## Custom Mamba implementation

`third_party/mamba` is a source snapshot of the custom Mamba implementation used by SurvMamba. It originates from the Mamba component of Vision Mamba and contains the required bidirectional and cross-input extensions. The bundled source retains its Apache License 2.0, `AUTHORS`, and README files.

Sources:

- Vision Mamba: https://github.com/hustvl/Vim
- Mamba: https://github.com/state-spaces/mamba

## Causal Conv1d

`third_party/causal_conv1d` is required to compile the bundled Mamba extension. Its source retains the upstream BSD 3-Clause License and `AUTHORS` file.

Source: https://github.com/Dao-AILab/causal-conv1d

## Upstream attribution review

The original project stated that its survival-loss implementation was borrowed from Patch-GCN. The release implementation was written separately and does not include the archived original loss source. Do not restore the archived loss implementation to this repository without a separate license review.
