"""Data loading and pathway feature preparation for SurvMamba."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset


def read_slide_manifest(
    path: str | Path,
    slide_column: Optional[str] = None,
    patient_id_column: Optional[str] = None,
) -> pd.DataFrame:
    """Read the slide manifest and add a normalized patient identifier column."""

    manifest = pd.read_csv(path, index_col=0)
    if manifest.empty:
        raise ValueError("The slide manifest is empty.")
    if slide_column is None:
        slide_column = manifest.columns[0]
    if slide_column not in manifest.columns:
        raise KeyError(f"Slide column '{slide_column}' is not present in the manifest.")

    manifest = manifest.copy()
    manifest[slide_column] = manifest[slide_column].astype(str)
    if patient_id_column is None:
        manifest["patient_id"] = manifest[slide_column].map(lambda value: Path(value).name[:15])
    else:
        if patient_id_column not in manifest.columns:
            raise KeyError(f"Patient-ID column '{patient_id_column}' is not present in the manifest.")
        manifest["patient_id"] = manifest[patient_id_column].astype(str)
    manifest["feature_file"] = manifest[slide_column].map(lambda value: Path(value).name)
    return manifest


class PathwayFeatureBuilder:
    """Map RNA expression vectors to the multi-grained pathway representation."""

    def __init__(self, rna_expression: pd.DataFrame, pathways: list[list[list[str]]]) -> None:
        self.rna_expression = rna_expression
        self.pathways = pathways
        self.pathway_sizes = [[len(genes) for genes in function] for function in pathways]

    @classmethod
    def from_files(cls, rna_path: str | Path, pathway_path: str | Path) -> "PathwayFeatureBuilder":
        rna_expression = pd.read_csv(rna_path, index_col=0)
        rna_expression.index = rna_expression.index.astype(str)
        rna_expression.columns = rna_expression.columns.astype(str)
        rna_expression = rna_expression.apply(pd.to_numeric, errors="raise")
        if (rna_expression < 0).any().any():
            raise ValueError("RNA expression must be nonnegative before log2(x + 1) transformation.")
        rna_expression = np.log2(rna_expression + 1)

        grouped_pathways: OrderedDict[str, list[list[str]]] = OrderedDict()
        with Path(pathway_path).open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                columns = line.rstrip("\n").split("\t")
                if len(columns) < 3:
                    raise ValueError(f"Pathway file line {line_number} has fewer than three tab-separated fields.")
                function_name = columns[1].strip()
                genes = [gene.strip() for gene in columns[2:] if gene.strip()]
                if not function_name:
                    raise ValueError(f"Pathway file line {line_number} has no functional category.")
                grouped_pathways.setdefault(function_name, []).append(genes)

        available_genes = set(rna_expression.columns)
        pathways = []
        for pathway_groups in grouped_pathways.values():
            valid_pathways = []
            for genes in pathway_groups:
                gene_set = set(genes)
                matched_genes = [gene for gene in rna_expression.columns if gene in gene_set and gene in available_genes]
                if matched_genes:
                    valid_pathways.append(matched_genes)
            if valid_pathways:
                pathways.append(valid_pathways)

        if not pathways:
            raise ValueError("No pathway genes overlap the RNA-expression columns.")
        return cls(rna_expression=rna_expression, pathways=pathways)

    def features_for_patient(self, patient_id: str) -> list[Tensor]:
        if patient_id not in self.rna_expression.index:
            raise KeyError(f"Patient '{patient_id}' is missing from the RNA-expression table.")
        expression = self.rna_expression.loc[patient_id]
        return [
            torch.tensor(
                np.concatenate([expression.loc[genes].to_numpy(dtype=np.float32) for genes in function]),
                dtype=torch.float32,
            )
            for function in self.pathways
        ]


class SlideSurvivalDataset(Dataset):
    """A one-patient-per-item multimodal survival dataset."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        feature_dir: str | Path,
        status_path: str | Path,
        pathway_builder: PathwayFeatureBuilder,
        feature_dim: int,
        image_path_column: str = "img_path",
    ) -> None:
        self.manifest = manifest.reset_index(drop=True)
        self.feature_dir = Path(feature_dir)
        self.pathway_builder = pathway_builder
        self.feature_dim = feature_dim
        self.image_path_column = image_path_column
        self.status = pd.read_csv(status_path, index_col=0)
        self.status.index = self.status.index.astype(str)
        required_columns = {"label", "OS_time", "status"}
        missing_columns = required_columns.difference(self.status.columns)
        if missing_columns:
            raise KeyError(f"The survival table is missing columns: {sorted(missing_columns)}")

    def __len__(self) -> int:
        return len(self.manifest)

    def _load_regions(self, feature_file: str) -> list[Tensor]:
        feature_path = self.feature_dir / feature_file
        if not feature_path.is_file():
            raise FileNotFoundError(f"Patch-feature file does not exist: {feature_path}")
        frame = pd.read_csv(feature_path)
        if self.image_path_column not in frame.columns:
            raise KeyError(f"Feature file '{feature_path}' is missing '{self.image_path_column}'.")

        coordinates = frame[self.image_path_column].map(self._parse_coordinates)
        coordinate_frame = pd.DataFrame(coordinates.tolist(), columns=["region_x", "region_y", "patch_x", "patch_y"])
        frame = pd.concat([frame.reset_index(drop=True), coordinate_frame], axis=1)
        frame = frame.sort_values(["region_x", "region_y", "patch_x", "patch_y"])
        feature_columns = [column for column in frame.columns if column not in {self.image_path_column, "region_x", "region_y", "patch_x", "patch_y"}]
        if len(feature_columns) != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} feature columns in '{feature_path}', found {len(feature_columns)}."
            )

        regions = []
        for _, group in frame.groupby(["region_x", "region_y"], sort=False):
            values = group[feature_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
            regions.append(torch.from_numpy(values))
        if not regions:
            raise ValueError(f"Feature file '{feature_path}' does not contain any patches.")
        return regions

    @staticmethod
    def _parse_coordinates(image_path: str) -> tuple[int, int, int, int]:
        tokens = Path(str(image_path)).stem.split("_")
        if len(tokens) < 4:
            raise ValueError(f"Cannot parse region and patch coordinates from '{image_path}'.")
        try:
            return tuple(int(token) for token in tokens[-4:])
        except ValueError as error:
            raise ValueError(f"Coordinates in '{image_path}' must be integers.") from error

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.manifest.iloc[index]
        patient_id = str(row["patient_id"])
        if patient_id not in self.status.index:
            raise KeyError(f"Patient '{patient_id}' is missing from the survival table.")
        survival = self.status.loc[patient_id]
        return {
            "patient_id": patient_id,
            "time_bin": torch.tensor(int(survival["label"]), dtype=torch.long),
            "event_time": torch.tensor(float(survival["OS_time"]), dtype=torch.float32),
            "censored": torch.tensor(float(survival["status"]), dtype=torch.float32),
            "wsi_regions": self._load_regions(str(row["feature_file"])),
            "rna_functions": self.pathway_builder.features_for_patient(patient_id),
        }


def single_patient_collate(batch: list[dict[str, object]]) -> dict[str, object]:
    """Keep variable-size regions intact while enforcing batch size one."""

    if len(batch) != 1:
        raise ValueError("SurvMamba requires batch_size=1 because WSI bags have variable sizes.")
    return batch[0]
