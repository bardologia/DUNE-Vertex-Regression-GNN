import shutil
from pathlib import Path

import numpy  as np
import pandas as pd
import pytest
import torch
from torch_geometric.data   import Batch, Data
from torch_geometric.loader import DataLoader

from configuration              import DatasetConfig
from configuration.data.general import StoreLayout
from pipelines.dataset          import CoordinateTransform, ParquetDatasetWriter
from tools.monitoring           import Logger


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data"


class LightDerivedGeometry:
    FACE_TOTAL_ROWS = (1, 5759, 6911)
    ENDCAP_ROWS     = 1152

    def __init__(self, raw_frame: pd.DataFrame) -> None:
        table     = raw_frame[["x", "y", "z"]].to_numpy(dtype=np.float64).copy()
        on_endcap = np.isclose(np.abs(table[:, 2]), np.abs(table[:, 2]).max())
        assert int(on_endcap.sum()) == self.ENDCAP_ROWS
        table[on_endcap, 1:] *= -1.0

        rows    = np.arange(table.shape[0])
        sources = np.where(rows % 2 == 0, rows, rows + 2)
        kept    = rows[~np.isin(rows, self.FACE_TOTAL_ROWS)]

        self.kept_rows = kept
        self.bins      = raw_frame["bin"].to_numpy()[kept].astype(np.int64)
        self.positions = table[sources[kept]]


@pytest.fixture(scope="session")
def quiet_logger() -> Logger:
    return Logger(log_dir="", name="tests", level="ERROR")


@pytest.fixture()
def synthetic_batch() -> Batch:
    def make_graph(node_count: int = 40, neighbors: int = 4) -> Data:
        node_features = torch.randn(node_count, 17)
        source        = torch.arange(node_count).repeat_interleave(neighbors)
        destination   = torch.randint(0, node_count, (node_count * neighbors,))
        edge_index    = torch.stack([source, destination])
        edge_attr     = torch.randn(node_count * neighbors, 23)
        graph_attr    = torch.randn(1, 33)
        target        = torch.randn(1, 3)
        return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr, graph_attr=graph_attr, y=target)

    return next(iter(DataLoader([make_graph() for _ in range(6)], batch_size=3)))


@pytest.fixture(scope="session")
def sample_csv_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("raw_csv")
    available = sorted(RAW_DATA_DIR.glob("*.csv"))
    if not available:
        pytest.skip("No raw CSV data available")

    transform                                     = CoordinateTransform()
    by_coord : dict[tuple[float, float, float], Path] = {}
    for path in available:
        if "(1)" in path.name:
            continue
        tokens     = path.stem.split("_")
        sx, sy, sz = transform.apply_to_target(float(tokens[1]), float(tokens[2]), float(tokens[3]))
        key        = (
            round(sx, StoreLayout.reflection_decimals) + 0.0,
            round(sy, StoreLayout.reflection_decimals) + 0.0,
            round(sz, StoreLayout.reflection_decimals) + 0.0,
        )
        by_coord.setdefault(key, path)

    lattice_size = 8
    xs           = sorted({coord[0] for coord in by_coord})[:lattice_size]
    ys           = sorted({coord[1] for coord in by_coord})[:lattice_size]
    zs           = sorted({coord[2] for coord in by_coord})[:lattice_size]
    assert len(xs) == lattice_size and len(ys) == lattice_size and len(zs) == lattice_size

    source_files = [by_coord[(xs[i], ys[j], zs[(i + j) % lattice_size])] for i in range(lattice_size) for j in range(lattice_size)]
    assert len(source_files) == lattice_size * lattice_size

    for source_file in source_files:
        shutil.copy(source_file, directory)
    return directory


@pytest.fixture(scope="session")
def parquet_store(tmp_path_factory: pytest.TempPathFactory, sample_csv_dir: Path, quiet_logger: Logger) -> Path:
    output_directory = tmp_path_factory.mktemp("store")
    ParquetDatasetWriter(sample_csv_dir, output_directory, worker_count=4, logger=quiet_logger).run()
    return output_directory / "parquet"


@pytest.fixture()
def raw_frame(sample_csv_dir: Path) -> pd.DataFrame:
    first_file = sorted(sample_csv_dir.glob("*.csv"))[0]
    return pd.read_csv(first_file)[["bin", "x", "y", "z"]]


@pytest.fixture()
def light_derived(raw_frame: pd.DataFrame) -> LightDerivedGeometry:
    return LightDerivedGeometry(raw_frame)


@pytest.fixture()
def dataset_config(parquet_store: Path) -> DatasetConfig:
    config                        = DatasetConfig()
    config.data.parquet_store_dir = parquet_store
    config.data.stats_sample_size = 32
    return config
