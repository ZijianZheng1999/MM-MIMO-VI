import os
import glob
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


def _find_scenario_csv(scenario_dir: str, scenario_name: str) -> str:
    """
    Locate the scenario CSV index file.

    Expected filenames:
      - scenarioXX_dev.csv (preferred)
      - scenarioXX.csv
    Fallback:
      - the first CSV whose name starts with scenarioXX
    """
    cand1 = os.path.join(scenario_dir, f"{scenario_name}_dev.csv")
    cand2 = os.path.join(scenario_dir, f"{scenario_name}.csv")

    if os.path.isfile(cand1):
        return cand1
    if os.path.isfile(cand2):
        return cand2

    cands = sorted(glob.glob(os.path.join(scenario_dir, f"{scenario_name}*.csv")))
    if len(cands) == 0:
        raise FileNotFoundError(f"Scenario CSV not found under: {scenario_dir}")
    return cands[0]


def _safe_join(base: str, rel: str) -> str:
    """
    Join base with a relative path. The CSV typically uses paths like './unit1/...'.
    """
    rel = str(rel).strip()
    if rel.startswith("./"):
        rel = rel[2:]
    return os.path.normpath(os.path.join(base, rel))


def _as_float_or_none(v: Any) -> Optional[float]:
    """
    Convert a scalar to float when possible; normalize NaN to None.
    """
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    try:
        return float(v)
    except Exception:
        return None


def _as_int_or_none(v: Any) -> Optional[int]:
    """
    Convert a scalar to int when possible; normalize NaN to None.
    """
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    try:
        return int(float(v))
    except Exception:
        return None


def _sentinel(missing_as_nan: bool) -> float:
    """
    Sentinel for missing numeric features.
    """
    return float("nan") if missing_as_nan else 0.0


def _load_xy_txt(path: str) -> np.ndarray:
    """
    Parse a 2D coordinate from a txt file.

    Returns:
      float32 ndarray with shape (2,) in the order [x, y].
    """
    with open(path, "r", encoding="utf-8") as f:
        s = f.read().strip()
    if len(s) == 0:
        raise ValueError(f"Empty coordinate file: {path}")

    for delim in [",", "\t", " "]:
        if delim in s:
            parts = [p for p in s.replace("\n", delim).split(delim) if p != ""]
            if len(parts) >= 2:
                return np.asarray([float(parts[0]), float(parts[1])], dtype=np.float32)

    lines = [ln.strip() for ln in s.splitlines() if ln.strip() != ""]
    if len(lines) >= 2:
        return np.asarray([float(lines[0]), float(lines[1])], dtype=np.float32)

    raise ValueError(f"Cannot parse x y from: {path}")


def _load_mmwave_power_txt(path: str, dim: int = 64) -> np.ndarray:
    """
    Load a fixed-length mmWave power vector.

    Returns:
      float32 ndarray with shape (dim,).
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    tokens: List[str] = []
    for ch in raw.replace(",", " ").replace("\t", " ").replace("\n", " ").split(" "):
        if ch.strip() != "":
            tokens.append(ch.strip())

    vals = [float(t) for t in tokens]
    if len(vals) < dim:
        raise ValueError(f"mmWave power length < {dim}: got {len(vals)} in {path}")
    if len(vals) > dim:
        vals = vals[:dim]
    return np.asarray(vals, dtype=np.float32)


def _load_radar_iq_npy(path: str) -> np.ndarray:
    """
    Load radar IQ data stored as a NumPy array.

    Returns:
      ndarray with original dtype/shape (no reshaping).
    """
    return np.load(path, allow_pickle=False)


def _load_rgb_jpg(path: str) -> np.ndarray:
    """
    Load an RGB image as a writable ndarray.

    Returns:
      uint8 ndarray with shape (H, W, 3) in RGB order.

    Note:
      The .copy() ensures a writable buffer so torch.from_numpy is safe and warning-free.
    """
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8).copy()


def _load_lidar_ply(path: str) -> np.ndarray:
    """
    Load LiDAR point cloud from PLY.

    Returns:
      float32 ndarray with shape (N, 3) for xyz.
    """
    try:
        import open3d as o3d  # type: ignore
        pcd = o3d.io.read_point_cloud(path)
        pts = np.asarray(pcd.points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Unexpected PLY points shape: {pts.shape} in {path}")
        return pts
    except Exception:
        pass

    try:
        from plyfile import PlyData  # type: ignore
        ply = PlyData.read(path)
        v = ply["vertex"]
        return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    except Exception as e:
        raise ImportError(
            "PLY loader unavailable. Install open3d or plyfile to read .ply. "
            f"Failed to load: {path}. Error: {repr(e)}"
        )


def _vectorize_features(
    row: pd.Series,
    keys: Sequence[str],
    missing_as_nan: bool,
    validity: bool,
) -> torch.Tensor:
    """
    Convert selected scalar columns from a CSV row into a float32 tensor.

    Args:
      keys: ordered list of column names
      validity: when False, all keys are treated as missing (sentinel-filled)

    Returns:
      float32 tensor with shape (len(keys),)
    """
    s = _sentinel(missing_as_nan)
    out: List[float] = []
    for k in keys:
        if not validity:
            out.append(s)
            continue
        v = _as_float_or_none(row.get(k, None))
        out.append(s if v is None else float(v))
    return torch.tensor(out, dtype=torch.float32)


class DeepSense6BeamPredict(Dataset):
    """
    =========================
    Dataset contract (IO spec)
    =========================

    This Dataset returns one sample as a dict with three top-level keys:

      sample = {
        "x":    Dict[str, Any],   # model inputs (modalities)
        "y":    Dict[str, Any],   # targets / labels
        "meta": Dict[str, Any],   # metadata for debugging / analysis
      }

    -----------------------
    sample["x"] (modalities)
    -----------------------
    The keys present in sample["x"] depend on `load_modalities`.
    Supported modality keys and their types:

      - "rgb":
          torch.Tensor uint8, shape (3, H, W)
          Unit1 RGB image (CHW). No normalization is applied here.

      - "mmwave_pwr":
          torch.Tensor float32, shape (64,)
          Unit1 60GHz received power vector.

      - "lidar":
          torch.Tensor float32, shape (N, 3)
          Unit1 LiDAR point cloud (xyz). N is variable per sample.

      - "radar":
          torch.Tensor, dtype/shape preserved from .npy
          Unit1 radar IQ data.

      - "unit1_loc":
          torch.Tensor float32, shape (2,)
          Unit1 xy coordinate [x, y].

      - "unit2_loc":
          torch.Tensor float32, shape (2,) or None
          Unit2 xy coordinate [x, y].

      - "unit2_gps":
          torch.Tensor float32, shape (10,)
          Vectorized Unit2 features in a fixed order:
            [unit2_x, unit2_y,
             spd_over_grnd_kmph,
             num_sats,
             altitude,
             geo_sep,
             mode_fix_type,
             pdop,
             hdop,
             vdop]

          Missing handling:
            - Any missing scalar is filled with sentinel (NaN or 0.0).
            - If `drop_unit2_telemetry_when_interpolated` is True and
              unit2_interpolated_position == 1, telemetry scalars are treated
              as missing; unit2_x/unit2_y are still loaded from unit2_loc.

    --------------------
    sample["y"] (targets)
    --------------------
      - "unit1_beam": int or None
          Classification target (best beam index). Required for training.

      - "unit1_max_pwr": float or None
          Optional regression target.

    --------------------
    sample["meta"] (info)
    --------------------
      - "scenario": str
      - "time_stamp": str
      - "seq_index": int/float
      - "index": int/float
      - "paths": Dict[str, str] (only when return_paths=True)

    ------------------------
    Batching (DataLoader note)
    ------------------------
    LiDAR has variable N, so default DataLoader collation will fail if "lidar" is enabled.
    Use `deepsense6g_collate_keep_lidar` to stack fixed-shape tensors and keep LiDAR as a list.
    """

    UNIT2_GPS_TELEMETRY_KEYS: Tuple[str, ...] = (
        "unit2_spd_over_grnd_kmph",
        "unit2_num_sats",
        "unit2_altitude",
        "unit2_geo_sep",
        "unit2_mode_fix_type",
        "unit2_pdop",
        "unit2_hdop",
        "unit2_vdop",
    )

    def __init__(
        self,
        base_dir: str,
        # scenarios: Optional[Sequence[int]] = None,
        load_modalities: Optional[Sequence[str]] = None,
        return_paths: bool = False,
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        target_transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        strict: bool = True,
        missing_as_nan: bool = True,
        drop_unit2_telemetry_when_interpolated: bool = True,
    ) -> None:
        self.base_dir = os.path.abspath(base_dir)
        self.scenarios = [31, 32, 33, 34]
        # self.scenarios = list(scenarios) if scenarios is not None else [31, 32, 33, 34]

        self.load_modalities = list(load_modalities) if load_modalities is not None else [
            "rgb",
            "mmwave_pwr",
            "lidar",
            "radar",
            "unit1_loc",
            "unit2_loc",
            "unit2_gps",
        ]

        self.return_paths = return_paths
        self.transform = transform
        self.target_transform = target_transform
        self.strict = strict

        self.missing_as_nan = missing_as_nan
        self.drop_unit2_telemetry_when_interpolated = drop_unit2_telemetry_when_interpolated

        self._df, self._row_map = self._build_index()

    def _build_index(self) -> Tuple[pd.DataFrame, List[Tuple[str, int]]]:
        dfs: List[pd.DataFrame] = []
        for s in self.scenarios:
            scenario_name = f"scenario{s}"
            scenario_dir = os.path.join(self.base_dir, scenario_name)
            if not os.path.isdir(scenario_dir):
                if self.strict:
                    raise FileNotFoundError(f"Scenario dir not found: {scenario_dir}")
                continue

            csv_path = _find_scenario_csv(scenario_dir, scenario_name)
            df = pd.read_csv(csv_path)

            df["_scenario"] = scenario_name
            df["_scenario_dir"] = scenario_dir
            df["_csv_path"] = csv_path
            dfs.append(df)

        if len(dfs) == 0:
            raise RuntimeError("No scenarios loaded. Check base_dir and scenarios list.")

        cat = pd.concat(dfs, axis=0, ignore_index=True)

        row_map: List[Tuple[str, int]] = []
        for i in range(len(cat)):
            row_map.append((str(cat.loc[i, "_scenario_dir"]), i))
        return cat, row_map

    def __len__(self) -> int:
        return len(self._row_map)

    def _get_col(self, row: pd.Series, col: str) -> Any:
        if col not in row.index:
            if self.strict:
                raise KeyError(f"Missing column in CSV: {col}")
            return None
        v = row[col]
        if isinstance(v, float) and np.isnan(v):
            return None
        return v

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scenario_dir, ridx = self._row_map[idx]
        row = self._df.iloc[ridx]

        paths: Dict[str, Optional[str]] = {}

        def resolve_csv_path(col: str) -> Optional[str]:
            rel = self._get_col(row, col)
            if rel is None:
                return None
            return _safe_join(scenario_dir, rel)

        x: Dict[str, Any] = {}
        y: Dict[str, Any] = {}
        meta: Dict[str, Any] = {
            "scenario": self._get_col(row, "_scenario"),
            "time_stamp": self._get_col(row, "time_stamp"),
            "seq_index": self._get_col(row, "seq_index"),
            "index": self._get_col(row, "index"),
        }

        beam = _as_int_or_none(self._get_col(row, "unit1_beam"))
        max_pwr = _as_float_or_none(self._get_col(row, "unit1_max_pwr"))
        if beam is None and self.strict:
            raise KeyError("unit1_beam is missing for this sample.")
        y["unit1_beam"] = beam
        y["unit1_max_pwr"] = max_pwr

        if "rgb" in self.load_modalities:
            p = resolve_csv_path("unit1_rgb")
            paths["rgb"] = p
            if p is None:
                x["rgb"] = None
            else:
                if self.strict and not os.path.isfile(p):
                    raise FileNotFoundError(f"RGB not found: {p}")
                x["rgb"] = None if (not os.path.isfile(p)) else torch.from_numpy(
                    _load_rgb_jpg(p)
                ).permute(2, 0, 1)

        if "mmwave_pwr" in self.load_modalities:
            p = resolve_csv_path("unit1_pwr_60ghz")
            paths["mmwave_pwr"] = p
            if p is None:
                x["mmwave_pwr"] = None
            else:
                if self.strict and not os.path.isfile(p):
                    raise FileNotFoundError(f"mmWave power not found: {p}")
                x["mmwave_pwr"] = None if (not os.path.isfile(p)) else torch.from_numpy(
                    _load_mmwave_power_txt(p, dim=64)
                )

        if "lidar" in self.load_modalities:
            p = resolve_csv_path("unit1_lidar")
            paths["lidar"] = p
            if p is None:
                x["lidar"] = None
            else:
                if self.strict and not os.path.isfile(p):
                    raise FileNotFoundError(f"LiDAR PLY not found: {p}")
                x["lidar"] = None if (not os.path.isfile(p)) else torch.from_numpy(_load_lidar_ply(p))

        if "radar" in self.load_modalities:
            p = resolve_csv_path("unit1_radar")
            paths["radar"] = p
            if p is None:
                x["radar"] = None
            else:
                if self.strict and not os.path.isfile(p):
                    raise FileNotFoundError(f"Radar NPY not found: {p}")
                x["radar"] = None if (not os.path.isfile(p)) else torch.from_numpy(_load_radar_iq_npy(p))

        if "unit1_loc" in self.load_modalities:
            p = resolve_csv_path("unit1_loc")
            paths["unit1_loc"] = p
            if p is None:
                x["unit1_loc"] = None
            else:
                if self.strict and not os.path.isfile(p):
                    raise FileNotFoundError(f"unit1_loc not found: {p}")
                x["unit1_loc"] = None if (not os.path.isfile(p)) else torch.from_numpy(_load_xy_txt(p))

        unit2_loc_xy: Optional[torch.Tensor] = None
        if "unit2_loc" in self.load_modalities or "unit2_gps" in self.load_modalities:
            p = resolve_csv_path("unit2_loc")
            paths["unit2_loc"] = p
            if p is None:
                unit2_loc_xy = None
            else:
                if self.strict and not os.path.isfile(p):
                    raise FileNotFoundError(f"unit2_loc not found: {p}")
                unit2_loc_xy = None if (not os.path.isfile(p)) else torch.from_numpy(_load_xy_txt(p))

        if "unit2_loc" in self.load_modalities:
            x["unit2_loc"] = unit2_loc_xy

        if "unit2_gps" in self.load_modalities:
            s = _sentinel(self.missing_as_nan)
            xy_vec = torch.tensor([s, s], dtype=torch.float32) if unit2_loc_xy is None else unit2_loc_xy.to(torch.float32)

            interp_flag = _as_int_or_none(self._get_col(row, "unit2_interpolated_position"))
            telemetry_valid = True
            if self.drop_unit2_telemetry_when_interpolated and interp_flag == 1:
                telemetry_valid = False

            tel_vec = _vectorize_features(
                row=row,
                keys=self.UNIT2_GPS_TELEMETRY_KEYS,
                missing_as_nan=self.missing_as_nan,
                validity=telemetry_valid,
            )
            x["unit2_gps"] = torch.cat([xy_vec, tel_vec], dim=0)

        if self.return_paths:
            meta["paths"] = paths

        sample = {"x": x, "y": y, "meta": meta}

        if self.target_transform is not None:
            sample["y"] = self.target_transform(sample["y"])
        if self.transform is not None:
            sample = self.transform(sample)

        return sample


def deepsense6g_collate_keep_lidar(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate policy:
      - Stack tensors with identical shapes.
      - Keep tensors with mismatched shapes as lists.
      - Keep meta as a list.

    Practical effect:
      - rgb -> (B, 3, H, W) if all H/W match
      - mmwave_pwr -> (B, 64)
      - unit2_gps -> (B, 10)
      - lidar -> List[Tensor(N_i, 3)]
      - radar -> stacked only if shapes match, else list
    """
    out: Dict[str, Any] = {"x": {}, "y": {}, "meta": {}}

    x_keys = set()
    for b in batch:
        x_keys.update(b["x"].keys())

    for k in x_keys:
        vals = [b["x"].get(k, None) for b in batch]

        if all((v is None or isinstance(v, torch.Tensor)) for v in vals):
            non_none = [v for v in vals if v is not None]
            if len(non_none) == 0:
                out["x"][k] = vals
                continue

            shapes = [tuple(v.shape) for v in non_none]
            if len(set(shapes)) == 1:
                z = torch.zeros(shapes[0], dtype=non_none[0].dtype)
                out["x"][k] = torch.stack([v if v is not None else z for v in vals], dim=0)
            else:
                out["x"][k] = vals
        else:
            out["x"][k] = vals

    beam = [b["y"].get("unit1_beam", None) for b in batch]
    maxp = [b["y"].get("unit1_max_pwr", None) for b in batch]

    out["y"]["unit1_beam"] = torch.tensor([(-1 if v is None else int(v)) for v in beam], dtype=torch.long)
    out["y"]["unit1_max_pwr"] = torch.tensor(
        [(float("nan") if v is None else float(v)) for v in maxp],
        dtype=torch.float32,
    )

    out["meta"] = [b["meta"] for b in batch]
    return out


if __name__ == "__main__":
    # Local sanity check only. This block is not part of the runtime API.

    from torch.utils.data import DataLoader
    import matplotlib
    matplotlib.use("TkAgg")  # or "Qt5Agg" if Tk is unavailable
    import matplotlib.pyplot as plt

    base_dir = r"F:\Dataset\DeepSense6G"

    ds = DeepSense6BeamPredict(
        base_dir=base_dir,
        load_modalities=["rgb", "mmwave_pwr", "lidar", "radar", "unit1_loc", "unit2_loc", "unit2_gps"],
        return_paths=True,
        strict=True,
        missing_as_nan=True,
        drop_unit2_telemetry_when_interpolated=True,
    )

    # Pick a few indices to verify idx->path->content mapping.
    idx_list = [0, 1, 10]

    for idx in idx_list:
        s = ds[idx]
        x, y, meta = s["x"], s["y"], s["meta"]

        print("\n==============================")
        print("idx:", idx)
        print("meta:", {k: meta.get(k, None) for k in ["scenario", "index", "seq_index", "time_stamp"]})
        print("paths:", meta["paths"])
        print("y:", y)

        rgb = x["rgb"]  # (3, H, W), uint8
        img = rgb.numpy().transpose(1, 2, 0)

        pwr = x["mmwave_pwr"].float()
        pwr_argmax = int(torch.argmax(pwr).item())
        pwr_max = float(torch.max(pwr).item())
        print("mmwave argmax:", pwr_argmax, "max:", pwr_max)

        u2gps = x["unit2_gps"].float().numpy()
        print("unit2_gps:", u2gps)

        pts = x["lidar"].float().numpy()
        step = max(1, pts.shape[0] // 5000)
        pts_s = pts[::step]

        r = x["radar"]
        if torch.is_complex(r):
            mag = torch.abs(r)
        else:
            if r.ndim >= 1 and r.shape[-1] == 2:
                mag = torch.sqrt(r[..., 0].float() ** 2 + r[..., 1].float() ** 2)
            else:
                mag = r.float()
        while mag.ndim > 2:
            mag = mag[0]
        mag_np = mag.numpy()

        # Single figure with subplots
        fig = plt.figure(figsize=(14, 8))
        fig.suptitle(f"idx={idx}  beam={y.get('unit1_beam', None)}  max_pwr={y.get('unit1_max_pwr', None)}")

        ax1 = fig.add_subplot(2, 3, 1)
        ax1.set_title("RGB")
        ax1.imshow(img)
        ax1.axis("off")

        ax2 = fig.add_subplot(2, 3, 2)
        ax2.set_title(f"mmWave power (argmax={pwr_argmax})")
        ax2.plot(pwr.numpy())
        ax2.grid(True)

        ax3 = fig.add_subplot(2, 3, 3)
        ax3.set_title("unit2_gps vector")
        ax3.plot(u2gps)
        ax3.set_xticks(range(len(u2gps)))
        ax3.grid(True)

        ax4 = fig.add_subplot(2, 3, 4)
        ax4.set_title(f"LiDAR top-down (N={pts.shape[0]})")
        ax4.scatter(pts_s[:, 0], pts_s[:, 1], s=0.1)
        ax4.axis("equal")
        ax4.grid(True)

        ax5 = fig.add_subplot(2, 3, 5)
        ax5.set_title(f"Radar mag {mag_np.shape}")
        im = ax5.imshow(mag_np, aspect="auto")
        fig.colorbar(im, ax=ax5, fraction=0.046, pad=0.04)

        ax6 = fig.add_subplot(2, 3, 6)
        ax6.set_title("Text summary")
        ax6.axis("off")
        ax6.text(
            0.0,
            1.0,
            "\n".join([
                f"scenario: {meta.get('scenario', None)}",
                f"index: {meta.get('index', None)}",
                f"seq_index: {meta.get('seq_index', None)}",
                f"time_stamp: {meta.get('time_stamp', None)}",
                f"beam(label): {y.get('unit1_beam', None)}",
                f"max_pwr(label): {y.get('unit1_max_pwr', None)}",
                f"mmwave argmax/max: {pwr_argmax} / {pwr_max}",
                f"unit2_loc(x,y): {u2gps[0]:.3f}, {u2gps[1]:.3f}",
            ]),
            va="top",
        )

        plt.tight_layout()
        plt.show()

    # Batch test to verify collate behavior
    dl = DataLoader(
        ds,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=deepsense6g_collate_keep_lidar,
    )

    batch = next(iter(dl))
    bx, by, bm = batch["x"], batch["y"], batch["meta"]

    print("\n==============================")
    print("BATCH CHECK")
    print("batch_size:", len(bm))
    print("batch y unit1_beam:", by["unit1_beam"].shape, by["unit1_beam"].dtype)
    print("batch x rgb:", bx["rgb"].shape, bx["rgb"].dtype)
    print("batch x mmwave_pwr:", bx["mmwave_pwr"].shape, bx["mmwave_pwr"].dtype)
    print("batch x unit2_gps:", bx["unit2_gps"].shape, bx["unit2_gps"].dtype)
    print("batch x lidar: list len =", len(bx["lidar"]), "lidar[0] shape =", tuple(bx["lidar"][0].shape))
    print("batch x radar type:", type(bx["radar"]),
          "stacked shape =" if isinstance(bx["radar"], torch.Tensor) else "list len =",
          bx["radar"].shape if isinstance(bx["radar"], torch.Tensor) else len(bx["radar"]))
