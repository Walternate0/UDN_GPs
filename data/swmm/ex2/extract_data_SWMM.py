# -*- coding: utf-8 -*-
"""
Created on Mon May  4 17:24:04 2026

@author: spyridp
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from swmm_api import read_inp_file, read_out_file


NODE_SECTIONS = ["JUNCTIONS", "STORAGE", "OUTFALLS", "DIVIDERS"]
EDGE_SECTIONS = ["CONDUITS", "PUMPS", "ORIFICES", "WEIRS", "OUTLETS"]
SKIP_FEATURES = {"elevation", "Open", "Closed", "Pipe", "Pump"}


def sanitize_name(name: str) -> str:
    return str(name).strip().replace(" ", "_")


def get_section(inp, section_name: str):
    try:
        return inp[section_name]
    except Exception:
        return None


def section_to_frame(sec) -> pd.DataFrame:
    if sec is None:
        return pd.DataFrame()
    if hasattr(sec, "frame"):
        df = sec.frame
        if isinstance(df, pd.DataFrame):
            return df.copy()
    if hasattr(sec, "to_frame"):
        maybe = sec.to_frame()
        if isinstance(maybe, pd.DataFrame):
            return maybe.copy()
    if hasattr(sec, "to_pandas"):
        maybe = sec.to_pandas()
        if isinstance(maybe, pd.DataFrame):
            return maybe.copy()
    try:
        return pd.DataFrame(sec)
    except Exception:
        return pd.DataFrame()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [sanitize_name(c).lower() for c in out.columns]
    if out.index.name is not None or not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index()
    out.columns = [sanitize_name(c).lower() for c in out.columns]
    return out


def infer_name_col(df: pd.DataFrame) -> str:
    for c in ["name", "id", "node", "link"]:
        if c in df.columns:
            return c
    return df.columns[0]


def infer_from_to_cols(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    from_candidates = ["from_node", "inlet_node", "from", "inlet", "node1"]
    to_candidates = ["to_node", "outlet_node", "to", "outlet", "node2"]
    fcol = next((c for c in from_candidates if c in df.columns), None)
    tcol = next((c for c in to_candidates if c in df.columns), None)
    return fcol, tcol


def coerce_numeric_or_string(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        converted = pd.to_numeric(out[c], errors="ignore")
        out[c] = converted
    return out


def one_hot_encode_types(df: pd.DataFrame, col: str, prefix_values: List[str]) -> pd.DataFrame:
    out = df.copy()
    values = out[col].fillna("").astype(str)
    for val in prefix_values:
        out[val] = (values.str.upper() == val.upper()).astype(int)
    return out


def build_node_table(inp) -> pd.DataFrame:
    frames = []

    for sec_name in NODE_SECTIONS:
        sec = get_section(inp, sec_name)
        df = section_to_frame(sec)
        if df.empty:
            continue

        df = normalize_columns(df)
        name_col = infer_name_col(df)
        df = df.rename(columns={name_col: "name"})
        df["node_type"] = sec_name[:-1].capitalize() if sec_name.endswith("S") else sec_name.capitalize()
        frames.append(df)

    if not frames:
        raise ValueError("No node sections found in the INP file.")

    nodes = pd.concat(frames, ignore_index=True, sort=False)
    nodes["name"] = nodes["name"].astype(str)
    nodes = nodes.drop_duplicates(subset=["name"]).reset_index(drop=True)

    coords_sec = get_section(inp, "COORDINATES")
    coords = section_to_frame(coords_sec)
    if not coords.empty:
        coords = normalize_columns(coords)
        cname = infer_name_col(coords)
        coords = coords.rename(columns={cname: "name"})
        xcol = next((c for c in ["x", "x_coord", "xcoordinate"] if c in coords.columns), None)
        ycol = next((c for c in ["y", "y_coord", "ycoordinate"] if c in coords.columns), None)
        keep = ["name"] + ([xcol] if xcol else []) + ([ycol] if ycol else [])
        coords = coords[keep].copy()
        if xcol:
            coords = coords.rename(columns={xcol: "x_coord"})
        if ycol:
            coords = coords.rename(columns={ycol: "y_coord"})
        nodes = nodes.merge(coords, on="name", how="left")

    nodes["idx"] = np.arange(len(nodes), dtype=int)
    nodes = coerce_numeric_or_string(nodes)
    return nodes


def build_edge_table(inp) -> pd.DataFrame:
    frames = []

    for sec_name in EDGE_SECTIONS:
        sec = get_section(inp, sec_name)
        df = section_to_frame(sec)
        if df.empty:
            continue

        df = normalize_columns(df)
        name_col = infer_name_col(df)
        df = df.rename(columns={name_col: "name"})
        fcol, tcol = infer_from_to_cols(df)

        if fcol is None or tcol is None:
            possible = [c for c in df.columns if c != "name"]
            if len(possible) >= 2:
                fcol, tcol = possible[0], possible[1]
            else:
                raise ValueError(f"Could not infer from/to node columns for section {sec_name}")

        df = df.rename(columns={fcol: "from_node", tcol: "to_node"})
        df["edge_type"] = sec_name[:-1].capitalize() if sec_name.endswith("S") else sec_name.capitalize()
        frames.append(df)

    if not frames:
        raise ValueError("No edge sections found in the INP file.")

    edges = pd.concat(frames, ignore_index=True, sort=False)
    edges["name"] = edges["name"].astype(str)
    edges["from_node"] = edges["from_node"].astype(str)
    edges["to_node"] = edges["to_node"].astype(str)
    edges = edges.drop_duplicates(subset=["name"]).reset_index(drop=True)

    xsec = section_to_frame(get_section(inp, "XSECTIONS"))
    if not xsec.empty:
        xsec = normalize_columns(xsec)
        xname = infer_name_col(xsec)
        xsec = xsec.rename(columns={xname: "name"})
        xsec = xsec.add_prefix("xsec_").rename(columns={"xsec_name": "name"})
        edges = edges.merge(xsec, on="name", how="left")

    edges["idx"] = np.arange(len(edges), dtype=int)
    edges = coerce_numeric_or_string(edges)
    return edges


def write_indicators(names: List[str], out_csv: Path):
    df = pd.DataFrame({
        "name": names,
        "idx": list(range(len(names)))
    })
    df.to_csv(out_csv, index=False)


def write_adjacency(edges: pd.DataFrame, node_to_idx: Dict[str, int], out_csv: Path):
    a = pd.DataFrame({
        0: edges["from_node"].map(node_to_idx),
        1: edges["to_node"].map(node_to_idx)
    })
    if a.isna().any().any():
        missing_rows = edges[a.isna().any(axis=1)][["name", "from_node", "to_node"]]
        raise ValueError(f"Some edge endpoints were not found among nodes:\n{missing_rows}")
    a = a.astype(int)
    a = a.T
    a.to_csv(out_csv, index=False, header=False)


def build_node_properties(nodes: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    cols_to_drop = {"idx", "name"}
    props = nodes.drop(columns=[c for c in cols_to_drop if c in nodes.columns]).copy()

    props = one_hot_encode_types(props, "node_type", ["Junction", "Storage", "Outfall", "Divider"])
    if "node_type" in props.columns:
        props = props.drop(columns=["node_type"])

    valid_cols = [c for c in props.columns if c not in SKIP_FEATURES]
    props = props[valid_cols]

    node_properties = props.T.reset_index()
    node_properties = node_properties.rename(columns={"index": "property"})
    node_properties.columns = ["property"] + nodes["name"].tolist()

    return node_properties, node_properties["property"].tolist()


def build_edge_properties(edges: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    cols_to_drop = {"idx", "name", "from_node", "to_node"}
    props = edges.drop(columns=[c for c in cols_to_drop if c in edges.columns]).copy()

    props = one_hot_encode_types(props, "edge_type", ["Conduit", "Pump", "Orifice", "Weir", "Outlet"])
    if "edge_type" in props.columns:
        props = props.drop(columns=["edge_type"])

    valid_cols = [c for c in props.columns if c not in SKIP_FEATURES]
    props = props[valid_cols]

    edge_properties = props.T.reset_index()
    edge_properties = edge_properties.rename(columns={"index": "property"})
    edge_properties.columns = ["property"] + edges["name"].tolist()

    return edge_properties, edge_properties["property"].tolist()


def detect_out_file(inp_path: Path, out_path: Optional[Path]) -> Optional[Path]:
    if out_path is not None and out_path.exists():
        return out_path
    candidate = inp_path.with_suffix(".out")
    return candidate if candidate.exists() else None


def flatten_out_frame(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = ["__".join(map(str, tup)) for tup in df.columns.to_flat_index()]
    return df


def build_dynamic_from_out(out_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out = read_out_file(str(out_path))
    df = out.to_frame()
    df = flatten_out_frame(df).reset_index().rename(columns={df.index.name or "index": "time"})

    node_cols = [c for c in df.columns if c.lower().startswith("node__")]
    link_cols = [c for c in df.columns if c.lower().startswith("link__")]

    node_signals = df[["time"] + node_cols].copy() if node_cols else pd.DataFrame()
    edge_signals = df[["time"] + link_cols].copy() if link_cols else pd.DataFrame()
    return node_signals, edge_signals


def write_empty_dynamic_files(out_dir: Path):
    pd.DataFrame(columns=["time"]).to_csv(out_dir / "node_signals.csv", index=False)
    pd.DataFrame(columns=["time"]).to_csv(out_dir / "edge_signals.csv", index=False)
    pd.DataFrame({"name": [], "idx": []}).to_csv(out_dir / "node_signal_indicators.csv", index=False)
    pd.DataFrame({"name": [], "idx": []}).to_csv(out_dir / "edge_signal_indicators.csv", index=False)
    pd.DataFrame(columns=["time"]).to_csv(out_dir / "node_labels.csv", index=False)
    pd.DataFrame({"name": [], "idx": []}).to_csv(out_dir / "node_label_indicators.csv", index=False)


def export_swmm_dataset(inp_path: str, out_dir: str, out_path: Optional[str] = None):
    inp_path = Path(inp_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inp = read_inp_file(str(inp_path))

    nodes = build_node_table(inp)
    edges = build_edge_table(inp)

    idx_to_name = dict(zip(nodes['idx'], nodes['name']))
    node_to_idx = dict(zip(nodes["name"], nodes["idx"]))

    nodes[["idx", "name"]].to_csv(out_dir / "node_index_mapping.csv", index=False) #csv connecting indexes to node names

    write_adjacency(edges, node_to_idx, out_dir / "A.csv")

    node_properties, node_prop_names = build_node_properties(nodes)
    edge_properties, edge_prop_names = build_edge_properties(edges)

    node_properties.to_csv(out_dir / "node_properties.csv", index=False)
    edge_properties.to_csv(out_dir / "edge_properties.csv", index=False)

    write_indicators(node_prop_names, out_dir / "node_property_indicators.csv")
    write_indicators(edge_prop_names, out_dir / "edge_property_indicators.csv")

    discovered_out = detect_out_file(inp_path, Path(out_path) if out_path else None)

    if discovered_out is not None:
        node_signals, edge_signals = build_dynamic_from_out(discovered_out)

        node_signals.to_csv(out_dir / "node_signals.csv", index=False)
        edge_signals.to_csv(out_dir / "edge_signals.csv", index=False)

        node_signal_names = [c for c in node_signals.columns if c != "time"]
        edge_signal_names = [c for c in edge_signals.columns if c != "time"]

        write_indicators(node_signal_names, out_dir / "node_signal_indicators.csv")
        write_indicators(edge_signal_names, out_dir / "edge_signal_indicators.csv")

        node_labels = node_signals.copy()
        node_labels.to_csv(out_dir / "node_labels.csv", index=False)
        write_indicators(node_signal_names, out_dir / "node_label_indicators.csv")
    else:
        write_empty_dynamic_files(out_dir)

    config = {
        "source_inp": str(inp_path.resolve()),
        "source_out": str(discovered_out.resolve()) if discovered_out else None,
        "num_nodes": int(len(nodes)),
        "num_edges": int(len(edges)),
        "node_sections": NODE_SECTIONS,
        "edge_sections": EDGE_SECTIONS,
        "skip_features": sorted(SKIP_FEATURES),
        "notes": {
            "A_csv": "pairs of integer node indices defining directed edges",
            "node_index_mapping.csv": "pairs of integers, connecting index number to original node name",
            "node_properties_csv": "static per-node attributes derived from SWMM node sections",
            "edge_properties_csv": "static per-link attributes derived from SWMM link sections",
            "node_signals_csv": "time-varying node results from .out if present",
            "edge_signals_csv": "time-varying link results from .out if present",
            "node_labels_csv": "currently duplicated from node_signals/useless; CHANGE THIS IF NEEDED"
        }
    }

    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        try:
            import yaml
            yaml.safe_dump(config, f, sort_keys=False)
        except Exception:
            f.write(json.dumps(config, indent=2))

    nodes.to_csv(out_dir / "nodes_debug.csv", index=False)
    edges.to_csv(out_dir / "edges_debug.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Convert SWMM INP/OUT files to repo-style CSV dataset.")
    parser.add_argument("inp", help="Path to SWMM .inp file")
    parser.add_argument("out_dir", help="Output directory for CSV files")
    parser.add_argument("--out", dest="out_file", default=None, help="Optional path to SWMM .out file")
    args = parser.parse_args()

    export_swmm_dataset(args.inp, args.out_dir, args.out_file)


if __name__ == "__main__":
    main()