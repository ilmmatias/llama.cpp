#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / "gguf-py").exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf

logger = logging.getLogger("gguf-merge-qwen4exp-imatrix")

SUFFIXES = (".in_sum2", ".counts", ".in_sum", ".stats")


def merge_qwen4exp_imatrix(
    imatrix_path: Path,
    output_path: Path,
    model_path: Path | None = None,
    *,
    fuse_gate_up_shexp: bool = False,
) -> list[str]:
    if imatrix_path.resolve() == output_path.resolve():
        raise ValueError("input and output must be different files")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")

    reader = gguf.GGUFReader(imatrix_path, "r")
    gtype = reader.get_field(gguf.Keys.General.TYPE)
    if gtype is None or str(gtype.contents()) != "imatrix":
        raise ValueError(
            "expected a GGUF imatrix file (general.type = 'imatrix'); "
            "convert legacy .dat files first with: llama-imatrix --in-file imatrix.dat --output-format gguf -o imatrix.gguf"
        )

    # If a merged model GGUF is provided, only merge imatrix entries for tensors actually merged there.
    target_model_tensors: set[str] | None = None
    if model_path is not None:
        model_reader = gguf.GGUFReader(model_path, "r")
        target_model_tensors = {t.name for t in model_reader.tensors}

    tensors = {t.name: t for t in reader.tensors}
    layers = sorted({int(m[1]) for name in tensors if (m := re.match(r"blk\.([0-9]+)\.", name))})

    renames: dict[str, str] = {}
    drops: set[str] = set()
    merged_names: list[str] = []

    merge_specs = list(gguf.QWEN4EXP_SHARED_INPUT_MERGES)
    if fuse_gate_up_shexp or target_model_tensors is not None:
        merge_specs.append((gguf.MODEL_TENSOR.FFN_GATE_UP_SHEXP, (gguf.MODEL_TENSOR.FFN_GATE_SHEXP, gguf.MODEL_TENSOR.FFN_UP_SHEXP), False))
    for bid in layers:
        for merged, parts, _linear_only in merge_specs:
            merged_base = gguf.TENSOR_NAMES[merged].format(bid=bid) + ".weight"
            first_base, second_base = (gguf.TENSOR_NAMES[p].format(bid=bid) + ".weight" for p in parts)

            if target_model_tensors is not None and merged_base not in target_model_tensors:
                continue

            if f"{merged_base}.in_sum2" in tensors:
                if any(f"{base}{suffix}" in tensors for base in (first_base, second_base) for suffix in SUFFIXES):
                    raise ValueError(f"{merged_base}.in_sum2 exists alongside unmerged entries")
                continue

            if f"{first_base}.in_sum2" not in tensors or f"{second_base}.in_sum2" not in tensors:
                continue

            t1, t2 = tensors[f"{first_base}.in_sum2"], tensors[f"{second_base}.in_sum2"]
            if tuple(t1.shape) != tuple(t2.shape):
                raise ValueError(f"mismatched imatrix shapes for {first_base} vs {second_base}: {t1.shape} vs {t2.shape}")

            c1, c2 = tensors.get(f"{first_base}.counts"), tensors.get(f"{second_base}.counts")
            if c1 is not None and c2 is not None and not np.allclose(c1.data, c2.data):
                logger.warning("Count mismatch between %s and %s; keeping %s", first_base, second_base, first_base)

            for suffix in SUFFIXES:
                if f"{first_base}{suffix}" in tensors:
                    renames[f"{first_base}{suffix}"] = f"{merged_base}{suffix}"
                if f"{second_base}{suffix}" in tensors:
                    drops.add(f"{second_base}{suffix}")

            merged_names.append(merged_base)
            logger.info("Merge imatrix %s + %s -> %s", first_base, second_base, merged_base)

    if not merged_names:
        raise ValueError("no matching shared-input imatrix entries found; no output written")

    output_tensors = []
    for tensor in reader.tensors:
        if tensor.name in drops:
            continue
        new_name = renames.get(tensor.name, tensor.name)
        output_tensors.append((new_name, tensor.data, tensor.tensor_type))

    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = str(arch_field.contents()) if arch_field is not None else "qwen4exp"

    with tempfile.TemporaryDirectory(prefix=".imatrix-merge-", dir=output_path.parent) as temporary:
        staging = Path(temporary) / "merged.imatrix.gguf"
        writer = gguf.GGUFWriter(staging, arch=arch, endianess=reader.endianess)
        writer.data_alignment = reader.alignment
        for field in reader.fields.values():
            if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
                continue
            sub_type = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), field.types[0], sub_type=sub_type)
        for name, data, tensor_type in output_tensors:
            writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes, raw_dtype=tensor_type)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for _, data, _ in output_tensors:
                writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        finally:
            writer.close()
        os.link(staging, output_path)

    logger.info("Merged %d imatrix pairs -> %s", len(merged_names), output_path)
    return merged_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge shared-input imatrix entries for merged Qwen4Exp GGUFs.")
    parser.add_argument("imatrix", type=Path, help="input GGUF imatrix filename")
    parser.add_argument("output", type=Path, help="output merged GGUF imatrix filename")
    parser.add_argument("--model", type=Path, default=None, help="optional merged model GGUF to match partial merges")
    parser.add_argument("--fuse-gate-up-shexp", action="store_true", help="also merge ffn_gate_shexp + ffn_up_shexp imatrix entries into ffn_gate_up_shexp")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        merge_qwen4exp_imatrix(args.imatrix, args.output, model_path=args.model, fuse_gate_up_shexp=args.fuse_gate_up_shexp)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
