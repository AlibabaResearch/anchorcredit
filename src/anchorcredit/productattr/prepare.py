"""Convert a released ProductAttr Parquet split to public ROLL VLM Parquet."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from .schema import LABELS, PHYSICAL_FIELDS, VARIANTS, validate_answer

DOMAIN = "productattr"
SPLITS = ("train", "evaluation")
INPUT_HEADINGS = {
    "title": "Product title",
    "description": "Product description",
    "category_level_1": "Level-1 category",
    "category_level_2": "Level-2 category",
    "category_leaf": "Leaf category",
    "attributes": "Standard product attributes",
    "sku_attributes": "SKU-specific attributes",
}

INSTRUCTIONS = """Estimate the product's shipping package attributes from its product information and image.

Return one JSON object with these fields:
- item_weight_cn: estimated packaged weight in grams, as a positive number.
- item_length_cn, item_width_cn, item_height_cn: estimated outer package dimensions in millimetres, as positive numbers. Order the dimensions from largest to smallest.
- final_fold_flag: 1 if the product can be folded or compressed for shipping, or 0 otherwise."""


def build_prompt(row: Mapping, *, variant: str) -> list[dict]:
    """Reconstruct a model-ready prompt from the released, redacted inputs."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown ProductAttr variant: {variant}")
    inputs = []
    for field, heading in INPUT_HEADINGS.items():
        value = row.get(field)
        if not isinstance(value, str):
            raise ValueError(f"{field} must be a string")
        inputs.append(f"- {heading}: {value}")

    instructions = INSTRUCTIONS
    if variant == "five-task":
        seasons = ", ".join(LABELS["seasonality"][:-1])
        festivals = ", ".join(LABELS["festival"])
        instructions += (
            f"\n- seasonality: a nonempty array of distinct relevant seasons ({seasons}),"
            ' or ["Non Seasonal"] by itself when none applies.'
            f"\n- festival: a single-element array. Choose one of {festivals}."
        )
    text = (
        "## Model input\n" + "\n".join(inputs) + "\n\n## Prediction targets\n" + instructions
        + "\n\nUse any reasoning before the final JSON object."
    )
    return [{"role": "user", "content": [{"type": "image", "text": None}, {"type": "text", "text": text}]}]


def _image_payload(image: object) -> dict:
    from PIL import Image

    payload = image.get("bytes") if isinstance(image, Mapping) else None
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("image must contain encoded image bytes")
    try:
        with Image.open(BytesIO(payload)) as decoded:
            decoded.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("image bytes could not be decoded") from exc
    return {"bytes": payload, "path": None}


def to_roll_row(row: Mapping, *, variant: str, split: str) -> dict:
    """Convert one source row without copying any unreviewed columns."""
    if variant not in VARIANTS or split not in SPLITS:
        raise ValueError("expected a supported ProductAttr variant and split")
    sample_id = row.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be a nonempty string")
    if row.get("split") != split:
        raise ValueError(f"row split does not match requested {split!r}")
    labels = {key: row.get(key) for key in PHYSICAL_FIELDS}
    if variant == "five-task":
        labels.update(seasonality=row.get("seasonality"), festival=[row.get("festival")])
    ground_truth = validate_answer(labels, variant=variant)
    return {
        "sample_id": sample_id,
        "split": split,
        "data_source": DOMAIN,
        "ability": DOMAIN,
        "prompt": build_prompt(row, variant=variant),
        "images": [_image_payload(row.get("image"))],
        "reward_model": {"style": "rule", "ground_truth": json.dumps(ground_truth, allow_nan=False)},
    }


def roll_schema():
    """Arrow schema with a list of inline HF Image features for ROLL."""
    import pyarrow as pa

    text = pa.string()
    image = pa.struct([("bytes", pa.binary()), ("path", text)])
    content = pa.struct([("type", text), ("text", text)])
    prompt = pa.list_(pa.struct([("role", text), ("content", pa.list_(content))]))
    reward = pa.struct([("style", text), ("ground_truth", text)])
    fields = [
        ("sample_id", text), ("split", text), ("data_source", text), ("ability", text),
        ("prompt", prompt), ("images", pa.list_(image)), ("reward_model", reward),
    ]
    # The metadata asks datasets to supply decoded Pillow images to ROLL's
    # standard load_images path. The file keeps images inline for portability.
    value = {"dtype": "string", "_type": "Value"}
    features = {
        "sample_id": value, "split": value, "data_source": value, "ability": value,
        "prompt": [{"role": value, "content": [{"type": value, "text": value}]}],
        "images": [{"_type": "Image"}],
        "reward_model": {"style": value, "ground_truth": value},
    }
    return pa.schema(fields, metadata={b"huggingface": json.dumps({"info": {"features": features}}).encode()})


def convert_parquet(
    source: Path, output: Path, *, variant: str, split: str, expected_rows: int | None = None,
) -> int:
    """Stream a split and publish the result only after validating every row."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if variant not in VARIANTS or split not in SPLITS:
        raise ValueError("expected a supported ProductAttr variant and split")
    if output.exists():
        raise FileExistsError(output)
    data = pq.ParquetFile(source)
    required = {"sample_id", "split", "image", *INPUT_HEADINGS, *PHYSICAL_FIELDS}
    columns = set(data.schema_arrow.names)
    if variant == "five-task":
        required.update(LABELS)
    elif columns.intersection(LABELS):
        raise ValueError("the main variant cannot consume a FiveTask split")
    if not required <= columns:
        raise ValueError(f"missing ProductAttr columns: {', '.join(sorted(required - columns))}")
    count = data.metadata.num_rows
    if not count or expected_rows is not None and count != expected_rows:
        raise ValueError(f"unexpected row count {count}; expected {expected_rows or 'at least one'}")

    output.parent.mkdir(parents=True, exist_ok=True)
    schema = roll_schema()
    seen = set()
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as handle:
        staged = Path(handle.name)
    try:
        with pq.ParquetWriter(staged, schema, compression="zstd") as writer:
            for batch in data.iter_batches(batch_size=64, columns=sorted(required)):
                converted = []
                for row in batch.to_pylist():
                    try:
                        result = to_roll_row(row, variant=variant, split=split)
                        if result["sample_id"] in seen:
                            raise ValueError("duplicate sample_id")
                    except ValueError as exc:
                        raise ValueError(f"row {len(seen) + 1}: {exc}") from exc
                    seen.add(result["sample_id"])
                    converted.append(result)
                writer.write_table(pa.Table.from_pylist(converted, schema=schema))
        os.link(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return len(seen)


def _sha256(path: Path) -> str:
    # hashlib.file_digest became public in Python 3.11.
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input", type=Path, help="Local released Parquet path.")
    input_group.add_argument("--hf-repo", help="Hugging Face dataset repository, as owner/name.")
    parser.add_argument("--hf-file", help="Path to the released Parquet file inside the dataset repository.")
    parser.add_argument("--hf-revision", help="Pinned 40-character dataset commit SHA.")
    parser.add_argument("--sha256", help="Optional expected SHA-256 of the input Parquet.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--expected-rows", type=int)
    args = parser.parse_args()
    if args.hf_repo:
        if not args.hf_file or not re.fullmatch(r"[0-9a-fA-F]{40}", args.hf_revision or ""):
            parser.error("--hf-repo requires --hf-file and a 40-character --hf-revision")
        from huggingface_hub import hf_hub_download

        source = Path(hf_hub_download(
            repo_id=args.hf_repo, filename=args.hf_file, repo_type="dataset", revision=args.hf_revision,
        ))
    else:
        if args.hf_file or args.hf_revision:
            parser.error("--hf-file and --hf-revision require --hf-repo")
        source = args.input
    if args.sha256 and _sha256(source) != args.sha256.lower():
        parser.error("SHA-256 mismatch")
    if args.output.suffix.lower() != ".parquet":
        parser.error("--output must have a .parquet extension")
    count = convert_parquet(
        source, args.output, variant=args.variant, split=args.split, expected_rows=args.expected_rows,
    )
    print(f"Wrote {count} rows to {args.output}")


if __name__ == "__main__":
    main()
