"""Generate tiny synthetic ProductAttr splits for a GPU training smoke test."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory


ITEMS = (
    ("Orange folding storage cube", "Fabric sides over a flexible frame.", (280, 225, 55), 390, 1,
     "Non Seasonal", "Non Festive", "#e77528"),
    ("Blue metal bolt tray", "Rigid stamped steel with a shallow rim.", (230, 165, 45), 560, 0,
     "Non Seasonal", "Non Festive", "#385bb1"),
    ("Purple winter knitted scarf", "Soft coarse knit with no rigid parts.", (290, 180, 45), 270, 1,
     "Winter", "Non Festive", "#8b53ac"),
    ("Green Christmas wreath", "Rigid wire wreath with artificial fir branches.", (390, 375, 95), 710, 0,
     "Winter", "Christmas", "#3b8b4c"),
)


def image_bytes(color: str, index: int) -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (112, 112), "#f0f0f0")
    draw = ImageDraw.Draw(image)
    x = 18 + index % 10
    draw.rounded_rectangle((x, 26, 96, 87), radius=6, fill=color, outline="#202020", width=2)
    draw.line((x + 7, 42, 88, 42), fill="#cfcfcf", width=3)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def rows(variant: str, split: str, count: int) -> list[dict]:
    result = []
    for index in range(count):
        item_index = index if split == "train" else index + 1
        name, description, dims, weight, fold, season, festival, color = ITEMS[item_index % len(ITEMS)]
        row = {
            "sample_id": f"synthetic-{split}-{index:04d}",
            "split": split,
            "title": f"{name}, synthetic sample {index + 1}",
            "description": (
                f"{description} The object is roughly {dims[0] // 10} cm across. "
                "Explain the material and the packaging assumptions in two short sentences, "
                "then give the requested JSON object with numeric physical estimates."
            ),
            "category_level_1": "Synthetic examples",
            "category_level_2": "Example shipping items",
            "category_leaf": name,
            "attributes": "",
            "sku_attributes": "",
            "image": {"bytes": image_bytes(color, item_index), "path": None},
            "item_weight_cn": weight + 3 * index,
            "item_length_cn": dims[0],
            "item_width_cn": dims[1],
            "item_height_cn": dims[2],
            "final_fold_flag": fold,
        }
        if variant == "five-task":
            row["seasonality"] = [season]
            row["festival"] = festival
        result.append(row)
    return result


def build_smoke_data(data_dir: Path, variant: str, train_count: int) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from anchorcredit.productattr.prepare import convert_parquet

    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        for split, count in (("train", train_count), ("evaluation", 8)):
            target = data_dir / f"{variant}-{split}.parquet"
            if target.is_file():
                if pq.read_metadata(target).num_rows != count:
                    raise ValueError(f"existing synthetic split has the wrong row count: {target}")
                continue
            source = Path(scratch) / f"{split}.parquet"
            pq.write_table(pa.Table.from_pylist(rows(variant, split, count)), source)
            convert_parquet(source, target, variant=variant, split=split, expected_rows=count)
