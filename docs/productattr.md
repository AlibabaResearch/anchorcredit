# ProductAttr data contract

Use the approved dataset revision accompanying the code release. The Hugging Face configurations are `main` and `five_task`. Each configuration has 6,400 training examples and 800 evaluation examples from the same 7,200 products. `sample_id` joins corresponding examples across configurations. The `train` and `evaluation` splits are disjoint. The evaluation split originates from the paper's validation split.

For a local copy, compare the four Parquet files against the SHA-256 manifest in the dataset release. For a Hub copy, use the immutable dataset commit as the revision. Give the training example the local Parquet paths or prepare them with the converter. See [the training example](../examples/productattr/README.md) for the complete commands.

| Public column | Meaning |
| --- | --- |
| `sample_id`, `split` | Release-specific identifier and fixed split |
| `image` | One image per product, encoded as an embedded WebP payload in the Hugging Face image struct |
| `title`, `description` | Product listing text |
| `category_level_1`, `category_level_2`, `category_leaf` | Product category hierarchy |
| `attributes`, `sku_attributes` | Standard listing and SKU attributes in text form |
| `item_weight_cn` | Packaged shipment weight in grams, finite and nonnegative |
| `item_length_cn`, `item_width_cn`, `item_height_cn` | Packaged dimensions in millimeters, finite and nonnegative |
| `final_fold_flag` | Binary foldability label, 0 or 1 |
| `seasonality` | FiveTask list drawn from Spring, Summer, Autumn and Winter, or the single label Non Seasonal |
| `festival` | FiveTask categorical label, one of Christmas, Halloween, Spring Festival, New Year, Easter, Carnival, Eid al-Fitr and Non Festive |

The converter constructs the VLM prompt from the image and listing fields. It preserves label values and materializes the exact answer fields required by the training recipe. In FiveTask the expected festival answer uses a one-element JSON array. The three dimensions share one reward component. The other components are weight, foldability, and, in FiveTask, seasonality and festival.

Main scoring reports weight and jointly sorted dimension relative MAE and foldability F1. FiveTask also reports task-specific seasonality and festival metrics. Follow the release manifest for label spelling, file names and revision. Release text cleanup and field projection can change model inputs relative to internal experiments.

Datasets are distributed under their own approved terms. The code recipes and tests use generated examples. The paper's sealed test split is outside the dataset release.
