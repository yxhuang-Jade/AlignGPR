# Resource provenance

- `personalization-apis-movement-sdk-categories.csv`: the archived Foursquare taxonomy supplied with the experiment files, extracted unchanged from `Datasets/tky.zip` → `tky/preprocessed/personalization-apis-movement-sdk-categories.csv`. It contains 1,245 rows with the fields `Category ID`, `Category Name`, and `Category Label`. [Official category documentation](https://docs.foursquare.com/data-products/docs/categories).
- `metadata_overrides.csv`: explicit exceptions that preserve the selected experimental POI labels for NYC POIs `2599` and `2887`, and TKY POI `6837`. These are project-specific compatibility rules, separate from the official taxonomy.
- CA upstream resources are preserved from the supplied `raw_ca.zip`. The derived `dataset_gowalla_ca_ne.csv` is packaged separately from `loc-gowalla_totalCheckins.txt`, `gowalla_spots_subset1.csv`, and `us_state_polygon_json.json`. For upstream processing, see [STHGCN](https://github.com/alipay/Spatio-Temporal-Hypergraph-Model) and [LLM4POI](https://github.com/neolifer/LLM4POI).

The scripts make no API requests. Original entity IDs and encoder mappings are supplied in each dataset's source ZIP.
