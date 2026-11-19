# SpCond: Spatially Conditional Neighborhood Testing

SpCond tests whether cells of type B occur near cells of type A more often than expected **given regional cell composition, per-cell detection depth and a spatial proxy for detection efficiency**. For example, two cell types may both be common in the stroma without preferentially neighboring each other within it. Shuffling labels across a whole section and testing conditional local enrichment answer different questions.

The method is named **SpCond**; the existing Python package and imports remain `spcond` (version `0.3.0`). The technical proxy comes from assay control features. It is not a pathology annotation and can retain biological signal. A positive conditional contrast is not evidence of signaling or physical contact, and a smaller number of calls is not itself evidence of better specificity.

## Try the software

See the [reviewer guide](REVIEWER_GUIDE.md) for source installation, the data-free numerical check and a fixed-direction Xenium tutorial using four checksum-verified members of the public GEO sample GSM7780153. To verify the software files without downloading tissue data:

```sh
shasum -a 256 -c SHA256SUMS
python3 -I redraw_frozen.py receipt/raw_statistics.json > /tmp/spcond-window-ratios.svg
cmp /tmp/spcond-window-ratios.svg receipt/window_ratios.svg
```

Redrawing the aggregate example does not refit the model. The guide separately explains how to obtain the original public inputs and rerun the numerical example. This repository distributes the Python research software, not patient data, manuscript files or the historical analysis workspace. See [LICENSE](LICENSE) for the source license.
