# M4.9 - UAVDT source-GT conversion to pinned TrackEval

**Evidence boundary:** CPU-only synthetic implementation and parser smoke tests. No
original UAVDT images, trained ReID checkpoints or real metric results are included.

## Input schema and semantics

Original annotation file: M0201_gt_whole.txt (similarly named for other
sequences). It has exactly nine integer fields:

| Position | UAVDT field | Accepted value |
| --- | --- | --- |
| 1 | frame index | 1 through original sequence length |
| 2 | sequence-local identity | positive, unique per frame |
| 3-6 | left, top, width, height | integer xywh, width/height positive |
| 7 | out of view | original code 1, 2, or 3 |
| 8 | occlusion | original code 1, 2, 3, or 4 |
| 9 | object category | original code 1, 2, or 3 |

Source annotation code names and scheme are described by the official UAVDT
project and the TensorBay loader. The distinct M0201_gt.txt from the official
MOT toolkit is NOT the same file as the original nine-column gt_whole source.

The pinned TrackEval MotChallenge2DBox parser reads the seventh field as
ground-truth mark and the eighth as ground-truth class. It supports only
the class name pedestrian. To score a single combined VEHICLE category,
we explicitly alias every source vehicle to TrackEval class ID 1 and
mark 1, without pretending the source category was a pedestrian label.
The converter's ten-column output is:

    frame,id,left,top,width,height,1,1,-1,-1

The last two fields are unused placeholders. No source occlusion or out-of-view
codes are silently recast as confidence, visibility, or class numbers. The
source-to-output transform is lossy for raw code metadata; provenance reports
source-code histograms and canonical nine-field roundtrip separately.

References:
- Official dataset description: https://sites.google.com/view/grli-uavdt/
- Public nine-column loader: https://tensorbay-python-sdk.graviti.com/en/v1.20.0/_modules/tensorbay/opendataset/UAVDT/loader.html
- Exact pinned TrackEval parser at commit 12c8791b303e0a0b50f753af204249e622d0281a:
  https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/datasets/mot_challenge_2d_box.py

## Validation invariants

1. Only the six ReID development-validation sequences are allowed. The frozen
   20-sequence test set is refused.
2. Input filename must be <sequence>_gt_whole.txt; its row count and sequence
   length must match the committed original UAVDT inventory.
3. Non-integer/nonfinite values, unknown attribute codes, duplicate
   frame/target pairs, nonpositive dimensions and out-of-range frames fail.
4. Canonically sort by frame then ID. Confirm every converted row matches the
   source identity and exact integer geometry, with a typed nine-field
   roundtrip and a ten-field output hash.
5. Generate a separate aggregate provenance manifest: actual file-byte
   SHA-256, split/inventory SHA-256, code distributions, pinned parser commit,
   class alias declaration and limitations.
6. Output must be fresh, in a separate directory. Existing results and
   original UAVDT files are not overwritten.

## Usage with authorized original annotation files

    mkdir -p experiments/reid_evaluation/gt_conversion/M0201

    python scripts/convert_uavdt_gt_trackeval.py \
      --sequence M0201 \
      --source /authorized/UAVDT/GT/M0201_gt_whole.txt \
      --output-dir experiments/reid_evaluation/gt_conversion/M0201

The output directory receives M0201_gt.txt and M0201_gt.conversion.json.
This creates TrackEval-compatible inputs, NOT ground-truth identity metrics.

Run data-free tests:

    python -m pytest -q -m 'not integration' tests/test_uavdt_gt_convert.py

Run the exact pinned TrackEval parser smoke test (synthetic GT and tracker):

    git submodule update --init baselines/TrackEval
    python -m pytest -q -m integration tests/test_uavdt_trackeval_parser.py

The same CI job scores three synthetic four-frame tracks using the pinned
HOTA, Identity and CLEAR implementations. The GT has one identity throughout.
Every reported box matches the GT exactly. CLEAR and Identity use IoU 0.5.
HOTA and AssA are checked at every threshold from 0.05 to 0.95.

| Tracker observations | HOTA | AssA | IDF1 | ID switches |
| --- | ---: | ---: | ---: | ---: |
| One ID throughout | 1 | 1 | 1 | 0 |
| New ID after frame 2 | √0.5 | 1/2 | 1/2 | 1 |
| Same ID, frame 2 missing | 3/4 | 3/4 | 6/7 | 0 |

For the switch, each tracker identity covers half the GT track and all four
detections match. For the miss, detection and association accuracy are both
3/4. Three identity true positives and one false negative give IDF1 = 6/7.
These fractions are regression expectations for fabricated tracks.

## Outstanding research gates

- Independent human review of a small sample of original UAVDT annotations
  and code semantics against official dataset documentation.
- Explicitly validate official MOT toolkit ground truth vs source GT conversion,
  especially any ignore-region handling and ground-truth retention decisions.
- Actual authorized validation sequence sources, detector inputs and paired
  tracker results for M4.8 preflight.
- Complete TrackEval metric protocol and real annotated identity evaluation.
  Only then may HOTA, IDF1, AssA and IDSW be reported; parser smoke tests cannot
  provide tracking performance evidence.

The historical 20-sequence frozen no-ReID baseline is unchanged.

## Structural comparison with a reference export

Run this read-only check on an authorized toolkit export in ten-column MOT
format with mark 1 and class 1, after the source inventory and split gates pass:

    python scripts/compare_uavdt_gt.py \
      --sequence M0201 \
      --source /authorized/UAVDT/GT/M0201_gt_whole.txt \
      --reference /authorized/toolkit/GT/M0201_gt.txt \
      --ignore-regions /authorized/toolkit/GT/M0201_gt_ignore.txt

The command emits JSON on stdout and writes no files. Exit 0 means all
frame/identity keys and exact numeric xywh boxes match. Exit 1 reports structural
differences, with counts of missing reference rows, extra reference rows and
changed boxes. Exit 2 indicates invalid inputs. Duplicate keys, fractional
frame/identity indices, invalid dimensions, nonfinite values and unsupported
mark/class values are rejected. An empty reference reports all source rows
missing. Numeric formatting and row ordering do not affect the comparison.
The last two numeric metadata fields are excluded from comparison.

The report includes conversion provenance and a hash of the reference bytes
used in the comparison. The optional ignore file is fingerprinted as opaque
bytes. Its presence does not validate its contents or apply ignore filtering.
A structural match leaves source authenticity, code semantics, retention
decisions, ignore-region equivalence and annotation-to-video alignment open.
A source observation omitted by the toolkit is reported as missing, even if
later independent review establishes a valid exclusion reason.

Synthetic comparison and CLI tests run with:

    python -m pytest -q tests/test_uavdt_gt_compare.py

### Reviewing discrepancies (report schema v2)

The report now includes `discrepancy_examples` for `missing_reference`,
`extra_reference` and `changed_geometry`. Each example identifies the frame
and sequence-local identity, with source and reference xywh values. An absent
row has a null box. Geometry is encoded as decimal strings to preserve exact
values without float rounding.

`--max-examples N` controls the maximum examples **per category** (default 10,
accepted range 0-1000). Examples are selected in ascending numeric frame/identity
order, independent of input row order. `omitted_examples` records the remaining
count for each category. Use 0 for counts only. Limits never change full-input
counts, structural-match decisions or exit status. Selection retains at most N
keys per category; parsing still holds all input rows for exact comparison.

Schema v2 adds these details to the v1 counts and provenance. Reports now expose
bounded annotation identities and geometry, so review before sharing them.
A mismatch is evidence to investigate, not permission to modify original GT
or infer toolkit retention/ignore policies.

### Binding conversion provenance to validated bytes

The converter reads each source annotation, split configuration and inventory
file once. Parsing, validation and SHA-256 fingerprints use those same captured
bytes, including original line endings. A later replacement or removal of a
file cannot cause the report to fingerprint a different version from the one
used for conversion. Reference-export comparison already parses and hashes the
same captured reference bytes.

This binds each fingerprint to the bytes consumed. It does not lock files,
provide an atomic snapshot across different files, or prove that paths still
contain those bytes after conversion. Keep experiment inputs immutable and
verify hashes when reusing them. Source authenticity, authorization and
annotation semantics still require independent evidence.
