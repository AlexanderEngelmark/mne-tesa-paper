#!/usr/bin/env bash
# run_ica_categories_v2.sh
# Run the ICA category-agreement comparison (compare_ica_categories.py) on the
# v2 outputs: fixed-pipeline Python ICA infos and MATLAB own-chain ICA
# decompositions, both in analysis_outputs_ica_comp_v2/ica_info/<subject>/.
# Uses a symlink staging tree matching the script's expected layout.
set -euo pipefail
cd "$(dirname "$0")/.."

STAGING=/tmp/ica_cat_staging_v2
INFO=analysis_outputs_ica_comp_v2/ica_info
OUT=analysis_outputs_ica_comp_v2

rm -rf "$STAGING"
for d in "$INFO"/GWM*/; do
    s=$(basename "$d")
    mkdir -p "$STAGING/mne/$s" "$STAGING/matlab/$s/cumulative"
    ln -s "$PWD/$INFO/$s/ica1_info.mat" "$STAGING/mne/$s/ica1_info.mat"
    ln -s "$PWD/$INFO/$s/ica2_info.mat" "$STAGING/mne/$s/ica2_info.mat"
    ln -s "$PWD/$INFO/$s/${s}_matlab_own_ica1.mat" "$STAGING/matlab/$s/cumulative/${s}_cumulative_step7_ica.mat"
    ln -s "$PWD/$INFO/$s/${s}_matlab_own_ica2.mat" "$STAGING/matlab/$s/cumulative/${s}_cumulative_step12_ica.mat"
done

.venv/bin/python analysis_code/compare_ica_categories.py \
    --mne_root "$STAGING/mne" --matlab_root "$STAGING/matlab" \
    --output_dir "$OUT"

echo "Done. Outputs in $OUT"
