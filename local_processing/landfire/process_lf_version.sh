#!/bin/bash
#SBATCH --job-name=lf_batch     
#SBATCH --output=lf_batch_%j.log
#SBATCH --nodes=1                     
#SBATCH --ntasks=1                    
#SBATCH --cpus-per-task=3
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --partition=free
#SBATCH --tmp=40G

LF_PATH="path/to/LANDFIRE/data"
OUTPUT_DIR="path/to/output/tifs"
PYROSTACK="../../"
CSV_PATH="../../temp/LF_2022_CONUS.csv"
REGION="CONUS"
VERSION="2022"
VARS=(
    "FBFM40" "FBFM13" "EVT" "CC" "CH" "CBH" "CBD" "ELEV" "SLPD" "ASP"
)
BILINEAR=(
    "False" "False" "False" "True" "True" "True" "True" "True" "True" "False"
)
# LANDFIRE provides roads for CONUS only
if [ "$REGION" == "CONUS" ]; then
    VARS+=("ROADS")
    BILINEAR+=("False")
fi

echo "Retrieving fire list for LF version: ${VERSION}"
# build_fire_list.py reads inputData/ relative to the repository root, so it runs from there
mkdir -p "$(dirname "$CSV_PATH")"
CSV_PATH="$(cd "$(dirname "$CSV_PATH")" && pwd)/$(basename "$CSV_PATH")"
(cd "$PYROSTACK" && python -u local_processing/landfire/build_fire_list.py \
                             --output "$CSV_PATH" \
                             --landfire-version $VERSION \
                             --region $REGION) || exit 1

for i in "${!VARS[@]}"; do
    LF_VAR="${VARS[$i]}"
    SAMPLING="${BILINEAR[$i]}"

    echo "--------------------------------------------------------"
    echo "Processing LF version: ${VERSION} | Variable: ${LF_VAR}"
    echo "--------------------------------------------------------"
    
    python -u extract_tifs.py --landfire-path $LF_PATH \
                            --landfire-version $VERSION \
                            --landfire-var $LF_VAR \
                            --input $CSV_PATH \
                            --output $OUTPUT_DIR \
                            --bilinear $SAMPLING \
                            --region $REGION
    
done

echo "All batch jobs completed successfully."
