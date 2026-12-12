#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"
THIRD_PARTY_DIR="${ROOT_DIR}/third_party"

mkdir -p "${DATA_DIR}/cones" "${DATA_DIR}/teddy" "${DATA_DIR}/motorcycle_full" "${DATA_DIR}/motorcycle_half" "${THIRD_PARTY_DIR}"

if [ ! -f "${THIRD_PARTY_DIR}/stb_image.h" ]; then
    echo "[fetch] Downloading stb_image.h..."
    curl -sSL -o "${THIRD_PARTY_DIR}/stb_image.h" https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
fi

if [ ! -f "${THIRD_PARTY_DIR}/stb_image_write.h" ]; then
    echo "[fetch] Downloading stb_image_write.h..."
    curl -sSL -o "${THIRD_PARTY_DIR}/stb_image_write.h" https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h
fi

if [ ! -f "${DATA_DIR}/cones/im2.png" ]; then
    echo "[fetch] Downloading cones..."
    curl -sSL -o "${DATA_DIR}/cones.zip" https://vision.middlebury.edu/stereo/data/scenes2003/newdata/cones/cones-png-2.zip
    python3 -m zipfile -e "${DATA_DIR}/cones.zip" "${DATA_DIR}/cones_tmp"
    mv "${DATA_DIR}"/cones_tmp/*/* "${DATA_DIR}/cones/" 2>/dev/null || mv "${DATA_DIR}"/cones_tmp/* "${DATA_DIR}/cones/"
    rm -rf "${DATA_DIR}/cones_tmp" "${DATA_DIR}/cones.zip"
fi

if [ ! -f "${DATA_DIR}/teddy/im2.png" ]; then
    echo "[fetch] Downloading teddy..."
    curl -sSL -o "${DATA_DIR}/teddy.zip" https://vision.middlebury.edu/stereo/data/scenes2003/newdata/teddy/teddy-png-2.zip
    python3 -m zipfile -e "${DATA_DIR}/teddy.zip" "${DATA_DIR}/teddy_tmp"
    mv "${DATA_DIR}"/teddy_tmp/*/* "${DATA_DIR}/teddy/" 2>/dev/null || mv "${DATA_DIR}"/teddy_tmp/* "${DATA_DIR}/teddy/"
    rm -rf "${DATA_DIR}/teddy_tmp" "${DATA_DIR}/teddy.zip"
fi

for f in im0.png im1.png disp0.pfm disp1.pfm calib.txt; do
    if [ ! -f "${DATA_DIR}/motorcycle_full/${f}" ]; then
        echo "[fetch] Downloading motorcycle_full/${f}..."
        curl -sSL -o "${DATA_DIR}/motorcycle_full/${f}" "https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Motorcycle-perfect/${f}"
    fi
done

echo "[fetch] Checking downloaded files:"
ls -lh "${DATA_DIR}/cones" "${DATA_DIR}/teddy" "${DATA_DIR}/motorcycle_full" "${THIRD_PARTY_DIR}"
