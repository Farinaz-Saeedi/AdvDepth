#!/usr/bin/env bash
set -e
mkdir -p weights/lite_mono
wget -c -O weights/lite_mono/model.zip \
  https://surfdrive.surf.nl/files/index.php/s/CUjiK221EFLyXDY/download
unzip -q -o weights/lite_mono/model.zip -d weights/lite_mono
