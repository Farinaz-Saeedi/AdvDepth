#!/usr/bin/env bash
set -e
mkdir -p weights/depth_hints
wget -c -O weights/depth_hints/models.zip \
  https://storage.googleapis.com/niantic-lon-static/research/depth-hints/DH-Resnet50/models.zip
unzip -q -o weights/depth_hints/models.zip -d weights/depth_hints
