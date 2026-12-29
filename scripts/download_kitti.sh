#!/usr/bin/env bash
set -e

mkdir -p data/kitti

wget -c -P data/kitti https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_selection.zip

unzip -q -n data/kitti/data_depth_selection.zip -d data/kitti
