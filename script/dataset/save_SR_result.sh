#!/bin/bash
set -e

# bash script/dataset/save_SR_result.sh

python -m app.dataset.save_SR_result --dataset_name CollegeMsg --batch_size 200
python -m app.dataset.save_SR_result --dataset_name email-Eu-core-temporal --batch_size 200
python -m app.dataset.save_SR_result --dataset_name soc-sign-bitcoinalpha --batch_size 200
python -m app.dataset.save_SR_result --dataset_name soc-sign-bitcoinotc --batch_size 200