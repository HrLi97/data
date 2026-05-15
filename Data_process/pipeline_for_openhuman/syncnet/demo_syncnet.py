#!/usr/bin/python
#-*- coding: utf-8 -*-

import time, pdb, argparse, subprocess

from SyncNetInstance import *

# ==================== LOAD PARAMS ====================


parser = argparse.ArgumentParser(description = "SyncNet")

parser.add_argument('--initial_model', type=str, default="data/syncnet_v2.model", help='')
parser.add_argument('--batch_size', type=int, default='20', help='')
parser.add_argument('--vshift', type=int, default='15', help='')
parser.add_argument('--videofile', type=str, default="/home/ubuntu/MyFiles/ruidi/silero-vad/datasets/不吃蒲萄_2024-08-29_22-41-03_000-400-800.mp4", help='')
parser.add_argument('--tmp_dir', type=str, default="./temp_dir", help='')
parser.add_argument('--reference', type=str, default="demo1205", help='')

opt = parser.parse_args()


# ==================== RUN EVALUATION ====================

s = SyncNetInstance()

s.loadParameters(opt.initial_model)
print("Model %s loaded."%opt.initial_model)

s.evaluate(opt, videofile=opt.videofile)
