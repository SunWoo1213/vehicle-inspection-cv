#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import os
from yolox.exp import Exp as MyExp

class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()
        
        # ---------------- [모델 구조 설정] ---------------- #
        self.depth = 0.33
        self.width = 0.50
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]

        # ---------------- [데이터셋 경로 및 설정] ---------------- #
        self.num_classes = 14
        self.data_dir = "datasets/vehicle_parts"  # 저장소 루트 기준
        
        self.train_ann = "instances_train_split.json"
        self.val_ann = "instances_val_split.json"

        # (중요) 실제 폴더명으로 고정
        self.train_image_folder = "train"
        self.val_image_folder = "validation"

        # ---------------- [학습 파라미터 튜닝] ---------------- #
        # ★★★ 20 epoch까지 학습하도록 수정 ★★★
        self.max_epoch = 20          # 10 -> 20으로 변경
        
        self.data_num_workers = 8   # (안정성을 위해 4 유지, 빠르면 8 추천)
        self.eval_interval = 1       # 1 epoch마다 검증
        
        self.basic_lr_per_img = 0.01 / 64.0
        self.input_size = (640, 640)
        
        # 마지막 5 epoch는 정밀 학습 (Mosaic 끄기)
        # 20 epoch 중 마지막 5 epoch는 약하게 학습
        self.no_aug_epochs = 5