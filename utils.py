import os
import logging
import json

import librosa
import numpy as np
from pathlib import Path


def setup_logging():
    """配置日志系统"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler()
        ]
    )


def validate_inputs(args):
    """验证输入参数"""
    if hasattr(args, "input") and args.input:
        if not os.path.exists(args.input):
            raise FileNotFoundError(f"输入文件不存在: {args.input}")

        ext = os.path.splitext(args.input)[1].lower()
        if ext not in [".mp3", ".wav", ".flac", ".m4a"]:
            raise ValueError(f"不支持的音频格式: {ext}")

    if hasattr(args, "voice_samples") and args.voice_samples:
        if not os.path.isdir(args.voice_samples):
            raise NotADirectoryError(f"样本目录不存在: {args.voice_samples}")

        samples = [f for f in os.listdir(args.voice_samples)
                   if f.lower().endswith((".wav", ".mp3", ".flac"))]
        if len(samples) < 3:
            raise ValueError(f"样本数量不足，至少需要3个音频文件，当前: {len(samples)}")

    if hasattr(args, "volume_balance") and args.volume_balance:
        if not 0 <= args.volume_balance <= 1:
            raise ValueError(f"音量平衡必须在0.0-1.0之间，当前: {args.volume_balance}")


def load_config(config_path="config.json"):
    """加载配置文件"""
    default_config = {
        "default_separator": "demucs",
        "default_quality": "medium",
        "default_model_type": "so-vits-svc",
        "default_epochs": 100,
        "default_volume_balance": 0.7,
        "default_output_format": "mp3",
        "clean_temp_files": True
    }

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            user_config = json.load(f)
        default_config.update(user_config)

    # 保存配置文件（如果不存在）
    if not os.path.exists(config_path):
        with open(config_path, "w") as f:
            json.dump(default_config, f, indent=2)

    return default_config


def audio_align(audio1, audio2, sr):
    """对齐两个音频的时间轴"""
    # 提取特征
    features1 = librosa.feature.mfcc(y=audio1, sr=sr, n_mfcc=13)
    features2 = librosa.feature.mfcc(y=audio2, sr=sr, n_mfcc=13)

    # 计算相似度矩阵
    from librosa.sequence import dtw
    _, wp = dtw(features1.T, features2.T, metric="cosine")

    # 根据DTW路径对齐音频
    aligned_audio2 = np.zeros_like(audio1)
    for i, j in wp:
        if i < len(audio1) and j < len(audio2):
            aligned_audio2[i] = audio2[j]

    return aligned_audio2