import os
import logging
import torch
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
from resemblyzer import VoiceEncoder, preprocess_wav

import sys
sys.path.append("./libs/so-vits-svc")
#so_vits_path = "/Users/jipan/soft-dev/tushare-dev/aiconver/libs/so-vits-svc"
#if so_vits_path not in sys.path:
#    sys.path.insert(0, so_vits_path)
from sovits.model import SynthesizerTrn
from sovits.data_utils import TextAudioLoader, TextAudioCollate

logger = logging.getLogger("aicnover")


def train_voice_model(sample_dir, output_path, model_type="so-vits-svc",
                      epochs=100, batch_size=8, pretrained_model=None):
    """
    训练音色模型

    参数:
        sample_dir: 声音样本目录
        output_path: 模型输出路径
        model_type: 模型类型 ("so-vits-svc" 或 "resemblyzer")
        epochs: 训练轮数
        batch_size: 批次大小
        pretrained_model: 预训练模型路径

    返回:
        模型保存路径
    """
    if model_type == "so-vits-svc":
        return _train_so_vits_svc(sample_dir, output_path, epochs, batch_size, pretrained_model)
    elif model_type == "resemblyzer":
        return _train_resemblyzer(sample_dir, output_path)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


def _train_so_vits_svc(sample_dir, output_path, epochs=100, batch_size=8, pretrained_model=None):
    """使用So-VITS-SVC训练音色模型"""
    # 检查样本文件
    sample_files = [f for f in os.listdir(sample_dir) if f.endswith((".wav", ".mp3"))]
    if len(sample_files) < 3:
        raise ValueError("至少需要3个声音样本进行训练")

    logger.info(f"使用So-VITS-SVC训练模型，样本数: {len(sample_files)}, 轮数: {epochs}")

    # 配置模型参数
    hparams = {
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": 0.0001,
        "n_mel_channels": 80,
        "inter_channels": 192,
        "hidden_channels": 192,
        "filter_channels": 768,
        "n_heads": 2,
        "n_layers": 6,
        "kernel_size": 3,
        "p_dropout": 0.1,
        "resblock": "1",
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "upsample_rates": [8, 8, 2, 2],
        "upsample_initial_channel": 512,
        "upsample_kernel_sizes": [16, 16, 4, 4]
    }

    # 准备数据集
    dataset = TextAudioLoader(sample_dir, hparams)
    collate_fn = TextAudioCollate()
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True
    )

    # 初始化模型
    model = SynthesizerTrn(
        hparams["n_mel_channels"],
        hparams["inter_channels"],
        hparams["hidden_channels"],
        hparams["filter_channels"],
        hparams["n_heads"],
        hparams["n_layers"],
        hparams["kernel_size"],
        hparams["p_dropout"],
        hparams["resblock"],
        hparams["resblock_kernel_sizes"],
        hparams["resblock_dilation_sizes"],
        hparams["upsample_rates"],
        hparams["upsample_initial_channel"],
        hparams["upsample_kernel_sizes"]
    )

    # 加载预训练模型
    if pretrained_model and os.path.exists(pretrained_model):
        logger.info(f"加载预训练模型: {pretrained_model}")
        model.load_state_dict(torch.load(pretrained_model, map_location="cpu"))

    model.train()

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams["learning_rate"])
    criterion = torch.nn.L1Loss()

    # 训练循环
    for epoch in range(epochs):
        total_loss = 0.0
        progress_bar = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for batch in progress_bar:
            x, x_lengths, spec, spec_lengths, y, y_lengths = batch
            optimizer.zero_grad()

            # 前向传播
            y_hat, _, _ = model(x, x_lengths, spec, spec_lengths)

            # 计算损失
            loss = criterion(y_hat, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(loader)
        logger.info(f"Epoch {epoch + 1}/{epochs}, 平均损失: {avg_loss:.6f}")

    # 保存模型
    torch.save(model.state_dict(), output_path)
    logger.info(f"So-VITS-SVC模型已保存至: {output_path}")

    return output_path


def _train_resemblyzer(sample_dir, output_path):
    """使用Resemblyzer提取音色特征"""
    logger.info("使用Resemblyzer提取音色特征...")

    # 获取所有音频样本
    sample_files = [os.path.join(sample_dir, f) for f in os.listdir(sample_dir)
                    if f.endswith((".wav", ".mp3"))]

    if not sample_files:
        raise ValueError("未找到声音样本文件")

    # 加载Resemblyzer编码器
    encoder = VoiceEncoder()

    # 预处理所有音频并提取嵌入
    embeddings = []
    for file_path in tqdm(sample_files, desc="处理样本"):
        try:
            # 加载并预处理音频
            wav = preprocess_wav(file_path)
            # 提取嵌入
            embedding = encoder.embed_utterance(wav)
            embeddings.append(embedding)
        except Exception as e:
            logger.warning(f"无法处理样本 {file_path}: {str(e)}")

    if not embeddings:
        raise RuntimeError("无法从样本中提取有效特征")

    # 计算平均嵌入作为音色模型
    avg_embedding = np.mean(embeddings, axis=0)

    # 保存特征向量
    np.save(output_path, avg_embedding)
    logger.info(f"Resemblyzer音色特征已保存至: {output_path}")

    return output_path