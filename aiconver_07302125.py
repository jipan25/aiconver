#!/usr/bin/env python3
"""
AI翻唱命令行工具 - 简化实现
支持在MacBook上运行，使用少量样本创建音色模型并进行人声替换
"""

import os
import sys
import argparse
import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch import nn
from pathlib import Path
from tqdm import tqdm

# 检查GPU可用性
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"使用设备: {device}")


class VoiceEncoder(nn.Module):
    """简化的音色编码器模型"""

    def __init__(self, input_dim=80, hidden_dim=256, emb_dim=128):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, 3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1)
        self.conv3 = nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, emb_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = x.permute(0, 2, 1)
        _, h_n = self.gru(x)
        return self.fc(h_n.squeeze(0))


class VoiceConverter(nn.Module):
    """音色转换模型"""

    def __init__(self, input_dim=80, output_dim=80, emb_dim=128):
        super().__init__()
        self.emb_dim = emb_dim
        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(512, 512, 3, padding=1),
            nn.ReLU()
        )
        self.converter = nn.Sequential(
            nn.Conv1d(512 + emb_dim, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(512, 256, 3, padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(256, output_dim, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x, emb):
        x = x.permute(0, 2, 1)
        x = self.encoder(x)

        # 将音色嵌入扩展到与特征图相同的时间步
        emb = emb.unsqueeze(2).repeat(1, 1, x.shape[2])

        # 拼接特征和音色嵌入
        x = torch.cat([x, emb], dim=1)
        x = self.converter(x)
        x = self.decoder(x)
        return x.permute(0, 2, 1)


def preprocess_audio(file_path, sr=22050, n_mels=80):
    """预处理音频文件"""
    audio, orig_sr = librosa.load(file_path, sr=sr)

    # 提取梅尔频谱
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=n_mels
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    # 归一化
    log_mel = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min()) * 2 - 1

    return torch.tensor(log_mel.T, dtype=torch.float32), audio, sr


def train_voice_model(voice_samples, epochs=100, batch_size=4):
    """训练音色模型"""
    print(f"开始训练音色模型，使用 {len(voice_samples)} 个样本...")

    # 预处理所有样本
    samples = []
    for sample in tqdm(voice_samples, desc="预处理样本"):
        mel, _, _ = preprocess_audio(sample)
        samples.append(mel)

    # 创建模型
    encoder = VoiceEncoder().to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.0001)

    # 训练循环
    for epoch in range(epochs):
        total_loss = 0
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            batch = [b for b in batch if b.shape[0] > 0]
            if not batch:
                continue

            # 填充批次
            max_len = max(b.shape[0] for b in batch)
            padded_batch = []
            for b in batch:
                pad_size = max_len - b.shape[0]
                padded = torch.cat([b, torch.zeros(pad_size, b.shape[1])], dim=0)
                padded_batch.append(padded)

            inputs = torch.stack(padded_batch).to(device)

            # 训练步骤
            optimizer.zero_grad()
            embeddings = encoder(inputs)

            # 简化损失函数 - 鼓励相似样本有相似嵌入
            loss = torch.mean(torch.abs(embeddings[1:] - embeddings[:-1]))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss:.4f}")

    print("音色模型训练完成!")
    return encoder


def convert_voice(input_file, output_file, voice_encoder, converter_model=None):
    """转换歌曲中的人声"""
    print(f"转换歌曲: {input_file} -> {output_file}")

    # 预处理输入音频
    input_mel, input_audio, sr = preprocess_audio(input_file)
    input_tensor = input_mel.unsqueeze(0).to(device)

    # 提取输入音频的音色嵌入
    with torch.no_grad():
        input_embedding = voice_encoder(input_tensor)

    # 如果没有提供转换模型，创建一个简单的
    if converter_model is None:
        converter_model = VoiceConverter().to(device)

    # 转换音频
    with torch.no_grad():
        converted_mel = converter_model(input_tensor, input_embedding)

    # 将梅尔频谱转换回音频
    converted_mel = converted_mel.squeeze(0).cpu().numpy().T
    converted_mel = (converted_mel + 1) / 2  # 反归一化
    mel_power = librosa.db_to_power(converted_mel)

    # 使用Griffin-Lim算法重建音频
    audio = librosa.feature.inverse.mel_to_audio(
        mel_power,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_iter=32
    )

    # 保存结果
    sf.write(output_file, audio, sr)
    print(f"转换完成! 输出保存至: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="AI翻唱命令行工具")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 创建音色模型命令
    create_parser = subparsers.add_parser("create-model", help="创建音色模型")
    create_parser.add_argument("--samples", nargs="+", required=True,
                               help="声音样本文件列表 (.wav)")
    create_parser.add_argument("--output", required=True,
                               help="输出模型文件 (.pth)")

    # 转换歌曲命令
    convert_parser = subparsers.add_parser("convert", help="转换歌曲中的人声")
    convert_parser.add_argument("--input", required=True, help="输入歌曲文件 (.mp3)")
    convert_parser.add_argument("--model", required=True, help="音色模型文件 (.pth)")
    convert_parser.add_argument("--output", required=True, help="输出文件 (.wav)")

    args = parser.parse_args()

    if args.command == "create-model":
        # 创建音色模型
        encoder = train_voice_model(args.samples)
        torch.save(encoder.state_dict(), args.output)
        print(f"音色模型已保存至: {args.output}")

    elif args.command == "convert":
        # 加载音色模型
        encoder = VoiceEncoder().to(device)
        encoder.load_state_dict(torch.load(args.model))
        encoder.eval()

        # 转换歌曲
        convert_voice(args.input, args.output, encoder)


if __name__ == "__main__":
    main()