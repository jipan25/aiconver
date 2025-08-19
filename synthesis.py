import os
import logging
import torch
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import resample

logger = logging.getLogger("aicnover")


def synthesize_audio(vocals_path, accompaniment_path, model_path, output_path,
                     model_type="so-vits-svc", volume_balance=0.7, output_format="mp3"):
    """
    合成音频（人声+伴奏）

    参数:
        vocals_path: 人声文件路径
        accompaniment_path: 伴奏文件路径
        model_path: 音色模型路径
        output_path: 输出文件路径
        model_type: 模型类型 ("so-vits-svc" 或 "resemblyzer")
        volume_balance: 人声/伴奏音量比 (0.0-1.0)
        output_format: 输出格式 ("mp3", "wav", "flac")

    返回:
        输出文件路径
    """
    # 加载音频文件
    vocals, sr_vocals = librosa.load(vocals_path, sr=None)
    accompaniment, sr_acc = librosa.load(accompaniment_path, sr=None)

    # 统一采样率
    target_sr = 44100
    if sr_vocals != target_sr:
        vocals = librosa.resample(vocals, orig_sr=sr_vocals, target_sr=target_sr)
    if sr_acc != target_sr:
        accompaniment = librosa.resample(accompaniment, orig_sr=sr_acc, target_sr=target_sr)

    # 转换人声
    converted_vocals = _convert_vocals(vocals, target_sr, model_path, model_type)

    # 对齐人声和伴奏长度
    min_length = min(len(converted_vocals), len(accompaniment))
    converted_vocals = converted_vocals[:min_length]
    accompaniment = accompaniment[:min_length]

    # 音量平衡
    vocal_loudness = librosa.amplitude_to_db(np.abs(librosa.stft(converted_vocals))).mean()
    acc_loudness = librosa.amplitude_to_db(np.abs(librosa.stft(accompaniment))).mean()
    loudness_diff = vocal_loudness - acc_loudness

    # 应用音量平衡
    converted_vocals *= volume_balance
    accompaniment *= (1 - volume_balance) * (10 ** (-loudness_diff / 20))

    # 混合音频
    mixed_audio = converted_vocals + accompaniment

    # 动态范围压缩
    mixed_audio = librosa.effects.trim(mixed_audio)[0]
    max_amplitude = np.max(np.abs(mixed_audio))
    if max_amplitude > 0:
        mixed_audio = mixed_audio / max_amplitude * 0.9  # 归一化

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 保存输出文件
    sf.write(output_path, mixed_audio, target_sr, format=output_format)

    return output_path


def _convert_vocals(vocals, sample_rate, model_path, model_type="so-vits-svc"):
    """使用训练好的模型转换人声"""
    if model_type == "so-vits-svc":
        return _convert_with_so_vits_svc(vocals, sample_rate, model_path)
    elif model_type == "resemblyzer":
        return _convert_with_resemblyzer(vocals, sample_rate, model_path)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


def _convert_with_so_vits_svc(vocals, sample_rate, model_path):
    """使用So-VITS-SVC转换人声"""
    from sovits.model import SynthesizerTrn

    # 提取梅尔频谱
    mel_spec = librosa.feature.melspectrogram(
        y=vocals, sr=sample_rate, n_fft=1024, hop_length=256, n_mels=80
    )
    mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec = (mel_spec - mel_spec.min()) / (mel_spec.max() - mel_spec.min()) * 2 - 1
    mel_tensor = torch.tensor(mel_spec).unsqueeze(0)

    # 加载模型
    model = SynthesizerTrn(80, 192, 192, 768, 2, 6, 3, 0.1,
                           "1", [3, 7, 11], [[1, 3, 5]] * 3,
                           [8, 8, 2, 2], 512, [16, 16, 4, 4])
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # 转换人声
    with torch.no_grad():
        converted_mel, _, _ = model.infer(mel_tensor)

    # 将梅尔频谱转换回音频
    converted_mel = converted_mel.squeeze(0).numpy()
    converted_mel = (converted_mel + 1) / 2 * 80 - 40  # 反归一化
    mel_power = librosa.db_to_power(converted_mel)

    # 使用Griffin-Lim算法重建音频
    converted_audio = librosa.feature.inverse.mel_to_audio(
        mel_power, sr=sample_rate, n_fft=1024, hop_length=256, n_iter=32
    )

    return converted_audio


def _convert_with_resemblyzer(vocals, sample_rate, embedding_path):
    """使用Resemblyzer特征转换人声（简化版）"""
    # 加载预训练的语音合成模型（这里使用一个简化的示例）
    # 实际应用中可能需要更复杂的实现或调用外部API
    logger.warning("Resemblyzer仅提供音色特征提取，完整人声转换需要额外的合成模型")

    # 加载预计算的音色嵌入
    voice_embedding = np.load(embedding_path)

    # 这里仅返回原始人声（实际应用中需要结合TTS模型）
    return vocals * 0.9  # 简化处理，实际应替换为真实转换逻辑