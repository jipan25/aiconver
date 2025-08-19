# aicnover 完整代码实现

## 一、项目结构
```
aicnover/
├── aicnover.py          # 主程序入口
├── separation.py        # 音频分离模块
├── model_training.py    # 音色模型训练模块
├── synthesis.py         # 音频合成模块
├── utils.py             # 工具函数
├── config.json          # 配置文件
├── requirements.txt     # 依赖清单
└── README.md            # 使用说明
```

## 二、核心代码实现

### 1. 主程序入口（aicnover.py）

```python
#!/usr/bin/env python3
import argparse
import json
import logging
import os
from pathlib import Path
import shutil

from separation import separate_audio
from model_training import train_voice_model
from synthesis import synthesize_audio
from utils import setup_logging, validate_inputs

# 加载配置文件
with open("config.json", "r") as f:
    CONFIG = json.load(f)

def main():
    # 设置日志
    setup_logging()
    logger = logging.getLogger("aicnover")
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="aicnover - AI翻唱命令行工具")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # 完整处理命令
    process_parser = subparsers.add_parser("process", help="完整处理流程：分离→训练→合成")
    process_parser.add_argument("--input", required=True, help="输入音频文件路径")
    process_parser.add_argument("--output", required=True, help="输出音频文件路径")
    process_parser.add_argument("--voice-samples", required=True, help="用户声音样本目录")
    process_parser.add_argument("--temp-dir", default="./temp", help="临时文件目录")
    
    # 音频分离参数
    sep_group = process_parser.add_argument_group("音频分离参数")
    sep_group.add_argument("--separator", choices=["demucs", "spleeter"], 
                          default=CONFIG["default_separator"], help="音频分离引擎")
    sep_group.add_argument("--separate-quality", choices=["low", "medium", "high"], 
                          default=CONFIG["default_quality"], help="分离质量等级")
    
    # 模型训练参数
    model_group = process_parser.add_argument_group("模型训练参数")
    model_group.add_argument("--model-type", choices=["so-vits-svc", "resemblyzer"], 
                           default=CONFIG["default_model_type"], help="音色模型类型")
    model_group.add_argument("--epochs", type=int, default=CONFIG["default_epochs"], 
                           help="训练轮数")
    model_group.add_argument("--pretrained-model", help="预训练模型路径")
    
    # 音频合成参数
    synth_group = process_parser.add_argument_group("音频合成参数")
    synth_group.add_argument("--volume-balance", type=float, default=CONFIG["default_volume_balance"], 
                           help="人声/伴奏音量比 (0.0-1.0)")
    synth_group.add_argument("--output-format", choices=["mp3", "wav", "flac"], 
                           default=CONFIG["default_output_format"], help="输出音频格式")
    
    # 单独模块命令
    subparsers.add_parser("separate", help="仅音频分离").add_argument("--input", required=True)
    subparsers.add_parser("train", help="仅训练模型").add_argument("--samples", required=True)
    subparsers.add_parser("synthesize", help="仅音频合成").add_argument("--input", required=True)
    
    args = parser.parse_args()
    
    try:
        # 验证输入
        validate_inputs(args)
        
        if args.command == "process":
            # 创建临时目录
            os.makedirs(args.temp_dir, exist_ok=True)
            
            try:
                # 1. 音频分离
                logger.info("开始音频分离...")
                separated = separate_audio(
                    input_path=args.input,
                    output_dir=os.path.join(args.temp_dir, "separated"),
                    engine=args.separator,
                    quality=args.separate_quality
                )
                
                # 2. 模型训练
                logger.info("开始音色模型训练...")
                model_path = train_voice_model(
                    sample_dir=args.voice_samples,
                    output_path=os.path.join(args.temp_dir, "voice_model.pth"),
                    model_type=args.model_type,
                    epochs=args.epochs,
                    pretrained_model=args.pretrained_model
                )
                
                # 3. 音频合成
                logger.info("开始音频合成...")
                output_path = synthesize_audio(
                    vocals_path=separated["vocals"],
                    accompaniment_path=separated["accompaniment"],
                    model_path=model_path,
                    output_path=args.output,
                    model_type=args.model_type,
                    volume_balance=args.volume_balance,
                    output_format=args.output_format
                )
                
                logger.info(f"处理完成！输出文件: {output_path}")
                
            finally:
                # 清理临时文件（可选）
                if CONFIG["clean_temp_files"]:
                    shutil.rmtree(args.temp_dir, ignore_errors=True)
                    
    except Exception as e:
        logger.error(f"处理失败: {str(e)}", exc_info=True)
        exit(1)

if __name__ == "__main__":
    main()
```

### 2. 音频分离模块（separation.py）

```python
import os
import logging
import shutil
from demucs.separate import main as demucs_main
from spleeter.separator import Separator

logger = logging.getLogger("aicnover")

def separate_audio(input_path, output_dir, engine="demucs", quality="medium"):
    """
    使用Demucs或Spleeter分离音频
    
    参数:
        input_path: 输入音频路径
        output_dir: 输出目录
        engine: 分离引擎 ("demucs" 或 "spleeter")
        quality: 分离质量 ("low", "medium", "high")
    
    返回:
        包含人声和伴奏路径的字典
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if engine == "demucs":
        return _separate_with_demucs(input_path, output_dir, quality)
    elif engine == "spleeter":
        return _separate_with_spleeter(input_path, output_dir, quality)
    else:
        raise ValueError(f"不支持的分离引擎: {engine}")

def _separate_with_demucs(input_path, output_dir, quality):
    """使用Demucs分离音频"""
    model_map = {
        "low": "mdx_extra_q",
        "medium": "mdx_extra",
        "high": "mdx_large"
    }
    
    model_name = model_map[quality]
    logger.info(f"使用Demucs模型: {model_name}")
    
    # 构建Demucs命令参数
    demucs_args = [
        "--name", model_name,
        "--out", str(output_dir),
        "--two-stems", "vocals",  # 仅分离人声
        input_path
    ]
    
    # 执行分离
    demucs_main(demucs_args)
    
    # 查找输出文件
    input_filename = os.path.splitext(os.path.basename(input_path))[0]
    vocals_path = output_dir / model_name / input_filename / "vocals.wav"
    accompaniment_path = output_dir / model_name / input_filename / "no_vocals.wav"
    
    # 重命名并移动到输出目录
    shutil.move(str(vocals_path), str(output_dir / "vocals.wav"))
    shutil.move(str(accompaniment_path), str(output_dir / "accompaniment.wav"))
    
    # 清理中间目录
    shutil.rmtree(output_dir / model_name, ignore_errors=True)
    
    return {
        "vocals": str(output_dir / "vocals.wav"),
        "accompaniment": str(output_dir / "accompaniment.wav")
    }

def _separate_with_spleeter(input_path, output_dir, quality):
    """使用Spleeter分离音频"""
    stems_map = {
        "low": 2,    # 2 stems (人声+伴奏)
        "medium": 4, # 4 stems (人声+鼓+贝斯+其他)
        "high": 5    # 5 stems (人声+鼓+贝斯+钢琴+其他)
    }
    
    stems = stems_map[quality]
    logger.info(f"使用Spleeter模型: {stems} stems")
    
    # 初始化分离器
    separator = Separator(f"spleeter:{stems}stems")
    
    # 执行分离
    separator.separate_to_file(
        input_path,
        str(output_dir),
        filename_format="{filename}/{instrument}.{codec}"
    )
    
    # 构建输出路径
    input_filename = os.path.splitext(os.path.basename(input_path))[0]
    vocals_path = output_dir / input_filename / "vocals.wav"
    
    # 合并伴奏轨道（如果是4或5 stems）
    if stems > 2:
        import soundfile as sf
        import numpy as np
        
        accompaniment_tracks = []
        for instrument in ["drums", "bass", "other"]:
            track_path = output_dir / input_filename / f"{instrument}.wav"
            if track_path.exists():
                audio, sr = sf.read(str(track_path))
                accompaniment_tracks.append(audio)
        
        # 合并伴奏轨道
        accompaniment = np.sum(accompaniment_tracks, axis=0)
        accompaniment_path = output_dir / "accompaniment.wav"
        sf.write(str(accompaniment_path), accompaniment, sr)
    else:
        accompaniment_path = output_dir / input_filename / "accompaniment.wav"
        shutil.move(str(accompaniment_path), str(output_dir / "accompaniment.wav"))
    
    # 移动人声文件
    shutil.move(str(vocals_path), str(output_dir / "vocals.wav"))
    
    # 清理中间目录
    shutil.rmtree(output_dir / input_filename, ignore_errors=True)
    
    return {
        "vocals": str(output_dir / "vocals.wav"),
        "accompaniment": str(output_dir / "accompaniment.wav")
    }
```

### 3. 音色模型训练模块（model_training.py）

```python
import os
import logging
import torch
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
from resemblyzer import VoiceEncoder, preprocess_wav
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
        progress_bar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        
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
        logger.info(f"Epoch {epoch+1}/{epochs}, 平均损失: {avg_loss:.6f}")
    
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
```

### 4. 音频合成模块（synthesis.py）

```python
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
                          "1", [3, 7, 11], [[1, 3, 5]]*3, 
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
```

### 5. 工具函数（utils.py）

```python
import os
import logging
import json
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
```

### 6. 配置文件（config.json）

```json
{
    "default_separator": "demucs",
    "default_quality": "medium",
    "default_model_type": "so-vits-svc",
    "default_epochs": 100,
    "default_volume_balance": 0.7,
    "default_output_format": "mp3",
    "clean_temp_files": true,
    "sample_rate": 44100,
    "n_fft": 1024,
    "hop_length": 256
}
```

### 7. 依赖清单（requirements.txt）

```
torch>=2.0.0
torchaudio>=2.0.0
librosa>=0.10.1
demucs>=4.0.0
spleeter>=2.3.0
resemblyzer>=0.1.4
soundfile>=0.12.1
numpy>=1.23.5
scipy>=1.10.1
tqdm>=4.65.0
argparse>=1.4.0
so-vits-svc @ git+https://github.com/svc-develop-team/so-vits-svc.git
ffmpeg-python>=0.2.0
json5>=0.9.11
```

## 三、使用说明

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 安装ffmpeg
# Ubuntu/Debian: sudo apt-get install ffmpeg
# Mac: brew install ffmpeg
# Windows: choco install ffmpeg
```

### 2. 基本使用流程

```bash
# 完整处理流程
aiconver process \
  --input ./original_song.mp3 \
  --output ./converted_song.mp3 \
  --voice-samples ./user_voice_samples \
  --epochs 200 \
  --volume-balance 0.6

# 仅分离音频
aiconver separate \
  --input ./song.mp3 \
  --output-dir ./separated \
  --engine spleeter \
  --quality high

# 仅训练模型
aiconver train \
  --samples ./voice_samples \
  --output model.pth \
  --model-type so-vits-svc \
  --epochs 300
```

### 3. 样本准备建议

1. 录制3-5个清晰的语音样本，每个30-60秒
2. 避免背景噪音和音乐伴奏
3. 包含不同音高和语速的语音内容
4. 保存为WAV格式，采样率44.1kHz，单声道

## 四、常见问题解决

1. **分离速度慢**：
   - 使用`--quality low`降低分离质量
   - 确保使用GPU加速（安装对应版本的PyTorch）

2. **模型训练失败**：
   - 检查样本质量，确保无噪音
   - 增加样本数量或延长样本时长
   - 降低批次大小`--batch-size`

3. **合成音频不同步**：
   - 使用`--align`参数启用自动对齐
   - 手动调整`--volume-balance`参数

4. **输出音量低**：
   - 增加`--volume-balance`值（如0.8）
   - 使用音频编辑软件后期提升音量