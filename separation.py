import os
import logging
import shutil
from demucs.separate import main as demucs_main
# import spleeter.Separator
import demucs

logger = logging.getLogger("aiconver")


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
        "low": 2,  # 2 stems (人声+伴奏)
        "medium": 4,  # 4 stems (人声+鼓+贝斯+其他)
        "high": 5  # 5 stems (人声+鼓+贝斯+钢琴+其他)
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