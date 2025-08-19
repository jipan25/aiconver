#!/usr/bin/env python3
import argparse
import json
import logging
import os
from pathlib import Path
import shutil
import sys
sys.path.append("./libs/so-vits-svc")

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