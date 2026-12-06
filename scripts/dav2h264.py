"""
Dahua dav format to mp4(H.264) converter
"""

import subprocess
from argparse import ArgumentParser
from pathlib import Path

from loguru import logger


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="包含 .dav 文件的文件夹")
    args = parser.parse_args()

    folder: Path = args.folder.expanduser()
    if not folder.is_dir():
        parser.error(f"{folder} 不是有效的文件夹路径")

    dav_files = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".dav")
    if not dav_files:
        logger.error(f"未找到 .dav 文件: {folder}")
        return 1

    (folder / "mp4").mkdir(parents=True, exist_ok=True)

    failed = 0
    for dav_file in dav_files:
        mp4_file = folder / "mp4" / dav_file.relative_to(folder).with_suffix(".mp4")

        cmd = ["ffmpeg", "-y", "-i", str(dav_file), "-c:v", "libx264", "-c:a", "aac", str(mp4_file)]
        logger.info(" ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError:
            logger.error("未找到 ffmpeg, 请先安装并添加到 PATH")
            return 1
        except subprocess.CalledProcessError:
            logger.error(f"转换失败: {dav_file}")
            failed += 1

    logger.info(f"转换完成: {len(dav_files) - failed}/{len(dav_files)}")
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
