from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.service import SUPPORTED_EXTENSIONS, ApplicationService


def main() -> None:
    parser = argparse.ArgumentParser(description="将本地文档批量导入知溯知识库")
    parser.add_argument("path", type=Path, help="单个文件或包含文档的目录")
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="首次初始化时不导入 knowledge_base 示例文档",
    )
    args = parser.parse_args()
    if not args.path.exists():
        parser.error(f"路径不存在：{args.path}")

    service = ApplicationService(get_settings(), seed=not args.no_seed)
    paths = [args.path] if args.path.is_file() else sorted(args.path.iterdir())
    success, failed = 0, 0
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            result = service.upload_document(path.name, path.read_bytes())
            print(f"[完成] {result.filename} -> {result.chunks} 个片段")
            success += 1
        except Exception as exc:
            print(f"[失败] {path.name}: {exc}")
            failed += 1
    print(f"导入结束：成功 {success}，失败 {failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

