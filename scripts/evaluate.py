from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings, get_settings
from app.service import ApplicationService


def main() -> None:
    parser = argparse.ArgumentParser(description="在仓库金标问题集上评估检索排序")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("evaluation/questions.json"),
        help="金标问题 JSON 文件",
    )
    parser.add_argument("--mode", choices=["demo", "ollama"], help="临时覆盖 APP_MODE")
    args = parser.parse_args()

    settings = get_settings()
    if args.mode:
        settings = Settings(**{**settings.__dict__, "mode": args.mode})
    service = ApplicationService(settings)
    gold = json.loads(args.questions.read_text(encoding="utf-8"))

    reciprocal_sum = 0.0
    hit_at_1 = 0
    hit_at_3 = 0
    for item in gold:
        state = service.pipeline.invoke(item["question"], f"eval_{item['id']}")
        filenames = [hit["filename"] for hit in state.get("hits", [])]
        expected = item["expected_filename"]
        rank = filenames.index(expected) + 1 if expected in filenames else 0
        hit_at_1 += int(rank == 1)
        hit_at_3 += int(1 <= rank <= 3)
        reciprocal_sum += 1 / rank if rank else 0.0
        marker = "✓" if rank else "×"
        print(f"{marker} {item['id']:>02}. rank={rank or '-'}  {item['question']}")

    total = max(1, len(gold))
    print()
    print(f"问题数：{len(gold)}")
    print(f"文档级 Top-1：{hit_at_1 / total:.1%}")
    print(f"文档级 Top-3：{hit_at_3 / total:.1%}")
    print(f"文档级 MRR：{reciprocal_sum / total:.3f}")
    print("说明：以上只评估最终 Top-3 的文档命中，不等同于答案正确率。")


if __name__ == "__main__":
    main()

