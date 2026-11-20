#!/usr/bin/env python3
"""归档恢复演示：半写 → 重启恢复 → 续写 → 再重启（进程内走完整剧本）。

与 scripts/walkthrough.py 不同，本脚本不连真实服务，而是用 TestClient 在进程内
调同一套 API；“重启”通过在同一镜像文件上重建 TapeImage 来模拟（等价于进程重启），
“崩溃半写”则直接向镜像文件追加半条记录。

用法: python3 scripts/archive_recovery_demo.py
"""
from __future__ import annotations

import base64
import hashlib
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 仓库根目录

# 演示用的镜像放在临时目录；必须在导入 app 之前设好（服务启动即扫描镜像）
DEMO_DIR = tempfile.mkdtemp(prefix="tape-recovery-demo-")
IMAGE = os.path.join(DEMO_DIR, "tape-volume-1.img")
os.environ["TAPE_IMAGE"] = IMAGE
os.environ["TAPE_VOLUME"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

import app.main as main  # noqa: E402
from app.main import app  # noqa: E402
from app.tape import TapeImage, encode_record  # noqa: E402

client = TestClient(app)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def archive(file: str, data: bytes) -> dict:
    r = client.post("/archive", json={"file": file, "content_base64": b64(data)})
    r.raise_for_status()
    return r.json()


def show_catalog(tag: str) -> dict:
    cat = client.get("/archive/catalog").json()
    copies = ", ".join(f"{c['file']}@{c['volume']}:{c['position']}" for c in cat["copies"]) or "（空）"
    print(f"  [{tag}] 卷{cat['volume']} 下一序号={cat['next_position']}")
    print(f"    完好副本: {copies}")
    print(f"    损坏/半写序号: {cat['damaged'] or '无'}")
    return cat


def restart() -> None:
    """模拟进程重启：丢掉内存里的 TapeImage，只凭镜像文件重建。"""
    main.tape = TapeImage(IMAGE, volume=1)


def main_() -> int:
    print(f"镜像文件: {IMAGE}")

    print("\n== 1. 归档员提交 3 份文件 (POST /archive)")
    for name, data in [("a.txt", b"alpha"), ("b.txt", b"bravo"), ("c.txt", b"charlie")]:
        got = archive(name, data)
        print(f"  {name} -> 卷{got['volume']} 序号{got['position']} ({got['size']}B, sha256={got['sha256'][:12]}…)")
    show_catalog("写入后")

    print("\n== 2. 模拟崩溃：第 4 条记录只写了一半（头部完整、内容残缺）")
    half = encode_record(1, 4, "d.txt", b"delta" * 20)
    with open(IMAGE, "ab") as f:
        f.write(half[: len(half) // 2])
    print(f"  镜像追加 {len(half) // 2} 字节残带（完整记录应为 {len(half)} 字节）")

    print("\n== 3. 重启服务：只凭镜像重建目录")
    restart()
    cat = show_catalog("重启后")
    assert [c["position"] for c in cat["copies"]] == [1, 2, 3]
    assert cat["damaged"] == [4], "半写记录应单列为损坏"
    r = client.get("/archive/records/4")
    print(f"  读 4 号记录 -> HTTP {r.status_code}（损坏记录不可取回）")

    print("\n== 4. 恢复后续写：已占序号不复用")
    for name, data in [("e.txt", b"echo"), ("f.txt", b"foxtrot")]:
        got = archive(name, data)
        print(f"  {name} -> 卷{got['volume']} 序号{got['position']}")
    assert got["position"] == 6, "4 号被残带占用，续写应从 5 开始"

    print("\n== 5. 再重启：坏位置后面的完好副本原序号找回")
    restart()
    cat = show_catalog("再重启后")
    assert [c["position"] for c in cat["copies"]] == [1, 2, 3, 5, 6]
    assert cat["damaged"] == [4]
    rec = client.get("/archive/records/6").json()
    ok = rec["content_base64"] == b64(b"foxtrot") and rec["sha256"] == hashlib.sha256(b"foxtrot").hexdigest()
    print(f"  读回 6 号 {rec['file']}: 内容校验 {'通过' if ok else '失败！'}")

    print("\n== 6. 目录直接衔接取回流程 (POST /jobs 用同一副本格式)")
    files = sorted({c["file"] for c in cat["copies"]})
    r = client.post("/jobs", json={"files": files, "copies": cat["copies"]})
    r.raise_for_status()
    plan = r.json()["plan"]
    print(f"  待取 {files} -> 装带 {plan['mounts']} 次、回卷 {plan['rewinds']} 次")
    for s in plan["steps"]:
        if s["action"] == "read":
            print(f"    读带  文件{s['file']}  卷{s['volume']} 序号{s['position']}")

    print("\n演示完成：半写恢复、续写不复用序号、再重启目录一致，全部符合预期。")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
