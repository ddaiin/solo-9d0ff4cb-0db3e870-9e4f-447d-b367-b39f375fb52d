"""归档接口集成测试：提交、目录重建、半写恢复、续写、再重启、与取回接口的格式衔接。"""
import base64
import hashlib

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.main import app
from app.tape import TapeImage, encode_record

client = TestClient(app)


@pytest.fixture()
def tape(tmp_path, monkeypatch):
    """把服务用的磁带镜像换到临时目录，返回 (镜像路径, 当前 TapeImage)。"""
    path = tmp_path / "tape-volume-1.img"
    t = TapeImage(path, volume=1)
    monkeypatch.setattr(main, "tape", t)
    return path, t


def restart(path):
    """模拟重启：丢掉内存对象，同一镜像上重建 TapeImage 并换入服务。"""
    t = TapeImage(path, volume=1)
    main.tape = t
    return t


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def archive(file: str, data: bytes):
    return client.post("/archive", json={"file": file, "content_base64": b64(data)})


def test_archive_returns_volume_and_position(tape):
    resp = archive("report.txt", b"hello, tape!")
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["volume"] == 1 and body["position"] == 1
    assert body["size"] == 12
    assert body["sha256"] == hashlib.sha256(b"hello, tape!").hexdigest()
    resp = archive("report.txt", b"second copy")
    assert resp.json()["position"] == 2  # 同名文件 = 新副本、新序号


def test_archive_validation(tape):
    # 非法 Base64
    resp = client.post("/archive", json={"file": "x", "content_base64": "!!!not-base64!!!"})
    assert resp.status_code == 422
    # 空文件名 / 纯空白文件名
    assert client.post("/archive", json={"file": "", "content_base64": b64(b"x")}).status_code == 422
    assert client.post("/archive", json={"file": "   ", "content_base64": b64(b"x")}).status_code == 422


def test_catalog_uses_retrieval_copy_format(tape):
    archive("a.txt", b"aaa")
    archive("b.txt", b"bbb")
    cat = client.get("/archive/catalog").json()
    assert cat["volume"] == 1 and cat["next_position"] == 3
    assert cat["damaged"] == []
    assert cat["copies"] == [
        {"file": "a.txt", "volume": 1, "position": 1},
        {"file": "b.txt", "volume": 1, "position": 2},
    ]
    # 目录副本格式与取回接口一致：可直接拿去建取回作业
    resp = client.post(
        "/jobs",
        json={"files": ["a.txt", "b.txt"], "copies": cat["copies"]},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["plan"]["cost"] == 1  # 同一卷升序读，一次装带
    client.delete("/job")


def test_restart_recovers_catalog_from_image(tape):
    path, _t = tape
    archive("a.txt", b"aaa")
    archive("b.txt", b"bbb")

    restart(path)  # 重启：内存目录丢失，只凭镜像重建
    cat = client.get("/archive/catalog").json()
    assert [c["position"] for c in cat["copies"]] == [1, 2]
    assert cat["next_position"] == 3

    # 恢复后续写，序号接着走
    assert archive("c.txt", b"ccc").json()["position"] == 3
    # 再重启，目录依旧
    restart(path)
    cat = client.get("/archive/catalog").json()
    assert [c["position"] for c in cat["copies"]] == [1, 2, 3]
    assert cat["damaged"] == []


def test_half_write_then_recover_continue_and_restart(tape):
    """完整剧本：写 3 份 → 崩溃半写第 4 份 → 重启恢复 → 续写 → 再重启。"""
    path, _t = tape
    archive("a.txt", b"aaa")
    archive("b.txt", b"bbb")
    archive("c.txt", b"ccc")

    # 模拟崩溃：第 4 条记录只写了一半（头部完整、内容残缺）
    half = encode_record(1, 4, "d.txt", b"d" * 100)
    with open(path, "ab") as f:
        f.write(half[: len(half) // 2])

    restart(path)  # 重启恢复
    cat = client.get("/archive/catalog").json()
    assert [c["position"] for c in cat["copies"]] == [1, 2, 3]
    assert cat["damaged"] == [4]  # 半写记录单列
    assert cat["next_position"] == 5  # 4 号已被占，不得复用

    # 读回：完好的能读，半写的 410，没影的 404
    assert client.get("/archive/records/1").json()["content_base64"] == b64(b"aaa")
    assert client.get("/archive/records/4").status_code == 410
    assert client.get("/archive/records/99").status_code == 404

    # 续写：从 5 号开始
    assert archive("e.txt", b"eee").json()["position"] == 5
    assert archive("f.txt", b"fff").json()["position"] == 6

    # 再重启：坏位置后面的完好副本原序号找回
    restart(path)
    cat = client.get("/archive/catalog").json()
    assert [c["position"] for c in cat["copies"]] == [1, 2, 3, 5, 6]
    assert cat["damaged"] == [4]
    assert cat["next_position"] == 7
    rec = client.get("/archive/records/6").json()
    assert rec["file"] == "f.txt"
    assert rec["content_base64"] == b64(b"fff")
    assert rec["sha256"] == hashlib.sha256(b"fff").hexdigest()


def test_concurrent_archive_requests_unique_positions(tape):
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        resp = archive(f"f{i}", bytes([i]) * 8)
        assert resp.status_code == 201, resp.text
        return resp.json()["position"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        positions = list(pool.map(one, range(20)))
    assert sorted(positions) == list(range(1, 21))  # 并发写入不占同一位置
