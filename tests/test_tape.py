"""磁带镜像单元测试：追加、扫描重建、半写/损坏恢复、序号不复用、并发占位。"""
import os
import struct
import threading

import pytest

from app.tape import (
    FIXED_HEADER_LEN,
    MAGIC,
    DamagedRecordError,
    TapeImage,
    UnknownPositionError,
    encode_record,
)


def make_tape(tmp_path, volume=1):
    return TapeImage(tmp_path / "tape.img", volume=volume)


def reopen(tape, volume=1):
    """模拟重启：同一镜像文件上新建 TapeImage（丢掉全部内存状态）。"""
    return TapeImage(tape._path, volume=volume)


def data_offset(tape, position):
    """计算某条记录内容字节在镜像中的起始偏移。"""
    info = tape._records[position]
    with open(tape._path, "rb") as f:
        f.seek(info.offset + 4)
        _vol, _pos, name_len, _dlen = struct.unpack(">IQHQ", f.read(FIXED_HEADER_LEN - 4))
    return info.offset + FIXED_HEADER_LEN + name_len + 4


def flip_byte(path, offset):
    with open(path, "r+b") as f:
        f.seek(offset)
        b = f.read(1)
        f.seek(offset)
        f.write(bytes([b[0] ^ 0xFF]))


def test_append_assigns_sequential_positions(tmp_path):
    tape = make_tape(tmp_path)
    assert tape.append("a.txt", b"aaa") == (1, 1)
    assert tape.append("b.txt", b"bbb") == (1, 2)
    assert tape.append("a.txt", b"second copy") == (1, 3)  # 同名文件 = 另一份副本
    cat = tape.catalog()
    assert cat["volume"] == 1
    assert cat["next_position"] == 4
    assert cat["copies"] == [
        {"file": "a.txt", "volume": 1, "position": 1},
        {"file": "b.txt", "volume": 1, "position": 2},
        {"file": "a.txt", "volume": 1, "position": 3},
    ]
    assert cat["damaged"] == []


def test_catalog_rebuilt_from_image_after_reopen(tmp_path):
    tape = make_tape(tmp_path)
    tape.append("a.txt", b"aaa")
    tape.append("b.txt", b"bbb")
    tape2 = reopen(tape)  # 重启：只凭镜像重建
    assert tape2.catalog() == tape.catalog()
    # 续写接着原序号走
    assert tape2.append("c.txt", b"ccc") == (1, 3)


def test_image_volume_wins_over_configured_default(tmp_path):
    tape = make_tape(tmp_path, volume=1)
    tape.append("a.txt", b"aaa")
    tape2 = TapeImage(tape._path, volume=7)  # 重启时配置变了：以镜像为准
    assert tape2.volume == 1
    assert tape2.append("b.txt", b"bbb") == (1, 2)


def test_half_written_tail_full_header(tmp_path):
    """崩溃发生在写内容中途：头部完整、数据只有一半。"""
    tape = make_tape(tmp_path)
    for i in range(1, 4):
        tape.append(f"f{i}", bytes([i]) * 10)
    half = encode_record(1, 4, "f4", b"x" * 100)
    with open(tape._path, "ab") as f:
        f.write(half[: len(half) // 2])  # 头写全了，内容只写一半

    tape2 = reopen(tape)
    cat = tape2.catalog()
    assert [c["position"] for c in cat["copies"]] == [1, 2, 3]
    assert cat["damaged"] == [4]  # 半写记录单列
    assert cat["next_position"] == 5  # 4 号已被占，不得复用

    # 恢复后续写：新记录追加在残带之后，序号不复用
    assert tape2.append("f5", b"55555") == (1, 5)
    assert tape2.append("f6", b"66666") == (1, 6)

    # 再重启：坏位置后面的完好副本照样找回，原序号照用
    tape3 = reopen(tape2)
    cat = tape3.catalog()
    assert [c["position"] for c in cat["copies"]] == [1, 2, 3, 5, 6]
    assert cat["damaged"] == [4]
    assert cat["next_position"] == 7
    assert tape3.read(5)[2] == b"55555"  # 坏位置之后的内容完好


def test_half_written_tail_partial_header(tmp_path):
    """崩溃发生在写头部中途：连 magic 都没写全。"""
    tape = make_tape(tmp_path)
    tape.append("f1", b"1" * 10)
    tape.append("f2", b"2" * 10)
    fragment = encode_record(1, 3, "f3", b"3" * 50)
    with open(tape._path, "ab") as f:
        f.write(fragment[:10])  # 固定头 26 字节，只写了 10 字节

    tape2 = reopen(tape)
    cat = tape2.catalog()
    assert [c["position"] for c in cat["copies"]] == [1, 2]
    assert cat["damaged"] == [3]  # 末尾残带占掉 3 号
    assert cat["next_position"] == 4
    # 续写、再重启后一致
    tape2.append("f4", b"4" * 10)
    cat = reopen(tape2).catalog()
    assert [c["position"] for c in cat["copies"]] == [1, 2, 4]
    assert cat["damaged"] == [3]


def test_corrupt_data_in_middle_recovered_records_after_it(tmp_path):
    """中间一条记录内容劣化：它单列损坏，其后的完好记录原序号找回。"""
    tape = make_tape(tmp_path)
    payloads = {}
    for i in range(1, 5):
        payloads[i] = bytes([i]) * 64
        tape.append(f"f{i}", payloads[i])
    flip_byte(tape._path, data_offset(tape, 2) + 5)  # 翻掉 2 号记录内容里一个字节

    tape2 = reopen(tape)
    cat = tape2.catalog()
    assert [c["position"] for c in cat["copies"]] == [1, 3, 4]
    assert cat["damaged"] == [2]
    assert cat["next_position"] == 5
    for p in (1, 3, 4):
        assert tape2.read(p)[2] == payloads[p]
    with pytest.raises(DamagedRecordError):
        tape2.read(2)


def test_corrupt_header_in_middle_resyncs(tmp_path):
    """中间一条记录头部劣化：重新对齐后其后的记录仍能找回，缺口序号列入损坏。"""
    tape = make_tape(tmp_path)
    for i in range(1, 5):
        tape.append(f"f{i}", bytes([i]) * 64)
    name_off = tape._records[2].offset + FIXED_HEADER_LEN  # 2 号记录文件名的首字节
    flip_byte(tape._path, name_off)  # 头部 CRC 不再匹配

    tape2 = reopen(tape)
    cat = tape2.catalog()
    assert [c["position"] for c in cat["copies"]] == [1, 3, 4]
    assert cat["damaged"] == [2]
    assert cat["next_position"] == 5


def test_multiple_bad_spots_and_tail_garbage(tmp_path):
    """多处损坏 + 末尾半写：所有完好副本都找回，损坏序号全部单列。"""
    tape = make_tape(tmp_path)
    for i in range(1, 7):
        tape.append(f"f{i}", bytes([i]) * 32)
    flip_byte(tape._path, data_offset(tape, 2))  # 2 号内容坏
    flip_byte(tape._path, tape._records[4].offset + FIXED_HEADER_LEN)  # 4 号头坏
    fragment = encode_record(1, 7, "f7", b"7" * 40)
    with open(tape._path, "ab") as f:
        f.write(fragment[:20])  # 7 号半写

    cat = reopen(tape).catalog()
    assert [c["position"] for c in cat["copies"]] == [1, 3, 5, 6]
    assert cat["damaged"] == [2, 4, 7]
    assert cat["next_position"] == 8


def test_empty_file_and_empty_content(tmp_path):
    tape = make_tape(tmp_path)
    assert tape.catalog() == {
        "volume": 1,
        "next_position": 1,
        "copies": [],
        "damaged": [],
    }
    tape.append("empty.bin", b"")  # 零字节内容也是合法记录
    tape2 = reopen(tape)
    assert tape2.read(1)[2] == b""
    assert tape2.catalog()["copies"] == [{"file": "empty.bin", "volume": 1, "position": 1}]


def test_read_unknown_and_damaged_positions(tmp_path):
    tape = make_tape(tmp_path)
    tape.append("f1", b"1")
    with pytest.raises(UnknownPositionError):
        tape.read(2)
    flip_byte(tape._path, data_offset(tape, 1))
    tape2 = reopen(tape)
    with pytest.raises(DamagedRecordError):
        tape2.read(1)
    with pytest.raises(UnknownPositionError):
        tape2.read(2)


def test_read_revalidates_crc(tmp_path):
    """扫描通过后又劣化的记录，读回时第二道校验照样拦下。"""
    tape = make_tape(tmp_path)
    tape.append("f1", b"content")
    flip_byte(tape._path, data_offset(tape, 1))
    with pytest.raises(DamagedRecordError):
        tape.read(1)


def test_concurrent_appends_never_share_position(tmp_path):
    tape = make_tape(tmp_path)
    results: list[tuple[int, int]] = []
    lock = threading.Lock()

    def worker(n):
        for i in range(10):
            got = tape.append(f"w{n}-{i}", os.urandom(64))
            with lock:
                results.append(got)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    positions = [p for _v, p in results]
    assert len(positions) == 80
    assert sorted(positions) == list(range(1, 81))  # 无一重复、无一遗漏
    # 重启后 80 条全部完好
    cat = reopen(tape).catalog()
    assert len(cat["copies"]) == 80
    assert cat["damaged"] == []
    assert cat["next_position"] == 81


def test_append_never_truncates_tail_garbage(tmp_path):
    """残带不截断：续写追加在残带之后，镜像只增不减。"""
    tape = make_tape(tmp_path)
    tape.append("f1", b"1" * 10)
    size_before = os.path.getsize(tape._path)
    fragment = encode_record(1, 2, "f2", b"2" * 40)
    with open(tape._path, "ab") as f:
        f.write(fragment[:15])
    tape2 = reopen(tape)
    tape2.append("f3", b"3" * 10)
    assert os.path.getsize(tape._path) > size_before + 15
    cat = reopen(tape2).catalog()
    assert [c["position"] for c in cat["copies"]] == [1, 3]
    assert cat["damaged"] == [2]
