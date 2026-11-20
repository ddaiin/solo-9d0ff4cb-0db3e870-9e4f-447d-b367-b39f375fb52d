"""只追加磁带镜像：归档副本的持久化与目录重建。

一卷 = 本地一个只追加的镜像文件（默认 data/tape-volume-1.img）。
归档员每提交一份文件，就在带尾追加一条记录，并拿到 (卷号, 卷内序号)。

记录格式（字节序均为大端）::

    固定头 26 字节:
        magic      4B   b"TDS1"
        volume     4B   uint32   卷号
        position   8B   uint64   卷内序号（从 1 起，绝不复用）
        name_len   2B   uint16   文件名 UTF-8 字节数
        data_len   8B   uint64   内容字节数
    变长部分:
        name       name_len 字节  文件名（UTF-8）
        header_crc 4B   uint32   CRC32(magic .. name，即此前全部字节)
        data       data_len 字节 文件内容（Base64 解码后的原始字节）
        data_crc   4B   uint32   CRC32(data)

恢复语义（重启后只凭镜像重建目录）：
- 顺序扫描；每条记录先校验 header_crc，再校验 data_crc，双双通过才收入目录。
- 头好但内容坏/半写：从头部读出序号，列入“损坏/半写”清单。跳过时分两种：
  声明的末尾正好接着下一条好记录 → 长度可信（写完后劣化），精确跳过；
  否则 → 半写后又有续写，长度不可信，退回 magic 搜索重新对齐。
- 头也坏（magic 不符或 header_crc 不符）：从下一字节起搜索下一个 magic 重新对齐，
  中间跳过的记录序号由“缺口推断”补入损坏清单（见下）。
- 缺口推断：序号连续发放、绝不复用，因此 1..max 之间既未通过校验
  又未被头部指认的序号，必属已毁记录；文件末尾的半截记录同理，
  占掉 max+1 号。坏位置之后的完好记录照常找回，序号不变。
- 追加写永远落在文件末尾（残带不截断、不覆盖），下一条序号 = 已知最大序号 + 1。
"""
from __future__ import annotations

import mmap
import os
import struct
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"TDS1"
FIXED_HEADER_LEN = 4 + 4 + 8 + 2 + 8  # magic + volume + position + name_len + data_len
MAX_NAME_BYTES = 1024  # 文件名 UTF-8 字节数上限（格式本身允许 65535）
MAX_DATA_BYTES = 16 * 1024 * 1024  # 单条记录内容上限（模拟器防呆）


class UnknownPositionError(Exception):
    """镜像里从未出现过的卷内序号。"""

    def __init__(self, position: int):
        super().__init__(f"position {position} not present on tape")
        self.position = position


class DamagedRecordError(Exception):
    """该卷内序号对应的记录损坏或只写了一半，未通过完整性校验。"""

    def __init__(self, position: int):
        super().__init__(f"record at position {position} is damaged or half-written")
        self.position = position


@dataclass(frozen=True)
class RecordInfo:
    """一条通过完整性校验的记录在目录中的登记项。"""

    file: str
    volume: int
    position: int
    offset: int  # 记录在镜像文件中的起始字节
    size: int  # 内容字节数


@dataclass
class _Header:
    """扫描时解析出的记录头（未必通过校验）。"""

    volume: int
    position: int
    name: bytes
    data_len: int
    header_ok: bool  # header_crc 是否匹配
    data_fits: bool  # data + data_crc 是否完整落在文件内
    end: int  # 整条记录（含 data_crc）的结束偏移
    data_start: int  # data 的起始偏移


def encode_record(volume: int, position: int, name: str, data: bytes) -> bytes:
    """把一份副本编码为一条镜像记录（供写入方与测试/演示脚本使用）。"""
    name_b = name.encode("utf-8")
    if not name_b:
        raise ValueError("文件名不能为空")
    if len(name_b) > MAX_NAME_BYTES:
        raise ValueError(f"文件名过长（{len(name_b)} 字节 > {MAX_NAME_BYTES}）")
    if len(data) > MAX_DATA_BYTES:
        raise ValueError(f"内容过大（{len(data)} 字节 > {MAX_DATA_BYTES}）")
    header = struct.pack(">4sIQHQ", MAGIC, volume, position, len(name_b), len(data)) + name_b
    header_crc = zlib.crc32(header) & 0xFFFFFFFF
    data_crc = zlib.crc32(data) & 0xFFFFFFFF
    return header + struct.pack(">I", header_crc) + data + struct.pack(">I", data_crc)


def _parse_header(buf, off: int) -> _Header | None:
    """尝试在 buf[off] 处解析记录头；magic 不符或连固定头都读不齐时返回 None。"""
    n = len(buf)
    if off + FIXED_HEADER_LEN > n:
        return None
    if bytes(buf[off : off + 4]) != MAGIC:
        return None
    volume, position, name_len, data_len = struct.unpack_from(">IQHQ", buf, off + 4)
    name_start = off + FIXED_HEADER_LEN
    name_end = name_start + name_len
    if name_end + 4 > n:  # 文件名或 header_crc 没写全（半写）
        return _Header(volume, position, b"", data_len, False, False, n, name_start)
    name = bytes(buf[name_start:name_end])
    (stored_crc,) = struct.unpack_from(">I", buf, name_end)
    header_ok = stored_crc == (zlib.crc32(buf[off:name_end]) & 0xFFFFFFFF)
    data_start = name_end + 4
    data_end = data_start + data_len
    data_fits = data_end + 4 <= n
    return _Header(volume, position, name, data_len, header_ok, data_fits, data_end + 4, data_start)


class TapeImage:
    """一卷只追加磁带镜像：启动时扫描重建目录，之后可继续追加。"""

    def __init__(self, path: str | os.PathLike, volume: int = 1):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.touch()
        self._lock = threading.Lock()
        self._records: dict[int, RecordInfo] = {}
        self._damaged: set[int] = set()
        self._next_position = 1
        self._end_offset = 0
        self.volume = volume  # 镜像为空时使用的卷号；非空则以镜像内记录为准
        self._scan()

    # ---------- 扫描 / 恢复 ----------

    def _scan(self) -> None:
        self._records.clear()
        self._damaged.clear()
        self._end_offset = self._path.stat().st_size
        max_known = 0
        if self._end_offset:
            with open(self._path, "rb") as f:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                    max_known = self._scan_buffer(buf)
        # 缺口推断：1..max_known 中既未通过校验又未被头部指认的序号 = 已毁记录
        for p in range(1, max_known + 1):
            if p not in self._records and p not in self._damaged:
                self._damaged.add(p)
        self._next_position = max_known + 1
        if self._records:
            # 镜像非空：卷号以镜像为准（重启后只凭镜像重建）
            self.volume = self._records[min(self._records)].volume

    def _scan_buffer(self, buf) -> int:
        """顺序扫描整个镜像，返回已知最大序号（含损坏记录）。"""
        n = len(buf)
        off = 0
        max_known = 0
        trailing_garbage = False
        while off < n:
            hdr = _parse_header(buf, off)
            if hdr is None or not hdr.header_ok:
                # 头也坏（或连头都读不齐）：搜索下一个 magic 重新对齐
                nxt = buf.find(MAGIC, off + 1)
                if nxt == -1:
                    trailing_garbage = True  # 末尾残带：一条没写完的记录
                    off = n
                else:
                    off = nxt
                continue
            # 头好：序号可信
            max_known = max(max_known, hdr.position)
            if not hdr.data_fits:
                # 记录被截断（半写）：声明的长度越过了文件末尾，其后皆残躯
                self._damaged.add(hdr.position)
                off = n
                continue
            (stored_crc,) = struct.unpack_from(">I", buf, hdr.end - 4)
            if stored_crc == (zlib.crc32(buf[hdr.data_start : hdr.end - 4]) & 0xFFFFFFFF):
                try:
                    name = hdr.name.decode("utf-8")
                except UnicodeDecodeError:  # 头校验通过却解不出 UTF-8，按损坏处理
                    name = None
                if name is not None:
                    if hdr.position not in self._records:  # 重复序号保留先到的
                        self._records[hdr.position] = RecordInfo(
                            file=name,
                            volume=hdr.volume,
                            position=hdr.position,
                            offset=off,
                            size=hdr.data_len,
                        )
                    off = hdr.end
                    continue
                self._damaged.add(hdr.position)
                off = hdr.end  # framing 可信，精确跳过
                continue
            # 头好但内容 CRC 不符：两种可能——
            #   a) 记录写完后内容劣化：长度可信，下一条正好接在 hdr.end；
            #   b) 半写后又有续写：声明的长度会吞掉后面的记录，不可信。
            self._damaged.add(hdr.position)
            nxt_hdr = _parse_header(buf, hdr.end) if hdr.end < n else None
            if nxt_hdr is not None and nxt_hdr.header_ok:
                off = hdr.end  # 情况 a)：精确跳过，不碰数据里可能存在的 magic
                continue
            nxt = buf.find(MAGIC, off + 1)  # 情况 b)：重新对齐找后面的完好记录
            off = nxt if nxt != -1 else n
        if trailing_garbage:
            # 末尾残带占掉下一个序号（半写的那条记录）
            self._damaged.add(max_known + 1)
            max_known += 1
        return max_known

    # ---------- 追加 ----------

    def append(self, file: str, data: bytes) -> tuple[int, int]:
        """把一份副本追加到带尾，返回 (卷号, 卷内序号)。

        序号分配与落盘在同一把锁内完成：并发写入不会占到同一位置，
        镜像中记录严格按序号升序排列。已占过的序号（含损坏记录）绝不复用。
        """
        record_pos: int
        with self._lock:
            record_pos = self._next_position
            record = encode_record(self.volume, record_pos, file, data)
            with open(self._path, "ab") as f:
                f.write(record)
                f.flush()
                os.fsync(f.fileno())  # 落盘后再放号，崩溃也只会留下半写的最后一条
            self._records[record_pos] = RecordInfo(
                file=file,
                volume=self.volume,
                position=record_pos,
                offset=self._end_offset,
                size=len(data),
            )
            self._end_offset += len(record)
            self._next_position = record_pos + 1
        return self.volume, record_pos

    # ---------- 查询 ----------

    def catalog(self) -> dict:
        """当前目录：只含通过完整性校验的副本，另列损坏/半写序号。"""
        with self._lock:
            return {
                "volume": self.volume,
                "next_position": self._next_position,
                "copies": [
                    {"file": r.file, "volume": r.volume, "position": r.position}
                    for r in sorted(self._records.values(), key=lambda r: r.position)
                ],
                "damaged": sorted(self._damaged),
            }

    def read(self, position: int) -> tuple[str, int, bytes]:
        """按卷内序号读回一份副本，返回 (文件名, 卷号, 内容)。

        读回时重新校验两道 CRC（防扫描后镜像劣化）。
        """
        with self._lock:
            info = self._records.get(position)
            if info is None:
                if position in self._damaged:
                    raise DamagedRecordError(position)
                raise UnknownPositionError(position)
            with open(self._path, "rb") as f:
                f.seek(info.offset)
                fixed = f.read(FIXED_HEADER_LEN)
                if len(fixed) < FIXED_HEADER_LEN or fixed[:4] != MAGIC:
                    raise DamagedRecordError(position)
                volume, _pos, name_len, data_len = struct.unpack_from(">IQHQ", fixed, 4)
                rest = f.read(name_len + 4 + data_len + 4)
            if len(rest) < name_len + 4 + data_len + 4:
                raise DamagedRecordError(position)
            name_b = rest[:name_len]
            (header_crc,) = struct.unpack_from(">I", rest, name_len)
            data = rest[name_len + 4 : name_len + 4 + data_len]
            (data_crc,) = struct.unpack_from(">I", rest, name_len + 4 + data_len)
            if header_crc != (zlib.crc32(fixed + name_b) & 0xFFFFFFFF):
                raise DamagedRecordError(position)
            if data_crc != (zlib.crc32(data) & 0xFFFFFFFF):
                raise DamagedRecordError(position)
            return name_b.decode("utf-8"), volume, data
