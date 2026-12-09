"""Chunk-level editing of WAV files: lossless trimming.

Every chunk of the source file is copied verbatim, so everything stored besides the audio is kept as-is:
the format chunk, tags (LIST/INFO and ID3 chunks), sampler loops (smpl), cue points, broadcast extension (bext), etc.
When trimming, only the audio data chunk is shortened, and the sample count of the fact chunk (if any) and the RIFF size
are updated. (Reading and writing the sampler chunk's loop points is in `wav_smpl`.)
"""

import struct
from typing import BinaryIO, List, NamedTuple, Tuple


class _ChunkHeader(NamedTuple):
    chunk_id: bytes
    offset: int  # Offset of the chunk's data in the file
    size: int  # Size of the chunk's data present in the file


def _read_riff_header(f: BinaryIO) -> Tuple[bytes, str]:
    """Returns the RIFF identifier (RIFF or RIFX) and the struct endianness of the file's integers."""
    header = f.read(12)
    if header[:4] not in (b"RIFF", b"RIFX") or header[8:12] != b"WAVE":
        raise ValueError("Not a RIFF WAVE file.")
    return header[:4], "<" if header[:4] == b"RIFF" else ">"


def _read_chunk_headers(f: BinaryIO, endian: str) -> List[_ChunkHeader]:
    """Lists the chunks of the file without reading their data, so that large files can be searched quickly."""
    file_size = f.seek(0, 2)
    chunks = []
    offset = 12
    while offset + 8 <= file_size:
        f.seek(offset)
        chunk_id, size = struct.unpack(f"{endian}4sI", f.read(8))
        # Files written by interrupted or streaming encoders can leave the data size as a placeholder:
        # 0 (then the data runs to the end of the file), or a size past the end of the file
        if chunk_id == b"data" and size == 0:
            size = file_size - offset - 8
        chunks.append(_ChunkHeader(chunk_id, offset + 8, min(size, file_size - offset - 8)))
        # Chunks are padded to an even size
        offset += 8 + size + (size & 1)
    return chunks


def _read_chunks(filepath: str) -> Tuple[bytes, str, List[Tuple[bytes, bytes]]]:
    """Returns the RIFF identifier, the endianness and the (chunk ID, chunk data) of every chunk of the file."""
    with open(filepath, "rb") as f:
        riff_id, endian = _read_riff_header(f)
        chunks = []
        for chunk in _read_chunk_headers(f, endian):
            f.seek(chunk.offset)
            chunks.append((chunk.chunk_id, f.read(chunk.size)))
    return riff_id, endian, chunks


def _write_riff(filepath: str, riff_id: bytes, endian: str, chunks: List[Tuple[bytes, bytes]]):
    body = []
    for chunk_id, chunk_data in chunks:
        body += [chunk_id, struct.pack(f"{endian}I", len(chunk_data)), chunk_data]
        if len(chunk_data) & 1:
            body.append(b"\x00")
    body = b"".join(body)

    with open(filepath, "wb") as f:
        f.write(riff_id + struct.pack(f"{endian}I", 4 + len(body)) + b"WAVE" + body)


def trim_wav(src_filepath: str, dest_filepath: str, n_frames: int) -> int:
    """Writes a copy of a PCM/float WAV file that ends after `n_frames` frames, keeping all its other chunks.

    Args:
        src_filepath (str): Path to the source WAV file.
        dest_filepath (str): Path of the trimmed file to write.
        n_frames (int): Number of frames (samples per channel) to keep from the start of the audio.

    Raises:
        ValueError: if the file is not a RIFF/RIFX WAVE file with a format and a data chunk.

    Returns:
        int: The length of the trimmed file in frames.
    """
    riff_id, endian, chunks = _read_chunks(src_filepath)

    fmt_data = next((chunk_data for chunk_id, chunk_data in chunks if chunk_id == b"fmt "), None)
    audio_idx = next((idx for idx, (chunk_id, _) in enumerate(chunks) if chunk_id == b"data"), None)
    if fmt_data is None or len(fmt_data) < 14 or audio_idx is None:
        raise ValueError("Invalid WAVE file: missing format or data chunk.")

    (block_align,) = struct.unpack_from(f"{endian}H", fmt_data, 12)
    if block_align == 0:
        raise ValueError("Invalid WAVE file: zero block alignment.")

    kept_frames = min(max(0, n_frames), len(chunks[audio_idx][1]) // block_align)

    trimmed_chunks = []
    for idx, (chunk_id, chunk_data) in enumerate(chunks):
        if idx == audio_idx:
            chunk_data = chunk_data[:kept_frames * block_align]
        elif chunk_id == b"fact" and len(chunk_data) >= 4:
            # The fact chunk starts with the number of frames (required for non-PCM formats, e.g. float)
            chunk_data = struct.pack(f"{endian}I", kept_frames) + chunk_data[4:]
        trimmed_chunks.append((chunk_id, chunk_data))

    _write_riff(dest_filepath, riff_id, endian, trimmed_chunks)

    return kept_frames
