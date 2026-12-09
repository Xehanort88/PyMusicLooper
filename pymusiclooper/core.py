"""Contains the core MusicLooper class that can be
used for programmatic access to the CLI's main features."""

import logging
import os
import shutil
from math import ceil
from typing import List, Optional, Tuple, Union

import lazy_loader as lazy
import numpy as np

from pymusiclooper.analysis import _DEDUP_PROXIMITY_S, LoopPair, find_best_loop_points
from pymusiclooper.audio import MLAudio
from pymusiclooper.exceptions import LoopNotFoundError
from pymusiclooper.flac import copy_flac_metadata
from pymusiclooper.ogg import trim_vorbis
from pymusiclooper.playback import PlaybackHandler
from pymusiclooper.wav import trim_wav
from pymusiclooper.wav_smpl import is_wav_file, read_wav_smpl, write_wav_smpl

# Lazy-load external libraries when they're needed
soundfile = lazy.load("soundfile")

# Write audio in fixed-size frame chunks to avoid libsndfile stack overflows
# (e.g. OGG/Vorbis on Windows and large buffers on Linux) and lower peak memory.
_WRITE_CHUNK_FRAMES = 65536
# Standard RIFF WAV uses a 32-bit size field; many players and parsers treat it
# as signed (2 GiB limit, ~3h 06m 24s at 48 kHz stereo PCM_16). Automatically
# upgrade WAV outputs exceeding this size to RF64 (64-bit WAV).
_WAV_STANDARD_MAX_BYTES = (2**31) - 1


def _resolve_soundfile_format(format: str, n_frames: int, n_channels: int) -> str:
    """Returns the soundfile container format to use, upgrading large WAV files to RF64."""
    if format.upper() == "WAV":
        # Default soundfile subtype for WAV is PCM_16 (2 bytes per sample per channel)
        estimated_bytes = 44 + int(n_frames) * int(n_channels) * 2
        if estimated_bytes > _WAV_STANDARD_MAX_BYTES:
            logging.info(
                "Output WAV exceeds the 2 GiB standard RIFF limit; "
                "using RF64 container format."
            )
            return "RF64"
    return format


def _write_audio_chunks(
    sf_file,
    audio: np.ndarray,
    chunk_size: int = _WRITE_CHUNK_FRAMES,
) -> None:
    """Writes a numpy audio array to an open SoundFile in contiguous fixed-size chunks."""
    n_frames = audio.shape[0]
    if n_frames == 0:
        return
    for start in range(0, n_frames, chunk_size):
        chunk = np.ascontiguousarray(audio[start : start + chunk_size])
        sf_file.write(chunk)

class MusicLooper:
    """High-level API access to PyMusicLooper's main functions."""
    def __init__(self, filepath: str):
        """Initializes the MusicLooper object with the provided audio track.

        Args:
            filepath (str): path to the audio track to use.
        """
        self.mlaudio = MLAudio(filepath=filepath)

    def find_loop_pairs(
        self,
        min_duration_multiplier: float = 0.35,
        min_loop_duration: Optional[float] = None,
        max_loop_duration: Optional[float] = None,
        approx_loop_start: Optional[float] = None,
        approx_loop_end: Optional[float] = None,
        brute_force: bool = False,
        disable_pruning: bool = False,
        read_tags: Optional[bool] = False,
        tag_names: Optional[Tuple[str, str]] = None,
        tag_offset: Optional[bool] = None,
        analyze_tagged: bool = False,
    ) -> List[LoopPair]:
        """Finds the best loop points for the track, according to the parameters specified.

        Optionally, the loop points already stored in the file's metadata tags (or in a WAV file's `smpl` chunk)
        are used instead of, or listed before, the detected ones (see `read_tags` and `analyze_tagged`).

        Args:
            min_duration_multiplier (float, optional): The minimum duration of a loop as a multiplier of track duration. Defaults to 0.35.
            min_loop_duration (float, optional): The minimum duration of a loop (in seconds). Defaults to None.
            max_loop_duration (float, optional): The maximum duration of a loop (in seconds). Defaults to None.
            approx_loop_start (float, optional): The approximate location of the desired loop start (in seconds). If specified, must specify approx_loop_end as well. Defaults to None.
            approx_loop_end (float, optional): The approximate location of the desired loop end (in seconds). If specified, must specify approx_loop_start as well. Defaults to None.
            brute_force (bool, optional): Checks the entire track instead of the detected beats (disclaimer: runtime may be significantly longer). Defaults to False.
            disable_pruning (bool, optional): Returns all the candidate loop points without filtering. Defaults to False.
            read_tags (bool, optional): True: return only the loop points read from the file's metadata tags, without analyzing the audio
                (the analysis parameters are then ignored); False: ignore the tags and analyze the audio;
                None: use the tags if the file has valid ones, and analyze the audio otherwise. Tags are not read when an approximate loop position is specified
                (unless `read_tags` is True). Defaults to False.
            tag_names (Tuple[str, str], optional): Names of the loop start and loop end tags to read. Defaults to auto-detecting them.
            tag_offset (bool, optional): Parse the loop end tag as a relative length (True) or as an absolute position (False). Defaults to auto-detecting based on the tag name.
            analyze_tagged (bool, optional): When `read_tags` is None and the file has valid loop tags, also analyze the audio and
                list the detected loop points after the tagged ones (detected loop points matching the tagged ones are left out). Defaults to False.

        Raises:
            LoopNotFoundError: raised in case no loops were found, or if `read_tags` is True and the file has no valid loop tags

        Returns:
            List[LoopPair]: A list of `LoopPair` objects containing the loop points related data. See the `LoopPair` class for more info.
        """
        tag_kwargs = {"tag_names": tag_names, "tag_offset": tag_offset}
        if read_tags is True:
            return [self.read_embedded_loop_pair(required=True, **tag_kwargs)]

        embedded_pair = None
        if read_tags is None and approx_loop_start is None and approx_loop_end is None:
            embedded_pair = self.read_embedded_loop_pair(**tag_kwargs)
            if embedded_pair is not None and not analyze_tagged:
                return [embedded_pair]

        try:
            loop_pairs = find_best_loop_points(
                mlaudio=self.mlaudio,
                min_duration_multiplier=min_duration_multiplier,
                min_loop_duration=min_loop_duration,
                max_loop_duration=max_loop_duration,
                approx_loop_start=approx_loop_start,
                approx_loop_end=approx_loop_end,
                brute_force=brute_force,
                disable_pruning=disable_pruning
            )
        except LoopNotFoundError:
            if embedded_pair is None:
                raise
            loop_pairs = []

        if embedded_pair is not None:
            # Same proximity as the deduplication of the detected loop points
            tolerance = self.mlaudio.seconds_to_samples(_DEDUP_PROXIMITY_S)
            loop_pairs = [
                pair
                for pair in loop_pairs
                if abs(pair.loop_start - embedded_pair.loop_start) > tolerance
                or abs(pair.loop_end - embedded_pair.loop_end) > tolerance
            ]
            loop_pairs.insert(0, embedded_pair)

        return loop_pairs

    def read_embedded_loop_pair(
        self,
        required: bool = False,
        tag_names: Optional[Tuple[str, str]] = None,
        tag_offset: Optional[bool] = None,
    ) -> Optional[LoopPair]:
        """Reads the loop points stored in the file's metadata tags (e.g. LOOP_START/LOOP_END),
        or else in a WAV file's sampler (smpl) chunk (when the tag names are auto-detected).

        Args:
            required (bool, optional): Raise a `LoopNotFoundError` explaining why, instead of returning None,
            if the file has no valid loop tags. Defaults to False.
            tag_names (Tuple[str, str], optional): Names of the loop start and loop end tags to read. Defaults to auto-detecting them.
            tag_offset (bool, optional): Parse the loop end tag as a relative length (True) or as an absolute position (False). Defaults to auto-detecting based on the tag name.

        Returns:
            Optional[LoopPair]: A `LoopPair` with `from_metadata=True`, or None if the file has no valid loop tags.
        """
        loop_start_tag, loop_end_tag = tag_names if tag_names is not None else (None, None)
        try:
            loop_start, loop_end = self.read_tags(loop_start_tag, loop_end_tag, tag_offset)
        except Exception as e:
            if required:
                # read_tags raises a ValueError for missing tags, and a TypeError for non-integer values
                reason = {ValueError: "missing loop tags", TypeError: "invalid loop tag values"}.get(
                    type(e), "loop tags could not be read"
                )
                # The errors of read_tags already name the file
                raise LoopNotFoundError(str(e), reason=reason) from e
            logging.debug(f"No embedded loop points read from \"{self.filename}\": {e}")
            return None

        if not 0 <= loop_start < loop_end <= self.mlaudio.length:
            detail = (
                f"{self.samples_to_ftime(loop_start)} -> {self.samples_to_ftime(loop_end)}"
                f" ({loop_start} -> {loop_end} samples); the audio is {self.samples_to_ftime(self.mlaudio.length)}"
                f" ({self.mlaudio.length} samples) long"
            )
            message = f"The embedded loop points of \"{self.filename}\" do not fit in the audio: {detail}."
            if required:
                raise LoopNotFoundError(message, reason="loop tags do not fit in the audio", detail=detail)
            logging.warning(f"{message} Ignoring them.")
            return None

        logging.info(
            f"Loaded loop points from metadata tags of \"{self.filepath}\" ({loop_start}, {loop_end})."
        )

        # Metadata loop points are not analyzed, so the similarity metrics are nominal
        return LoopPair(
            _loop_start_frame_idx=self.samples_to_frames(loop_start),
            _loop_end_frame_idx=self.samples_to_frames(loop_end),
            note_distance=0.0,
            loudness_difference=0.0,
            score=1.0,
            loop_start=loop_start,
            loop_end=loop_end,
            from_metadata=True,
        )

    @property
    def filename(self) -> str:
        return self.mlaudio.filename

    @property
    def filepath(self) -> str:
        return self.mlaudio.filepath

    def samples_to_frames(self, samples: int) -> int:
        return self.mlaudio.samples_to_frames(samples)
    
    def samples_to_seconds(self, samples: int) -> float:
        return self.mlaudio.samples_to_seconds(samples)

    def frames_to_samples(self, frame: int) -> int:
        return self.mlaudio.frames_to_samples(frame)

    def seconds_to_frames(self, seconds: float) -> int:
        return self.mlaudio.seconds_to_frames(seconds)

    def seconds_to_samples(self, seconds: float) -> int:
        return self.mlaudio.seconds_to_samples(seconds)

    def frames_to_ftime(self, frame: int) -> str:
        return self.mlaudio.frames_to_ftime(frame)
    
    def samples_to_ftime(self, samples: int) -> str:
        return self.mlaudio.samples_to_ftime(samples)

    def play_looping(self, loop_start: int, loop_end: int, start_from: int = 0):
        """Plays an audio file with a loop active at the points specified

        Args:
            loop_start (int): Index of the loop start (in samples)
            loop_end (int): Index of the loop end (in samples)
            start_from (int, optional): Index of the sample point to start from. Defaults to 0.
        """
        playback_handler = PlaybackHandler()
        playback_handler.play_looping(
            self.mlaudio.playback_audio,
            self.mlaudio.rate,
            self.mlaudio.n_channels,
            loop_start,
            loop_end,
            start_from,
        )

    def export(
        self,
        loop_start: int,
        loop_end: int,
        format: str = "WAV",
        output_dir: Optional[str] = None,
        loop_only: bool = False,
    ):
        """Exports the audio into three files: intro, loop and outro (or only loop if `loop_only` is True).

        Args:
            loop_start (int): Loop start in samples.
            loop_end (int): Loop end in samples.
            format (str, optional): Audio format of the exported files (formats available depend on the `soundfile` library). Defaults to "WAV".
            output_dir (str, optional): Path to the output directory. Defaults to the same directory as the source audio file.
            loop_only (bool, optional): If True, only export the `-loop` section without `-intro` and `-outro`. Defaults to False.
        """
        if output_dir is not None:
            out_path = os.path.join(output_dir, self.mlaudio.filename)
        else:
            out_path = os.path.abspath(self.mlaudio.filepath)

        if loop_only:
            sections = [
                ("loop", self.mlaudio.playback_audio[loop_start:loop_end]),
            ]
        else:
            sections = [
                ("intro", self.mlaudio.playback_audio[:loop_start]),
                ("loop", self.mlaudio.playback_audio[loop_start:loop_end]),
                ("outro", self.mlaudio.playback_audio[loop_end:]),
            ]

        ext = format.lower()
        for suffix, section_audio in sections:
            sf_format = _resolve_soundfile_format(
                format, section_audio.shape[0], self.mlaudio.n_channels
            )
            with soundfile.SoundFile(
                f"{out_path}-{suffix}.{ext}",
                mode="w",
                samplerate=self.mlaudio.rate,
                channels=self.mlaudio.n_channels,
                format=sf_format,
            ) as sf:
                _write_audio_chunks(sf, section_audio)

    def extend(
        self,
        loop_start: int,
        loop_end: int,
        extended_length: Optional[float] = None,
        fade_length: float = 5,
        disable_fade_out: bool = False,
        format: str = "WAV",
        output_dir: Optional[str] = None,
        extended_count: Optional[float] = None,
    ) -> str:
        """Extends the audio by looping to at least the specified length or loop count.
        Returns the path to the extended audio file. 

        Args:
            loop_start (int): Loop start in samples.
            loop_end (int): Loop end in samples.
            extended_length (float, optional): Desired length of the extended audio in seconds. Mutually exclusive with `extended_count`.
            fade_length (float, optional): Desired length of the extended audio's fade out in seconds.
            disable_fade_out (bool, optional): Disable fading out from the loop section, and instead, includes the audio outro section. If `True`, `extended_length` and `extended_count` will be treated as an 'at least' constraint.
            format (str, optional): Audio format of the exported files (formats available depend on the `soundfile` library). Defaults to "WAV".
            output_dir (str, optional): Path to the output directory. Defaults to the same directory as the source audio file.
            extended_count (float, optional): Desired number of loop repetitions (>= 1). Mutually exclusive with `extended_length`.
        """
        if output_dir is not None:
            out_path = os.path.join(output_dir, self.mlaudio.filename)
        else:
            out_path = os.path.abspath(self.mlaudio.filepath)

        if extended_length is None and extended_count is None:
            raise ValueError(
                "Must specify either extended_length or extended_count."
            )
        if extended_length is not None and extended_count is not None:
            raise ValueError(
                "Must not specify extended_length and extended_count simultaneously."
            )
        if (
            extended_length is not None
            and extended_length < self.mlaudio.total_duration
        ):
            raise ValueError(
                "Extended length must be greater than the audio's original length."
            )
        if extended_count is not None and extended_count < 1:
            raise ValueError("Extended count must be at least 1.")

        intro = self.mlaudio.playback_audio[:loop_start]
        loop = self.mlaudio.playback_audio[loop_start:loop_end]
        outro = self.mlaudio.playback_audio[loop_end:]

        if extended_count is not None:
            if disable_fade_out:
                n_full_loops = max(0, ceil(extended_count) - 1)
                final_loop = loop
            else:
                loop_extended_length = round(extended_count * loop.shape[0])
                n_full_loops = int(loop_extended_length // loop.shape[0])
                remainder_samples = int(loop_extended_length % loop.shape[0])
                if remainder_samples == 0 and n_full_loops > 0:
                    n_full_loops -= 1
                    remainder_samples = loop.shape[0]
                final_loop = loop[:remainder_samples].copy()
        else:
            loop_extended_length = (
                self.mlaudio.seconds_to_samples(extended_length) - intro.shape[0]
            )
            # If the outro will be included, account for its length when calculating the new loop duration
            if disable_fade_out:
                loop_extended_length -= outro.shape[0]
                n_full_loops = max(0, int(loop_extended_length // loop.shape[0]))
                final_loop = loop
            else:
                n_full_loops = max(0, int(loop_extended_length // loop.shape[0]))
                remainder_samples = max(
                    0, int(loop_extended_length - n_full_loops * loop.shape[0])
                )
                if remainder_samples == 0 and n_full_loops > 0:
                    n_full_loops -= 1
                    remainder_samples = loop.shape[0]
                final_loop = loop[:remainder_samples].copy()

        if not disable_fade_out:
            samples_to_fade = min(
                self.mlaudio.seconds_to_samples(max(0.0, fade_length)),
                final_loop.shape[0],
            )
            if samples_to_fade > 0:
                final_loop[-samples_to_fade:] = (
                    final_loop[-samples_to_fade:]
                    * np.linspace(1, 0, samples_to_fade)[:, np.newaxis]
                )

        # Calculate total extended audio length (needed for RF64 check and duration suffix)
        extended_loop_length = final_loop.shape[0] + (loop.shape[0] * n_full_loops)
        extended_audio_length = (
            intro.shape[0]
            + extended_loop_length
            + (outro.shape[0] if disable_fade_out else 0)
        )

        # Format extended file name with its duration or loop count suffixed
        if extended_count is not None:
            loop_count_display = (
                ceil(extended_count) if disable_fade_out else extended_count
            )
            extended_audio_length_fmt = f"{loop_count_display:g}lp"
        else:
            total_length_seconds = self.mlaudio.samples_to_seconds(
                extended_audio_length
            )
            duration_sec = ceil(total_length_seconds % 60)
            duration_mins = int(total_length_seconds // 60)
            if duration_sec == 60:
                duration_sec = 0
                duration_mins += 1
            extended_audio_length_fmt = f"{duration_mins:d}m{duration_sec:02d}s"
        output_file_path = (
            f"{out_path}-extended-{extended_audio_length_fmt}.{format.lower()}"
        )

        # Export with chunked buffered write logic to avoid storing the entire extended audio in-memory
        # and to avoid libsndfile stack overflows on large single writes; upgrade >2 GiB WAVs to RF64
        sf_format = _resolve_soundfile_format(
            format, extended_audio_length, self.mlaudio.n_channels
        )
        with soundfile.SoundFile(
            output_file_path,
            mode="w",
            samplerate=self.mlaudio.rate,
            channels=self.mlaudio.n_channels,
            format=sf_format,
        ) as sf:
            _write_audio_chunks(sf, intro)
            for _ in range(n_full_loops):
                _write_audio_chunks(sf, loop)
            _write_audio_chunks(sf, final_loop)
            if disable_fade_out:
                _write_audio_chunks(sf, outro)

        # TagLib does not support RF64 WAV files
        if sf_format != "RF64":
            self._copy_tags(output_file_path)

        return output_file_path

    def trim(
        self,
        loop_end: int,
        keep_after: int = 0,
        output_dir: Optional[str] = None,
    ) -> str:
        """Losslessly cuts the audio `keep_after` samples after the loop end, removing the rest of the track.
        The original container, bit depth and metadata are kept; only WAV, FLAC and Ogg Vorbis files are supported.
        WAV and Ogg Vorbis files are trimmed at the container level, without re-encoding the audio, and all their
        metadata is copied (e.g. WAV sampler loops and cue points). FLAC audio is re-encoded losslessly, and all its
        metadata except the seek table and cue sheet is copied (e.g. tags and cover art).
        Returns the path to the trimmed audio file.

        Args:
            loop_end (int): Loop end in samples.
            keep_after (int, optional): Number of samples to keep after the loop end. Defaults to 0.
            output_dir (str, optional): Path to the output directory. Defaults to the same directory as the source audio file.

        Raises:
            ValueError: if the source file is not a PCM/float WAV, FLAC or single-stream Ogg Vorbis file.
        """
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(self.mlaudio.filepath))

        track_name, file_extension = os.path.splitext(self.mlaudio.filename)
        output_file_path = os.path.join(output_dir, f"{track_name}-trimmed{file_extension}")

        self._trim_to(output_file_path, loop_end, keep_after)

        return output_file_path

    def supports_lossless_trim(self) -> bool:
        """Returns whether the source file's format can be losslessly trimmed with `trim`."""
        return self._supports_lossless_trim(soundfile.info(self.filepath))

    @staticmethod
    def _supports_lossless_trim(info) -> bool:
        if info.format == "OGG":
            return info.subtype == "VORBIS"
        return info.format in ("WAV", "FLAC") and (
            info.subtype.startswith("PCM_") or info.subtype in ("FLOAT", "DOUBLE")
        )

    def _trim_to(self, output_file_path: str, loop_end: int, keep_after: int):
        """Writes the source audio, losslessly cut `keep_after` samples after the loop end, to `output_file_path`."""
        info = soundfile.info(self.filepath)
        if not self._supports_lossless_trim(info):
            raise ValueError(
                f"Lossless trimming is only supported for PCM/float WAV, FLAC and Ogg Vorbis files; \"{self.filename}\" is {info.format} ({info.subtype})."
            )

        # The pages/chunks holding the metadata are copied verbatim, so the metadata is kept as-is
        if info.format == "OGG":
            trim_vorbis(self.filepath, output_file_path, loop_end + keep_after)
            return
        if info.format == "WAV":
            trim_wav(self.filepath, output_file_path, loop_end + keep_after)
            return

        # FLAC audio frames cannot be cut, so the kept samples are re-encoded (losslessly).
        # Read the samples in their native representation so that writing them back is bit-exact
        dtype = {"FLOAT": "float32", "DOUBLE": "float64"}.get(info.subtype, "int32")
        n_frames = min(info.frames, loop_end + keep_after)
        audio, rate = soundfile.read(self.filepath, frames=n_frames, dtype=dtype, always_2d=True)

        soundfile.write(
            output_file_path,
            audio,
            rate,
            format=info.format,
            subtype=info.subtype,
            endian=info.endian,
        )

        try:
            copy_flac_metadata(self.filepath, output_file_path)
        except ValueError as e:
            logging.warning(
                f"Could not copy the FLAC metadata blocks of \"{self.filename}\" ({e}); copying its tags only."
            )
            self._copy_tags(output_file_path)

    def _copy_tags(self, dest_filepath: str):
        """Attempts to copy the metadata tags of the source audio file to `dest_filepath`, logging a warning on failure."""
        try:
            import taglib
            original_tags = None
            with taglib.File(self.filepath, save_on_exit=False) as src_file:
                original_tags = src_file.tags

            with taglib.File(dest_filepath, save_on_exit=True) as dest_file:
                for tag in original_tags:
                    dest_file.tags[tag] = original_tags[tag]
        except Exception as e:
            # Tag copying is best-effort: the exported audio is still valid without them
            logging.warning(
                f"Could not copy the metadata tags of \"{self.filename}\" to \"{os.path.basename(dest_filepath)}\": {e}"
            )

    def export_txt(
        self,
        loop_start: Union[int, float, str],
        loop_end: Union[str, int, float, str],
        txt_name: str = "loops",
        output_dir: Optional[str] = None
    ) -> str:
        """Exports the given loop points to a text file named `loops.txt` in append mode with the format:
        `{loop_start} {loop_end} {filename}`
        Returns the path to the text file.

        Args:
            loop_start (Union[int, float, str]): Loop start in samples, seconds or ftime.
            loop_end (Union[int, float, str]): Loop end in samples, seconds or ftime.
            txt_name (str, optional): Filename of the text file to export to. Defaults to "loops".
            output_dir (str, optional): Path to the output directory. Defaults to the same directory as the source audio file.
        """
        if output_dir is not None:
            out_path = os.path.join(output_dir, f"{txt_name}.txt")
        else:
            out_path = os.path.join(os.path.dirname(self.mlaudio.filepath), f"{txt_name}.txt")

        with open(out_path, "a") as file:
            file.write(f"{loop_start} {loop_end} {self.mlaudio.filename}\n")

        return out_path


    def _find_start_tag(
        self,
        file_tags: dict[str, List[str]],
    ) -> str:
        # List derived from:
        # https://github.com/libsdl-org/SDL_mixer/blob/5175907b515ea9e07d0b35849bfaf09870d07d33/src/codecs/music_ogg.c#L289-L302
        # https://github.com/vgmstream/vgmstream/blob/02d3c3f875fb97b682c4479fe66c7e0a0eeee04d/src/meta/ogg_vorbis.c#L647-L675
        known_tags = [
            'COMMENT=LOOPPOINT',
            'LOOP',
            'LOOP_BEGIN',
            'LOOPPOINT',
            'LOOPS',
            'LOOPSTART',
            'LOOP_START',
            'LOOP-START',
            'UM3.STREAM.LOOPPOINT.START',
            'XIPH_CUE_LOOPSTART',
        ]

        for tag in known_tags:
            if tag in file_tags:
                return tag

        raise ValueError(f"No loop start tag could be automatically detected in the metadata of \"{self.filename}\".")


    def _find_end_tag(
        self,
        file_tags: dict[str, List[str]],
    ) -> str:
        known_tags = [
            'LOOPE',
            'LOOPEND',
            'LOOP_END',
            'LOOP-END',
            'LOOPLENGTH',
            'LOOP_LENGTH',
            'LOOP-LENGTH',
            'XIPH_CUE_LOOPEND',
        ]

        for tag in known_tags:
            if tag in file_tags:
                return tag

        raise ValueError(f"No loop end tag could be automatically detected in the metadata of \"{self.filename}\".")


    def _end_tag_is_offset(
        self,
        loop_end_tag: str,
        is_offset: Optional[bool],
    ) -> bool:
        if is_offset is not None:
            return is_offset

        upper_loop_end_tag = loop_end_tag.upper()

        return "LEN" in upper_loop_end_tag or "OFFSET" in upper_loop_end_tag


    def export_tags(
        self,
        loop_start: int,
        loop_end: int,
        loop_start_tag: Optional[str] = None,
        loop_end_tag: Optional[str] = None,
        is_offset: Optional[bool] = None,
        output_dir: Optional[str] = None,
        in_place: bool = False,
        write_smpl: Optional[bool] = None,
        trim: bool = False,
        keep_after: int = 0,
    ) -> Tuple[str, str]:
        """Adds metadata tags of loop points to a copy of the source audio file (or in-place).

        For WAV files, also writes a standard RIFF `smpl` chunk by default unless `write_smpl=False`.

        Args:
            loop_start (int): Loop start in samples.
            loop_end (int): Loop end in samples.
            loop_start_tag (str, optional): Name of the loop_start metadata tag.
            loop_end_tag (str, optional): Name of the loop_end metadata tag.
            is_offset (bool, optional): Export second tag as relative length / absolute end. Defaults to auto-detecting based on tag name.
            output_dir (str, optional): Path to the output directory. Defaults to the same directory as the source audio file. Ignored when `in_place=True`.
            in_place (bool, optional): If True, write tags directly to the source file without creating a copy. Defaults to False.
            write_smpl (bool, optional): If True, write a WAV RIFF `smpl` chunk; if False, skip it; if None, automatically write it for WAV files.
            trim (bool, optional): Also losslessly cut the tagged copy `keep_after` samples after the loop end (see `trim`). Cannot be combined with `in_place`. Defaults to False.
            keep_after (int, optional): Number of samples to keep after the loop end when trimming. Defaults to 0.

        Raises:
            ValueError: if the tag names or `write_smpl` do not suit the file, if `trim` is combined with `in_place`,
            or if `trim` is set and the source file does not support lossless trimming.
        """
        has_tag_names = loop_start_tag is not None and loop_end_tag is not None
        if (loop_start_tag is None) != (loop_end_tag is None):
            raise ValueError(
                "Both loop_start_tag and loop_end_tag must be provided together."
            )

        wav_file = is_wav_file(self.mlaudio.filepath)
        should_write_smpl = wav_file if write_smpl is None else write_smpl

        if write_smpl is True and not wav_file:
            raise ValueError(
                f'Cannot write WAV smpl chunk to non-WAV file "{self.mlaudio.filename}".'
            )

        if not has_tag_names and not should_write_smpl:
            raise ValueError(
                "Must specify loop_start_tag and loop_end_tag for non-WAV files "
                "(or use a WAV file to write a smpl chunk)."
            )

        if in_place and trim:
            raise ValueError(
                "Trimming is not supported when tagging in place, since it would cut the source file itself."
            )

        if in_place:
            exported_file_path = self.mlaudio.filepath
        else:
            if output_dir is None:
                output_dir = os.path.dirname(os.path.abspath(self.mlaudio.filepath))

            track_name, file_extension = os.path.splitext(self.mlaudio.filename)

            exported_file_path = os.path.join(
                output_dir, f"{track_name}-tagged{file_extension}"
            )
            if trim:
                self._trim_to(exported_file_path, loop_end, keep_after)
            else:
                shutil.copyfile(self.mlaudio.filepath, exported_file_path)

        tag_loop_end = loop_end

        if has_tag_names:
            # Workaround for taglib import issues on Apple silicon devices
            # Import taglib only when needed to isolate ImportErrors
            import taglib

            # Handle LOOPLENGTH tag
            if self._end_tag_is_offset(loop_end_tag, is_offset):
                tag_loop_end = loop_end - loop_start

            with taglib.File(exported_file_path, save_on_exit=True) as audio_file:
                audio_file.tags[loop_start_tag] = [str(loop_start)]
                audio_file.tags[loop_end_tag] = [str(tag_loop_end)]

        # Game engines and samplers read the loop points of WAV files from their sampler chunk
        # (written after the tags, so that saving the tags cannot affect it)
        if should_write_smpl:
            write_wav_smpl(
                exported_file_path,
                loop_start,
                loop_end,
                self.mlaudio.rate,
            )

        return str(loop_start), str(tag_loop_end)


    def read_tags(
        self,
        loop_start_tag: Optional[str] = None,
        loop_end_tag: Optional[str] = None,
        is_offset: Optional[bool] = None,
    ) -> Tuple[int, int]:
        """Reads the tags provided from the file and returns the read loop points.

        When `loop_start_tag` and `loop_end_tag` are both None, the tag names are auto-detected,
        and a WAV file without loop tags has its loop points read from its RIFF `smpl` chunk instead.

        Args:
            loop_start_tag (str, optional): The name of the metadata tag containing the loop_start value
            loop_end_tag (str, optional): The name of the metadata tag containing the loop_end value
            is_offset (bool, optional): Parse second tag as relative length / absolute end. Defaults to auto-detecting based on tag name.

        Returns:
            Tuple[int, int]: A tuple containing (loop_start, loop_end)
        """
        try:
            return self._read_loop_tags(loop_start_tag, loop_end_tag, is_offset)
        except (ValueError, OSError):
            if loop_start_tag is None and loop_end_tag is None and is_wav_file(self.filepath):
                smpl_points = read_wav_smpl(self.filepath)
                if smpl_points is not None:
                    return min(smpl_points), max(smpl_points)
            raise

    def _read_loop_tags(self, loop_start_tag: Optional[str], loop_end_tag: Optional[str], is_offset: Optional[bool] = None) -> Tuple[int, int]:
        # Workaround for taglib import issues on Apple silicon devices
        # Import taglib only when needed to isolate ImportErrors
        import taglib

        loop_start = None
        loop_end = None

        with taglib.File(self.filepath) as audio_file:
            if loop_start_tag is None:
                loop_start_tag = self._find_start_tag(audio_file.tags)
            if loop_end_tag is None:
                loop_end_tag = self._find_end_tag(audio_file.tags)
            if loop_start_tag not in audio_file.tags:
                raise ValueError(f"The tag \"{loop_start_tag}\" is not present in the metadata of \"{self.filename}\".")
            if loop_end_tag not in audio_file.tags:
                raise ValueError(f"The tag \"{loop_end_tag}\" is not present in the metadata of \"{self.filename}\".")
            try:
                loop_start = int(audio_file.tags[loop_start_tag][0])
                loop_end = int(audio_file.tags[loop_end_tag][0])
            except Exception as e:
                raise TypeError(
                    f"One of the loop tags of \"{self.filename}\" has an invalid (non-integer or empty) value."
                ) from e

        # Re-order the loop points in case
        real_loop_start = min(loop_start, loop_end)
        real_loop_end = max(loop_start, loop_end)

        # Handle LOOPLENGTH tag
        if self._end_tag_is_offset(loop_end_tag, is_offset):
            real_loop_end = real_loop_start + real_loop_end

        return real_loop_start, real_loop_end
