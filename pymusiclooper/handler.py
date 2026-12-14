import logging
import os
import signal
import sys
from collections import Counter
from contextlib import contextmanager
from typing import List, Literal, NamedTuple, Optional, Tuple

from rich.markup import escape
from rich.progress import MofNCompleteColumn, Progress, SpinnerColumn, TimeElapsedColumn
from rich.table import Table

from pymusiclooper.analysis import LoopPair
from pymusiclooper.console import rich_console
from pymusiclooper.core import MusicLooper
from pymusiclooper.exceptions import AudioLoadError, LoopNotFoundError, NotAudioError
from pymusiclooper.utils import DEFAULT_OUTPUT_DIRECTORY_NAME

# Default number of samples to keep after the loop end when trimming (interactively or with the trim command): enough for players
# that read slightly past the loop end (e.g. for resampling), while being inaudible (~2 ms at 44.1 kHz)
RECOMMENDED_KEEP_AFTER = 100


class LoopHandler:
    def __init__(
        self,
        *,
        path: str,
        min_duration_multiplier: float = 0.35,
        min_loop_duration: Optional[float] = None,
        max_loop_duration: Optional[float] = None,
        approx_loop_position: Optional[tuple] = None,
        brute_force: bool = False,
        disable_pruning: bool = False,
        start_before_end: Optional[float] = None,
        read_tags: Optional[bool] = False,
        tag_names: Optional[Tuple[str, str]] = None,
        tag_offset: Optional[bool] = None,
        analyze_tagged: bool = False,
        _progressbar: Progress = None,
        **kwargs,
    ):
        self.filepath = path
        self._musiclooper = MusicLooper(filepath=path)
        self.interactive_mode = "PML_INTERACTIVE_MODE" in os.environ
        self.in_samples = "PML_DISPLAY_SAMPLES" in os.environ
        self.start_before_end = start_before_end
        self._progressbar = _progressbar
        if approx_loop_position is not None:
            self.approx_loop_start = approx_loop_position[0]
            self.approx_loop_end = approx_loop_position[1]
        else:
            self.approx_loop_start = None
            self.approx_loop_end = None

        # The detected loop points are only needed besides the tagged ones to choose among them, or to export them
        analyze_tagged = analyze_tagged or self.interactive_mode

        embedded_pair = None
        if read_tags is True or (read_tags is None and approx_loop_position is None and not analyze_tagged):
            # The loop points of the metadata tags are enough: skip the (slower) loop analysis
            embedded_pair = self.musiclooper.read_embedded_loop_pair(
                required=read_tags is True, tag_names=tag_names, tag_offset=tag_offset
            )

        if embedded_pair is not None:
            self.loop_pair_list = [embedded_pair]
        else:
            logging.info(f"Loaded \"{path}\". Analyzing...")

            self.loop_pair_list = self.musiclooper.find_loop_pairs(
                min_duration_multiplier=min_duration_multiplier,
                min_loop_duration=min_loop_duration,
                max_loop_duration=max_loop_duration,
                approx_loop_start=self.approx_loop_start,
                approx_loop_end=self.approx_loop_end,
                brute_force=brute_force,
                disable_pruning=disable_pruning,
                # Without analyze_tagged, the tags were already found missing or invalid above
                read_tags=None if (read_tags is None and analyze_tagged) else False,
                tag_names=tag_names,
                tag_offset=tag_offset,
                analyze_tagged=True,
            )
        # Whether the loop points read from the metadata tags are the first choice
        self.used_tags = bool(self.loop_pair_list) and self.loop_pair_list[0].from_metadata

    def get_all_loop_pairs(self) -> List[LoopPair]:
        """
        Returns the discovered loop points of an audio file as a list of LoopPair objects
        """
        return self.loop_pair_list

    @property
    def musiclooper(self) -> MusicLooper:
        """Returns the handler's `MusicLooper` instance."""
        return self._musiclooper
    
    def format_time(self, samples: int, in_samples: bool = False):
        return samples if in_samples else self.musiclooper.samples_to_ftime(samples)

    def play_looping(self, loop_start: int, loop_end: int, start_from: int = 0):
        self.musiclooper.play_looping(loop_start, loop_end, start_from=start_from)

    def choose_loop_pair(self, interactive_mode=False):
        index = 0
        # There is nothing to choose from when only the loop points of the metadata tags are listed
        only_tagged = len(self.loop_pair_list) == 1 and self.loop_pair_list[0].from_metadata
        if self.loop_pair_list and interactive_mode and not only_tagged:
            with _hideprogressbar(self._progressbar):
                index = self.interactive_handler()

        return self.loop_pair_list[index]

    def interactive_handler(self, show_top=25):
        preview_looper = self.musiclooper
        total_candidates = len(self.loop_pair_list)
        _display_more_hint_msg = "\nEnter 'more' to display additional loop points, 'all' to display all of them, or 'reset' to display the default amount." if show_top < total_candidates else ""
        rich_console.print(f"Processing: \"{self.filepath}\"", markup=False)
        _discovered_points_msg = f"Discovered loop points\n({min(show_top, total_candidates)}/{total_candidates} displayed)"
        table = Table(title=_discovered_points_msg, caption=_display_more_hint_msg)
        table.add_column("Index", justify="right", style="cyan", no_wrap=True)
        table.add_column("Loop Start", style="magenta")
        table.add_column("Loop End", style="green")
        table.add_column("Length", style="white")
        table.add_column("Note Distance", style="yellow")
        table.add_column("Loudness Difference", style="blue")
        table.add_column("Score", justify="right", style="red")

        for idx, pair in enumerate(self.loop_pair_list[:show_top]):
            start_time = (
                pair.loop_start
                if self.in_samples
                else preview_looper.samples_to_ftime(pair.loop_start)
            )
            end_time = (
                pair.loop_end
                if self.in_samples
                else preview_looper.samples_to_ftime(pair.loop_end)
            )
            length = (
                pair.loop_end - pair.loop_start
                if self.in_samples
                else preview_looper.samples_to_ftime(pair.loop_end - pair.loop_start)
            )
            if pair.from_metadata:
                metrics = ("-", "-", "[bold]from tags[/]")
            else:
                metrics = (
                    f"{pair.note_distance:.4f}",
                    f"{pair.loudness_difference:.4f}",
                    f"{pair.score:.2%}",
                )
            table.add_row(
                str(idx),
                str(start_time),
                str(end_time),
                str(length),
                *metrics,
            )

        rich_console.print(table)
        rich_console.print()

        def get_user_input():
            try:
                num_input = rich_console.input("Enter the index number for the loop you'd like to use (append [cyan]p[/] to preview; e.g. [cyan]0p[/]):")
                idx = 0
                preview = False

                if num_input == "more":
                    return self.interactive_handler(show_top=show_top * 2)
                if num_input == "all":
                    return self.interactive_handler(show_top=total_candidates)
                if num_input == "reset":
                    return self.interactive_handler()
                if not num_input:
                    raise ValueError

                if num_input[-1] == "p":
                    idx = int(num_input[:-1])
                    preview = True
                else:
                    idx = int(num_input)

                if not 0 <= idx < len(self.loop_pair_list):
                    raise IndexError

                if preview:
                    rich_console.print(f"Previewing loop [cyan]#{idx}[/] | (Press [red]Ctrl+C[/] to stop looping):")
                    loop_start = self.loop_pair_list[idx].loop_start
                    loop_end = self.loop_pair_list[idx].loop_end
                    # start preview before the looping point (default 5 seconds)
                    preview_seconds = (
                        self.start_before_end if self.start_before_end is not None else 5
                    )
                    offset = preview_looper.seconds_to_samples(preview_seconds)
                    preview_offset = loop_end - offset if loop_end - offset > 0 else 0
                    preview_looper.play_looping(loop_start, loop_end, start_from=preview_offset)
                    return get_user_input()
                else:
                    return idx

            except (ValueError, IndexError):
                rich_console.print(f"Please enter a number within the range [0,{len(self.loop_pair_list)-1}].")
                return get_user_input()

        try:
            selected_index = get_user_input()

            if selected_index is None:
                rich_console.print("[red]Please select a valid number.[/]")
                return get_user_input()

            return selected_index
        except (KeyboardInterrupt, EOFError):
            _exit_by_user()


class LoopExportHandler(LoopHandler):
    def __init__(
        self,
        *,
        path: str,
        min_duration_multiplier: float,
        output_dir: str,
        min_loop_duration: Optional[float] = None,
        max_loop_duration: Optional[float] = None,
        approx_loop_position: Optional[tuple] = None,
        brute_force: bool = False,
        disable_pruning: bool = False,
        split_audio: bool = False,
        loop_only: bool = False,
        format: Literal["WAV", "FLAC", "OGG", "MP3"] = "WAV",
        to_txt: bool = False,
        to_stdout: bool = False,
        fmt: Literal["SAMPLES", "SECONDS", "TIME"] = "SAMPLES",
        alt_export_top: int = 0,
        tag_names: Optional[Tuple[str, str]] = None,
        tag_offset: Optional[bool] = None,
        read_tags: Optional[bool] = False,
        smpl: Optional[bool] = None,
        in_place: bool = False,
        tag_mode: bool = False,
        batch_mode: bool = False,
        extended_length: Optional[float] = None,
        extended_count: Optional[float] = None,
        fade_length: float = 0,
        disable_fade_out: bool = False,
        trim: bool = False,
        keep_after: int = 0,
        **kwargs,
    ):
        has_other_export = (
            split_audio
            or to_txt
            or to_stdout
            or bool(extended_length)
            or extended_count is not None
            or trim
        )
        effective_tag_mode = (
            tag_mode
            or (smpl is True)
            or (tag_names is not None and not has_other_export and read_tags is False)
        )
        super().__init__(
            path=path,
            min_duration_multiplier=min_duration_multiplier,
            min_loop_duration=min_loop_duration,
            max_loop_duration=max_loop_duration,
            approx_loop_position=approx_loop_position,
            brute_force=brute_force,
            disable_pruning=disable_pruning,
            # The tag command (tag_mode) may read existing loop points to write them anew (with auto-detected tag names);
            # tag names given for writing are not read
            read_tags=read_tags if (tag_mode or not effective_tag_mode) else False,
            tag_names=None if effective_tag_mode else tag_names,
            tag_offset=None if effective_tag_mode else tag_offset,
            analyze_tagged=alt_export_top != 0,
            **kwargs,
        )
        self.output_directory = output_dir
        self.split_audio = split_audio
        self.loop_only = loop_only
        self.format = format
        self.to_txt = to_txt
        self.to_stdout = to_stdout
        self.fmt = fmt.lower()
        self.alt_export_top = alt_export_top
        self.tag_names = tag_names
        self.tag_offset = tag_offset
        self.smpl = smpl
        self.in_place = in_place
        self.tag_mode = effective_tag_mode
        self.batch_mode = batch_mode
        if extended_length and extended_count is not None:
            raise ValueError(
                "Must not specify --extended-length and --extended-count simultaneously."
            )
        self.extended_length = extended_length
        self.extended_count = extended_count
        self.disable_fade_out = disable_fade_out
        self.fade_length = fade_length
        self.trim = trim
        self.keep_after = keep_after
        self._is_autocreated_outdir = False
        self.chosen_loop_pair: Optional[LoopPair] = None
        # Errors of the exports that are logged instead of raised, reported in the batch summary
        self.errors: List[str] = []

    def run(self):
        self.loop_pair_list = self.get_all_loop_pairs()
        chosen_loop_pair = self.choose_loop_pair(self.interactive_mode)
        self.chosen_loop_pair = chosen_loop_pair
        loop_start = chosen_loop_pair.loop_start
        loop_end = chosen_loop_pair.loop_end

        # Exporting the loop points to the console only prints them, so it does not offer to write a trimmed file
        if (
            self.interactive_mode
            and not self.trim
            and not self.to_stdout
            # Tagging in place cannot also trim (see MusicLooper.export_tags)
            and not (self.tag_mode and self.in_place)
            and self.musiclooper.supports_lossless_trim()
        ):
            with _hideprogressbar(self._progressbar):
                self.trim, self.keep_after = self.trim_prompt()

        # Runners that do not need an output directory
        if self.to_stdout:
            self.stdout_export_runner(loop_start, loop_end)

        # TODO: refactor into a context manager instead
        try:
            # Runners that need an output directory
            needs_output_dir = (
                (self.tag_mode and not self.in_place)
                or self.to_txt
                or self.split_audio
                or bool(self.extended_length)
                or self.extended_count is not None
                or self.trim
            )
            if needs_output_dir and not os.path.exists(self.output_directory):
                os.mkdir(self.output_directory)
                self._is_autocreated_outdir = True

            if self.tag_mode:
                self.tag_runner(loop_start, loop_end)

            if self.to_txt:
                self.txt_export_runner(loop_start, loop_end)

            if self.split_audio:
                self.split_audio_runner(loop_start, loop_end)

            if self.extended_length or self.extended_count is not None:
                self.extend_track_runner(loop_start, loop_end)

            # The tag runner trims its tagged copy itself, so that a single file is written
            if self.trim and not self.tag_mode:
                self.trim_runner(loop_end)
        finally:
            if (
                self._is_autocreated_outdir
                and os.path.exists(self.output_directory)
                and len(os.listdir(self.output_directory)) == 0
            ):
                os.rmdir(self.output_directory)

    def split_audio_runner(self, loop_start: int, loop_end: int):
        try:
            self.musiclooper.export(
                loop_start,
                loop_end,
                format=self.format,
                output_dir=self.output_directory,
                loop_only=self.loop_only,
            )
            sections_desc = (
                "loop section" if self.loop_only else "intro/loop/outro sections"
            )
            message = f"Successfully exported \"{self.musiclooper.filename}\" {sections_desc} to \"{self.output_directory}\""
            self._report(message)
        # Usually: unknown file format specified; raised by soundfile
        except ValueError as e:
            self._report_error(e)

    def extend_track_runner(self, loop_start: int, loop_end: int):
        # Add a progress bar since it could take some time to export
        # Do not enable if batch mode is active, since it already has a progress bar
        if not self.batch_mode:
            progress = Progress(
                SpinnerColumn(),
                *Progress.get_default_columns(),
                TimeElapsedColumn(),
                console=rich_console,
                transient=True,
            )
            progress.add_task(f"Exporting an extended version of {escape(self.musiclooper.filename)}...", total=None)
            progress.start()
        try:
            output_path = self.musiclooper.extend(
                loop_start,
                loop_end,
                format=self.format,
                output_dir=self.output_directory,
                extended_length=self.extended_length,
                extended_count=self.extended_count,
                disable_fade_out=self.disable_fade_out,
                fade_length=self.fade_length,
            )
            message = f'Successfully exported an extended version of "{self.musiclooper.filename}" to "{output_path}"'
            if self.batch_mode:
                logging.info(message)
            else:
                progress.stop()
                rich_console.print(message, markup=False)
        # Usually: unknown file format specified; raised by soundfile
        except ValueError as e:
            self._report_error(e)

    def trim_prompt(self) -> Tuple[bool, int]:
        """Asks whether to also losslessly trim the audio after the chosen loop end (yes by default),
        and how many samples to keep after it."""
        try:
            while True:
                answer = rich_console.input("Trim the audio after the loop end? [cyan]\\[Y/n][/]: ").strip().lower()
                if answer in ("n", "no"):
                    return False, 0
                if answer in ("", "y", "yes"):
                    break
                rich_console.print("Please answer y or n, or press Enter for yes.")

            while True:
                keep_after = rich_console.input(
                    f"Samples to keep after the loop end (press Enter for the recommended [cyan]{RECOMMENDED_KEEP_AFTER}[/]): "
                ).strip()
                if not keep_after:
                    return True, RECOMMENDED_KEEP_AFTER
                try:
                    if int(keep_after) >= 0:
                        return True, int(keep_after)
                except ValueError:
                    pass
                rich_console.print(f"Please enter a whole number of samples (0 or more), or press Enter for {RECOMMENDED_KEEP_AFTER}.")
        except (KeyboardInterrupt, EOFError):
            _exit_by_user()

    def trim_runner(self, loop_end: int):
        try:
            output_path = self.musiclooper.trim(
                loop_end,
                keep_after=self.keep_after,
                output_dir=self.output_directory,
            )
            message = f'Successfully exported a trimmed version of "{self.musiclooper.filename}" to "{output_path}"'
            self._report(message)
        # Unsupported (lossy) source format
        except ValueError as e:
            self._report_error(e)

    def txt_export_runner(self, loop_start: int, loop_end: int):
        if self.alt_export_top != 0:
            self.alt_export_runner(mode="TXT")
        else:
            out_path = self.musiclooper.export_txt(
                self._fmt(loop_start),
                self._fmt(loop_end),
                output_dir=self.output_directory,
            )
            message = f'Successfully added "{self.musiclooper.filename}" loop points to "{out_path}"'
            self._report(message)

    def stdout_export_runner(self, loop_start: int, loop_end: int):
        if self.alt_export_top != 0:
            self.alt_export_runner(mode="STDOUT")
        else:
            rich_console.print(
                f'\nLoop points for "{self.musiclooper.filename}":\n'
                f"LOOP_START: {self._fmt(loop_start)}\n"
                f"LOOP_END: {self._fmt(loop_end)}\n",
                markup=False,
            )

    def alt_export_runner(self, mode: Literal["STDOUT", "TXT"]):
        pair_list_slice = (
            self.loop_pair_list
            if self.alt_export_top < 0
            or self.alt_export_top >= len(self.loop_pair_list)
            else self.loop_pair_list[: self.alt_export_top]
        )

        def fmt_line(pair: LoopPair):
            return f"{self._fmt(pair.loop_start)} {self._fmt(pair.loop_end)} {pair.note_distance} {pair.loudness_difference} {pair.score}\n"

        formatted_lines = [fmt_line(pair) for pair in pair_list_slice]
        if mode == "STDOUT":
            rich_console.out(*formatted_lines, sep="", end="")
        elif mode == "TXT":
            out_path = os.path.join(
                self.output_directory, f"{self.musiclooper.filename}.alt_export.txt"
            )
            with open(out_path, mode="w") as f:
                f.writelines(formatted_lines)

    def tag_runner(self, loop_start: int, loop_end: int):
        loop_start_tag, loop_end_tag = (
            self.tag_names if self.tag_names is not None else (None, None)
        )
        out_start, out_end = self.musiclooper.export_tags(
            loop_start,
            loop_end,
            loop_start_tag,
            loop_end_tag,
            is_offset=self.tag_offset,
            output_dir=self.output_directory,
            in_place=self.in_place,
            write_smpl=self.smpl,
            trim=self.trim,
            keep_after=self.keep_after,
        )
        if loop_start_tag is not None and loop_end_tag is not None:
            tag_desc = f"{loop_start_tag}: {out_start} and {loop_end_tag}: {out_end}"
        else:
            tag_desc = f"smpl loop ({out_start} - {out_end})"

        if not self.trim:
            copy_description = "a copy"
        elif self.keep_after:
            copy_description = f"a copy trimmed {self.keep_after} samples after the loop end"
        else:
            copy_description = "a copy trimmed at the loop end"

        if self.in_place:
            message = f'Exported {tag_desc} in-place to "{self.musiclooper.filepath}"'
        else:
            message = f'Exported {tag_desc} of "{self.musiclooper.filename}" to {copy_description} in "{self.output_directory}"'
        self._report(message)

    def _report(self, message: str):
        """Logs the message in batch mode, or prints it otherwise
        (as plain text: file names may contain brackets, which rich would parse as markup)."""
        if self.batch_mode:
            logging.info(message)
        else:
            rich_console.print(message, markup=False)

    def _report_error(self, e: Exception):
        logging.error(e)
        self.errors.append(str(e))

    def _fmt(self, samples: int):
        if self.fmt == "seconds":
            return str(self.musiclooper.samples_to_seconds(samples))
        elif self.fmt == "time":
            return str(self.musiclooper.samples_to_ftime(samples))
        else:
            return str(samples)


class BatchFileResult(NamedTuple):
    """Outcome of processing one file in batch mode."""
    path: str
    # "tags" or "detected" (processed with the loop points from the file's tags, or with detected/chosen ones),
    # "skipped" (no loop points found, or the audio could not be analyzed), "not_audio" or "failed" (an export failed)
    outcome: Literal["tags", "detected", "skipped", "not_audio", "failed"]
    messages: Tuple[str, ...] = ()
    # Short reason shared by the files skipped the same way, to group them in the summary, and the file's details
    reason: Optional[str] = None
    detail: Optional[str] = None


class BatchHandler:
    def __init__(
        self,
        *,
        path: str,
        output_dir: str,
        recursive: bool = False,
        flatten: bool = False,
        **kwargs,
    ):
        """Processes all audio files in a directory with `LoopExportHandler`.

        Args:
            path (str): Path to directory.
            output_dir (str): Output directory to use for exports. 
            recursive (bool, optional): Process directories recursively. Defaults to False.
            flatten (bool, optional): Flatten the output directory structure instead of preserving it when processing it recursively. Defaults to False.
            kwargs: Additional `kwargs` are passed onto `LoopExportHandler`.
        """
        self.directory_path = os.path.abspath(path)
        self.output_directory = output_dir
        self.recursive = recursive
        self.flatten = flatten
        self.kwargs = kwargs
        self._created_dirs = []

    def run(self):
        files = self.get_files_in_directory(
            self.directory_path, recursive=self.recursive
        )

        if len(files) == 0:
            raise FileNotFoundError(f"No files found in \"{self.directory_path}\"")

        needs_output_dirs = not (
            self.kwargs.get("in_place", False)
            and not self.kwargs.get("split_audio", False)
            and not self.kwargs.get("to_txt", False)
            and not self.kwargs.get("extended_length")
            and self.kwargs.get("extended_count") is None
        )
        output_dirs = (
            None
            if self.flatten or not needs_output_dirs
            else self.clone_file_tree_structure(files, self.output_directory)
        )

        results = []
        with Progress(
            SpinnerColumn(),
            *Progress.get_default_columns(),
            MofNCompleteColumn(),
            console=rich_console,
        ) as progress:
            pbar = progress.add_task("Processing...", total=len(files))
            for file_idx, file_path in enumerate(files):
                progress.update(
                    pbar,
                    advance=1,
                    description=(
                        f"Processing \"{escape(os.path.relpath(file_path, self.directory_path))}\""
                    ),
                )
                task_kwargs = {
                    **self.kwargs,
                    "_progressbar": progress,
                    "path": file_path,
                    "output_dir": (
                        self.output_directory
                        if (self.flatten or not needs_output_dirs)
                        else output_dirs[file_idx]
                    ),
                }
                try:
                    results.append(self._batch_export_helper(**task_kwargs))
                finally:
                    self._cleanup_empty_created_dirs()

        self.print_summary(results)
        return results

    def print_summary(self, results: List[BatchFileResult]):
        """Prints how many files were processed (and with which loop points), skipped or failed, with the reasons."""
        def with_outcome(outcome):
            return [result for result in results if result.outcome == outcome]

        def relpath(result):
            return os.path.relpath(result.path, self.directory_path)

        def print_plain(text):
            # File names and error messages may contain brackets, which rich would otherwise parse as markup
            rich_console.print(text, markup=False, highlight=False)

        n_tags, n_detected = len(with_outcome("tags")), len(with_outcome("detected"))
        rich_console.print(f"\n[bold]Batch summary[/] ({len(results)} file{'' if len(results) == 1 else 's'}):")
        rich_console.print(
            f"  [green]Processed: {n_tags + n_detected}[/]"
            f" ({n_tags} with the loop points from their tags, {n_detected} with detected loop points)"
        )

        for outcome, label in (("skipped", "[yellow]Skipped"), ("failed", "[red]Failed")):
            listed = with_outcome(outcome)
            if not listed:
                continue
            rich_console.print(f"  {label}: {len(listed)}[/]")

            groups = {}
            for result in listed:
                if result.reason is not None:
                    groups.setdefault(result.reason, []).append(result)
            for reason, group in groups.items():
                print_plain(f"    {reason[0].upper()}{reason[1:]} ({len(group)}):")
                for result in group:
                    print_plain(f"      {relpath(result)}" + (f": {result.detail}" if result.detail else ""))

            for result in listed:
                if result.reason is None:
                    for message in result.messages:
                        print_plain(f"    - {relpath(result)}: {message}")

        not_audio = with_outcome("not_audio")
        if not_audio:
            extensions = Counter(os.path.splitext(result.path)[1].lower() or "(no extension)" for result in not_audio)
            print_plain(
                f"  Not audio files: {len(not_audio)}"
                f" ({', '.join(f'{extension}: {count}' for extension, count in extensions.most_common())})"
            )

    def clone_file_tree_structure(self, in_files: List[str], output_directory: str) -> List[str]:
        common_path = os.path.commonpath(in_files)
        output_dirs = [
            os.path.join(
                os.path.abspath(output_directory),
                os.path.dirname(os.path.relpath(file, start=common_path)),
            )
            for file in in_files
        ]
        for out_dir in output_dirs:
            if not os.path.isdir(out_dir):
                os.makedirs(out_dir, exist_ok=True)
                self._created_dirs.append(out_dir)
        return output_dirs

    @staticmethod
    def get_files_in_directory(dir_path: str, recursive: bool = False) -> List[str]:
        return (
            [
                os.path.join(directory, filename)
                for directory, sub_dir_list, file_list in os.walk(dir_path)
                for filename in file_list
            ]
            if recursive
            else [
                os.path.join(dir_path, f)
                for f in os.listdir(dir_path)
                if os.path.isfile(os.path.join(dir_path, f))
            ]
        )

    @staticmethod
    def _batch_export_helper(**kwargs) -> BatchFileResult:
        path = kwargs["path"]
        try:
            export_handler = LoopExportHandler(**kwargs, batch_mode=True)
            export_handler.run()
        # Skipped files are listed in the summary, so they are only logged in verbose mode
        except NotAudioError as e:
            logging.info(e)
            return BatchFileResult(path, "not_audio", (str(e),))
        except (AudioLoadError, LoopNotFoundError) as e:
            logging.warning(e)
            return BatchFileResult(
                path, "skipped", (str(e),), reason=getattr(e, "reason", None), detail=getattr(e, "detail", None)
            )
        except Exception as e:
            logging.error(e)
            return BatchFileResult(path, "failed", (str(e),))

        if export_handler.errors:
            return BatchFileResult(path, "failed", tuple(export_handler.errors))
        return BatchFileResult(path, "tags" if export_handler.chosen_loop_pair.from_metadata else "detected")

    def _cleanup_empty_created_dirs(self):
        dirs_to_check = self._created_dirs

        if os.path.basename(self.output_directory) == DEFAULT_OUTPUT_DIRECTORY_NAME:
            dirs_to_check += [self.output_directory]

        for directory in dirs_to_check:
            if (
                os.path.exists(directory)
                and len(os.listdir(directory)) == 0
            ):
                os.removedirs(directory)


def _exit_by_user():
    """Exits after the user interrupted a prompt.

    Catch both KeyboardInterrupt and EOFError around prompts: on Windows, Ctrl+C at a prompt
    can surface as an EOFError, with the actual interrupt delivered moments later.
    """
    rich_console.print("\n[red]Operation terminated by user. Exiting.[/]")
    # Ignore further Ctrl+C so that a late interrupt does not break the audio cleanup at exit
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.exit()


@contextmanager
def _hideprogressbar(progress: Progress):
    """
    Intended to pause and hide the progress bar while a prompt is active.

    Based on @abrahammurciano's answer in rich issue #1535
    https://github.com/Textualize/rich/issues/1535#issuecomment-1745297594
    """
    # Handle edge case where a progressbar might not exist
    if progress is None:
        try:
            yield
        finally:
            pass
        return
    transient = progress.live.transient # save the old value
    progress.live.transient = True
    progress.stop()
    try:
        yield
    finally:
        # make space for the progress to use so it doesn't overwrite any previous lines
        print("\n" * (len(progress.tasks) - 2))
        progress.live.transient = transient # restore the old value
        progress.start()
