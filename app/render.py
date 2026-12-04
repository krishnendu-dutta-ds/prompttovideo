"""Video assembly with plain FFmpeg subprocesses (no MoviePy).

Each scene is rendered to a short clip on disk, clips are chained with xfade (or
concatenated with the demuxer for very long videos), audio is mixed last, and
subtitles are burned in during the final pass. Memory stays flat.
"""

from __future__ import annotations

from pathlib import Path

from .utils import (
    CommandError,
    detect_ffmpeg,
    escape_filter_path,
    probe_duration,
    run_cmd,
)

RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080)}
MAX_XFADE_CLIPS = 40

SUBTITLE_STYLE = (
    "FontName=Arial,FontSize=22,PrimaryColour=&H00FFFFFF,"
    "OutlineColour=&H90000000,BorderStyle=1,Outline=1,Shadow=0,MarginV=34"
)


class Renderer:
    def __init__(self, width: int, height: int, fps: int, use_nvenc: bool = True,
                 ken_burns: bool = True, log=lambda msg: None):
        self.width = int(width) - int(width) % 2
        self.height = int(height) - int(height) % 2
        self.fps = max(12, min(60, int(fps)))
        self.ken_burns = ken_burns
        self.log = log
        ff = detect_ffmpeg()
        if not ff.ready:
            raise CommandError(ff.install_hint, ["ffmpeg"])
        self.ffmpeg = ff.ffmpeg or "ffmpeg"
        self.use_nvenc = bool(use_nvenc and ff.nvenc_usable)
        self.has_libass = ff.has_libass
        log(
            f"Renderer: {self.width}x{self.height}@{self.fps}fps, "
            f"{'h264_nvenc' if self.use_nvenc else 'libx264 (veryfast)'}"
            f"{'' if self.has_libass else ', subtitles unavailable (no libass)'}"
        )

    # ------------------------------------------------------------------ encoder
    def encoder_args(self, crf: int = 20) -> list[str]:
        if self.use_nvenc:
            return [
                "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
                "-cq", str(crf), "-b:v", "0", "-pix_fmt", "yuv420p",
            ]
        return [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-threads", "0",
        ]

    # -------------------------------------------------------------------- clips
    def render_clip(self, image_path: Path, out_path: Path, duration: float,
                    variant: int = 0) -> None:
        duration = max(0.5, float(duration))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        base = [
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", str(self.fps), "-i", str(image_path),
            "-t", f"{duration:.3f}", "-an",
        ]
        tail = ["-r", str(self.fps), *self.encoder_args(20), "-movflags", "+faststart", str(out_path)]

        if self.ken_burns:
            vf = self._ken_burns_filter(duration, variant)
            try:
                run_cmd([*base, "-vf", vf, *tail], timeout=1200)
                return
            except CommandError as exc:
                self.log(
                    "Ken Burns filter failed; retrying this scene as a static shot "
                    f"({str(exc.stderr)[:120]})"
                )
        static = (
            f"scale={self.width}:{self.height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={self.width}:{self.height},setsar=1,fps={self.fps},format=yuv420p"
        )
        run_cmd([*base, "-vf", static, *tail], timeout=1200)

    def _ken_burns_filter(self, duration: float, variant: int) -> str:
        w, h, fps = self.width, self.height, self.fps
        frames = max(2, int(duration * fps))
        variant = variant % 4
        if variant == 0:  # slow zoom in
            z = "min(1.0+0.0013*on,1.22)"
            x = "iw/2-(iw/zoom/2)"
            y = "ih/2-(ih/zoom/2)"
        elif variant == 1:  # slow zoom out
            z = "max(1.22-0.0013*on,1.0)"
            x = "iw/2-(iw/zoom/2)"
            y = "ih/2-(ih/zoom/2)"
        elif variant == 2:  # pan left -> right
            z = "1.14"
            x = f"(iw-iw/zoom)*on/{frames}"
            y = "ih/2-(ih/zoom/2)"
        else:  # pan right -> left
            z = "1.14"
            x = f"(iw-iw/zoom)*(1-on/{frames})"
            y = "ih/2-(ih/zoom/2)"
        return (
            f"scale={w * 2}:{h * 2}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={w * 2}:{h * 2},"
            f"zoompan=z='{z}':x='{x}':y='{y}':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,format=yuv420p"
        )

    # ------------------------------------------------------------------- concat
    def concat_xfade(self, clips: list[Path], out_path: Path, transition: float) -> None:
        transition = max(0.15, float(transition))
        durations = [max(0.6, probe_duration(c)) for c in clips]
        cmd = [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        for clip in clips:
            cmd += ["-i", str(clip)]

        parts: list[str] = []
        last = "0:v"
        prev_len = durations[0]
        for i in range(1, len(clips)):
            offset = max(0.0, prev_len - transition)
            label = f"v{i}"
            parts.append(
                f"[{last}][{i}:v]xfade=transition=fade:duration={transition:.2f}:"
                f"offset={offset:.3f}[{label}]"
            )
            last = label
            prev_len = prev_len + durations[i] - transition

        filter_complex = ";".join(parts)
        cmd += [
            "-filter_complex", filter_complex,
            "-map", f"[{last}]",
            "-r", str(self.fps), *self.encoder_args(20),
            "-an", "-movflags", "+faststart", str(out_path),
        ]
        run_cmd(cmd, timeout=3600)

    def concat_copy(self, clips: list[Path], out_path: Path, work_dir: Path) -> None:
        list_file = work_dir / "concat_list.txt"
        lines = []
        for clip in clips:
            safe = str(Path(clip).resolve()).replace("\\", "/").replace("'", r"'\''")
            lines.append(f"file '{safe}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        run_cmd(
            [
                self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-c", "copy", "-movflags", "+faststart", str(out_path),
            ],
            timeout=1800,
        )

    def concat(self, clips: list[Path], out_path: Path, transition: float,
               work_dir: Path) -> None:
        if len(clips) == 1:
            run_cmd(
                [
                    self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(clips[0]), "-c", "copy", str(out_path),
                ],
                timeout=600,
            )
            return
        if transition > 0 and len(clips) <= MAX_XFADE_CLIPS:
            try:
                self.log(f"Chaining {len(clips)} clips with {transition:.2f}s crossfades...")
                self.concat_xfade(clips, out_path, transition)
                return
            except CommandError as exc:
                self.log(f"Crossfade chain failed ({str(exc.stderr)[:150]}) - using hard cuts.")
        self.log(f"Concatenating {len(clips)} clips (hard cuts)...")
        self.concat_copy(clips, out_path, work_dir)

    # -------------------------------------------------------------------- audio
    def build_voice_track(self, audio_files: list[Path], starts: list[float],
                          total: float, out_path: Path) -> None:
        cmd = [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        parts: list[str] = []
        labels: list[str] = []
        for i, (audio, start) in enumerate(zip(audio_files, starts)):
            cmd += ["-i", str(audio)]
            delay = int(round(max(0.0, start) * 1000))
            parts.append(
                f"[{i}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"adelay={delay}|{delay}[a{i}]"
            )
            labels.append(f"[a{i}]")
        parts.append(
            "".join(labels)
            + f"amix=inputs={len(labels)}:duration=longest:normalize=0,"
            # pad to the full timeline so `-shortest` in the mux never trims the
            # last scene while it is still on screen
            "alimiter=limit=0.95,apad[aout]"
        )
        cmd += [
            "-filter_complex", ";".join(parts), "-map", "[aout]",
            "-t", f"{total:.3f}", "-ar", "44100", "-ac", "2",
            "-c:a", "aac", "-b:a", "192k", str(out_path),
        ]
        run_cmd(cmd, timeout=1800)

    def mix_music(self, voice_path: Path, music_path: Path, total: float,
                  out_path: Path, music_volume: float = 1.0) -> None:
        cmd = [
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(voice_path), "-i", str(music_path),
            "-filter_complex",
            (
                f"[1:a]volume={min(1.0, max(0.0, music_volume)):.2f}[mu];"
                "[mu][0:a]sidechaincompress=threshold=0.02:ratio=12:attack=20:release=420[duck];"
                "[0:a][duck]amix=inputs=2:duration=first:normalize=0,"
                "alimiter=limit=0.95,apad[a]"
            ),
            "-map", "[a]", "-t", f"{total:.3f}", "-ar", "44100", "-ac", "2",
            "-c:a", "aac", "-b:a", "192k", str(out_path),
        ]
        run_cmd(cmd, timeout=1800)

    # --------------------------------------------------------------------- mux
    def finalize(self, video_path: Path, audio_path: Path, srt_path: Path | None,
                 out_path: Path) -> bool:
        """Mux video+audio, burning subtitles when available. Returns subs_burned."""
        cmd = [
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path), "-i", str(audio_path),
        ]
        burn = bool(srt_path and srt_path.exists() and srt_path.stat().st_size > 8
                    and self.has_libass)
        if burn:
            escaped = escape_filter_path(srt_path)
            vf = f"subtitles=filename='{escaped}':force_style='{SUBTITLE_STYLE}'"
            attempt = [
                *cmd, "-vf", vf, "-map", "0:v", "-map", "1:a",
                *self.encoder_args(21), "-c:a", "copy", "-shortest",
                "-movflags", "+faststart", str(out_path),
            ]
            try:
                run_cmd(attempt, timeout=3600)
                return True
            except CommandError as exc:
                self.log(
                    f"Subtitle burn failed ({str(exc.stderr)[:160]}) - "
                    "exporting without burned subtitles (SRT kept alongside)."
                )
        run_cmd(
            [
                *cmd, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(out_path),
            ],
            timeout=1800,
        )
        return False
