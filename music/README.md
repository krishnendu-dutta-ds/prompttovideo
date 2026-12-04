# Background music

Drop royalty-free tracks here. The app scores each file by matching words in its
**filename** (and optionally a folder name) against the script's `mood` and
`music_style`, so descriptive names work best:

```
music/calm-piano-ambient.mp3
music/epic-cinematic-trailer.mp3
music/upbeat-electronic-loop.mp3
music/sad-strings-melancholy.mp3
```

Supported: `.mp3`, `.wav`, `.ogg`, `.m4a`, `.flac`.

Tracks shorter than the video are looped (`-stream_loop`) and trimmed, with a
1s fade in/out. Tracks are ducked under the voice automatically.

Optional explicit mapping - create `music/index.json`:

```json
{
  "calm": "calm-piano-ambient.mp3",
  "epic": "epic-cinematic-trailer.mp3",
  "default": "upbeat-electronic-loop.mp3"
}
```

Keys are matched against the script's `mood` first, then `music_style`.

Good free sources: YouTube Audio Library, Pixabay Music, Free Music Archive (CC0).
No network is used to fetch music - the folder is the whole feature, zero GPU cost.
If the folder is empty and music is enabled, the app renders the video without
music and says so in the log.
