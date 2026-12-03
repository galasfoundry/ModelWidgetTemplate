# First Book originals

This folder holds short animated explainers made for The First Book
(CC BY 4.0, credited to The First Book / galasfoundry).

The `.mp4.json` sidecar and `.srt` subtitles for each episode are in git.
The `.mp4` itself is not. Download library fetches episodes 001 to 012 from
the live GitHub Release `episodes-v1`. To place a file by hand, copy it here
next to those sidecars:

    cp 001-head-and-flow.mp4 library/videos/originals/

At 720p the files are about: 001 6.7 MB, 002 6.5 MB, 003 5.4 MB, 004 4.8 MB,
005 7.1 MB, 006 5.6 MB, 007 5.7 MB, 008 5.8 MB, 009 7.7 MB, 010 7.0 MB,
011 5.7 MB, 012 8.6 MB. Once a file is in place it appears on `/videos` in
its branch lane, with credits and subtitles. Episodes follow the same layout:
`<id>-<slug>.mp4`, `<id>-<slug>.mp4.json` and optional `<id>-<slug>.srt`.
