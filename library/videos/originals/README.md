# First Book originals

This folder holds short animated explainers made for The First Book
(CC BY 4.0, credited to The First Book / galasfoundry).

The `.mp4.json` sidecar and `.srt` subtitles for each episode are in git.
The `.mp4` itself is not. Download library fetches episodes 001 to 044 from
the live GitHub Release `episodes-v1`. To place a file by hand, copy it here
next to those sidecars:

    cp 001-head-and-flow.mp4 library/videos/originals/

At 720p the files are about 5 to 9 MB each. Once a file is in place it
appears on `/videos` in its branch lane, with credits and subtitles.
Episodes follow the same layout:
`<id>-<slug>.mp4`, `<id>-<slug>.mp4.json` and optional `<id>-<slug>.srt`.
