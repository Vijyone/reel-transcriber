# Reel Transcriber

Local video transcription and optional Notion synchronization for Apple Silicon Macs. Built for creators, researchers and editors who want to organize video references without sending audio to a paid transcription API.

## Features

- Transcribe with MLX Whisper on your Mac, or reuse available captions.
- Fetch supported video metadata, including available likes, views and comments.
- Process individual URLs, or discover videos from supported YouTube channels.
- Optionally save metadata and full transcripts to Notion.
- No paid transcription API required.

Transcription runs locally; downloading videos, retrieving metadata or captions, first-time model downloads and Notion synchronization require internet access. Notion requires its own integration token. Availability and metrics vary by platform, permissions and extractor support. Only process media you are authorized to access and use.

## Install

Requires macOS with Apple Silicon, Python 3.12 and FFmpeg. Intel Macs are not supported by this MLX backend.

```sh
brew install python@3.12 ffmpeg git
git clone https://github.com/Vijyone/reel-transcriber.git
cd reel-transcriber
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

Open http://localhost:8501. The first Whisper run downloads the chosen model; turbo is approximately 1.5 GB. Later inference uses the local model cache. Select browser cookies only if necessary and authorized; cookies are sensitive credentials.

## Workflows

**Try a few links:** paste video URLs and view available metadata and transcripts in the local UI.

**From Notion:** create an internal Notion integration, connect it to a database, and enter its token in the sidebar. Paste the database URL. The database needs a URL property named `Reference`; optional properties are `Likes`, `Views`, `Comments` (Number) and `Caption ` (Rich text, trailing space intentional).

Transcripts are saved as paragraphs inside each Notion page, not in the old Transcript column. Existing transcripts in that column are still recognized. The default pending filter checks both locations. Force mode may append a second transcript; use it deliberately.

**Pull from a creator:** discover videos from a supported YouTube channel or playlist. Instagram profile enumeration is not supported in this UI.

## CLI

For Notion CLI use, copy `.env.example` to `.env` and configure your own token and database ID or URL. Do not share or commit that file.

```sh
python reel_agent.py --limit 5
python reel_agent.py --title "expensive"
python reel_agent.py --force
python reel_agent.py --dry-run
```

Dry-run still fetches media and runs transcription, but does not write to Notion. The CLI requires a connected database.

## Troubleshooting

- If MLX installation fails, check that you are running native Apple Silicon Python 3.12.
- If a video is unavailable, verify the link and your access rights. Some sites change extraction behavior or restrict automated access.
- If Notion rejects access, confirm the integration has been connected to the database and has the necessary read/write permissions.
- If pending-row detection is slow on large databases, note that checking page bodies requires additional Notion API requests.
- If a transcript upload fails partway through, inspect the page before retrying; the pending detector is not a transactional completeness check.

## Project status and contributing

This project is a public preview; full Apple Silicon and live integration validation is required before a stable release. Bug reports, reproducible examples and contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md).

Licensed under [MIT](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for dependency and model licensing.
