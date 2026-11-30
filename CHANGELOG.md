# Changelog

## Unreleased — public preview preparation

- Document local transcription, optional Notion synchronization and network requirements accurately.
- Add project licensing, direct dependency notices, contribution and security guidance.
- Restrict the default UI listener to loopback and make browser-cookie use opt-in.
- Recognize transcripts already saved to Notion page bodies when identifying pending rows.
- Add regression tests for pending-row detection and UTF-16 chunking.

Release gate: run automated tests, install on a clean Apple Silicon Mac, test public-media transcription, check Notion synchronization on a disposable database, and confirm re-running without force does not append duplicate transcripts. This is not yet a verified stable release.
