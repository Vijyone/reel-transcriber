# Contributing

Reel Transcriber welcomes bug reports, reproducible examples, documentation and code improvements. Please open an issue before substantial changes so the approach can be discussed.

## Development

Follow the README setup instructions. Use Python 3.12 and Apple Silicon for full transcription testing. Run:

```sh
python -m compileall -q app.py reel_agent.py
python -m unittest discover -s tests -v
```

Use a disposable Notion database and media you have permission to process when checking integrations. Never commit credentials, browser cookies, private media or client transcripts. In issues, redact tokens, private links and personal information.

Keep changes focused, explain behavior and include a regression test where feasible. Contributions are under the repository's MIT license; submit only material you have the right to license.

## Useful first contributions

- Reproduce and document installation on supported Apple Silicon systems.
- Improve caption parsing with synthetic test fixtures.
- Improve error messages when platforms or Notion reject a request.
- Improve accessibility, keyboard navigation and setup documentation.

See GitHub Issues for current work.
