# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch and the latest tagged release.

## Reporting a Vulnerability

Do not open a public GitHub issue for security vulnerabilities.

Report vulnerabilities privately using GitHub Security Advisories on this repository, with:

- A description of the vulnerability and its potential impact.
- Minimal steps or a proof of concept to reproduce the issue.
- Your OS, ROCm or AMD HIP SDK version, and affected component (`caldera` engine, `serve/`, or `.caldera`/`.basalt` loader).

You will receive an acknowledgment as soon as possible, and we will coordinate disclosure once a fix is ready.

## Official Model Pack Policy

Model packs are separate works published by third parties; verify pack checksums and licences from their publishers before use.

- Treat `.caldera` / `.basalt` files, config JSONs, and custom GGUF/tokenizer assets from untrusted third parties with caution.
- Verify section SHA-256 hashes (see [docs/model-file.md](docs/model-file.md)) and run `serve/` behind appropriate network and `--api-key` controls when exposing the server beyond `127.0.0.1`.
