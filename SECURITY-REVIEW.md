# Security review

Static security review of this codebase, recorded so the findings travel
with the code. This repository is a whitelabelled snapshot import of
`yassinsolim/caldera` at commit `114303af8ceccdba4e19a3aef2f7f223953c5d0f`
(an AMD ROCm/HIP port of Basalt). Line references below were re-verified
against the tree in this repository.

## Scope and method

- Date: 2026-12-28.
- Static review only: source was read, nothing was built or executed, no
  model packs were downloaded.
- Coverage: 2,655 files in the upstream tree, including 8 GitHub workflows
  and 1 composite action, the Python serving layer (`serve/`), conversion
  tools (`tools/`), install/build scripts, dependency manifests, and
  committed blobs.
- Categories checked: backdoors, telemetry/phone-home, credential handling
  and theft, shell execution paths, network fetch and SSRF guards, server
  bind/auth defaults, CI workflow triggers and secret access, committed
  binaries/submodules/LFS, dependency pinning and typosquats, unsafe
  deserialization in the Python layer, and instructions embedded in docs
  aimed at AI agents.

## Verdict

No backdoor, telemetry/phone-home, credential theft, committed binaries,
submodules, LFS objects, or real secrets were found. The code is safe to
import and run with the operational cautions below. Two medium findings
(the operator shell hook and optional auth) are configuration risks, not
vulnerabilities, as long as the defaults are respected.

## Findings

### High — upstream CI workflows (fixed by deletion in this import)

The upstream tree shipped 8 GitHub workflows. Two triggered on
`pull_request_target`, several referenced repository secrets
(`LLM_API_KEY`, `BASALT_REVIEW_APP_PRIVATE_KEY`), some used write-capable
`GITHUB_TOKEN` permissions, and CI had a `schedule:` trigger. Third-party
actions were SHA-pinned, which is good practice, but none of that automation
belongs in this repository. The entire `.github/` directory was deleted in
the import; this repository has no workflows. If CI is added later, it
should be written fresh: read-only token by default, no
`pull_request_target` with secrets, pinned actions.

### Medium — operator config shell hook (`before_load`)

`serve/service.py:502` runs a `before_load` command taken from the operator
configuration:

```python
subprocess.run(cmd, shell=isinstance(cmd, str), timeout=120, stdin=subprocess.DEVNULL)
```

This is not reachable from network input, but anyone who can edit the
server config can execute arbitrary shell commands as the server user.
Treat the config file as code: do not expose config editing through any
remote interface, and do not put anything in `before_load` you did not
write yourself.

### Medium — authentication is optional

Defaults are sane, but the API key is opt-in:

- Default bind is loopback (`serve/config.py:677-678`).
- `--api-key` defaults to empty (`serve/config.py:704-707`); an explicitly
  empty key is rejected (`serve/server.py:581-584`).
- The server warns when bound beyond loopback without a key
  (`serve/server.py:643-644`).
- Without a key, a Host-header check provides DNS-rebinding protection
  (`serve/handler.py:382-395`).

Risk: binding `0.0.0.0` without `--api-key` exposes an unauthenticated
inference API to the local network. Keep it on loopback, or set a key
before binding beyond it.

### Low — subprocess use

Subprocess calls in the serving layer are list-form (engine binary at
`serve/engine/process.py:432`, ffmpeg at `serve/engine/vision.py:57`,
`nvidia-smi` at `serve/engine/vision.py:946`). No `shell=True` on network
data, and no `eval`/`exec`/`pickle` in `serve/`, `tools/`, or `scripts/`
(the `before_load` hook above is the one deliberate exception).

### Low — outbound network

No analytics or phone-home endpoints. The "telemetry" in the tree is local
GPU/RAM sampling (`serve/router.py:483-491`). Outbound fetches are
user-supplied image/document URLs behind SSRF guards with tests
(`serve/engine/image_source.py:521-525`, including blocking cloud-metadata
addresses), and a SHA-256-verified model-file fetch in the conversion
tools (`tools/convert/mtp_fetch.py:107-110`).

### Low — dependencies and install scripts

`requirements.txt` is fully pinned with no typosquat-looking names. CMake
performs no `FetchContent`/`file(DOWNLOAD)` at configure time. The Windows
install script only *suggests* a `irm ... | iex` command in a message
(`scripts/install.ps1:112`); it does not run it. Review any such command
yourself before running it manually.

### Agent-directed documentation (removed)

The upstream `AGENTS.md` contained instructions aimed at AI coding agents.
It was treated as untrusted content, not followed, and deleted in the
import.

## Licence note

MIT, with `LICENSE` and `THIRD_PARTY_LICENSES` retained byte-identical to
upstream. Model packs are not distributed in this repository; pack
licences apply to the packs themselves.

## Limits of this review

This is a static read, not a line-by-line audit of the C++/HIP kernels, and
the native model-pack parser was not fuzzed. A malicious `.caldera`/`.basalt`
pack is the main untested surface. Operational rules that follow from that:

- Only load model packs from sources you trust; verify published hashes.
- Keep the server on loopback, or set `--api-key` before exposing it.
- Treat the server config (especially `before_load`) as code.
- Re-review on upstream syncs: this review covers the imported snapshot,
  not future upstream changes.
