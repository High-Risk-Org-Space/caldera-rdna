# caldera-rdna

A local LLM inference engine and OpenAI-compatible server for AMD Radeon
GPUs, built on native ROCm/HIP kernels. It runs large mixture-of-experts
models from pre-packed model files, with experts placed across VRAM and
system RAM when they do not fit on the card alone — for example, a 35B
MoE model with 3B active parameters on a 16 GB card.

## Supported hardware

- RDNA 4 (`gfx1201`, `gfx1200`) — e.g. RX 9070 XT, RX 9060 XT (16 GB)
- RDNA 3.5 (`gfx1151`, `gfx1150`) — Strix Halo / Radeon 890M class
- RDNA 3 (`gfx1100`–`gfx1103`) — RX 7900 / 7800 / 7600 series
- RDNA 2 (`gfx1030`–`gfx1032`) — RX 6900 / 6800 / 6700 / 6600 series

Linux (ROCm 6.3+ / 7.x) and Windows (AMD HIP SDK) are supported.

## Models

The engine loads pre-packed model files (`.caldera` / `.basalt`
container). Model packs are **not** included in this repository; obtain
them from their respective publishers and check each pack's own licence
before use. Supported model families include Qwen4-35B-A3B,
Qwen3.8-Flash-Next, Gemma-4 (26B-A4B and 12B), Qwen3.8-27B and
Inkling-2-Mini; see `docs/` for per-model notes and memory requirements.
Some packs need substantial system RAM in addition to VRAM (for example,
the 122B Flash-Next pack needs roughly 36 GB of RAM alongside a 16 GB
card).

Performance figures in `docs/` are upstream-reported measurements on the
hardware named there; they have not been independently reproduced in
this repository.

## Build

Linux (ROCm 6.3+ / 7.x), auto-detecting the local GPU target:

```bash
./scripts/install.sh
```

Or with a CMake workflow preset (`hip-rdna4`, `hip-rdna35`, `hip-rdna3`,
`hip-rdna2`, `hip-all-rdna`):

```bash
cmake --workflow --preset hip-rdna4
```

Windows: build with the AMD HIP SDK via CMake/Ninja and
`-DBASALT_BACKEND=HIP -DBASALT_HIP_ARCHES=<your gfx target>`. See
`docs/building.md` and `docs/platforms.md` for details. The build
fetches nothing from the network.

## Serve

```bash
./build/bin/basalt serve models/<pack>.caldera --port 8080
```

Then open `http://127.0.0.1:8080` for the built-in web chat UI, or use
the OpenAI-compatible API. See `docs/running.md` and
`docs/configuration/` for options.

## Security notes

- The server binds to loopback by default. The API key (`--api-key`) is
  optional; **set one before binding beyond loopback** (e.g.
  `--host 0.0.0.0`), otherwise anyone who can reach the port can use
  the model and read server state.
- The server configuration supports a `before_load` command hook that
  runs with shell access. Treat the config file as trusted code: anyone
  who can edit it can execute commands as the server user. Do not expose
  config editing to untrusted users.
- Model packs are untrusted input like any other file format; only load
  packs from sources you trust, and verify checksums where published.

## Provenance and licence

This repository is a snapshot import of the upstream Caldera project
(github.com/yassinsolim/caldera, commit
`114303af8ceccdba4e19a3aef2f7f223953c5d0f`), itself a port of the
Basalt inference engine to AMD ROCm/HIP. Surface branding has been
neutralised and upstream CI workflows removed; internal naming
(including the `basalt` binary and `.basalt` pack format) is retained
for compatibility.

The code is MIT licensed. See `LICENSE` for the main licence and
`THIRD_PARTY_LICENSES` for the full list of bundled third-party
components and their notices (MIT and Apache-2.0). Model packs are
separate works under their own licences and are not covered by this
repository's licence.
