<div align="center">

<img src="assets/ultron-banner.png" alt="Open Ultron: a red neural-sphere logo next to the word ULTRON" width="820">

# Open Ultron

### Your own voice AI assistant, running on your PC, for $0.

Say **"Ultron"**. Ask anything. Get a spoken answer in under a second.<br>
Free cloud models when they're faster, a local model when you're offline, and your data stays on your machine.

[![Stars](https://img.shields.io/github/stars/thiruking/ultron-voice?style=social)](https://github.com/thiruking/ultron-voice/stargazers)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](pyproject.toml)
[![Local-first](https://img.shields.io/badge/local--first-127.0.0.1%20only-red)](#privacy-and-security)
[![Built on OpenJarvis](https://img.shields.io/badge/built%20on-OpenJarvis%20(Stanford)-8c1515)](https://github.com/open-jarvis/OpenJarvis)

[Quick start](#1-install) · [Free API keys](#3-free-nvidia-nemotron-api-key) · [Local LLM](#2-local-llm-ollama) · [Privacy](#privacy-and-security) · [Credits](#credits-openjarvis) · [Support](#support-ultron)

<img src="assets/ultron-demo.gif" alt="The Ultron orb listening for its wake word, hearing a question, thinking, then speaking the answer" width="640">

</div>

> **Standing on the shoulders of giants.** Open Ultron is built on **[OpenJarvis](https://github.com/open-jarvis/OpenJarvis)**, the local-first personal AI framework by **Jon Saad-Falcon, Avanika Narayan and the team at Stanford's [Hazy Research](https://hazyresearch.stanford.edu/) and [Scaling Intelligence Lab](https://scalingintelligence.stanford.edu/)** ([paper](https://arxiv.org/abs/2605.17172) · [project site](https://openjarvis.stanford.edu/)). All of the agent, memory, skills and eval machinery is theirs. Ultron adds the voice assistant on top. Please go star **[their repo](https://github.com/open-jarvis/OpenJarvis)** too. Full credits [below](#credits-openjarvis).

---

## See it run

[![Ultron answering a spoken question on a Windows desktop](assets/ultron-demo-poster.png)](assets/ultron-demo.mp4)

46 seconds, recorded on the laptop that runs it: the window that opens is opened
by Ultron's own desktop tool, and the numbers in the answers (time, RAM, weather)
came back from the real machine and the real weather service. Sound on.

## What this build changes

This repo is my working build of Open Ultron (see [Credit](#credit) below) on a
Windows 11 laptop. Everything runs on the local machine, with a free Gemini key
as the cloud brain. The parts I reworked, and why:

| Problem | Cause | Fix in this build |
|---|---|---|
| Wake word almost never fired | Windows had the **microphone capture level at 28%**; every burst reached Whisper at ≈ -49 dBFS and came back as *"All right."*, *"Playtone"*, *"Trunk"* | `Ears.fix_mic_level()` sets the default capture endpoint to 100%, off mute, at every boot (`src/ultron/tools/mic_level.ps1`) |
| Ultron answered itself | Its own TTS echoed off the speakers and was transcribed as a fresh command (*"Wake up"*) | Mic frames are dropped while the voice plays and for 0.8 s after (`ECHO_TAIL`), instead of a loudness comparison a loud answer could pass |
| Silence produced sentences | Whisper hallucinates on keyboard clicks and fan noise | `no_speech_prob` gate on the wake clip, plus a tiny.en → base.en second pass on the first 2.4 s |
| The wake word went deaf for hours | An idle HUD tab kept claiming the mic through `/v1/jarvis/events` | The desktop ear owns the wake word and never yields; the HUD only claims while its tab is visible |
| Reddit-grade latency | Reasoning was routed through OmniRoute and older Gemini models with `reasoning_effort` | Direct call to Google's OpenAI-compatible endpoint, `reasoning_effort` removed, instant local intents widened |

Measured on this machine (`/v1/jarvis/reply/stream`, 15 queries):

| Path | Latency |
|---|---|
| Instant intents (time, battery, RAM/CPU, weather, identity) | **0.02 – 0.2 s** |
| Cloud model, first token | **1.4 s** avg (was 5.6 s) |
| Wake word detected | **0.55 s** after speech starts |
| Speech end → spoken reply | **2.1 – 2.7 s** |
| "Ultron, open YouTube" through the ego browser | **1.6 s** |

The persona also has a configurable name: set `JARVIS_USER` in
`~/.openjarvis/cloud-keys.env` and Ultron uses it instead of the neutral default.

---

## Why Ultron?

Most "personal" assistants send every word you say to someone else's server and charge you monthly for it. Ultron flips that:

| | Typical cloud assistant | **Open Ultron** |
|---|---|---|
| Cost | Subscription | **Free** (NVIDIA + OpenRouter free tiers, or 100% local) |
| Wake word + speech-to-text | In the cloud | **On your CPU, offline** |
| Works offline | No | **Yes**, falls back to Ollama automatically |
| Screen reading | Uploads screenshots | **Local vision model**, screenshots never leave |
| Your name / identity | Sent to the model | **Kept on your PC**, swapped in after the reply |
| Risky actions (send email, shutdown) | Often just happen | **Held until you say "yes"** |
| Open source | No | **Apache 2.0** |

## Features

- 🎙️ **Hands-free voice.** Offline "Ultron" wake word + faster-whisper speech-to-text, a deep metallic voice (Edge neural TTS, or fully offline SAPI).
- 🔴 **Floating orb + holographic HUD.** An always-on-top neural orb on your desktop, and a full-screen sci-fi HUD with live transcript at `/jarvis`.
- ⚡ **Sub-second replies.** Instant local path for time, volume, media, brightness, lock and app launching (~0.1 s, no model call). Cloud replies stream sentence by sentence.
- 🆓 **Free cloud brain.** NVIDIA Nemotron + OpenRouter `:free` models through [OmniRoute](https://github.com/cheaper-inference/OmniRoute), with automatic fallback between them.
- 🏠 **Local fallback.** Any [Ollama](https://ollama.com) model (default `qwen3.5:2b`, runs on a 4 GB GPU).
- 🧰 **Real tools.** Weather, web search, reminders + morning brief, Google Calendar, Gmail (read + draft), memory, files, clipboard, media keys, open/close apps, browser automation, "what's on my screen".
- 📱 **Telegram bot.** Text or voice notes in, voice replies out, locked to your own chat.
- 🛡️ **Safety built in.** Secret/OTP/card redaction before anything reaches a model, approval gates on side effects, an action log, CSRF + DNS-rebinding protection.
- 🧪 **The whole OpenJarvis framework.** Agents, skills, presets, memory backends, evals and the learning loop are all still here via the `jarvis` CLI.

---

## How it fits together

```
 you ──voice──▶ orb / HUD ──▶ Ultron server (127.0.0.1:8000)
                                   │
                                   ├──▶ OmniRoute (127.0.0.1:20128) ──▶ NVIDIA Nemotron (free)
                                   │                                 └─▶ OpenRouter :free models
                                   └──▶ Ollama (127.0.0.1:11434) ── local fallback + vision
```

Everything listens on `127.0.0.1` only. Nothing is reachable from your network.

---

## Requirements

| | |
|---|---|
| OS | Windows 10/11 for the desktop orb and PC control. The server, CLI and HUD also run on macOS/Linux. |
| Python | 3.11 – 3.13 |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Python package manager |
| [Node.js](https://nodejs.org) 22+ | HUD frontend + OmniRoute |
| [Ollama](https://ollama.com/download) | Local models (optional but recommended) |
| [Rust](https://rustup.rs) | Only for the native extension (`--group desktop-native`) |
| A microphone | For voice |

---

## 1. Install

```bash
git clone https://github.com/thiruking/ultron-voice.git
cd ultron-voice
uv sync --extra desktop --extra voice --extra browser --group desktop-native
cd frontend && npm install && cd ..
```

Drop `--group desktop-native` if you do not have Rust installed; everything still works, a little slower.

---

## 2. Local LLM (Ollama)

1. Install Ollama from [ollama.com/download](https://ollama.com/download) and start it.
2. Pull the default fallback model (≈2 GB, runs on 4 GB VRAM or CPU):

   ```bash
   ollama pull qwen3.5:2b
   ```

3. Check it answers:

   ```bash
   ollama run qwen3.5:2b "Say hi in five words"
   ```

Want a different local model? Pull it and set `OMNIROUTE_LOCAL_FALLBACK=<model>` (step 5). The same model is used for "what's on my screen" unless you set `JARVIS_VISION_MODEL`.

**Fully offline?** Skip steps 3–4. Ultron answers from Ollama whenever OmniRoute is unreachable. Expect slower replies (≈2–3 s to first word on a mid-range GPU vs. under 1 s on the cloud).

---

## 3. Free NVIDIA Nemotron API key

NVIDIA hosts Nemotron models for free (rate-limited) on its developer API.

1. Go to **[build.nvidia.com](https://build.nvidia.com)** and sign in or create a free NVIDIA Developer account.
2. Search for **Nemotron** and open a model page.
3. Click **Get API Key** (sometimes shown as *Generate API Key*) and copy the key. It starts with `nvapi-`.
4. Keep it somewhere safe. You will paste it into OmniRoute in the next step, and optionally into `cloud-keys.env`.

**Optional second provider: OpenRouter.** Sign in at [openrouter.ai](https://openrouter.ai), open **Keys** → **Create Key** (starts with `sk-or-`). Models whose name ends in `:free` cost nothing. Having two providers means one being rate-limited does not stop Ultron.

> Free tiers change. If a model disappears, pick another free one in OmniRoute; no code changes needed.

---

## 4. OmniRoute (free model router)

OmniRoute is a local OpenAI-compatible gateway. Ultron sends every chat to it, and it tries your free models in order, falling back automatically.

1. Install and start it:

   ```bash
   npm install -g omniroute
   omniroute --no-open
   ```

   On Windows, set `OMNIROUTE_SERVER_HOST=127.0.0.1` first so it only listens locally (the desktop app does this for you).

2. Open the dashboard at **http://127.0.0.1:20128**.
3. Under providers, add **NVIDIA** with your `nvapi-…` key, and **OpenRouter** with your `sk-or-…` key if you have one.
4. Create a **combo** named exactly **`jarvis-free`** and add models in this order:
   1. an NVIDIA Nemotron model (fast "lightning"/"nano" variants first, bigger ones second)
   2. one or two OpenRouter `:free` models
5. Keep client API-key auth **off** for local use. Ultron calls OmniRoute from the same machine without a key.

> **Keep OmniRoute's storage key stable.** OmniRoute encrypts saved provider keys. Put a fixed `STORAGE_ENCRYPTION_KEY` in `~/.omniroute/.env` (any long random string, e.g. `openssl rand -hex 32`). Without it, your saved keys become unreadable after a restart.

Using a different combo name? Set `OMNIROUTE_MODELS=<name>`.

---

## 5. Your keys file

Create `~/.openjarvis/cloud-keys.env` (on Windows: `C:\Users\<you>\.openjarvis\cloud-keys.env`). The desktop app loads it at start and never logs the values. It lives outside the repo, so it can never be committed.

```ini
# Required for the cloud brain (also stored in OmniRoute)
NVIDIA_API_KEY=nvapi-xxxxxxxx
OPENROUTER_API_KEY=sk-or-xxxxxxxx

# Optional: your name. Swapped in on THIS PC only, never sent to a cloud model.
JARVIS_CREATOR=YourName

# Optional: Telegram bot (get a token from @BotFather)
TELEGRAM_BOT_TOKEN=

# Optional: Gmail read + draft (use a Google "App password", not your real password)
GMAIL_ADDRESS=
GMAIL_APP_PASSWORD=

# Optional: Google Calendar secret iCal URL (Calendar settings → "Secret address in iCal format")
GOOGLE_CALENDAR_ICS=

# Optional tuning
JARVIS_HOME_CITY=
OMNIROUTE_LOCAL_FALLBACK=qwen3.5:2b
```

Then set the model in `~/.openjarvis/config.toml`:

```toml
[intelligence]
default_model = "jarvis-free"
```

---

## 6. Run it

**Windows (desktop app with the orb):**

```powershell
.venv\Scripts\pythonw.exe -m ultron.jarvis_desktop --open
```

or double-click **`Start Jarvis.cmd`**. This starts OmniRoute and the Ultron server hidden, shows the tray icon and floating orb, and opens the HUD. Right-click the orb or tray icon for options (mute mic, private offline voice, quit).

**Any OS (server + HUD in the browser):**

```bash
uv run jarvis gui
```

Then open **http://localhost:5173/jarvis**.

**Talk to it:** say **"Ultron"**, then your question. Or click the core in the HUD.

> Only one listener runs at a time. While the HUD's mic is on, the floating orb pauses itself so you are not answered twice. Turn the HUD mic off (or close it) and the orb resumes within ~8 seconds.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Orb doesn't react to "Ultron" | A HUD tab is listening (see the note above), or the wrong mic is picked. Check `~/.openjarvis/desktop.log` for `Listening on …` and `Wake check:` lines. |
| "Network error" opening the HUD | Vite listens on `localhost` (IPv6 on some PCs). Use `http://localhost:5173`, not `127.0.0.1`. |
| Empty replies from Nemotron | Leave `OMNIROUTE_REASONING` unset (default `none`). Reasoning mode spends the whole reply on hidden thinking. |
| Provider keys "expired" after restart | Set a fixed `STORAGE_ENCRYPTION_KEY` in `~/.omniroute/.env` and re-enter the keys once. |
| Slow first local reply | Normal: the model loads into memory once (10–20 s), then stays warm. |
| `jarvis gui` won't start after an update | Close any open `jarvis chat` window (it locks `jarvis.exe`) and run `uv sync` again. |

Logs: `~/.openjarvis/desktop.log` (orb) and `~/.openjarvis/server.log` (server).

---

## Privacy and security

- **Local by default.** Telemetry, leaderboard uploads and update pings from upstream are disabled. The only data that leaves your PC is the chat you send to the cloud model, and you can go fully local.
- **Secrets are redacted** (API keys, OTPs, card numbers) from tool results before anything reaches a cloud model.
- **Your name stays local.** The creator name is inserted on your PC after the reply comes back.
- **Side effects need your "yes".** Sending email, power actions, moving files and similar are held until you confirm.
- **Localhost only,** with Origin + Host checks on every Ultron route (CSRF and DNS-rebinding protection).
- Screen reading uses a **local** vision model; screenshots never leave the machine.

Full write-up: [SECURITY-ASSESSMENT.md](SECURITY-ASSESSMENT.md). Found a vulnerability? Please open a private security advisory on GitHub instead of a public issue.

---

## The framework underneath

Everything from OpenJarvis is still available through the `jarvis` CLI:

```bash
uv run jarvis                     # chat in the terminal
uv run jarvis init --preset deep-research --force
uv run jarvis ask "Summarize this repo"
uv run jarvis doctor              # check your setup
```

Presets (`morning-digest-*`, `deep-research`, `code-assistant`, `scheduled-monitor`, `chat-simple`), skills, memory, agents and evals are documented in [`docs/`](docs/).

## Contributing

```bash
uv sync --extra dev
uv run pytest tests/ -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Good first contributions: new wake-word variants, more instant commands, macOS/Linux support for the desktop orb, translations, new voices.

## Roadmap

- [ ] One-click Windows installer
- [ ] macOS + Linux desktop orb
- [ ] Custom wake words from the settings drawer
- [ ] Ultron logo and artwork (the image assets still carry upstream branding)
- [ ] More free providers in the default OmniRoute combo

## FAQ

**Is it really free?** Yes. NVIDIA and OpenRouter both offer free, rate-limited tiers, and Ollama is free and fully local. You never need a credit card to run Ultron.

**Does it need a GPU?** No. Speech-to-text runs on the CPU. A 4 GB GPU makes the local fallback model faster; without one, Ollama runs on the CPU.

**Is my voice sent to the cloud?** No. The wake word and speech-to-text run locally. Only the text of your question goes to the cloud model, and only if you configured one.

**Why "Ultron" and not "Jarvis"?** Same idea, villain-red aesthetic. Internal module names (`openjarvis`, `/v1/jarvis/*`) are kept so upstream updates still merge cleanly.

---

<div align="center">

**If Ultron is useful to you, a ⭐ helps other people find it.**

[![Star History](https://api.star-history.com/svg?repos=thiruking/ultron-voice&type=Date)](https://star-history.com/#thiruking/ultron-voice&Date)

</div>

---

## Support the upstream project

Ultron is free and always will be. The original author keeps a tip jar (USDT on
Ethereum, ERC-20) at
[codeWithNitish01/OpenUltron](https://github.com/codeWithNitish01/OpenUltron#support-ultron)
— the credit for this software is his, not mine.

---

## Credit

This build is a fork of **[Open Ultron](https://github.com/codeWithNitish01/OpenUltron)** by **Nitish ([@codeWithNitish01](https://github.com/codeWithNitish01))** — the desktop orb, wake word, HUD, OmniRoute engine and assistant tools are his work, and the changes here are mine on top of it. Apache 2.0 requires that notice, and it is also just true.

## Credits: OpenJarvis

Open Ultron would not exist without **[OpenJarvis](https://github.com/open-jarvis/OpenJarvis)**, created and owned by the **[open-jarvis](https://github.com/open-jarvis)** organization and developed at Stanford's **[Hazy Research](https://hazyresearch.stanford.edu/)** and **[Scaling Intelligence Lab](https://scalingintelligence.stanford.edu/)** ([Stanford SAIL](https://ai.stanford.edu/)), as part of the [Intelligence Per Watt](https://www.intelligence-per-watt.ai/) research initiative.

**OpenJarvis authors:** Jon Saad-Falcon, Avanika Narayan, Robby Manihani, Tanvir Bhathal, Herumb Shandilya, Hakki Orhun Akengin, Gabriel Bo, Andrew Park, Matthew Hart, Caia Costello, Chuan Li, Christopher Ré and Azalia Mirhoseini.

**What comes from OpenJarvis:** the framework itself: the engine layer (Ollama, vLLM, cloud engines), agents, tools and registries, memory and storage backends, skills, connectors, channels, presets, the eval suite, the learning loop, the Rust security crates, the CLI and the base web/desktop UI.

**What Open Ultron adds:** the voice assistant layer: desktop orb and tray app, offline "Ultron" wake word, the holographic HUD, the OmniRoute free-model engine with local fallback, the assistant brain and its tools (PC, browser, desktop control, reminders, calendar, Gmail, screen reading), the Ultron voice, Telegram voice notes, secret redaction for assistant tool output, and telemetry removal.

Open Ultron is a derivative work used under the [Apache License 2.0](LICENSE); the original copyright notice is kept and attribution is in [NOTICE](NOTICE). Project site: [openjarvis.stanford.edu](https://openjarvis.stanford.edu/). If you use the framework in research, please cite the original paper:

```bibtex
@misc{saadfalcon2026openjarvispersonalaipersonal,
      title={OpenJarvis: Personal AI, On Personal Devices},
      author={Jon Saad-Falcon and Avanika Narayan and Robby Manihani and Tanvir Bhathal and Herumb Shandilya and Hakki Orhun Akengin and Gabriel Bo and Andrew Park and Matthew Hart and Caia Costello and Chuan Li and Christopher Ré and Azalia Mirhoseini},
      year={2026},
      eprint={2605.17172},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.17172},
}
```

Ultron is an independent project and is not affiliated with or endorsed by the OpenJarvis authors, NVIDIA, OpenRouter or OmniRoute.

## License

[Apache 2.0](LICENSE)
