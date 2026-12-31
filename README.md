# AI Prompt Writer

A desktop app for Windows that writes, improves and organises prompts for image and video models. Use the AI you already
have: a local model, a cloud provider with your own key, or the free route.

![AI Prompt Assistant: everything you need to create with AI](docs/screenshots/banner.png)

> **This repository holds the source of the prompt-writer edition.** The banner shows the release version, AI Prompt
> Assistant, which does more. Some tabs (Studio, Song Storyboard, Video Storyboard and PromptFill, and Chat's Agent mode)
> are in this edition only as a note. See [what is only in the release version](#only-in-the-release-version).

## What it does

![The prompt writer in the Chat tab](docs/screenshots/chat.png)

- **Chat.** Turn an idea into a finished prompt, with one model or several side by side. Attach pictures or a video and
  get a prompt that describes them.
- **System prompts.** A small basic set comes with the app, for writing, improving and describing images and videos. Add
  your own, or build one with the System Prompt Builder.
- **Director and Co-Creator.** Choose style, camera, light and mood from lists, or answer a few questions and refine the
  idea step by step.
- **Prompts.** Browse and search a collection of 1,526 image prompts, keep favourites and send a prompt to Chat.
- **SVG Studio.** Describe an icon or a scene and get a still or animated SVG, with export to PNG, GIF and video.
- **Bulk Analysis.** Describe every picture in a folder, and save each prompt as a text file beside its picture.
- **Two designs and many themes**, light and dark, with full keyboard control.

| | |
| --- | --- |
| ![Home](docs/screenshots/home.png) | ![The system prompt browser](docs/screenshots/prompts.png) |
| ![SVG Studio](docs/screenshots/svg-studio.png) | |

*The answers in these pictures are samples.*

## Only in the release version

The release version is the full app, **AI Prompt Assistant**. It has everything above, and the features below. Their code is
not in this repository. Download it from [Releases](https://github.com/rorsaeed/ai-prompt-assistant-pro/releases/latest):
version 1.6.0 or later. Versions 1.0 to 1.5 there are the earlier program.

### Agent mode in Chat

Say what you want and the agent does the steps: it searches the prompt libraries, writes a prompt from a guide for your
model, compares models, and makes images and videos. You choose whether it asks before every generation or only before paid
ones. It can also read web pages and run code, both off until you switch them on.

![An agent conversation with a generated picture and a video prompt](docs/screenshots/release/agent.png)

### Studio for images and videos

Make images and videos in one place, with one history. Use reference pictures, start and end frames, and turn an image into
a video with one press.

![The Studio with a generated picture and the model's settings](docs/screenshots/release/studio.png)

A model library lists every model once, with all the ways to run it: online providers, WanGP, ComfyUI, or the app's own
**Built-in AI · Images & Video**, which runs on your computer. It can also find models and LoRAs on Civitai.

![The model library with a model's page open](docs/screenshots/release/models.png)

### Song Storyboard

Plan a music video from a song: its parts and lyrics, a picture and a clip for each scene, and the final video under the
song. A Director can interview you and prepare it with you.

| | |
| --- | --- |
| ![The preview of a song's storyboard](docs/screenshots/release/song-storyboard.png) | ![A scene with its picture and its clip](docs/screenshots/release/song-scene.png) |

### Video Storyboard

Take a video apart into its shots, describe each one, and export the storyboard as a sheet.

![A storyboard sheet made from a video](docs/screenshots/release/video-storyboard.png)

### PromptFill

Prompt templates with banks of ready values to fill them in. Adapted from
[Prompt Fill](https://github.com/TanShilongMario/PromptFill) by [TanShilongMario](https://github.com/TanShilongMario).

![A PromptFill template with its values](docs/screenshots/release/promptfill.png)

### And more

- **A setup page** that looks at your computer and suggests the local models that suit it.
- **More prompt libraries**, such as Nano Banana Pro, GPT Image 2, Seedance and Grok Imagine, with a search by meaning.
- **Hundreds of system prompts**, many written for one image or video model.
- **Your AI subscriptions.** Codex CLI, Claude Code, Antigravity and six more command-line tools can answer with no API key.
- **Dictation and transcripts** with Whisper, on your computer.
- **Automatic updates.**

![The setup page with its suggested models](docs/screenshots/release/setup.png)

*The answers, pictures and videos in these screenshots are samples.*

## Models this edition can use

| | |
| --- | --- |
| On your computer | Built-in AI (llama.cpp, set up by the app), Ollama, LM Studio, KoboldCpp, Unsloth Studio, OmniRoute |
| With your API key | Google Gemini, Vertex AI, OpenAI, Anthropic, Mistral, OpenRouter, Groq, Together, SwiftRouter, NVIDIA, MiniMax |
| Without a key | Free (Pollinations) |
| Anything else | Any OpenAI-compatible address, added as a custom provider |

## Run it from the source

You need Windows 10 or 11 (64-bit) and [Node.js](https://nodejs.org) 22.12 or newer.

```powershell
git clone https://github.com/rorsaeed/ai-prompt-assistant-pro.git
cd ai-prompt-assistant-pro
npm ci
npm run dev
```

To make a program you can start without Node:

```powershell
npm run package   # dist/win-unpacked/ai-prompt-writer.exe
npm run dist      # an installer in dist/
```

## Your data

- Everything is kept on your computer, in `Documents\ai_prompt_writer`.
- **API keys are stored as plain text** in `data\config.json` in that folder. They stay in the app's main process and are
  sent only to the provider they belong to. Do not share that file.
- What you send goes to the provider you chose, and nowhere else. The app has no accounts, no analytics and no update
  check.
- The Prompts tab and Home load the pictures of the prompt collection from GitHub. Built-in AI
  downloads its engine from GitHub and its models from Hugging Face, and video analysis downloads FFmpeg, when you use them.

## Working on the code

Electron, React 19 and TypeScript. `src/main` does everything that touches files, keys, the database or the network;
`src/renderer` is the interface; `src/preload` is the only bridge between them, and `src/shared` is what both know.

```powershell
npm run verify     # types, lint, tests and build
npm run test:e2e   # the real app, in windows kept off the screen (run `npm run build` first)
```

No test uses a real provider or your data.

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE). You may use, change and share this software for **any noncommercial purpose**,
such as in a free app. Selling it, or using it in a paid product or for commercial work, is not allowed. Whoever gets a
copy from you must also get the licence and its `Required Notice` line.

Libraries, the prompt collection and downloaded programs belong to their authors: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Versions 1.0 to 1.5 of this repository were a different program, written in Flutter and published under the MIT licence.
That licence still applies to them.
