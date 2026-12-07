# Client setup

Point clients at the **inference engine** on `8084`, not at a model server. Then
the model picker lists everything the machine can run, and choosing one starts
it. Port `8083` stays directly reachable for `inference run` and your own
benchmarks.

The dashboard's **Clients** tab lists the addresses clients can use, each with
a ready-to-paste VS Code model list for every live model, and the
`modelCapabilityOverrides` setting that goes with it. The addresses come from `client_endpoints` in `config.json` - a list of
`label`, `base_url` and `note`; without it the tab offers this machine's own
`http://<host>:8084/v1`.

On the machine running the engine that is `http://127.0.0.1:8084/v1`. From
anywhere else, set `bind` (see [Configuration](configuration.md#configuration)) and use the
machine's address.

| Setting | Value |
|---|---|
| **Protocol** | OpenAI API compatible |
| **Base URL** | `http://<host>:8084/v1` — the engine |
| **Model ID** | the alias (`qwen3.8`, `kat-coder2.5`, …), for every backend. The engine rewrites it for engines that expect something else, so HF repo ids never appear in client config. `GET /v1/models` lists them, which is how most pickers fill themselves. |
| **API Key** | `none` |

One key for the whole system, and `none` really is the value. llama-server and
mlx_lm.server ignore the field entirely; MTPLX genuinely checks it, because it
requires a non-empty key on a non-localhost bind, and is started with this exact
string. The engine passes whatever the client sent straight through — if the two
disagree you get the 401, rather than a silent success against a key you didn't
think you were using — and fills one in only when the client sent nothing at all.

Set a real key with `api_key` in `config.json`, `INFERENCE_API_KEY`, or
`--api-key` on `inference engine` (and on `inference run`, for a server you
start by hand). The engine then **checks it on every request** except
`/health` and the dashboard page itself: clients send
`Authorization: Bearer <key>` (Anthropic-API clients can send `x-api-key`), and
anything else gets a 401. The dashboard asks for the key the first time it
needs it and keeps it in that browser. MTPLX is started with the same key, so
going direct to `8083` needs it too.

## Open WebUI

1. In **Settings > Connections**, add an OpenAI-compatible connection
2. Base URL `http://<host>:<port>/v1`, API key `none`
3. The model appears by its alias

## Cline (VS Code)

1. Provider: **OpenAI Compatible**
2. Base URL `http://<host>:<port>/v1`, API key `none`
3. Model ID: the alias (or full HF repo id for MLX models)

For `muse-glimmer`, add `Reasoning strength: high` to Cline's custom instructions
— that's the only way to set its reasoning level.

## opencode

Edit `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Local server",
      "options": { "baseURL": "http://127.0.0.1:8084/v1" },
      "models": {
        "qwen3.8": { "name": "Qwen 3.8 27B" },
        "kat-coder2.5": { "name": "KAT-Coder V2.5 (35B-A3B)" },
        "muse-glimmer": { "name": "Muse Glimmer 30B" },
        "FakeRockert543/gemma-4-31b-it-MLX-8bit": { "name": "Gemma 4 31B" }
      }
    }
  },
  "model": "local/qwen3.8"
}
```

## VS Code (custom model endpoint)

Current VS Code keeps custom model providers in `chatLanguageModels.json`, a
file in your user folder next to `settings.json` (`%APPDATA%\Code\User` on
Windows, `~/Library/Application Support/Code/User` on a Mac). The file is a
JSON array with one entry per provider. Add this entry, or add the models to
one you already have. Older VS Code read the same array from the
`github.copilot.chat.customModels` setting in `settings.json`.

```json
[
  {
    "name": "http://127.0.0.1:8084/v1",
    "vendor": "customendpoint",
    "apiKey": "none",
    "apiType": "chat-completions",
    "models": [
      {
        "id": "kat-coder2.5",
        "name": "kat-coder2.5",
        "url": "http://127.0.0.1:8084/v1/chat/completions",
        "toolCalling": true,
        "vision": false,
        "thinking": true,
        "maxInputTokens": 250000,
        "maxOutputTokens": 16000
      }
    ]
  }
]
```

- `apiType` is always `chat-completions` — none of the engines speak the OpenAI
  Responses API. MTPLX does serve Anthropic Messages at `/v1/messages`, but VS
  Code's custom-endpoint support doesn't use it.
- `apiKey` must be `"none"` for `qwen3.8` — MTPLX checks it, and an empty
  string is rejected. The other engines ignore the field, so `"none"` is safe
  everywhere and no client needs a per-model key. If you entered the key
  through VS Code's UI, the file holds a reference such as
  `"${input:chat.lm.secret.…}"` instead. Leave that as it is.
- `toolCalling: true` is required for agent mode.
- `vision: true` works for `qwen3.8` and `muse-glimmer`; the rest are text-only.
- `thinking: true` for every model that reasons: all the live ones. It does
  not turn reasoning on. Without it VS Code sends a model's earlier reasoning
  back only as `cot_summary`, the format Copilot uses with GitHub's own
  models, and no chat template reads that field. With it VS Code also sends
  `reasoning_content` ([microsoft/vscode#318809](https://github.com/microsoft/vscode/pull/318809)).
  Without its reasoning in the history, every earlier turn reaches the model as
  an empty `<think></think>`. Qwen4 learns from that to stop thinking
  altogether: at high effort the chance it skips is 0.04 on the first turn and
  0.92 after four empty ones.
- `thinking: true` also makes VS Code drop `temperature`, which the engine
  strips anyway, and adds no reasoning controls of its own. Whether a turn
  reasons is still the engine's decision. Don't set `supportsReasoningEffort`:
  VS Code would then choose the effort, and the engine leaves a request alone
  when the client has chosen.
- `maxInputTokens` should sit a bit under the server's `-c` context (262K here);
  250000 leaves headroom for VS Code's bookkeeping.

On Chat Completions, VS Code replays reasoning only for the rounds since your
latest message. To keep it across your messages too, which is how Qwen 3.8 and
Qwen4 are trained to work, add `github.copilot.chat.modelCapabilityOverrides`.
This is an ordinary setting, so it goes in `settings.json`, not in
`chatLanguageModels.json`. It has one entry per reasoning model, keyed by the
model `id`:

```json
{
  "qwen3.8": { "thinkingInHistory": true },
  "qwen4-moe": { "thinkingInHistory": true }
}
```

The Clients tab builds both blocks from the live models.
