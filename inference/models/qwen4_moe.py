"""Qwen4-35B-A3B - MoE, 3B active. The first Qwen4, released 2026-12-03.

The Qwen3.6-35B-A3B slot, one generation on: 35B total with 3B active, plus a
20B n-gram embedding table (the "engram") and a 2B MTP head. Attention is a
hybrid of linear and sparse layers, so the KV cache is far smaller than
Qwen3.6's at the same context, and the native window is 1M tokens.

Engine:  llama-server (llama.cpp) - the GGUF architecture is `qwen4exp`
         Needs llama.cpp 1.1.1 or later - see MIN_LLAMA_BUILD below.
Weights: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
Card:    https://huggingface.co/Qwen/Qwen4-35B-A3B
"""

from ..machine import Machine, Options, Unsupported
from ..specs import LlamaServerSpec

ALIAS = "qwen4-moe"
FAMILY = "qwen"
SUMMARY = "MoE 35B/3B active - Qwen4, hybrid attention, 1M native context"

HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"

# llama.cpp 1.1.1 (build 12977) is the first release that knows the `qwen4`
# pre-tokenizer the GGUF declares. 1.1.0 knows the architecture but not that,
# and the server exits with "unknown pre-tokenizer type: 'qwen4'".
MIN_LLAMA_BUILD = 12977

# ------------------------------------------------------------
# Quant per machine.
#
# Every quant is bigger than its Qwen3.6 equivalent by the engram, which is
# roughly a third of a 4-bit file and ships as the last part of each split.
# Unsloth's own launch line keeps it on SSD (`--lazy-mode on -ot
# per_layer_token_embd=CPU`) for small machines; on these Macs it stays in
# unified memory with the rest, which is the faster path.
#
# The cache is the reason this fits where the sizes say it shouldn't: with
# hybrid linear/sparse attention the KV cost per token is a fraction of
# Qwen3.6's, so the M4 Max carries Q8_K_XL and a 256K window together.
# Measured on the M4 Max over the fastapi-auth scenario (contexts to 42K):
# 51-62GB peak, ~56 tok/s decode, against ~35 for qwen3.8 on MTPLX.
#
# Each quant is a split in its own folder; name the first part and the pull
# fetches the rest.
# ------------------------------------------------------------
MACHINES = {
    "m4": dict(
        hf_file="UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",  # 62.3GB
        ctx=262144,
        predict=32768,
        parallel=1,
    ),
    "m1": dict(
        hf_file="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",  # 36.2GB
        ctx=65536,
        predict=16384,
        parallel=2,
    ),
    # Unsloth runs IQ4_XS on 24GB only by leaving the engram on SSD, which this
    # launcher doesn't do.
    "m2": None,
    "unknown": dict(
        hf_file="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",  # 32.0GB
        ctx=16384,
        predict=8192,
        parallel=1,
    ),
}

# The model card's two profiles, unchanged from Qwen3.6/3.8.
SAMPLING_THINKING = dict(
    temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0
)
SAMPLING_INSTRUCT = dict(
    temp=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repeat_penalty=1.0
)

# ------------------------------------------------------------
# Thinking - off by default, like the rest of the qwen family on llama.cpp.
#
# Qwen4 replaces enable_thinking with reasoning_effort: xhigh, high, low or
# off, defaulting to high. The template takes `off` and closes the think block
# itself, so off is a real setting here (unlike Qwen3.8's GGUF, where low was
# the floor). The template rejects any other level, including medium.
#
# --thinking turns it on at low; --reasoning-effort picks another level.
# Reasoning is preserved across turns (llama-server's default).
#
# Replaying the four VS Code loop points behind qwen3.8's reasoning on demand
# (inference/reasoning.py) with reasoning off, 6 tries at each of 1, 2 and 4
# copies of the repeated call in context:
#
#   copies in context:            1        2        4
#   qwen4-moe, off - repeated   5/24    19/24    24/24
#   qwen3.8,   off - repeated  18/24      -      24/24
#
# It holds out better at one copy - by varying the arguments of the same call,
# never by changing approach - and is as stuck as qwen3.8 from two.
#
# Those replays cannot test reasoning. Every earlier assistant turn in them has
# no reasoning, the template renders each as an empty <think></think>, and this
# model learns from that to skip thinking: P(</think> as the first token) at
# high effort is 0.04 on VS Code's first turn, 0.48 after one empty turn, 0.92
# after four. Asked for low, high or xhigh per request on those histories, it
# reasoned in none of 81 replies. Live sessions had the same gap: VS Code sends
# earlier reasoning back as cot_summary, which no template reads, unless the
# model is configured with `thinking: true` - see docs/clients.md.
#
# With reasoning restored to the last 10 turns of the same histories - the
# model's own, synthesized, with the original calls kept - it reasons on every
# request asked to, and loops much less:
#
#   copies in context:              1        2        4
#   off, empty history - repeated  5/24    19/24    24/24
#   off, reasoning in history      3/24    13/24    17/24
#   low, reasoning in history      1/24     8/24    11/24
#
# Reasoning mostly made it try something else or stop and answer, rather than
# vary the same call. It costs: a median 2,275 output tokens and ~48s a turn at
# low, against ~200 and ~5s off. It helps, but it doesn't end a loop the way
# low reasoning did for qwen3.8 (0/24 at four copies), so the loop collapser
# still matters.
# ------------------------------------------------------------
THINKING_DEFAULT = False
REASONING_EFFORT_ON = "low"
EFFORTS = ("xhigh", "high", "low")
# The CLI offers MTPLX's medium too; Qwen4 has no medium, so it goes up a level.
EFFORT_ALIASES = {"medium": "high"}

# ------------------------------------------------------------
# Multi-token prediction (opt-in, `--spec`).
#
# Every Unsloth quant has the MTP head built in, so unlike kat-coder there is no
# second repo: the same file, plus the flags. Unsloth measured ~1.3x decode on
# an M5 Max at n-max 2 (acceptance ~0.68), and found 3 and 4 slower. Off until
# it's measured on an M4 Max, the way kat-coder's was.
# ------------------------------------------------------------
SPEC_DEFAULT = False
MTP_DRAFT_N_MAX = 2

# The model takes images, but the projector isn't pulled or passed when the
# GGUF loads from the local cache, so it runs text-only here for now.
VISION = False

# Produces reasoning, whether or not it is on by default - so the Clients tab
# tells VS Code `thinking: true`, and the client sends earlier reasoning back
# as reasoning_content. See docs/clients.md.
REASONS = True


def spec(machine: Machine, opts: Options) -> LlamaServerSpec:
    cfg = MACHINES.get(machine.key)
    if cfg is None:
        raise Unsupported(
            f"qwen4-moe is too large for {machine.chip} ({machine.ram_gb}GB)."
        )

    effort = getattr(opts, "reasoning_effort", None)
    effort = EFFORT_ALIASES.get(effort, effort)
    thinking = THINKING_DEFAULT if opts.thinking is None else opts.thinking
    if effort and opts.thinking is not False:
        thinking = True
    if thinking:
        effort = effort if effort in EFFORTS else REASONING_EFFORT_ON
    use_mtp = SPEC_DEFAULT if opts.spec_decode is None else opts.spec_decode

    sampling = SAMPLING_THINKING if thinking else SAMPLING_INSTRUCT
    # llama-server's own switches, not --chat-template-kwargs: the server
    # always passes enable_thinking to the template, defaulting to true, and
    # the template raises on enable_thinking=true with reasoning_effort=off.
    # --reasoning off sends false, which the template reads as effort off.
    # Reasoning is preserved across turns by default (--reasoning-preserve).
    reasoning_args = (["--reasoning", "on", "--reasoning-effort", effort]
                      if thinking else ["--reasoning", "off"])

    spec_args: list[str] = []
    notes = [
        ("Reasoning", f"on, effort={effort} (preserved across turns)"
         if thinking else "off"),
    ]
    if use_mtp:
        spec_args = [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(MTP_DRAFT_N_MAX),
        ]
        notes.append(("Speculative", f"MTP (built in), n-max={MTP_DRAFT_N_MAX}"))
    else:
        notes.append(("Speculative", "off (--spec enables MTP)"))

    return LlamaServerSpec(
        alias=ALIAS,
        hf_repo=HF_REPO,
        hf_file=cfg["hf_file"],
        ctx=opts.ctx or cfg["ctx"],
        predict=cfg["predict"],
        parallel=cfg["parallel"],
        vision=VISION,
        extra_args=reasoning_args,
        spec_args=spec_args,
        notes=notes,
        **sampling,
    )
