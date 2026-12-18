# Experimental Clef-2 text scoring

Opt-in for a single CUDA GPU and the q4_lite geometry. The normal server
and default builds do not enable this endpoint. From the repository root
on a GB10 with CUDA 13, Ninja and Python with regex installed, run

```sh
cmake -G Ninja -S engine -B build-clef -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_CLEF2=ON
cmake --build build-clef --target strata -j 4
python3 terminal/serve/clef2.py --engine build-clef/strata --hf "$HF" \
  --pack "$PACK" --trunk "$TRUNK" --ple "$PLE" --profile "$PROFILE"
```

Use matching Clef-2 artifacts. HF contains joint_head.safetensors and
model-00032-of-00033.safetensors (original BF16 lm_head.weight). PACK
is the converted 40-layer native pack, TRUNK its dense/expert GGUF with
the tokenizer, PLE the GGUF with the PLE table, PROFILE the expert ordering.
The head loads lazily on the first request.

```sh
curl http://127.0.0.1:18112/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model":"clef-2-strata","state":"The lamp is on.","questions":{"lit":{"type":"noul","instructions":"Is the lamp on?"}}}'
```

The standalone loopback server is serial and unauthenticated. It accepts
text, choice/noul/score, up to 64 KiB JSON, 2048 total tokens, 64 fields
and 1024 options total. The clef-2 alias uses the Sparkles Workers confidence
formula. Treat results as predictions only. A fatal engine error requires
restarting the process.

The pipe command is `CLEF <schema> <ids>` with two comma-separated integer
lists. The first contains the logit count, field count, then each field's
type (0 noul, 1 choice, 2 score), half-open instruction span, option count
and half-open option spans. The reply after RESUME is `CLEF <rows> <logits...>`.
Each request starts from zero. The final HC read uses the current chunk's
GPU scratch and writes to a contiguous device buffer. Only logits return
to the host from the head. The joint kernels and JSON reader are adapted
from [Sparkles](https://github.com/liuzl/Sparkles/tree/5b25d30339075021c69b19622004e14f2537e0c3/src)
under the adjacent MIT license.

## Profiling

Set `STRATA_CLEF_PROFILE=1` to emit one CLEF_PROFILE line per successful
request on stderr. The counters contain no prompts, token IDs or scores.
The first request includes lazy startup in init_ms and head_ms. The read
interval includes expert lending and refill, with the synchronous final
HC callbacks subtracted and reported as hc_ms. stage_ms is host time
staging experts inside that interval, including waits and DMA submission.
It can overlap GPU work. file_mb counts logical expert reads and
storage_mb covers process storage reads during prefill, including PLE
(-1 if unavailable). head_mib counts explicit allocations excluding the
CUDA context and cuBLAS. For the detailed GPU timeline use
`STRATA_PREFILL_TIMING=1` separately.

The standalone server accepts `--expert-cache N` (default 1536). For the
40-layer Q4_K pack, 5120 slots use about 8.44 GiB for cached experts
alone. Check free memory and the budget for other services first. Omit
the option to restore the baseline.
