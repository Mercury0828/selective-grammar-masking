# What Selective Grammar Masking Leaves for Reasoning — code, data and run records

Code, prompts, grammars, data slices, per-problem outputs and the records of every run for the article
"What Selective Grammar Masking Leaves for Reasoning: A Charged Budget and a Calibrated Certificate"
by Jiachen Shen (University of Houston) and Hui Zhong (Miami University).

## Layout

| path | content |
|---|---|
| `experiments/run_*.py`, `experiments/e3_stress.py` | decoding experiments; the prompts and grammars are defined in these files |
| `experiments/analysis_tpcA.py`, `experiments/analysis_tpcA_new.py`, `experiments/analyze_p1.py` | statistics computed from the run outputs (CPU only) |
| `experiments/make_fig_p1_cl.py`, `experiments/make_fig_track_cl.py` | Figures 3 and 4, drawn from `runs/` (need a LaTeX installation with pdflatex and TikZ) |
| `figures/fig1_two_runs.tex`, `experiments/fig1_numbers.py` | Figure 1 (TikZ source) and the script that prints its texts and numbers from `runs/` |
| `figures/fig2_trace.tex` | Figure 2, a hand-constructed illustrative trace (TikZ source; no run behind it) |
| `experiments/run_sql_float16_legacy.py` | the version of `run_sql.py` that ran J-0333 (gate statistics on float16 logits) |
| `experiments/dump_gsm8k.py`, `experiments/gsm8k_qa.json`, `experiments/gsm8k_prompts.json` | the GSM8K training-split slices used by the experiments |
| `sims/` | the enumerable model and the toy coverage check |
| `cos_kit.py`, `experiments/cosio.py` | heartbeat, checkpoint and resume helpers of the job runner |
| `runs/<job>/[<shard>/]run.json` | the record of one run: command, model revision, environment, hardware, start and end time |
| `runs/<job>/[<shard>/]out/` | the files the run wrote, unchanged |
| `runs/INDEX.md` | every run with its name, final state and number of shards |

## Running

Python 3.11 with the versions in `requirements.txt` (torch 2.6.0, transformers 5.15.0, xgrammar 0.2.3). Every model is
loaded from the Hugging Face Hub at the revision given in the run record. Decoding runs use one GPU; the GPU of each run
is in its record.

Every run was executed by a job runner that sets `COS_ARRAY_INDEX` to the shard index of an array job; the command in
`run.json` is the command that ran. Without the job runner the scripts run directly: set `COS_ARRAY_INDEX` yourself,
and the outputs go to `./out_local` and the checkpoints to `./ckpt_local`. The analysis scripts read the outputs of
earlier runs from `runs/<job>/<shard>/out/`.

Run each job or shard with its own output and checkpoint directories, for example
`COS_ARRAY_INDEX=3 COS_OUT=out_local/J-0325/3 COS_CKPT=ckpt_local/J-0325/3 python <command of runs/J-0325/3/run.json>`;
a shared checkpoint directory makes the next run stop with a signature mismatch. The analysis of J-0591 reads its
inputs with `--inputs runs` (`python experiments/analysis_tpcA.py --part existing --inputs runs --out analysis_tpcA_existing.json`).
Seven of the sizing runs (`quick-*`) used Python 3.12; every reported run used Python 3.11, as its record shows.

The GSM8K test problems are fetched by `experiments/run_p1.py --data gsm8k_test` from the original release
(`openai/grade-school-math` at commit `b0bb162a`) and checked against their git blob hash. The training-split slices
were written by `experiments/dump_gsm8k.py` from the Hugging Face dataset `openai/gsm8k` (this script also needs the
`datasets` package); every run records the sha256 of the slice it read (`data_sha256`).

Details that the code fixes and the article states in its appendices:
- The expression set of the budget family holds every token made only of the digits, the characters `+-*/=.,()$%`,
  the space and the newline (`EXPR_CHARS` in `experiments/run_p1.py`).
- The switch-rule experiment (`experiments/run_e4.py`, J-0334) reports as its masked fraction the number of answer
  digits divided by the number of reasoning steps and answer digits; the step that ends the answer is not counted.
- The text-to-SQL generator (`make_data` in `experiments/run_sql.py`, seed 0) draws each of the 60 pairs
  independently, so pairs repeat; the family that selects all columns has a single question.

Per-problem outputs: the switch rules (J-0334), JSON extraction (J-0336, J-0337), the certificate's stress run (J-0332)
and its per-region comparison (J-0335) save the aggregates the article reports; every other decoding run saves one
record per problem (a result for each problem; decoded texts where listed below). The decoded texts of the budget family are saved by J-0486 (repaired expression set
and the controls) and J-1648 (first expression set, every reasoning step masked); J-0325 and J-0326 save per-problem
counts.

Medians of an even number of values: `analyze_p1.py` reports the upper of the two middle values (139, the median
free chain of the problems that F160 solves) and `analysis_tpcA_new.py` the lower one (the median free lengths 1,163
with thinking on and 259 with thinking off).

## Runs

| jobs | what they compute |
|---|---|
| J-0321 | enumerable model (iterated S5 word problem) and the toy coverage check |
| J-0325 | budget family on 150 GSM8K training problems, Qwen2.5-7B-Instruct |
| J-1648 | first expression set, every reasoning step masked (R0), with decoded texts |
| J-0326 | repaired expression set, same problems and model |
| J-0485 | test-split replication on 150 GSM8K test problems |
| J-0486, J-0611 | control arms: a non-arithmetic token set, two fillers, an arithmetic-looking schedule, and a filler with letter tokens |
| J-0487 | budget family with a horizon of 256 reasoning steps |
| J-0512 | second model, Llama-3.1-8B-Instruct, test problems |
| J-1539 | sampled replication of the main contrast: temperature 0.7, seeds 1–5, test problems |
| J-0327, J-0328 | answer-only masking and the other policies with 160 and 512 free steps, Qwen2.5-7B-Instruct |
| J-0329, J-1523 | the same on Phi-3-mini-4k-instruct, with the tokenizer's end token and with the model's end set |
| J-0330, J-0488, J-0707 | reasoning model Qwen3-8B with and without thinking mode, and the grid of caps on free steps |
| J-0331, J-0332 | calibrated certificate and its stress test |
| J-1642 | text-to-SQL outputs, gate statistics in float32 (the reported run) |
| J-0333 | first text-to-SQL run, gate statistics in float16 (the entropy is not a number, so the entropy gate never masks); code `experiments/run_sql_float16_legacy.py` |
| J-0336, J-0337 | JSON outputs |
| J-0334, J-0335 | switch signals for answer-only masking (alignment mass against entropy) and the per-region decomposition |
| J-0490, J-0708, J-1343, J-1367 | first versions and pilots of the tracking task |
| J-1368 | tracking task, Qwen2.5-14B-Instruct, arrow format |
| J-1524 | tracking task, number of charged slots |
| J-1533, J-1582 | alignment gate on the scratch grammar of the tracking task: threshold calibration and the full run |
| J-0534 … J-1628 (`analysis-*`) | statistics of the runs above; each record lists the runs it reads |
| `quick-*` | sizing and smoke tests of the code; no reported number comes from them |

J-0481 and J-0491 ended with an error; J-0591 is the repeat of J-0491.

## Licence

The code is released under the MIT licence (`LICENSE`). The GSM8K problems come from the GSM8K release (MIT licence,
copied in `licenses/GSM8K_LICENSE`). The text-to-SQL and JSON-extraction data are generated by the seeded generators in
`experiments/run_sql.py` and `experiments/run_json.py` and are released under the MIT licence with the code.
Model outputs are subject to the licence of the model that produced them.
