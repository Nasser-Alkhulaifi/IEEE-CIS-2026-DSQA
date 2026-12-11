# Method description (v10) — Fuzzy evidence fusion RAG with LLM relevance judgements

Base model: `allenai/Olmo-3.1-32B-Instruct` (fixed by the challenge, bf16, no fine-tuning).
One additional small model is bundled: the text-embedding model
`Snowflake/snowflake-arctic-embed-m-v1.5` (109M parameters, Apache-2.0, fp16, folder
`embed_model/`), used for dense passage retrieval. No external data is used; every other
component is classical IR / computational intelligence code written for this submission.

## 1. Corpus ingestion (once per run, overlapped with model loading)
* All PDFs in `corpus_dir` are parsed with PyMuPDF in ~30 forked worker processes while the
  32B model is being loaded onto the GPU (pypdf is the fallback parser).
* Text is read as layout blocks (paragraphs), de-hyphenated and ligature-normalised.
  Running headers/footers (blocks repeated at the page margins of >=30 % of the pages) and
  page numbers are removed.
* Bibliographies are detected (heading + citation-density heuristic) and excluded from
  retrieval, so that papers which merely *cite* a method do not outrank the paper itself.
* Pages with a table caption get an additional structured (markdown) copy of their tables
  (`page.find_tables`, time-capped), keeping table rows together for numerical questions.
* The title is taken from the page-1 lines set in the largest horizontal font (rotated arXiv
  stamps ignored), complemented by the PDF metadata title. Spans of a line are joined with a
  space only where there is a visible gap, which recovers both small-capitals titles
  (`ZERODIFF: ...`) and PDFs that store every word as a separate span without spaces.
* Passages of ~190 words (max 280) with ~45-word overlap are built on block boundaries;
  passages keep their unit range so that neighbouring passages can later be merged without
  duplicated text.

## 2. Lexical indices
Three sparse BM25 indices (scipy CSC matrices): passages; document heads (title x2 +
first ~250 words, i.e. title/abstract); whole documents. Tokenisation lower-cases, Porter
stems, removes stop words, adds joined forms of hyphenated compounds (`RQ-VAE -> rqvae`)
and normalises isotope notations (`7Be`, `Be-7`, `^7Be` -> `be7`).

## 2b. Dense index
Passages (title + text) are embedded once with the bundled arctic-embed model (fp16, GPU).
The question (with the model's retrieval query prefix) and the LLM's hypothetical passage
are embedded at query time; cosine similarities are robustly normalised (median/max) and
mixed 50/50 with the normalised BM25 score; 16 extra candidates are taken from the dense
ranking alone. If the embedding model cannot be loaded the system falls back to BM25 only.

## 3. Document prior (which document is the question about?)
Combination of: BM25 of the question on heads and whole documents; *name matching* of
distinctive surface forms in the question (mixed case / acronyms / alphanumerics such as
WinStat, ONB-MACF, SimCLR) weighted by their rarity across document heads — capitalised
common words of the question ("Heat Exchanger") are not treated as names when the corpus
uses them in lower case in several documents; fuzzy matching
of quoted titles; *title coverage* (share of a title's content words present in the
question, for unquoted title mentions); and fuzzy matching of the title of the paper the LLM
believes the question refers to (step 4).

## 4. Per-question pipeline (v3)
1. **Title-anchored document identification** (`Corpus.anchor_doc`, no LLM): benchmark questions
   usually name their paper, while the corpus contains near-duplicate distractors (same authors,
   same method family: ZeroDiff vs ZeroDiff++, SimCLR vs BYOL, several "lush spaces" papers).
   A document is *anchored* when (a) (nearly) its whole cleaned title appears in the question, or
   (b) a distinctive name of the question opens its title or is defined in parentheses in it
   ("Mamba: ...", "REVEL framework ...", "... (ONB-MACF): ...") and in at most two titles, or
   (c) a quoted phrase / the LLM's one-line title guess matches its title closely and uniquely.
   Retrieval evidence cannot overrule an anchor (passages of a distractor often score higher).
   Titles are cleaned first: the layout analysis may glue "Abstract"/"1. Introduction" text,
   journal names or template junk to the title. An anchored paper that fits the context is read
   whole, and the LLM passage judgements are skipped (they cannot change the evidence).
2. **Candidate generation** (other questions): union of the best passages by
   `hybrid(BM25, dense) + 0.3·prior` and the best passages inside the three highest-prior
   documents (≈56 candidates); a one-line LLM paper-title guess is used for title matching.
3. **LLM relevance judgements**: `P(Yes)` of the 32B model for every candidate, read from the
   next-token logits of one batched forward pass (pointwise cross-encoder with the base model).
4. **Choquet-integral fusion** of {LLM relevance, lexical/dense score, document prior}.
5. **Context**: a locked paper whole (≤20k tokens) or its best sections; otherwise a
   multi-document evidence set (≤12k tokens) with neighbour expansion and page markers.
6. **Evidence-first answer** (greedy; v6 default `answer_style="quote"`, the answer writing of v2): a brief
   `<analysis>` (about 200 words at most) that first copies verbatim the one to three sentences, table
   entries or values that answer the question (with their document number), resolves conflicting
   values by matching the question's exact conditions, checks the question's premise and does any
   calculation; then a self-contained `<answer>` that opens with a direct one- or two-sentence answer.
   If the answer is cut by the token/time cap it is completed in a second call.
   (v3-v5 used a capped two-stage reasoning/answer variant with special forms for quantity questions
   and for questions challenging a paper; it is still in the code, `answer_style="v3s"`, but is no
   longer used: see Development and validation (v6).)
7. **Program-aided arithmetic check** (`dsqa_arith.py`): every explicit `expression = result`
   in the answer is re-evaluated in Python (units stripped; + − × / ^ √ ln only); a result that
   is wrong at the precision it is written with is replaced, together with its rounded
   repetitions. Power-of-ten ratios (unit conversions) are left untouched. The calculations written
   in the analysis are checked too: when the answer only reports the (wrong) result of a calculation
   done in the analysis, the corrected value replaces it. Results stated before their formula
   ("about 637,000 m³, calculated as 137 m × 111 m × 40.5 m", "about 2.5 % (2.015 / 97.5)") are
   checked as well (v8): products and quotients only, the formula must follow the number in the same
   clause after a cue ("calculated as", "obtained from", an opening parenthesis), and the computed value
   must lie within 25 % of the stated one.
7b. **Key-statement spotlight for explanatory questions** (`dsqa_spot.py`, v10): for questions that ask for an
   explanation the documents state somewhere (why, purpose, reason, mechanism, method, comparison), every
   sentence of the assembled evidence is scored against the question (dense embedding of the bundled
   retriever, 0.65, plus BM25 over the sentences, 0.35) and the six closest sentences are repeated verbatim,
   with their document number, right before the question; the analysis is asked to look at them first and
   to verify them against the excerpts. Value, fact and prediction questions are answered exactly as before.
8. **Refusal retry**: broader retrieval, then a knowledge-based answer (refusals score zero).

## 5. Robustness and time management
* Attention backend: FlashAttention-2 with an on-GPU self-test, automatic fallback to SDPA.
* Prompt-lookup decoding (assisted generation with n-gram candidates copied from the prompt) is
  implemented but off by default in v6 (`DSQA_PLD=0`): it could never be exercised on our own GPUs
  under the conditions of the evaluation machine, and v6 ships only what was tested.
* A time governor keeps the average below ~52 s/question (1 h for 50 questions, 2 h for
  100): if exceeded it drops query expansion, then LLM re-ranking; per-generation
  `max_time` caps; CUDA OOM triggers retries with smaller contexts; any failure falls back
  to the next simpler stage (zero-shot answer at worst), so a string is always returned.

## Files
`main.py` (entry point), `dsqa_pdf.py` (parsing), `dsqa_text.py` (tokenisation),
`dsqa_index.py` (BM25, document prior, Choquet fusion), `dsqa_llm.py` (model wrapper),
`dsqa_pipeline.py` (per-question pipeline), `dsqa_prompts.py` (prompts), `dsqa_arith.py` (arithmetic check), `dsqa_dense.py`
(dense passage index), `embed_model/` (Snowflake arctic-embed-m-v1.5, Apache-2.0).

## Development and validation (v3)
Error analysis of the organiser sample questions (not tuning on them): each change targets a
failure *mechanism* observed there and was checked, in paired blinded comparisons with v2, on 57
local questions: 20 organiser samples whose source documents are public, 19 held-out questions
written before the v3 runs, 18 hard questions; corpus of 176 documents with topical distractors.
Results (v2 -> v3, questions judged correct): organiser samples 15 -> 16 / 20, held-out
16 -> 17 / 19, hard 17 -> 18 / 18 (4 paired wins, 1 loss). On a 278-document corpus with
near-duplicate distractor papers, the title anchor pinned the named paper for every question
that names it, while the previous locking logic gave mixed multi-paper contexts for 6 of 20 such
questions (3 of them led by a look-alike paper). Local time per question -24 % vs v2 (one LLM call less, bounded reasoning, no passage
judgements for anchored papers that fit). Rejected after testing: answer-first single call (lost
calculations and false-premise checks), reading only the single most likely source document
(helped one question, broke two).

## Development and validation (v4)
Three changes, each aimed at a failure mechanism observed on the organiser samples, checked in blind
paired grading against v3 on the same 59 local questions (21 organiser samples, 20 held-out, 18 hard):
* reasoning cap 220 -> 400 tokens (64 % of the v3 analyses were cut before their conclusion);
* the arithmetic check also reads the analysis (a slip made there reached the answer as a bare result;
  offline replay over 795 earlier answers: one correction, no false correction);
* a premise field in the quantity analysis form (v3 answered "the on-line nitrogen trap runs at
  600 C" in 2 of 7 runs of v3 variants; the trap exists only off-line).
Result: 3 questions gained (2 organiser samples, both borderline; 1 held-out unit derivation), none
lost; every other grade unchanged. Local time per question +4 %.
Rejected after testing: program-aided calculation with a Python step (the model rarely wrote it,
and two answers regressed), and a rule preferring the most relevant document when documents
disagree (two organiser-sample regressions, target question not fixed).

## Development and validation (v5)
Calibration: strict blind grading of the 19 organiser samples (an answer counts only if it states the
reference's central claims without contradicting it) gives v2 12.5/19 (66 %), close to v2's public
score (68.1 %), and v4 15/19 (79 %). The public score is domain-balanced accuracy on about 50
questions (all leaderboard scores are multiples of 1/210, consistent with 35 + 15 questions).
Changes in v5, both deterministic and gated (they only act when their condition holds; every other
question gets exactly the same prompt as v4):
* anchoring on a distinctive title phrase: the longest word run shared by the question and a title,
  if it holds a mathematical symbol (LaTeX such as $(\alpha,f)$ is converted to the characters the
  PDF shows) or at least three words found in at most two titles, and no other title shares as long
  a run. Example: "(alpha,f)-Byzantine resilience" now selects the paper named after it;
* anchoring on a method name introduced in exactly one abstract ("This paper presents SimCLR",
  "we propose Krum"); names used as ordinary lower-case words or found in several titles are skipped.
Offline audit on 89 local questions: the two rules change the selected paper for 9 questions, all
to the correct paper, and for no other question. Blind paired grading (v5 vs v4, the 5 changed
questions with references): 1 gained (S23, partial -> correct), none lost.
Rejected after testing: a single-paper instruction asking for every point the authors give (29
questions: answers reworded throughout, net 0: +1 / -1). Not run: an analogous instruction for
multi-document questions (instruction-level changes flipped answers at random in every test).
Also rejected: repeating the paper's three best-ranked passages right before the question (17
single-paper questions: wording closer to the paper, but no grade gained and one answer invented a
data split).

## Development and validation (v6)
v5 scored 63.81 on the public leaderboard against 68.10 for v2. Post-mortem: the v3-v5 answer-writing
changes had been designed from the organiser sample questions and then validated on the same questions
(in-sample; ~20 gradable questions, about +/-10 points of noise). An independent blind re-grading still
ranks v5 first on those samples (16/25 vs 14/25 for v2), i.e. the samples cannot validate prompt features
designed on them. Retrieval was not the cause: on the 20 samples whose source paper is available locally,
the deciding evidence reached the model's context in every version. A lexical coverage measure (share of
the reference's content words present in the answer) is the only local measure that ranks v2 above v5
(0.330 vs 0.307), consistently with the leaderboard. v5 also replaced v2's query expansion by a title-only
guess and enabled prompt-lookup decoding that had never run on our own GPUs.

v6 therefore returns to v2 for everything that the leaderboard validated - the evidence-first answer
writing (identical prompt and generation path) and the full query expansion (title guess, keywords and a
hypothetical answer passage) - and keeps from v3-v5 only mechanisms whose effect can be checked
objectively: document identification ("anchoring" on the paper a question names: title coverage, names
at a title start or in parentheses, names defined in exactly one abstract, distinctive title phrases),
whole-paper reading of an anchored paper, and the arithmetic check, which now also re-evaluates the
calculations written in the evidence-first analysis (replayed on 1,063 archived answers: it changed only
answers whose explicit calculation was wrong, each time correctly). Prompt-lookup decoding is off.

Validation of v6 against v2 (exact code of both, same local hardware; blind grading with shuffled system
labels (organiser samples by an independent grader; v6-vs-v2 differing answers graded blind before
opening the label key), strict binary criteria fixed before any answer was seen; the references
of our own question sets were audited independently against the source text before grading):
* organiser samples (25): v2 14/25, v6 13/25 (answers identical on 7 questions; of the 18 that differ, v6 loses one (ZeroDiff R generator) and wins none);
* 101 new questions written from randomly sampled passages no earlier question used (factual,
  calculation, causal, comparative, false-premise; both domains): answers identical on 45; of the 56 that differ, v6 wins 5 and loses 3
  (one-sided sign test p = 0.36), i.e. no significant difference;
* coverage measure: v2 0.330 / 0.770 / 0.683, v6 0.313 / 0.770 / 0.676 (organiser / new set 1 / new set 2);
* calibration of our own question set: v5 coverage 0.746 and 35/44 on a mechanical key-fact check vs v2 0.770 and 37/44 (our new questions do not rank v5 above v2, consistently with the leaderboard);
* time per question over all 126 questions: v6 133.7 s vs v2 156.1 s locally (4-bit model on 2x RTX 5000),
  i.e. about 1,475 s for 50 questions on the H100 (v2 took 1,723 s).
In short, v6 answers as well as v2 within the precision of our tests (126 paired questions: 5 wins, 4
losses); its additions are mechanisms whose effect is verifiable (correct paper selected, arithmetic
corrected) and a ~15 % shorter run time.
Rejected after this analysis: v5's capped two-stage reasoning answers, the quantity-plan/premise form and
the challenge note (in-sample gains only), the title-only query expansion (unvalidated), prompt-lookup
decoding (untestable on our hardware).

## v8 (final): one deterministic fix on top of v6
v8 is v6 with a single addition to the arithmetic check (method step 7): results that the answer states
before their formula. The forward check needs an explicit `expression = result`, so it missed answers
such as "a volume of approximately 637,000 m³, calculated as length × width × height: 137 m × 111 m ×
40.5 m" (organiser sample 9; the product is 615,883.5 m³). The new check changes nothing else: model,
retrieval, prompts and generation are those of v6, and the check only rewrites a number when the formula
written next to it evaluates to a different value at the precision the number is written with.
Validation by replay on every archived answer of our development runs (1,047 distinct answers from all
versions and question sets; 424 of them also with their written analysis): the new pattern occurs in 35
answers and changes 2, both correctly (organiser sample 9: 637,000 → 615,884 m³, now matching the
reference; one other answer: 4,150 → 4,157 kg for 8.2 m³ × 507 kg/m³). No other answer changes, and the
check runs in under a millisecond even on adversarial input (bounded, backtracking-safe patterns).

## v10 (final): key-statement spotlight for explanatory questions
Failure analysis of v8 showed reading-focus errors on explanatory questions: the sentence that states the
purpose, reason or method was in the evidence, but the answer was written from the general gist of the
excerpts (e.g. organiser sample 20: "At the testing stage, we cannot get real unseen class representations
... Thus, we train another representation generator DRG R"). The spotlight repeats the evidence sentences
closest to the question before it, so the model reads them first; nothing is removed from the evidence.
Applied to every question it also pulled some value/fact answers towards a highlighted statement before the
premise was checked (organiser sample 7: a non-existent on-line trap given a temperature), so v10 uses it
only for explanatory questions (a fixed lexical gate on the question); all other questions are answered
byte-identically to v8.

Validation (answer step re-run on the exact evidence of the evaluated runs; blind grading by independent
graders with shuffled labels and pre-written criteria; decision rules registered before the outputs):
* organiser samples (25): v8 14/25, v10 16/25 (wins: samples 20 and 23; no losses);
* held-out explanatory questions written by us (69 questions in five sets; none used to design the
  spotlight): v10 better on 9, worse on 5, equal on 55 (net +4). On the two sets written in the style of the
  organiser samples (28 questions) +4 with no loss; on the random-passage sets (41 questions) 5 better, 5 worse;
* the exact submission zip reproduces the evaluated answers word for word (7/7 test questions);
* run time unchanged (one extra embedding pass over ~300-800 sentences per explanatory question).
Rejected after testing: two answers per question with the model selecting the better one (chain-of-thought
and log-probability selectors; the selectors chose the correct answer in only 5 of 10 disagreements).

