# MP2 Reflection

## What worked
Combining paragraph-boundary chunking (`TARGET_CHUNK_SIZE = 500`, `CHUNK_OVERLAP = 80`) with heuristic section-header detection produced 73 well-scoped chunks across the 5 stories (13–18 chunks per file) while preserving exact `` metadata on every Qdrant point. Passing those formatted source headers into `gpt-4o-mini` at `temperature=0.0` yielded deterministic answers and a **5/5 (100%) source-match rate** across both `predefined_questions.jsonl` (2/2) and `learner_questions.jsonl` (3/3), with end-to-end latencies between 2.7s and 4.5s per query.

## What didn't work
While source-level retrieval hit 5/5, fact-level completeness dropped on multi-hop questions whose clues were split across non-adjacent sections of a story. For example, `q1_red_headed_league_assistant` matched 2/5 expected facts because the alias (*Vincent Spaulding*) and the real identity (*John Clay* and his trouser-knee clue) live in separate sections (*The Vacancy in the Red-Headed League* vs. *The Identity of the Assistant*). Similarly, `q5_scandal_in_bohemia_escape` matched 2/6 facts because `k=3` retrieved the escape scene (*Irene Adler Wins*) but missed earlier chunks detailing Holmes's groom disguise and St Monica's wedding. Additionally, exact substring matching in `validate_against` penalized valid paraphrases.

## What I'd change
With another 5 hours, I would:
1. Increase retrieval depth to `k=5` or add the W9 hybrid retrieval (BM25 + dense RRF) with a cross-encoder reranker over top-10 candidates so multi-hop questions gather evidence across distant sections without crowding the context window.
2. Add an interactive `ask` test log demonstrating explicit abstention on an out-of-corpus question (e.g., asking about *The Hound of the Baskervilles*, which is not in the 5-story corpus) to verify zero pretraining leakage.
3. Upgrade the validation harness to include an LLM-as-a-Judge faithfulness/completeness check alongside substring matching.

## One surprise
I was surprised by how well `text-embedding-3-small` separated all 5 Sherlock Holmes stories using dense-only cosine similarity—retrieving the exact right story on all 5 queries despite overlapping characters (Holmes and Watson appear in every file) and Victorian narrative prose. On the engineering side, I was surprised by how much environment plumbing mattered compared to the core RAG logic: Windows PowerShell execution policies, non-portable `.venv` launcher paths, UTF-8 console redirection encoding (`cp1252` vs. `UTF-8`), and configuring `OPENAI_BASE_URL` for the Vocareum API gateway took careful debugging before the clean 250-line RAG pipeline could run end-to-end.