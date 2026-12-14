# MP2 · Mini-RAG: Ask Your Documents (Sherlock Holmes Corpus)

End-to-end Retrieval-Augmented Generation (RAG) pipeline built in Python using OpenAI (`text-embedding-3-small`, `gpt-4o-mini`) and Qdrant for the **IIT Roorkee Post Graduate Certificate in Agentic & RAG Systems**.

---

## Repository Structure

~~~text
.
├── corpus/                         # 5 Sherlock Holmes story summaries (.txt)
├── data/
│   ├── predefined_questions.jsonl  # 2 supplied golden benchmark questions
│   └── learner_questions.jsonl     # 3 custom multi-difficulty questions
├── mp2_rag.py                      # Complete ingestion, retrieval, generation & CLI pipeline
├── mp2_reflection.md               # 4-section engineering reflection
├── mp2_validation.txt              # Saved validation output (5/5 source-match)
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
└── .gitignore                      # Excludes .env, .venv/, and __pycache__/
~~~

---

## Evaluator Setup & Reproduction Steps

### 1. Clone and Create a Virtual Environment

~~~bash
git clone [https://github.com/gaurav16194-cyber/IIT-Roorkee-MP2-MINI-RAG.git](https://github.com/gaurav16194-cyber/IIT-Roorkee-MP2-MINI-RAG.git)
cd IIT-Roorkee-MP2-MINI-RAG

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
~~~

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and populate your OpenAI and Qdrant credentials:

~~~bash
cp .env.example .env
~~~

Required variables in `.env`:
- `OPENAI_API_KEY` — OpenAI API key (or Vocareum gateway key)
- `OPENAI_BASE_URL` *(optional)* — Set only when using a custom OpenAI-compatible proxy
- `QDRANT_URL` — Qdrant Cloud cluster URL or `http://localhost:6333`
- `QDRANT_API_KEY` — Qdrant Cloud API key (omit for local Docker Qdrant)

### 3. Run the Pipeline

1. **Ingest corpus into Qdrant (loads 5 stories, creates 73 section-aware chunks, embeds & upserts):**
   ~~~bash
   python mp2_rag.py ingest
   ~~~
2. **Run validation against all 5 benchmark questions (`predefined_questions.jsonl` + `learner_questions.jsonl`):**
   ~~~bash
   python mp2_rag.py validate
   ~~~
3. **Interactive Q&A mode:**
   ~~~bash
   python mp2_rag.py ask
   ~~~

---

## Validated 5 Q&A Pairs Summary

All 5 questions achieved **100% source-match (5/5)** against the target corpus files (full output saved in [`mp2_validation.txt`](mp2_validation.txt)):

1. **`q1_red_headed_league_assistant`** (`01_red_headed_league.txt`) — *Who was the assistant working at Jabez Wilson's pawnshop, and what was his real identity?*
   - **Grounded Answer Summary:** Jabez Wilson's assistant was **Vincent Spaulding**, who was actually **John Clay**, a notorious London criminal using the pawnshop cellar to tunnel into the nearby bank vault.
2. **`q2_speckled_band_murder_weapon`** (`02_speckled_band.txt`) — *What killed Julia Stoner at Stoke Moran, and how was the method discovered?*
   - **Grounded Answer Summary:** Julia Stoner was killed by a deadly **Indian swamp adder** sent through a dummy ventilator from Dr. Grimesby Roylott's adjoining room; Holmes discovered the method by inspecting the ventilator, bell-rope, and clamped bed during his night vigil.
3. **`q3_blue_carbuncle_discovery`** (`03_blue_carbuncle.txt`) — *Who discovered the Blue Carbuncle inside the Christmas goose, and from whom was the gemstone originally stolen?*
   - **Grounded Answer Summary:** **Peterson** (the commissionaire) and his wife found the Blue Carbuncle inside the bird's crop after Henry Baker dropped the goose; the gem had been stolen from the **Countess of Morcar** at the **Hotel Cosmopolitan**.
4. **`q4_engineers_thumb_press`** (`04_engineers_thumb.txt`) — *What cover story did Colonel Lysander Stark give Victor Hatherley for needing a hydraulic press repaired, and what illegal operation was the press actually used for?*
   - **Grounded Answer Summary:** Stark claimed the press compressed **fuller's earth** into bricks, whereas it was actually used to stamp **counterfeit half-crowns** from an alloy of nickel and tin.
5. **`q5_scandal_in_bohemia_escape`** (`05_scandal_in_bohemia.txt`) — *How did Irene Adler recognize Sherlock Holmes during his investigation, and how did she escape with the photograph before Holmes and the King returned to Briony Lodge?*
   - **Grounded Answer Summary:** Adler saw through Holmes's **clergyman** disguise after the fire alarm ruse, married **Godfrey Norton** at St Monica's Church, and fled via the **5:15 train from Charing Cross** with the photograph, leaving a letter and solo portrait behind.