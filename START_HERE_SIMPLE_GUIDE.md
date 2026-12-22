# START HERE — Simple Step-by-Step Guide (Explained Like You're 5)

This file explains **two things** in plain, simple English:
1. **What I already built for you** (in short).
2. **What YOU and your 2 teammates must do next** to get full marks (100/100) based on your CSE425 / EEE474 project PDF.

---

## Part 1: Why Do I Need a Whole Folder Instead of Just the Colab File?

Think of the **Colab notebook (`.ipynb`)** like a **recipe book**, and the **folder (`Face-Liveness-Detection/`)** like the **kitchen box** where everything lives safely.

Here is why you need the folder:
1. **Your professor's PDF requires it (5 marks + report checks):**
   Your GitHub repository MUST contain:
   - `README.md` (with the command that reprints your test table)
   - `src/` (the Python code for training & testing)
   - `results/metrics.json` (your exact test scores)
   - `CONTRIBUTIONS.md` (one row per group member)
   - `report/report.pdf` (your final 8–12 page paper)
   - **Git commits from all 3 students**
2. **Colab forgets everything when it closes:**
   When Colab disconnects, temporary files vanish. Putting the folder inside **Google Drive** keeps your trained model (`best_model.pth`), charts (`.png`), and results (`metrics.json`) safe forever.
3. **Good news:** Even if you upload **only** `Face_Liveness_WMCA.ipynb` into Google Colab, it will **automatically create** the folder structure and `src/` code files inside your Google Drive for you! Uploading the whole folder just gives you `README.md`, `CONTRIBUTIONS.md`, and `requirements.txt` ready to go for GitHub too.

---

## Part 2: What I Already Built for You (Short Summary)

| Step | What I Built | File |
|---|---|---|
| 1. Setup & settings | Central config, random seed (reproducibility), GPU/CPU auto-check, WMCA category names | `src/config.py` |
| 2. Data loader | Folder/HDF5 inspector, official `grandtest` protocol loader, blocks identity leakage between train/val/test, lazy frame loading, face cropper, train-only augmentation | `src/dataset.py` |
| 3. The Brain (CNN) | Exact 3-layer CNN from your PDF (`16 → 32 → 64` filters, `3×3`, ReLU, MaxPool, Flatten, Sigmoid), **36,129 trainable parameters**, trained from scratch | `src/model.py` |
| 4. Math / Scores | Exact ISO/IEC 30107-3 formulas: `BPCER`, `APCER`, `ACER`, `APCER3D`, 3D-mask rejection rate, plus separate scores for print, replay, rigid mask, flexible mask, paper mask, fake head, glasses | `src/metrics.py` |
| 5. Training loop | Trains on `train` only, checks `val` after every epoch, picks best threshold τ* by lowest `val ACER`, early stopping (patience 10), saves & freezes best model | `src/train.py` |
| 6. Testing & charts | Scores `test` **once** at frozen τ*, makes all 8 plots, saves up to 4 rejected real faces & 4 accepted 3D masks, writes `results/metrics.json`, reprints table via CLI | `src/evaluate.py` |
| 7. Colab Notebook | All 17 required sections neatly organized, ready to open in Google Colab (zero fake numbers inside!) | `Face_Liveness_WMCA.ipynb` |
| 8. Repo Docs | Full `README.md`, `CONTRIBUTIONS.md` template, and `requirements.txt` | `README.md`, `CONTRIBUTIONS.md`, `requirements.txt` |

> **Important:** I did **NOT** run training or fake any numbers because the WMCA dataset requires Idiap permission and isn't on this computer. All real scores get created when **you** run the notebook on the real dataset in Colab.

---

## Part 3: What YOU Have to Do From Here (Step by Step)

### Step 1: Get the WMCA Dataset (Legally!)
- WMCA is locked behind a research permission form (EULA). You cannot download it anonymously.
- Ask your **faculty / supervisor** (who has a permanent university job & official email) to be the signatory on:
  https://www.idiap.ch/en/dataset/wide-multi-channel-presentation-attack-wmca
- Once approved, download the **preprocessed RGB-only version** (it's free online and much smaller than the huge raw video dataset) + its **README / protocol files**.
- *(Tip: Because your PDF says you may use Replay-Attack, CASIA-FASD, 3DMAD, or WMCA—if WMCA approval takes too long, check with your teacher whether you can use **3DMAD** or another faster-to-get dataset that has labeled 3D masks.)*

### Step 2: Put the Dataset in Google Drive
- Open Google Drive and make a folder called `WMCA_RGB`.
- Put the downloaded RGB-only files (or zip/tar archive) inside `MyDrive/WMCA_RGB/`.
- Keep the README handy — if the filenames look like `001_01_000_0_000.hdf5`, you'll copy the official number-to-name list from Idiap's README into a tiny file called `pai_map.json`. (The notebook will actually tell you the exact codes it sees and ask you for that file — it won't guess!)

### Step 3: Upload & Open the Notebook in Google Colab
- Put this whole `Face-Liveness-Detection` folder into Google Drive at `MyDrive/Face-Liveness-Detection/` *(OR just upload `Face_Liveness_WMCA.ipynb` to Colab — it builds the `src/` files for you!).*
- Double-click `Face_Liveness_WMCA.ipynb` to open it in **Google Colab**.
- Turn on a GPU: click **Runtime → Change runtime type → T4 GPU → Save**.

### Step 4: Fill in Your Paths (Section 3)
- In Section 3 of the notebook, check `DATA_ROOT = "/content/drive/MyDrive/WMCA_RGB"` (change it if you named the folder something else).
- If you have an archive zip/tar, put its path in `ARCHIVE_PATH`.
- If you have `pai_map.json` or a protocol CSV from Idiap, put their paths in `PAI_MAP_FILE` / `PROTOCOL_FILE`.

### Step 5: Run the Notebook Top to Bottom (Sections 1 → 17)
- Run each cell in order.
- Watch **Section 5** — it proves no person appears in both train and test, and prints your exact dataset counts (you need those numbers for your report!).
- Watch **Section 9 & 10** — the CNN trains, picks the best threshold τ* on **validation only**, and **freezes** both the model and τ*.
- Watch **Section 12** — the test set is scored **EXACTLY ONCE**!
  - **SUPER IMPORTANT RULE FROM PDF:** Do **NOT** look at the test score and then go back to tweak the threshold or CNN to make it look better! Doing that gets **0 marks** for the threshold/metrics section.

### Step 6: Look at the 8 Error Pictures (Section 15)
- Section 15 shows:
  - Up to **4 real (live) faces** the model wrongly rejected
  - Up to **4 3D masks** the model wrongly accepted
- Look at them with your own eyes! Write down **honest** observations about what you actually see (lighting, glare, blurry mask edges, eye holes, shiny skin, glasses, etc.).

### Step 7: Build Your Team's GitHub Repository (All 3 Students!)
- Put everything from `Face-Liveness-Detection/` into **one GitHub repo**.
  - **NEVER upload the WMCA dataset files or big private data** to GitHub! Only code, `README.md`, `CONTRIBUTIONS.md`, `results/metrics.json`, plots, and `report/report.pdf`.
- Make sure **every single group member (all 3 students)** makes real commits in Git history!
- Edit `CONTRIBUTIONS.md` with your real names, student IDs, tasks, and matching commits.
- Check that this command works and prints your exact table:
  ```bash
  python -m src.evaluate --print-table --metrics-file results/metrics.json
  ```

### Step 8: Write Your Final Report (`report/report.pdf`, 8–12 pages)
This is the **other big half** of your grade (the code alone is NOT the whole submission!). Use **exact numbers copied from `results/metrics.json`** and put them into these 9 required sections from the PDF:
1. **Abstract** — Dataset, model, frozen threshold τ*, test `BPCER`, `APCER`, `APCER3D`.
2. **Introduction** — Explain liveness detection vs face recognition + state **RQ1, RQ2, RQ3**.
3. **Related Work (~1 page)** — Cite **all 7 papers already in the PDF** (ISO/IEC 30107-3, Replay-Attack, CASIA-FASD, 3DMAD, WMCA, Atoum 2017, Liu 2018) **PLUS at least 4 more papers your group actually read** (at least 2 about 3D masks or silicone masks). End with the gap your study fills.
4. **Data** — Exact counts per split (train/val/test) and per attack type, test 3D-mask count, and explain the identity-disjoint rule.
5. **Method** — Layer table, parameter count (`36,129`), BCE loss, optimizer/learning rate, early stopping, validation threshold rule.
6. **Experiments** — Test results table tied to RQ1 & RQ2, error curve with frozen τ* marked, training curves, confusion matrix, attack comparison charts.
7. **Discussion** — Show the 8 error frames (RQ3), say what the errors look like, explain whether false rejects or 3D-mask accepts are the bigger remaining risk, and explain why a low pooled ACER can hide weak 3D-mask rejection if masks are rare.
8. **Limitations** — RGB-only limits, cross-camera / cross-dataset weakness, harm of locking out a real person vs letting a mask in.
9. **References** — Every paper you cited (and every listed paper must be cited in text).

---

## Part 4: Quick Final Checklist (100 Marks in Your PDF)

- [ ] **Problem & questions (10 marks):** Live vs attack explained; RQ1–RQ3 stated & linked to tables
- [ ] **Related work (10 marks):** ISO/IEC 30107-3 + Replay-Attack + CASIA-FASD + 3DMAD + WMCA + Atoum + Liu + **4 new papers (2+ on 3D/silicone masks)**
- [ ] **Data protocol (15 marks):** Public data only, zero identity overlap, counts by split & attack type, 3D-mask test count printed
- [ ] **Model (20 marks):** Exact CNN trained on liveness labels, layer table & `36,129` parameter count match code
- [ ] **Threshold & metrics (20 marks):** τ* chosen on validation only & frozen; test scored **once**; `BPCER`, `APCER`, `ACER`, `APCER3D`, `print`, `replay`, `rigid`, `flexible` reported; curve marks frozen τ*
- [ ] **Error reading (10 marks):** 4 rejected live + 4 accepted 3D masks (or honest note if fewer exist) with real visual discussion
- [ ] **Report (10 marks):** `report/report.pdf`, 8–12 pages (excluding appendix & refs), every number matches `results/metrics.json`
- [ ] **Repository (5 marks):** `README.md` command reprints the table, all 3 members have Git commits, `CONTRIBUTIONS.md` matches Git history

> **Golden Rule:** Never record private faces of classmates/people, never point the model at a real security system, and never tune your threshold on the test set!
