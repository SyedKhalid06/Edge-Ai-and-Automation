# How to push this repo to GitHub

Everything is staged and ready in this folder:
`C:\Khalid\Claude Worstation\_github_repo\`

It's **code-only** — no datasets, no buyer lists/contacts, no WhatsApp images,
no real API keys. A `.gitignore` keeps those out permanently.

Follow the two steps below. Total time: ~2 minutes.

---

## Step 1 — Create the empty repo on GitHub

1. Go to https://github.com/new
2. **Repository name:** `edge-ai-and-automation`
3. **Owner:** `SyedKhalid06`
4. Set it to **Public**.
5. **Description (optional):** `Edge AI & ML projects (time-series forecasting, model quantization, deep RL) + automation tooling — by Credos IT Solutions / iSpices`
6. **Do NOT** check "Add a README", "Add .gitignore", or "Choose a license" —
   the folder already has all three. (Starting empty avoids a merge conflict.)
6. Click **Create repository**.

---

## Step 2 — Push from your computer

Open **PowerShell** (or Git Bash / Terminal) and paste this block.

> Requires Git installed. Check with `git --version`. If it's missing,
> install from https://git-scm.com/download/win and reopen the terminal.

```powershell
cd "C:\Khalid\Claude Worstation\_github_repo"

git init
git add .
git commit -m "Initial commit: Credos edge-AI projects + iSpices ad pipeline"
git branch -M main
git remote add origin https://github.com/SyedKhalid06/edge-ai-and-automation.git
git push -u origin main
```

When prompted to sign in, use the browser pop-up (recommended) or a
Personal Access Token as the password.

That's it — refresh the repo page and all the code + READMEs will be there,
folders and all.

---

## If `git push` asks for a username/password and a plain password fails

GitHub no longer accepts account passwords on the command line. Either:

- **Easiest:** when the browser window opens, click **Authorize** — done.
- **Or** create a token at https://github.com/settings/tokens (classic, scope
  `repo`), and paste that token in place of the password.

---

## First-time Git identity (only if Git complains it doesn't know who you are)

```powershell
git config --global user.name  "Khalid Syed"
git config --global user.email "khalidsyed91@gmail.com"
```

Then re-run the `git commit` line.

---

## What's inside

```
edge-ai-and-automation/
├── README.md                     top-level overview
├── LICENSE                       MIT
├── .gitignore                    excludes data, models, secrets, private files
├── edge-ai/
│   ├── gru-edge-optimization/    from-scratch GRU + INT8 quantization (NumPy)
│   ├── virtual-sensor/           coolant-temp virtual sensor → ONNX → INT8 C header
│   ├── timeseries-rul/           C-MAPSS RUL: 5 models, edge-graded (PyTorch) + firmware
│   └── drone-drl/                two-fan drone control: DDPG / TD3 / SAC
└── ispices-ad-pipeline/          automated Instagram ad-video generator (Kling + ffmpeg)
```

To update the repo later, just run:

```powershell
cd "C:\Khalid\Claude Worstation\_github_repo"
git add .
git commit -m "describe your change"
git push
```
