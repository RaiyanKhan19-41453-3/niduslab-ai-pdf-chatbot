# Submission checklist

## Deadline
**11 December 2026**

## Repository to submit
**https://github.com/RaiyanKhan19-41453-3/niduslab-ai-pdf-chatbot** (public)

## Where to send
**info@nidusjob.com**

## Email subject
`AI_Intern_Assessment_[Name]` — replace `[Name]` with your name.

## What to attach in the email
1. A GitHub repository link.
2. A demo video link (3–5 minutes).

Use `DEMO_SCRIPT.md` to record the video. It shows one table question, one
figure question and one calculation, then the "I don't know" case.

## ⚠️ Conflicting visibility instructions

The two sources you were given disagree:

- **Email (screenshot):** "Public GitHub Repository Link … Ensure that our
  team can access and review your code … your GitHub repository is set to
  **public**."
- **Task PDF ("What to send us"):** "Make it **private** and share it with us.
  It must run."

Both agree the NidusLab team must be able to access the repo. It cannot be both
public and private, so pick one and, if possible, confirm with the recruiter.
**My recommendation:** follow the email, since it is the actual submission
instruction and says "public" twice — create the repo **public**, then paste the
link in the email. If the recruiter confirms the PDF instead, make it private
and add the NidusLab account as a collaborator before sending.

## Before you send
```bash
cd <repo>
docker compose up --build -d
docker compose --profile tools run --rm tests   # 27/27 QA + extraction + retrieval + 16 unit tests
curl -s -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which algorithms are slow to scale to big data?"}'
```

- Confirm no `.env` or API key is committed (there is none in this repo).
- Confirm all of these files are in the repo: `README.md`, `ARCHITECTURE.md`,
  `TEST_REPORT.md`, `AI_USAGE.md`, `.env.example`, `DEMO_SCRIPT.md`, `app/`,
  `tests/`, `data/`, `index/`.
- Confirm the video link is accessible to the team.
