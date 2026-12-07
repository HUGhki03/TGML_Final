# T00: Smoke test of the Claude -> Codex hand-off (read-only)

Effort: low

## Goal
Confirm Codex loads this project's rules, skills and sub-agents, and that
Python tooling runs inside a read-only sandbox.

## Scope
- May change: nothing (read-only).

## Done when
- [ ] Reply in at most 6 lines:
  (1) the project question from AGENTS.md section 1, in one line;
  (2) the collaboration-mode names listed in AGENTS.md section 6;
  (3) the skill names in .agents/skills/;
  (4) the custom sub-agent names in .codex/agents/;
  (5) the output of `.venv/bin/python -c "import torch, phate, ripser, dreimac, matplotlib; print('ok')"`;
  (6) the last line of `.venv/bin/pytest --version` and whether any command failed because the sandbox is read-only.

## Result — codex (review), 2026-12-06 22:46, exit 0

.agents/handoffs/T00-smoke.md:16 — The Python import command exited 1 before printing `ok`. Matplotlib raised `OSError: Matplotlib requires access to a writable cache directory`. Give the sandbox a writable temporary directory for `MPLCONFIGDIR` while keeping the project read-only.  
At which level (information, topology, metric) does the label-free geometry of thalamic head-direction (HD) activity match the HD circle, and when do behavioral labels become necessary?  
Collaboration modes — `split`, `cross-check`, `codex-leads`, `claude-solo`.  
Skills — `agent-handoff`, `nwb-data`, `report-rubric`, `scientific-critical-thinking`, `tgml-methods`. Custom sub-agents — `implementer`, `stats_reviewer`, `verifier`.  
`.venv/bin/pytest --version` printed `pytest 9.2.0`. Only the import command failed due to the read-only sandbox. No files changed. No methods checklist items applied. No open questions.  
VERDICT: fail
_Full log: .agents/handoffs/logs/T00-smoke-codex-review-20261206-224612.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24e9b-f322-77e1-91a5-d4f82bc60b3d_

## Result — codex (review), 2026-12-06 22:49, exit 0

At which level (information, topology, metric) does the label-free geometry of thalamic head-direction (HD) activity match the HD circle, and when do behavioral labels become necessary?  
Collaboration modes — `split`, `cross-check`, `codex-leads`, `claude-solo`.  
Project skills — `agent-handoff`, `nwb-data`, `report-rubric`, `scientific-critical-thinking`, `tgml-methods`. Custom sub-agents — `implementer`, `stats_reviewer`, `verifier`.  
The five-package import printed `ok`. `.venv/bin/pytest --version` printed `pytest 9.2.0`. Both exited 0. No project files changed. No methods checklist items applied.  
`.agents/handoffs/T00-smoke.md:7` — This run used a workspace-write sandbox, so fully read-only execution remains unverified. Repeat both commands with the project mounted read-only and a writable temporary cache.  
VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/T00-smoke-codex-review-20261206-224929.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24e9e-f4b8-7a40-8497-410ae9c63f2a_
