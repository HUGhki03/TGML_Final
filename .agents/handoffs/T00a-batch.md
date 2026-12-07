# T00a: Parallel batch smoke test (a)

Effort: low

## Goal
Prove that two Codex runs execute at the same time and that Python with
matplotlib works in the sandbox.

## Scope
- May change: .cache/t00a.txt

## Done when
- [ ] `.venv/bin/python -c "import time, matplotlib, torch, phate; print('start', time.time()); time.sleep(20); print('end', time.time())" > .cache/t00a.txt` exits 0.
- [ ] `cat .cache/t00a.txt` shows a start and an end line.

## Result — codex (implement), 2026-12-06 22:48, exit 0

T00a 通过。A、B 两次运行的时间区间重叠 **19.900 秒**，确认并行执行。

- 本次写入的文件仅有 [.cache/t00a.txt](/Users/qianxiuqi/Desktop/TGML_Final/.cache/t00a.txt)。
- 按任务书运行 `.venv/bin/python -c "import time, matplotlib, torch, phate; print('start', time.time()); time.sleep(20); print('end', time.time())" > .cache/t00a.txt`，退出码为 `0`。
- `cat .cache/t00a.txt` 输出 `start 1796615279.315648` 和 `end 1796615299.32078`。B 的对应时间戳为 `1796615279.21045` 和 `1796615299.21558`。

待解决问题：无。
_Full log: .agents/handoffs/logs/T00a-batch-codex-implement-20261206-224735.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24e9d-3758-7841-b2cc-62a475289567_

## Result — codex (review), 2026-12-06 22:49, exit 0

T00a passed both acceptance checks. The independent `verifier` reran the brief’s Python command, which imported `matplotlib`, `torch`, and `phate` and exited with code `0`. `cat .cache/t00a.txt` also exited with code `0` and returned:

```text
start 1796615328.099981
end 1796615348.105185
```

The original A and B runs overlapped by **19.899932 seconds**, confirming concurrent execution and matching the reported 19.900 seconds. [A run log](/Users/qianxiuqi/Desktop/TGML_Final/.agents/handoffs/logs/T00a-batch-codex-implement-20261206-224735.jsonl:7) · [B run log](/Users/qianxiuqi/Desktop/TGML_Final/.agents/handoffs/logs/T00b-batch-codex-implement-20261206-224735.jsonl:7)

The only project file changed by the rerun was [.cache/t00a.txt](/Users/qianxiuqi/Desktop/TGML_Final/.cache/t00a.txt). The `tgml-methods` checklist yielded no findings for this import-and-timing test. No open questions.

VERDICT: pass
_Full log: .agents/handoffs/logs/T00a-batch-codex-review-20261206-224826.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24e9d-fcb3-7fb0-a3d5-cc2d1f8ec99d_
