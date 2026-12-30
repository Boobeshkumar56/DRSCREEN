# AI tools and evidence boundaries

| Tool or model | Repository evidence | Scope of claim |
| --- | --- | --- |
| Antigravity | `FRIEND_HANDOFF_GUIDE.md:59` names Antigravity and a frontend skill. `PROJECT_ACTIVITY_LOG.md:25` points to a planning artifact in an Antigravity CLI directory. | Development planning and guidance are documented. These references do not prove which model produced any specific change. |
| Groq and the OpenAI-compatible Python SDK | `backend/requirements.txt:6`, `backend/app/config.py:19–21`, `backend/app/rag_service.py:99–169` | Optional runtime report generation. Default identifier `llama-3.3-70b-versatile`. The application supplies grade-specific context. Template fallback works without credentials. The backend suite explicitly disables live Groq calls (`backend/tests/test_api.py:8–15`). The SDK import alone does not establish use of an OpenAI-hosted model. |
| ResNet-152 and MobileNetV3-Large | `ml/src/config.py:28–41`, `ml/results/ieee_ablation_table.csv:1–4`, `ml/export_bundle/model_metadata.json:1–13` | Research classifiers, separate from development assistants and optional text generation. The PWA deploys the distilled student. |

**Current packaging disclosure.** Codex assisted with this evidence package, source review, verification, figure preparation and documentation. This is a disclosure of the current session. Historical assistant model IDs, versions, prompt logs and a complete contributor attribution record are **MISSING** at proposed `docs/ai_tool_log.md`. The repository's handoff prompts are instructions, not proof that a particular assistant executed them. No generative image or text model supplied the performance measurements.
