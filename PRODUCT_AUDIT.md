# PlixBi product judge report

This audit treats PlixBi as a user-facing assistant, not as a visual demo. The checks below cover the most common student, developer, and general-use journeys.

| Journey | Expected behavior | Current product state | Remaining limit |
|---|---|---|---|
| Casual Hindi/Hinglish chat | Reply naturally in the user's language | Routed before web search; short greetings do not invoke the model | The lightweight local model may still be less fluent on long regional-language writing |
| Current people, weather, sport, and news | Use live retrieval and show a source only when useful | Live routes exist for current facts; failed retrieval is reported honestly | Internet access and source quality still control freshness |
| Simple code | Small, runnable answer with no unused imports | Deterministic starter programs plus a minimal-import system contract | Larger projects still depend on the local model's capability |
| Uploaded notes | Read in chunks, summarize without overflowing context | Chunked processing and a deterministic study-summary path | Scanned/image-only PDFs need OCR or a vision model |
| Uploaded assignments | Solve questions rather than echo metadata | Chunked solve-and-merge pipeline | A small local model cannot reliably solve every advanced problem |
| Long generation | Visible progress, stop control, no repetition loops | Stop is wired; duplicate sentences/imports are filtered | Generation quality remains bounded by the model |
| Learn / Build / Decide / Create | Select the right specialist, then ask for depth | Guided specialist routing and a five-level depth chooser | Profiles share one engine; they are behaviors, not five separately trained models |
| Privacy and accounts | Explain storage honestly | Chats, settings, usage, memory, and device account stay in browser storage | Device accounts are local identities, not cloud synchronization |
| Motion and visual design | 3D depth without jank or obscured content | Event-driven parallax, throttled low-resolution glow, calmer orbs | Low-end devices should use the 3D motion toggle |
| Accessibility and recovery | Keyboard close, readable sizes, explicit errors | Escape routes, labelled dialogs, responsive layouts, and retry states | A complete screen-reader and cross-browser certification is still required before public launch |

## Honest competitive boundary

PlixBi Stable is the reliable default local engine. Qwen2.5 0.5B is retained as an optional beta because its browser download can stall on some systems. Neither small on-device model can match the general reasoning, coding, or multilingual quality of frontier cloud assistants. PlixBi can differentiate through privacy, visible memory, regional UX, safe actions, live verification, and affordability. To compete on frontier answer quality, the product still needs an optional hybrid cloud model or a substantially stronger local model selected for the user's hardware.

## Release gate

Do not call the product production-ready until it passes real-device testing at 360 px, 768 px, 1366 px, and 1920 px; network-offline testing; cache restore testing; file fixtures for DOCX/PDF/CSV; and at least 100 scored prompts across English, Hindi, Punjabi, Hinglish, code, current facts, and document work.
