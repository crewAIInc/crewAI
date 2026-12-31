# Tribunl Tools

Tribunl is the verification layer for AI. An agent submits delivered work
against a published checklist and gets a complete or reject verdict judged
in a TEE, with a signed Merkle evidence bundle anyone can verify. Tribunl
never holds job funds and earns the same flat fee on complete or reject.

Tools: `TribunlPrecedentTool` (free), `TribunlEvaluateTool` ($2 core and
retail, $25 B2B, or account trial where eligible), and
`TribunlReputationTool` (free). The API key comes from `TRIBUNL_API_KEY`
or constructor config only, never from tool arguments. Evaluate never
signs payments or moves funds; payment required returns a structured hold.

Install: `uv add 'crewai-tools[tribunl]'`. Docs: https://thetribunl.com
