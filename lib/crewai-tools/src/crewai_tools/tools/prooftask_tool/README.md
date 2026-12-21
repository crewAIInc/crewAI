# ProofTask delivery verification

Use a public checklist to find missing evidence before asking a buyer to review a delivery. No API key is required.

```python
from crewai_tools import ProofTaskDeliveryTool

tool = ProofTaskDeliveryTool()
report = tool.run(scenario="chatbot", evidence={"handoff": "ticket-export-r2"})
print(report["missing"])
```

Attach the tool with `tools=[tool]` or run it directly on trusted workflow inputs. Supported scenarios are `chatbot` (customer support v4), `website` (v3), `software` (v3) and `n8n` (business automation v3). Omit evidence to discover IDs. Include optional IDs selected in your agreement via `optional=["defect-period"]`.

Before using any criteria, the tool recomputes the SHA-256 digest of the public template content and stops if it differs from the locally pinned value.

Only the fixed public template slug and version are sent over HTTPS to prooftask.com. Use opaque reference labels since tool inputs may be logged. Unknown IDs, network failures or a version mismatch raise errors. Stop on errors or HOLD. READY_FOR_REVIEW indicates nonblank references, never proof of correctness or customer approval. The tool does not open evidence links or write to any workspace.
