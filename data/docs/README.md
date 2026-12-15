# Company documents

Put your documents here, in any folder layout. Ingestion reads everything under
`data/docs/` recursively, for example:

```
data/docs/
└─ olly-rag-corpus/
   ├─ 01_company_overview.md
   ├─ 03_hr_policies.md
   └─ ...
```

Supported formats: `.md` (with optional YAML front matter), `.docx`, `.pdf` (text-based, not
scanned) and `.txt`. `README` files are skipped on purpose, because they often describe the docs
or hold eval answers.

**Everything in this folder except this README is gitignored**, so your documents are never
pushed to GitHub.
