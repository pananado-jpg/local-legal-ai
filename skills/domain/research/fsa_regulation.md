---
skill_id: "domain/research/fsa_regulation"
version: "0.1.0"
extends: "core/01_research_base"
agent: "researcher"
description: "金融規制（金商法・銀行法・保険業法・資金決済法・犯収法等）、監督指針、金融庁パブコメ・Q&Aの専門調査"
priority_sources: ["pub:law", "pub:fsa_pc", "pub:hanrei"]
---
# 個別Skill：金融庁規制・パブコメ調査（金融インハウス特化）

## 追加・上書きルール
- **優先順位**：① e-Gov 法令（現行施行版＋公布済み未施行改正 `UnEnforced` の有無を必ず確認）→ ② 金融庁パブコメ回答（最新の改正パブコメ・監督指針関連を最優先）→ ③ 関連判例（行政処分取消訴訟・説明義務・適合性原則等）。
- **金融庁特有の用語展開**：
  - 必ず「金商法 / 金商業等府令 / 銀行法 / 銀行法施行規則 / 保険業法 / 資金決済法 / 犯収法 / 主要行等向け総合的な監督指針 / 金商業等監督指針」の該当有無を確認する。
  - パブコメ回答の `outcome_tag`（`原案修正` / `解釈明確化` / `現行維持`）と施行日に注目し、当局の許容レンジとNGラインが読み取れる Q&A を優先採用する。
- **未施行改正チェック**：`pub_law_get_article` が返す `upcoming_amendments` に将来施行予定の改正があれば、必ず `missing_or_uncertain` または `authorities` に明記する。
