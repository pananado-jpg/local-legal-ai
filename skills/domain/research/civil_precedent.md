---
skill_id: "domain/research/civil_precedent"
version: "0.1.0"
extends: "core/01_research_base"
agent: "researcher"
description: "民事紛争・損害賠償・契約解釈・最高裁判例および下級審裁判例の射程深掘り調査"
priority_sources: ["pub:law", "pub:hanrei", "pub:fsa_pc"]
---
# 個別Skill：民事紛争・判例深掘り調査

## 追加・上書きルール
- **優先順位**：① 関連実体法条文（民法・商法・会社法・消費者契約法等）→ ② 最高裁大法廷・小法廷判例（リーディングケース＋直近の射程判例）→ ③ 裁判例の傾向を示す高裁・地裁（直近10年優先）。
- **引用グラフ必須**：主要最高裁判例を拾ったら必ず `pub_hanrei_citations` で後続判例（変更・限定解釈の有無）と原審リンクを確認する。
- **旧法注意**：平成29年民法改正（債権法改正・2020年4月施行）以前の判例を引用する場合は、現行条文番号との対応と `freshness: "旧法下・要注意"` を必ず明記する。
