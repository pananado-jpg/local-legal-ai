# local-legal-ai

[![CI](https://github.com/pananado-jpg/local-legal-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/pananado-jpg/local-legal-ai/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-green.svg)](#quickstart)
[![Google ADK](https://img.shields.io/badge/Harness-Google_ADK-4285F4.svg)](#architecture)

**企業法務・金融機関インハウス向けの「完全ローカル完結・法務AIエージェント」ワークベンチ（Google ADK + Unified MCP Gateway + FastAPI 3ペインUI + 決定論 Word 脚注起案）** です。

ローカル OpenAI 互換 LLM（vLLM / llama.cpp / Ollama）とローカル一次資料 DB（法令・改正新旧対照・監督指針・金融庁公式Q&A・パブコメ・当局新着・判例）を組み合わせ、**一次資料URIの実在・取得実績・抜粋一致を決定論的に検証して架空引用の混入を構造的に抑止**します。

> **免責事項（Legal Disclaimer）**
> 本ソフトウェアは法務リサーチ・文書起案の支援ツールであり、法的助言（弁護士法72条に定める法律事務の提供）を行うものではありません。AI の出力はすべて「ドラフト」として扱い、最終的な法的判断・確認・対外提出は必ず有資格者または責任者が一次資料（原本）を確認の上で行ってください。

---

## 主な特徴（実装済みアーキテクチャ）

1. **薄型オーケストレーター（`LegalOrchestrator`）＋ プラグイン型エージェント登録（`AgentRegistry`）**
   - ローカル LLM の高速 JSON Prefill Planner が、ユーザー発言とセッション状態から最小限の実行列（`["chat"]` / `["research"]` / `["write"]` / `["research", "write"]` 等）と個別業務 Skill（`skills/domain/**` から自動検出・該当なしは `null`）を決定。
   - 挨拶・前提整理は `chat` が自然に応答し、万が一法令・判例に言及した場合のみ安全網で `research` へ自動エスカレーションします。
   - `AgentSpec` が素材依存関係（`produces_material` / `requires_material`）を宣言的に持つため、将来的な契約審査（`review`）等の専門エージェント追加が容易です。
2. **自律型法務リサーチャー（`AutonomousLegalResearcher`）＋ 決定論的引用検証ゲート**
   - 7系統の統一 URI スキーム（`law:` / `fsa_gl:` / `fsa_qa:` / `fsa_pc:` / `reg_news:` / `hanrei:` / 任意 `web:`）を横断調査。e-Gov 法令 API v2 による改正履歴・新旧対照（`pub_law_diff`）にも対応。
   - `AnswerCitationGateAgent` が、法令名簿の最長一致照合・判例言渡日照合・本ターン取得済み URI 照合・`[S#]` 短縮ハンドル展開を非 AI の Python コードで検証し、未確認箇所があれば最大 2 ラウンドで再執筆、未解消時は `escalated_to_human` として明示します。
3. **テンプレート非依存リーガルライティング（`WritingPipeline` → `.docx` ページ下部脚注）**
   - `DraftingBundle` に調査結果と一次資料を束ね、`MemoStructurer` → `AdversarialCritic`（ローカルモデル向け Assessment-First JSON Prefill `LocalJsonCriticAgent`）→ `WritingGate` の最大 2 ループで検証後、`python-docx` 決定論レンダラーが正式なページ下部脚注付き Word 文書（`.docx`）を生成します。
4. **ローカル優先フェイルセーフ ＆ 任意 SearXNG Web 検索ガード**
   - `allow_external_llm: false` が既定。外部 LLM へ接続するには YAML 設定と環境変数 `LEGAL_AI_ALLOW_EXTERNAL=1` の両方が必要です。
   - Web 検索は既定 OFF。有効化時も、ローカル LLM クエリ抽象化＋禁止語チェック（fail-closed）＋ SSRF/DNS リバインディング対策＋非信頼データのランダム nonce 隔離枠を通過します。

---

## Architecture

```mermaid
flowchart TB
  U["User / 3-Pane Web & PWA Workbench (Offline Vendored UI)"] --> ORCH["LegalOrchestrator<br/>Thin Local-LLM Planner + AgentRegistry + SessionWorkspace"]

  ORCH -->|"chat"| CHAT["ConversationalResponder<br/>自然な対話窓口 (法令言及時は research へ自動切替)"]
  ORCH -->|"research"| RES["AutonomousLegalResearcher (ADK LoopAgent, max=2)<br/>Core + Dynamic Domain Skills / 7系統ソース + e-Gov新旧対照"]
  ORCH -->|"write"| WRT["WritingPipeline (ADK SequentialAgent)"]

  subgraph RES_GATE["決定論的検証 & 原文ハイドレート"]
    RES --> G1{{"AnswerCitationGateAgent (非AI)<br/>法令名簿最長一致・判例日付・取得済URI照合"}}
    G1 -->|"NG (赤ペン差し戻し)"| RES
    G1 -->|"OK"| PKT["ResearchPacket (検証済一次資料)"]
  end

  subgraph WRT_FLOW["構造化起案 & 決定論 Word (.docx) 生成"]
    PKT --> BDL["DraftingBundle"]
    BDL --> MS["MemoStructurer (JSON起案)"]
    MS --> AC["AdversarialCritic / LocalJsonCriticAgent<br/>(Nonce隔離・Assessment-First JSON)"]
    AC --> WG{{"WritingGate (非AI)<br/>スキーマ・全引用URI・承認検証"}}
    WG -->|"NG (改訂)"| MS
    WG -->|"OK"| DOCX["DeterministicDocxRender<br/>(python-docx ページ下部脚注 .docx)"]
  end
```

詳細な設計および「実装済み／計画中」の境界は [docs/architecture.md](docs/architecture.md) と [SECURITY.md](SECURITY.md) をご覧ください。

---

## Quickstart（リポジトリクローン・完全オフライン3ステップ）

> 現在の推奨導入方式はリポジトリのクローン＋`uv sync` です（wheel パッケージにも `skills/`・`templates/`・`config/runtime.example.yaml` を同梱しています）。

実 DB がなくても、同梱の架空サンプル DB 生成スクリプトで **30秒以内に CLI ステータス確認と全テスト** を実行できます。

```bash
# 1. クローン & インストール（uv 推奨）
git clone https://github.com/pananado-jpg/local-legal-ai.git
cd local-legal-ai
uv sync --extra dev

# 2. 架空サンプルDB（判例・金融庁パブコメ・監督指針・公式Q&A・法令名簿・e-Govキャッシュ）を生成
uv run python examples/build_sample_dbs.py

# 3. 既定設定（config/runtime.example.yaml）でステータス確認 & オフラインテスト実行
uv run python -m legal_ai.harness.app --status
uv run pytest -v -m "not live"
```

### ローカル LLM（vLLM / llama.cpp / Ollama）での本番起動

1. テンプレートをコピーして自分のローカル設定を作成します（`config/runtime.local.yaml` は `.gitignore` 対象のため、取引先名などの機密設定を誤ってコミットしません）：

```bash
cp config/runtime.local.example.yaml config/runtime.local.yaml
```

2. `config/runtime.local.yaml` の `paths:`（各種 `.sqlite` / `法令名簿_eGov.json`）と `llm.api_base`（例：`http://127.0.0.1:8000/v1`）を環境に合わせて編集します。
3. `LEGAL_AI_CONFIG=config/runtime.local.yaml` を指定して起動します：

```bash
# 3-ペイン Web / PWA ワークベンチを起動（ブラウザで http://127.0.0.1:8088）
LEGAL_AI_CONFIG=config/runtime.local.yaml uv run python -m legal_ai.bff.main --host 127.0.0.1 --port 8088

# CLI から調査実行
LEGAL_AI_CONFIG=config/runtime.local.yaml uv run python -m legal_ai.harness.app "銀行のクラウド外部委託における再委託先監査の許容範囲を調べて"

# FastMCP サーバー（public-legal-mcp）単体起動
LEGAL_AI_CONFIG=config/runtime.local.yaml uv run python -m legal_ai.mcp_gateway.server
```

---

## 実装状況（Implemented vs. Planned）

| 機能領域 | 状態 | 概要 |
|---|---|---|
| **Orchestrator (`LegalOrchestrator` / `AgentRegistry`)** | 実装済み | ローカル LLM Planner、動的 Skill 検出、`SessionWorkspace` 共有黒板 |
| **Research (`AutonomousLegalResearcher` + `AnswerCitationGateAgent`)** | 実装済み | 7系統ソース横断調査、e-Gov 改正履歴・新旧対照、決定論的引用ゲート |
| **Writing (`WritingPipeline` + `LocalJsonCriticAgent` + `.docx`)** | 実装済み | `DraftingBundle` → 構造化JSON起案 → 敵対的Critic → Word ページ下部脚注出力 |
| **3-Pane Web/PWA UI (`legal_ai.bff`)** | 実装済み | セッション管理、SSE ストリーミング、証拠・原文ビューワー、オフライン vendored UI |
| **任意 Web 検索（SearXNG + 抽象化ガード）** | 実装済み | 既定 OFF。ローカル LLM クエリ抽象化・SSRF 対策・nonce 隔離枠 |
| **Contract / Document Reviewer（契約・規程レビュー）** | 計画中 | `AgentSpec` / `SessionWorkspace.documents` / `internal_document` 接続口を整備済み |
| **Private Matter DB / Archivist（案件DB仮登録・承認フロー）** | 計画中 | 公開・非公開の一方向分離設計のみ定義（未実装） |
| **ローカル日本語 Embedding + Reranker ハイブリッド検索** | 計画中 | 現在は SQLite FTS5 + シソーラス展開 + 法令名簿最長一致で稼働 |

---

## 関連リポジトリ

- **金融庁パブコメDBビルダー**：[pananado-jpg/fsa-pubcom-db](https://github.com/pananado-jpg/fsa-pubcom-db)

## Security, Third-Party Notices & License

- セキュリティ設計・データフロー・残存リスクは [SECURITY.md](SECURITY.md) を参照してください。
- 同梱フロントエンドライブラリの帰属・ライセンス全文は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
- ライセンス：**Apache License 2.0**（[LICENSE](LICENSE)）
