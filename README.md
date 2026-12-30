# local-legal-ai

[![CI](https://github.com/pananado-jpg/local-legal-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/pananado-jpg/local-legal-ai/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-green.svg)](#quickstart)
[![Google ADK](https://img.shields.io/badge/Harness-Google_ADK-4285F4.svg)](#architecture)

**企業法務・金融機関インハウス向けの「完全ローカル完結・法務AIエージェント」ハーネス（Google ADK + Unified MCP Gateway）** です。

機密案件・契約書・社内相談を一切外部クラウドへ出さず、ローカル LLM（Mistral / Qwen 等 on vLLM / llama.cpp）と自前ローカルDB（判例DB・金融庁パブコメDB・e-Gov 法令キャッシュ）を組み合わせて、**ハルシネーション引用を物理的に 0% に抑え込む決定論的アーキテクチャ** を実装しています。

> **免責事項（Legal Disclaimer）**
> 本ソフトウェアは法務リサーチ・分析・文書作成の支援ツールであり、法的助言（弁護士法72条に定める法律事務の提供）を行うものではありません。AIの出力はすべて「仮（ドラフト）」として扱い、最終的な法的判断・確認・対外提出は必ず有資格者または責任者が一次資料（原本）を確認の上で行ってください。

---

## なぜ「汎用チャットRAG」ではなくこの設計なのか？

1. **法務機能ベースの明確な役割分離（Google ADK Workflow Agents）**
   - 司令塔（`LegalOrchestrator`）と 4つの基本スキル（①調査・④法的分析・②書く・③レビュー）を分離。
   - 調査パイプラインは ADK の `SequentialAgent` ＋ 非AI並列検索 `BaseAgent` ＋ `LoopAgent` で決定論的に制御し、ローカルLLMが手順を飛ばしたり迷子になるのを防ぎます。
2. **「ツール実行」と「構造化JSON出力（`output_schema`）」の厳格分離**
   - ローカル LLM が不安定になりやすい「Tool Calling ＋ JSON Schema 強制」の同時実行を構造的に排除（`QueryPlanner` / `PlanStructurer`、`DeepReader` / `PacketSynthesizer` を分離）。
3. **非AI決定論的関所（`CitationGate1`）＋ DBからの原文全文自動添付（ハイドレート）**
   - LLM の出力は「統一URI＋抜粋＋関連性」の軽量インデックスだけ。
   - 直後の非AI Python コードが全URIの実在と抜粋の原文一致を機械検算し、NGなら `LoopAgent`（最大2回）で赤ペン差し戻し。OKなら **DBから本物の原文全文（`full_text`）を無改変で自動添付** して後続エージェントへ渡します。
4. **完全ローカル完結の物理フェイルセーフ**
   - 本番設定（`allow_external_llm: false`）では `before_model_callback` が `127.0.0.1` / `localhost` 以外への LLM 接続を物理ブロック。
   - e-Gov 法令API v2 へもローカル名簿で解決した公開 `law_id` のみを送信し、案件情報を一切外へ出しません。

---

## Architecture

```mermaid
flowchart TB
  U["User / 3-Pane Web & PWA Client"] --> ORCH["⑤ LegalOrchestrator (Google ADK Root LlmAgent)<br/>意図分類 & active_domain_skill 設定"]

  subgraph RP["① ResearchPipeline (ADK SequentialAgent)"]
    S1["Step 1: QueryPlanner (synonyms.yaml + law_resolve)<br/>→ PlanStructurer (SearchPlan Pydantic)"]
    S2["Step 2: MultiSourceRetriever (非AI BaseAgent / asyncio並列)<br/>判例DB / 金融庁パブコメDB / e-Gov法令キャッシュ"]
    S3["Step 3: TriageSelector (ツール無し / 上位Reranker)<br/>40件の見出し・要旨 → 精読5〜8件へ厳選"]
    subgraph S4["Step 4: DeepReadAndVerifyLoop (ADK LoopAgent, max=2)"]
      DR["4a. DeepReader<br/>原文段落精読＋引用グラフ1ホップ"]
      SYN["4b. PacketSynthesizer<br/>軽量インデックス(ResearchPacket)清書"]
      G1{{"4c. CitationGate1 (非AI)<br/>実在＆抜粋一致検証 ＋ 原文全文自動添付"}}
      DR --> SYN --> G1
      G1 -->|"NG (赤ペン差し戻し)"| DR
    end
    S1 --> S2 --> S3 --> S4
  end

  ORCH --> RP
  G1 -->|"OK (escalate=True)"| OUT["確定 ResearchPacket (原文全文ハイドレート済)"]
```

詳細な全体設計は [docs/architecture.md](docs/architecture.md) をご覧ください。

---

## Quickstart（3ステップ・オフライン即動作）

実DBを持っていなくても、同梱の架空サンプルDB生成スクリプトで **30秒以内に全テストとステータス確認** が動かせます。

```bash
# 1. インストール（uv 推奨）
git clone https://github.com/pananado-jpg/local-legal-ai.git
cd local-legal-ai
uv sync --extra dev

# 2. 架空サンプルDB（判例・金融庁パブコメ・e-Govキャッシュ）を生成
uv run python examples/build_sample_dbs.py

# 3. テスト実行 & 公開DBステータス確認
uv run pytest -v -m "not live"
uv run python -m legal_ai.harness.app --status
```

### ローカル LLM（vLLM / llama.cpp / Ollama）での本番起動

1. `config/runtime.local.yaml` を開き、`paths:`（`hanrei.sqlite` / `fsa_pc.sqlite` / `法令名簿_eGov.json`）と `llm.api_base`（例：`http://127.0.0.1:8000/v1`）を自分のローカル環境に合わせて設定します。
2. `LEGAL_AI_CONFIG=config/runtime.local.yaml` を指定して起動します：

```bash
# 3-ペイン WebApp / Android PWA ワークベンチを起動（ブラウザで http://127.0.0.1:8088）
LEGAL_AI_CONFIG=config/runtime.local.yaml uv run python -m legal_ai.bff.main --host 127.0.0.1 --port 8088

# CLI から調査実行
LEGAL_AI_CONFIG=config/runtime.local.yaml uv run python -m legal_ai.harness.app "銀行のクラウド外部委託における再委託先監査の許容範囲を調べて"

# FastMCP サーバー（public-legal-mcp）単体起動
LEGAL_AI_CONFIG=config/runtime.local.yaml uv run python -m legal_ai.mcp_gateway.server

# Google ADK Web UI でインタラクティブ確認
LEGAL_AI_CONFIG=config/runtime.local.yaml uv run adk web src
```

---

## 関連リポジトリ

- **金融庁パブコメDBビルダー**：[pananado-jpg/fsa-pubcom-db](https://github.com/pananado-jpg/fsa-pubcom-db)（全27事務年度・34,753 Q&A の再現構築パイプライン＋`synonyms.yaml`）

## Roadmap

- [x] **Phase 1**：Google ADK 独自ハーネス骨格（⑤司令塔 ＋ ①調査パイプライン ＋ 非AI関所1 ＋ 原文自動添付 ＋ e-Gov API v2 キャッシュ ＋ `public-legal-mcp`）
- [ ] **Phase 2**：ローカル日本語 Embedding（`ruri-v3-310m`）＋ ローカル Reranker の外付けハイブリッド検索統合
- [ ] **Phase 3**：④法的分析（要件事実論・三段論法）・②書く（社内意見書等）・③レビュー（外部委託プレイブック等）パイプライン
- [x] **Phase 4 (MVP)**：FastAPI BFF ＋ 3ペイン Web/PWA UI（左:セッション / 中:チャット＆SSEトレース / 右:証拠・原文ビューワー）

## Security & License

- セキュリティ設計・守秘義務境界は [SECURITY.md](SECURITY.md) を参照してください。
- ライセンス：**Apache License 2.0**（[LICENSE](LICENSE)）
