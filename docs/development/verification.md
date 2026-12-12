---
title: 作画と配布の動作検証
description: 作画スキルを単独で導入し、線画の品質、再生結果、PSD・PNG・動画の整合性を検証する手順。
updated: 2026-12-12
read_when:
  - 描画や書き出しの実装、依存ライブラリを変更したとき
  - スキルの配置や導入手順を検証するとき
---

# 作画と配布の動作検証

## 開発用と配布用の確認

`skills/` には配布する `lets-drawing`、`dev-skills/` には文書管理に使う `agent-docs` を置く。`.agents/skills/` と `.claude/skills/` から、それぞれの実体を参照できることを確認する。

リポジトリのルートから次のコマンドを実行する。配布候補が `lets-drawing` のみであることを確認し、空の作業先へコピーしたスキルを起動する。

```sh
root="$PWD"
mkdir -p .context/tmp
sandbox=$(mktemp -d "$root/.context/tmp/install.XXXXXX")
(
  cd "$sandbox" || exit 1
  npx --yes skills add "$root" --list --full-depth
  npx --yes skills add "$root" --skill lets-drawing -a codex --copy -y
  node .agents/skills/lets-drawing/scripts/run.mjs --help
)
```

## 回帰テスト

```sh
uv run --no-project --python 3.12 \
  --with-requirements skills/lets-drawing/scripts/requirements.txt \
  --with pytest --with 'psd-tools[composite]' python -B -m pytest -q
```

`psd-tools[composite]` は PSD の画素レイヤーを独立に再合成するテストに使う。

- 交差する線は一筆の向きが連続し、分岐した線でのみ筆が離れることを確認する。
- 揺れのある弧と折れ角の補正で、位置のばらつきが減り、始終点と角が保たれることを確かめる。二重線や隙間の修正後に領域を再検査し、別の状態の指摘番号が拒否されることを確認する。
- 部位別の候補点から一筆を選び、各行が三次ベジェ1本で記録されることを確認する。複数のバッチで同じ端点を共有できることも調べる。
- 袖口を描く直前と直後で、腕の隠れる区間だけが消えることを確認する。自己交差のある一筆を拒否した場合には途中の結果を保存しない。
- 複数のクリップ層を重ねても下地の半透明の縁が濃くならないことを確認する。
- PSD を開き直し、フォルダー階層とマスクを確認する。マスクを外した状態で元の画素が残っていることを確かめる。
- PSD の統合画像、JSON の再生結果、原寸 PNG の画素を比較する。PSD の各層から再合成するときは、描画モードと不透明度を確認し、整数への丸めを考慮する。
- 筆の途中表示で色が累積しないこと、短い目標秒数でも全筆の終点にフレームが割り当てられることを確認する。実際に MP4 を復号して筆の向きと最終フレームを照合する。

## 制作例での確認

同じ画角で線画、ベタ、影、仕上げの比較画像を残す。全体では表情の読みやすさ、拡大時は目、指、毛先、装飾の境界を確認する。検証に使った素材と生成物は配布スキルやコミットに含めない。

動画では不透明度30%の下絵が一度に表示され、清書を終えると隠れることを確認する。各工程の切り替わりと終端を確認し、記録した操作とフレーム数が対応することを確かめる。
