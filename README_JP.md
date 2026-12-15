# IRIS-PSE-Detection

[![PyPI version](https://badge.fury.io/py/iris-pse-detection.svg)](https://pypi.org/project/iris-pse-detection/)
[![CI](https://github.com/tokoroten/iris-pse-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/tokoroten/iris-pse-detection/actions/workflows/ci.yml)

[IRIS](https://github.com/electronicarts/IRIS) の Python 移植版 - Electronic Arts が開発した光過敏性てんかんリスク検出ライブラリです。

IRIS は、光過敏性てんかんを持つ人々に発作を引き起こす可能性のあるフラッシュパターンを動画コンテンツから検出・解析します。本パッケージは EA の IRIS を Python に移植したもので、検出ロジックと既定の閾値はオリジナルに従っています（EA はこれを「公開されているガイドラインに基づく」と説明しています）。IRIS も本移植版も、W3C WCAG や ISO 9241-391 などの規格への準拠を認証・検証したものではありません。

## インストール

```bash
pip install iris-pse-detection
```

または開発用:

```bash
git clone https://github.com/tokoroten/iris-pse-detection
cd iris-pse-detection
uv sync
```

## 使い方

### コマンドライン

```bash
# pip インストール後
iris video.mp4

# または uv 経由
uv run iris video.mp4
```

### Python API

```python
from iris_pse_detection import VideoAnalyser, Configuration

config = Configuration()
analyser = VideoAnalyser(config)
result = analyser.analyse_video("video.mp4")
print(result.overall_result)
```

## 機能

- **輝度フラッシュ検出** - 明暗の急激な変化を検出
- **赤色飽和フラッシュ検出** - 危険な赤色フラッシュを検出
- **1秒スライディングウィンドウ** - 遷移回数の追跡
- **拡張失敗検出** - 4秒以上の連続違反を検出
- **パターン検出** (オプション) - 縞模様などの危険なパターンを検出

## 技術仕様

- EA IRIS (C++) の Python 移植
- Python 3.10 以上対応

## 依存関係

- numpy >= 1.22
- opencv-python >= 4.10.0.84

## 精度に関する注意

C++ と Python/NumPy の浮動小数点演算の精度差により、オリジナルの IRIS と結果が微妙に異なる場合があります。この差異は非常に小さく、検出閾値の境界付近でのみ発生します。

## 謝辞

このプロジェクトは、Electronic Arts Inc. が BSD 3-Clause License で公開した [IRIS](https://github.com/electronicarts/IRIS) の Python 移植版です。

## 免責事項

本ソフトウェアは情報提供のみを目的としており、動画コンテンツの安全性を確保する唯一の方法として使用すべきではありません。本実装はオリジナルの IRIS ライブラリに基づいていますが、精度や規格への準拠について保証するものではありません。本番環境での使用には、アクセシビリティの専門家への相談と適切なテストを必ず実施してください。

## ドキュメント

- [使用ガイド](docs/USAGE_JP.md) - 結果の読み方と設定の詳細

## リンク

- [PyPI パッケージ](https://pypi.org/project/iris-pse-detection/)
- [GitHub リポジトリ](https://github.com/tokoroten/iris-pse-detection)
- [オリジナル IRIS (C++)](https://github.com/electronicarts/IRIS)

## ライセンス

MIT License - 詳細は [LICENSE](LICENSE) を参照してください。
