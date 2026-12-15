# IRIS-PSE-Detection 使用ガイド

IRIS-PSE-Detection は EA の [IRIS](https://github.com/electronicarts/IRIS) を Python に移植したもので、上流のコミット 6b901de に追従しています。意図的に C++ 版と挙動を変えている点は、[C++ 版 IRIS との違い](#c-版-iris-との違い) にまとめています。

## 基本的な使い方

### コマンドライン

```bash
# フラッシュの解析
iris video.mp4

# result.json と frameData.json も出力する
iris video.mp4 --json

# 危険な縞模様（パターン）も検出する
iris video.mp4 --pattern-detection

# 解析前にフレームを 50% に縮小する（高速だが精度は下がる）
iris video.mp4 --resize 0.5
```

| オプション | 意味 |
|-----------|------|
| `-c DIR`, `--config DIR` | `appsettings.json` のあるディレクトリ（既定: カレントディレクトリ）。ファイルがなければ既定値で解析する |
| `-j`, `--json` | CSV に加えて `result.json` と `frameData.json` を出力する |
| `-o DIR`, `--output DIR` | 出力先ディレクトリ（既定: `Results/`） |
| `--pattern-detection` | パターン検出を有効にする（既定は無効） |
| `--resize P` | 解析前にフレームを比率 `P` でリサイズする |

#### 終了コード

パイプラインでの合否判定には終了コードを使ってください。

| コード | 意味 |
|-------|------|
| 0 | `Pass` |
| 1 | `Fail`（有害な動画） |
| 2 | `PassWithWarning` |
| 3 | エラー（動画が見つからない・読めない、`appsettings.json` の値が不正、解析中のエラー） |

### Python API

```python
from iris_pse_detection import AnalysisResult, Configuration, VideoAnalyser

config = Configuration()
config.pattern_detection_enabled = True
analyser = VideoAnalyser(config)
result = analyser.analyse_video("video.mp4")

if result.overall_result == AnalysisResult.Fail:
    print("有害:", [r.name for r in result.results])
```

`analyse_video` の引数は次のとおりです。

| 引数 | 意味 |
|------|------|
| `source_video` | 動画のパス |
| `output_json` | `result.json` と `frameData.json` も出力する（既定 `False`） |
| `progress_callback` | フレームごとに進捗（0〜100 の %）を渡して呼ばれる。動画がフレーム数を報告しない場合は呼ばれない |
| `start_frame` | 解析を始めるフレームの位置（0 始まり、既定 0） |
| `end_frame` | 解析を止める位置。範囲は `start_frame` ≤ 位置 < `end_frame`。動画が報告するフレーム数より小さい必要がある |

動画を開けない・読めない場合と、指定した範囲を最後まで読めなかった場合は `RuntimeError` を送出します。範囲の指定が不正な場合は `ValueError` を送出します。

### 解析されるフレーム

- `end_frame` を指定しなければ、動画の最後まで読みます。コンテナによってはフレーム数が推定値なので、報告されたフレーム数では打ち切りません。実際に読めた数と違う場合は標準エラーに警告を出し、`TotalFrames` と `FrameEnd` には実際に読んだ数を入れます。
- `end_frame` を指定すると、そこで止めます。動画がそれより先に終わった場合は、範囲の一部だけの結果を返さずにエラーにします（終了コード 3）。
- 最初に解析するフレームには比較する前のフレームがないので、フラッシュの差分は 0 になります。

---

## 結果の読み方

### 全体結果 (`AnalysisResult`)

`result.overall_result` は次のいずれかです。

| 値 | 意味 |
|---|------|
| `Pass` | 問題なし |
| `PassWithWarning` | フラッシュの上限に近いフレームはあったが、不合格のフレームはない |
| `Fail` | 不合格。理由は `result.results` に入る（下表） |

`result.results` には、見つかった不合格の種類が入ります（不合格でなければ空）。

| 値 | 意味 |
|---|------|
| `LuminanceFlashFailure` | 1 秒間の輝度（明るさ）のフラッシュが多すぎる |
| `LuminanceExtendedFlashFailure` | 上限に近い輝度のフラッシュが 5 秒中 4 秒続いた |
| `RedFlashFailure` | 1 秒間の飽和赤色のフラッシュが多すぎる |
| `RedExtendedFlashFailure` | 上限に近い赤色のフラッシュが 5 秒中 4 秒続いた |
| `PatternFailure` | 危険な縞模様 |

### フレームごとのフラッシュ結果 - `FlashResult`

`LuminanceFrameResult` と `RedFrameResult` で使われます。

| 値 | コード | 意味 |
|---|--------|------|
| `Pass` | 0 | 安全 |
| `PassWithWarning` | 1 | 直近 1 秒の遷移が 4 回以上 |
| `ExtendedFail` | 2 | 延長不合格（[フラッシュ検出](#フラッシュ検出) を参照） |
| `FlashFail` | 3 | 直近 1 秒の遷移が 6 回を超えた |

### フレームごとのパターン結果 - `PatternResult`

`PatternFrameResult` で使われます。

| 値 | コード | 意味 |
|---|--------|------|
| `Pass` | 0 | 危険なパターンなし |
| `Fail` | 1 | 危険なパターン（[パターン検出](#パターン検出) を参照） |

---

## 結果オブジェクトの構造

```python
result = analyser.analyse_video("video.mp4")

result.overall_result        # AnalysisResult: Pass、PassWithWarning、Fail のいずれか
result.results               # list[AnalysisResult]: 不合格の種類
result.total_frames          # 解析したフレーム数
result.frame_start           # 最初に解析したフレームの位置
result.frame_end             # 最後に解析したフレームの次の位置
result.video_len             # 動画の長さ（ミリ秒）
result.analysis_time         # 処理時間（ミリ秒）

# 輝度フラッシュ
result.total_luminance_incidents.flash_fail_frames         # FlashFail のフレーム数
result.total_luminance_incidents.extended_fail_frames      # ExtendedFail のフレーム数
result.total_luminance_incidents.pass_with_warning_frames  # PassWithWarning のフレーム数
result.total_luminance_incidents.total_failed_frames       # FlashFail + ExtendedFail

# 赤色フラッシュ（同じ構造）
result.total_red_incidents.flash_fail_frames
result.total_red_incidents.extended_fail_frames
result.total_red_incidents.pass_with_warning_frames
result.total_red_incidents.total_failed_frames

# パターン検出
result.pattern_fail_frames   # PatternFrameResult が 1 のフレーム数
```

---

## 出力ファイル

ファイルは `<出力先>/<動画ファイル名>/` に書き出されます（例: `Results/video.mp4/`）。

### CSV 出力 (`framedata.csv`)

常に出力されます。解析したフレームごとに 1 行です。列の並びは C++ 版 IRIS に合わせており、今後も列が途中に追加されることがあるので、列名で読んでください。

| 列 | 説明 |
|----|------|
| `Frame` | フレーム番号。1 始まり（位置 + 1） |
| `TimeStamp` | フレームの時刻（`HH:MM:SS.ffffff`）。位置 / FPS |
| `AverageLuminance` | フレームの平均相対輝度（0〜1） |
| `FlashAreaLuminance` | 輝度が変化した面積の割合（%） |
| `AverageLuminanceDiff` | 前フレームからの平均輝度の変化。変化した面積が 25% 未満なら 0 |
| `AverageLuminanceDiffAcc` | 同じ向き（明るくなる／暗くなる）の輝度変化の累積 |
| `AverageRed` | フレームの平均赤色飽和度 |
| `FlashAreaRed` | 赤色飽和度が変化した面積の割合（%） |
| `AverageRedDiff` | 前フレームからの平均赤色飽和度の変化。変化した面積が 25% 未満なら 0 |
| `AverageRedDiffAcc` | 同じ向きの赤色飽和度の変化の累積 |
| `LuminanceTransitions` | 直近 1 秒の輝度の遷移回数 |
| `RedTransitions` | 直近 1 秒の赤色の遷移回数 |
| `LuminanceExtendedFailCount` | 直近 5 秒のうち、1 秒あたりの輝度の遷移が 4〜6 回だったフレーム数 |
| `RedExtendedFailCount` | 赤色について同じもの |
| `LuminanceFrameResult` | `FlashResult` のコード（0〜3） |
| `RedFrameResult` | `FlashResult` のコード（0〜3） |
| `PatternArea` | 危険なパターンが覆う面積の割合（%） |
| `PatternDetectedLines` | 危険なパターンで数えた明暗の縞の本数 |
| `PatternLumDiff` | 明るい縞と暗い縞の平均輝度の差 |
| `PatternFrameResult` | `PatternResult` のコード（0〜1） |

- 小数は C++ 版 IRIS と同じく小数点以下 6 桁で書きます（`std::to_string` と同じ）。
- 改行はどの OS でも LF です。
- `PatternArea`、`PatternDetectedLines`、`PatternLumDiff` は、危険なパターンが見つかったフレームにだけ値が入ります。パターン検出は一部のフレームでしか実行しないので、`PatternFrameResult` が 1 でもこれらの列が 0 のフレームがあります。

### JSON 出力 (`result.json`)

`--json` または `output_json=True` で出力されます。

```json
{
  "VideoLen": 10500.0,
  "AnalysisTime": 1234,
  "TotalFrames": 315,
  "FrameStart": 0,
  "FrameEnd": 315,
  "OverallResult": "Fail",
  "Results": ["LuminanceFlashFailure"],
  "TotalLuminanceIncidents": {
    "ExtendedFailFrames": 0,
    "FlashFailFrames": 45,
    "PassWithWarningFrames": 5,
    "TotalFailedFrames": 45
  },
  "TotalRedIncidents": {
    "ExtendedFailFrames": 0,
    "FlashFailFrames": 0,
    "PassWithWarningFrames": 0,
    "TotalFailedFrames": 0
  },
  "PatternFailFrames": 0
}
```

キーは結果オブジェクトの属性に対応しています。

- `Results` には見つかった不合格の種類が入り、合格なら空です。
- 警告は C++ 版 IRIS と同じく、`OverallResult` と `PassWithWarningFrames` で表し、`Results` には入りません。

### JSON 出力 (`frameData.json`)

`--json` または `output_json=True` で出力されます。2 つのリストを持ちます。

- `NonPassFrameData`: 合格でなかったフレーム。項目は CSV と同じです（`PatternLumDiff` は除く）。
- `LineGraphFrameData`: すべてのフレーム。`Frame`、遷移回数、3 つのフレーム結果だけを持ちます。

構造は C++ 版 IRIS の `frameData.json` とは異なります。

---

## 検出のしくみ

### フラッシュ検出

各フレームを前のフレームと比べます。相対輝度と飽和赤色のそれぞれについて、次の手順で判定します。

1. フレームの 25% 以上（`AreaProportion`）が変化したときだけ、変化として数えます。
2. 同じ向き（明るくなる／暗くなる）の変化を累積します。
   - 累積が相対輝度で 0.1（`RelativeLuminanceFlashThreshold`）、赤色で 20（`FlashThreshold`）に達すると、遷移を 1 回と数えます。
   - 輝度の場合は、2 つのフレームのうち暗いほうが 0.8 未満（`RelativeDarkLuminanceThreshold`）であることも条件です。
   - 向きの反対な遷移 2 回で、フラッシュ 1 回になります。
3. 直近 1 秒の遷移回数で、各フレームを判定します。
   - 6 回を超えると（`MaxTransitions`。フラッシュ 3 回超）`FlashFail` です。
   - 4 回以上（`WarningTransitions`）で `PassWithWarning` です。
   - 1 秒あたり 4〜6 回（`MinTransitions`〜`MaxTransitions`）が直近 5 秒のうち 4 秒続くと `ExtendedFail` です。この 4 秒と 5 秒は C++ 版 IRIS と同じく固定で、`ExtendedFailSeconds` と `ExtendedFailWindow` は読み込まれますが使われません。

### パターン検出

パターン検出は既定では無効です。`--pattern-detection`、`config.pattern_detection_enabled = True`、`"PatternDetectionEnabled": true` のいずれかで有効にします。

1. 幅 480 px（`MinimumScalableResolutionWidth`）を超えるフレームは、70%（`FrameScaleFactor`）に縮小します。
2. 輝度をフーリエ変換して、周期的な構造を探します。それがフレームの 15%（`MinimumRelevantArea`）未満なら、パターンなしとします。
3. 次の 3 つをすべて満たすと、そのパターンを**危険**とします。
   - フレームの 25% 以上を覆っている（`AreaProportion`）。
   - 明るい縞と暗い縞を合わせて 8 本以上ある（`MinStripes`）。色の多いフレームで輝度だけでは縞が足りない場合は、色チャンネルでも数えます。
   - 明るい縞が暗い縞より 0.8 以上明るい（`LuminanceDifference`）。
4. すべてのフレームを検査するわけではありません。
   - 時間窓は `TimeThreshold` × FPS フレームです（30 fps なら 15 フレーム）。
   - 窓 1 つあたり約 5 フレームを検査します。対象は位置が (窓 + 4) // 5 の倍数のフレームで、30 fps なら 3 フレームおきです。
5. 窓の中で**危険なフレームが 2 つ以上**見つかっている間、そのフレームは不合格（`PatternFrameResult` が 1）になります。
   - そのため 30 fps では、3 フレーム離れた 2 つの検査フレームでパターンが見つかった時点で不合格です。
   - パターンが 0.5 秒続く必要はありません。

---

## 設定

### Python

| 属性 | 既定値 | 説明 |
|------|-------|------|
| `luminance_flash_threshold` | 0.1 | 遷移と数える輝度変化の累積 |
| `luminance_dark_threshold` | 0.8 | 輝度の遷移には、暗いほうのフレームがこれ未満である必要がある |
| `red_flash_threshold` | 20.0 | 遷移と数える赤色飽和度の変化の累積 |
| `red_dark_threshold` | 321.0 | 赤色について同じもの。赤色飽和度は 320 を超えないので、既定では遷移を妨げない |
| `area_proportion` | 0.25 | 変化が必要な面積の割合 |
| `max_transitions` | 6 | 1 秒の遷移がこれを超えると不合格 |
| `min_transitions` | 4 | 延長不合格の範囲の下限 |
| `warning_transitions` | 4 | 1 秒の遷移がこの回数以上で警告 |
| `extended_fail_seconds` | 4 | 使われない（C++ 版 IRIS と同じく 4 秒で固定） |
| `extended_fail_window` | 5 | 使われない（C++ 版 IRIS と同じく 5 秒で固定） |
| `pattern_detection_enabled` | False | パターン検出を有効にする |
| `pattern_min_stripes` | 8 | 危険なパターンに必要な明暗の縞の本数 |
| `pattern_time_threshold` | 0.5 | パターンの時間窓（秒） |
| `pattern_area_proportion` | 0.25 | 危険なパターンが覆う必要のある面積の割合 |
| `pattern_relevant_area` | 15.0 | これ未満（%）ならパターンなしとする面積 |
| `pattern_scale_factor` | 70.0 | 幅の広いフレームの縮小率（%、整数として扱う） |
| `pattern_minimum_scalable_width` | 480 | パターン検出でこれより幅の広いフレームを縮小する |
| `pattern_luminance_difference` | 0.8 | 明るい縞と暗い縞の輝度差の下限 |
| `frame_resize_enabled` | False | 解析前にフレームをリサイズする |
| `frame_resize_proportion` | 0.2 | リサイズの比率 |
| `results_path` | `"Results/"` | 出力先ディレクトリ |

```python
config = Configuration()
config.area_proportion = 0.30            # フレームの 30% の変化を要求する
config.pattern_detection_enabled = True
result = VideoAnalyser(config).analyse_video("video.mp4")
```

### `appsettings.json`

`Configuration.from_json(ディレクトリ)` と `iris -c ディレクトリ` は、C++ 版 IRIS と同じキーを読みます。書かれていないセクションやキーは既定値のままです。

```json
{
  "Luminance": { "RelativeLuminanceFlashThreshold": 0.1, "RelativeDarkLuminanceThreshold": 0.8 },
  "RedSaturation": { "FlashThreshold": 20, "RedDarkThreshold": 321 },
  "FlashDetection": { "AreaProportion": 0.25 },
  "TransitionTracker": {
    "MaxTransitions": 6, "MinTransitions": 4, "ExtendedFailSeconds": 4,
    "ExtendedFailWindow": 5, "WarningTransitions": 4
  },
  "PatternDetection": {
    "MinStripes": 8, "TimeThreshold": 0.5, "AreaProportion": 0.25,
    "MinimumRelevantArea": 15.0, "FrameScaleFactor": 70.0,
    "MinimumScalableResolutionWidth": 480, "LuminanceDifference": 0.8
  },
  "VideoAnalyser": {
    "PatternDetectionEnabled": false, "FrameResizeEnabled": false, "ResizeFrameProportion": 0.2
  },
  "ResultsPath": "Results/"
}
```

- C++ 版 IRIS と同じく、コメント（`//`）を書けます。
- 読み込み時にすべての値の型を確認します。
  - 数値に `null`・文字列・`NaN` が入っていたり、フラグが `true` / `false` 以外だったりすると、`ValueError` になり、CLI は終了コード 3 で終わります。
  - この確認がないと、閾値に `null` を書いたときに判定が黙って無効になってしまいます。
- `FlashDetection.sRGBValues`（256 個の数値）で、sRGB から線形値への変換表を差し替えられます。
- 次のキーは、C++ 版 IRIS と同じく読み込まれますが使われません。
  - `PatternDetection.RelativeDarkLuminanceThreshold`
  - `TransitionTracker.ExtendedFailSeconds`
  - `TransitionTracker.ExtendedFailWindow`

---

## 結果の解釈

### 安全な動画

```
Overall Result: Pass
```

### 警告付きで合格

```
Overall Result: PassWithWarning
```

1 秒あたりの遷移が 4〜6 回の時間がありましたが、不合格になるほど長くは続いていません。CLI は不合格のフラッシュがあったときにしか警告の件数を表示しないので、件数は `result.json` の `PassWithWarningFrames` で確認してください。

### 不合格の動画

```
Overall Result: Fail

Luminance Flash Failures: 45
Luminance Extended Failures: 12
Luminance Warnings: 5
```

動画に危険なフラッシュが含まれています。次の対策を検討してください。

- 明暗のコントラストを下げる
- 遷移を遅くする
- フラッシュする面積を小さくする

---

## C++ 版 IRIS との違い

38 本のテスト動画（`tools/cpp_reference/`）では、C++ 版 IRIS 6b901de と出力が完全に一致します（`framedata.csv` がバイト単位で同一）。意図的に違えているのは次の点です。詳細と上流への報告は [tools/cpp_reference/UPSTREAM_ISSUES.md](../tools/cpp_reference/UPSTREAM_ISSUES.md) にあります。

| | C++ 版 IRIS 6b901de | このパッケージ |
|---|---|---|
| パターン検出での縮小 | `INTER_AREA` を指定する引数を間違えているため `INTER_LINEAR` | `INTER_AREA`（[electronicarts/IRIS#16](https://github.com/electronicarts/IRIS/pull/16)） |
| 最初と最後のフレーム | 最初のフレームが 2 番になり、最後のフレームが解析されない | `Frame` 1 からすべて解析する（[#17](https://github.com/electronicarts/IRIS/pull/17)） |
| 画面全体を覆う縞模様 | 検出されない | 検出する（[#18](https://github.com/electronicarts/IRIS/pull/18)） |
| 動画の末尾 | コンテナが報告するフレーム数で打ち切る | 動画の最後まで読む |
| 指定した範囲を最後まで読めない場合 | 読めた部分だけの結果を返す | エラー |
| `appsettings.json` の不正な値 | 値によってエラーまたは未定義動作 | `ValueError` |

出力形式も C++ 版に合わせています。CSV の小数は 6 桁、計算は float32 で、解析中は OpenCV の Intel IPP を無効にしています（C++ 版のビルドには IPP が入っていないため）。

---

## 1.1.x からの移行

- パターン検出を IRIS 6b901de に合わせて作り直したので、パターンの判定結果が変わります。`MinStripes` の既定値は 6 から 8 になりました。
- `framedata.csv` の `PatternFrameResult` の前に `PatternLumDiff` 列を追加しました。小数は 6 桁で、改行は LF です。
- `result.json` に `FrameStart` と `FrameEnd` を追加しました。`Result` にも `frame_start` と `frame_end` を追加しました。
- `analyse_video` で `start_frame` と `end_frame` を指定できるようになりました。
- コンテナが実際より少ないフレーム数を報告しても、動画の最後まで読みます。
- 動画ファイルが見つからない場合、CLI の終了コードは 1 ではなく 3 になりました。`appsettings.json` の不正な値はエラーにします。
- フラッシュの遷移を C++ 版 IRIS と同じく float32 で計算します。結果が変わるのは、変化量が閾値の 1e-7 程度以内にある場合だけです。
- opencv-python 4.10.0.84 以降が必要です。

---

## 参考資料

以下は背景資料です。本パッケージは EA の IRIS の移植で、閾値もオリジナルのものを使っています。これらは公開ガイドラインに基づくものですが、特定の規格とは一致しておらず、規格への準拠は検証していません。

- フラッシュの閾値は WCAG 2.x や ITU-R BT.1702 とほぼ同じです。ただし面積はフレーム全体の 25% です（WCAG は視野 10° の 25%）。赤色フラッシュは WCAG 2.0 の式 `(R-G-B)x320 > 20` を使っており、WCAG 2.1 (2022) 以降の CIE 1976 UCS による定義ではありません。
- WCAG には空間パターン（縞模様）の基準はありません。IRIS のパターン閾値（0.5 秒、面積 25%、縞の本数）は Harding ら (Epilepsia, 2005) の専門家コンセンサスや Wilkins ら (2005) に関連するものです。また、IRIS は明暗のペア数ではなく、明るい縞と暗い縞を合わせた本数を数えます。

- [W3C WCAG 2.1 - 3回のせん光、または閾値以下](https://www.w3.org/WAI/WCAG21/Understanding/three-flashes-or-below-threshold.html)
- [ISO 9241-391:2016 - 人間工学](https://www.iso.org/standard/56350.html)
- [オリジナル IRIS プロジェクト](https://github.com/electronicarts/IRIS)
