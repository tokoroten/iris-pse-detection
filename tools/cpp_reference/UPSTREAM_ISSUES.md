# EA IRIS（C++ オリジナル）で見つけた問題

Python 移植と C++ の一致性を確認する過程で見つけた、上流 [electronicarts/IRIS](https://github.com/electronicarts/IRIS) の不具合や疑わしい挙動の記録です。
対象は 6b901de（2026-12 リリース）で、行番号もこのコミットのものです。

本パッケージは一致性を優先しており、ここに挙げた挙動も原則としてそのまま再現しています（「移植」欄）。
ただし U-01、U-02、U-16 は移植側で修正済みで、上流に PR を出しています。
上流に PR を出すかどうかは「PR」欄で判断します。

一致性確認の参照ビルドは、6b901de に U-01、U-02、U-16 の修正を加えた
[tokoroten/IRIS `iris-py-reference`](https://github.com/tokoroten/IRIS/tree/iris-py-reference)（66a3b3d）です。
この参照ビルドと、`make_test_videos.py` の合成動画 18 本、上流テスト動画 15 本、issue #1 の動画 5 本で、`compare.py --strict` を実行しました。
framedata.csv と pattern_metrics.csv はバイト単位で一致しています。

上流の状況：

- 外部からの PR は、#2（macOS プリセット）がマージ、#6（綴り修正）がクローズ、#12 がオープン中。
- main へのマージは主に社内同期（"Sync with internal development"）。
- そのため、外部 PR は小さく明確なものに絞るのがよい。

## 判定に影響するもの

### U-01 パターン検出の縮小が INTER_AREA ではなく INTER_LINEAR になっている

- **場所:** `src/PatternDetection.cpp:159`, `:190`
- **内容:**
  - `cv::resize(src, dst, scaleSize, cv::INTER_AREA)` の第 4 引数は補間方式ではなく `fx` で、`dsize` を指定しているため無視される。
  - その結果、実際の補間は既定の `INTER_LINEAR` になる。
  - コメント（"Best interpolation to avoid aliasing"）からは INTER_AREA を意図しているとわかる。
  - 縞模様は縮小でエイリアシングを起こしやすく、判定が変わる。
  - 例: 640×360 で幅 12 px の縞 16 本の場合、LINEAR では面積 30.35%・16 成分で有害、AREA では 17.66%・10 成分で有害でない。
- **影響:**
  - 上流テスト動画 15 本で変わるのは、Hypno Spiral Small.mp4 のパターン失敗フレーム数だけ（482 → 499）。
  - ほかの動画は幅 480 px 以下で、縮小されない。
  - 全体判定はどの動画でも変わらない。
  - 上記の 640×360 の例のように、LINEAR のほうが実際の面積（30%）に近い入力もある。そのため PR には「明示的に INTER_LINEAR にする」という代案も書いた。
- **移植:** 修正済み。INTER_AREA を使う（`pattern_detection.py` の `detect_pattern` と `_color_fallback`）。
- **PR:** [electronicarts/IRIS#16](https://github.com/electronicarts/IRIS/pull/16)。上流 gtest の結果は修正前と同じ（88 passed / 29 skipped）。

### U-02 解析ループの番号ずれ（最初のフレームが位置 1、最後のフレームが解析されない）

- **場所:** `src/VideoAnalyser.cpp:173-215`
- **内容:**
  - `numFrames = startFrame` から始まり、最初の `while (frame.empty()) { read; numFrames++; }` で 1 になる。
  - そのため、最初のフレームは位置 1（CSV の Frame=2、タイムスタンプ 1/fps）として解析される。
  - ループ条件 `numFrames < endFrame` により、最後のフレームが解析されない（N フレームの動画で N−1 フレーム）。
  - 1.1.x の C++（`numFrames = 0` から開始）にはなかった、6b901de で入った退行。
- **確認:** Docker で C++ をビルドして確認済み。109 フレームの動画で CSV は Frame=2〜109 の 108 行。
- **影響:**
  - 全動画で 1 フレーム目と最終フレームが解析されるようになる。
  - パターン検出は間引きの位相がずれるため、失敗フレーム数が変わる。例: AreaTest 6 → 7、Hypno Spiral 482 → 474。
  - 全体判定はどの動画でも変わらない。
- **移植:** 修正済み。最初のフレームを位置 `start`（Frame=start+1、時刻 0）として、範囲の最後まで解析する（`video_analyser.py` `analyse_video`）。
- **PR:** [electronicarts/IRIS#17](https://github.com/electronicarts/IRIS/pull/17)。
  - 空フレームを読み飛ばすループに `endFrame` の上限を付けたので、U-06 の無限ループも解消する。
  - 上流 gtest の結果は修正前と同じ（88 passed / 29 skipped）。

### U-03 `shiftPeakCoords` のインデックスから座標への変換がずれている

- **場所:** `src/PatternDetection.cpp:1548-1625`（呼び出しは `:505-535`）
- **内容:** ピーク位置は「DFT 用にパディングした magnitude を平坦化し、最大要素（通常は DC 成分）を 1 つ削除した配列」の添字だが、次の 2 点で座標がずれる。
  - **幅の食い違い:** 添字をパディングしていない偶数幅 `imgWidth = 2*center.x` で `y = idx / imgWidth`, `x = idx % imgWidth` と分解している。`getOptimalDFTSize` で幅が広がると、行・列の対応がずれる。例: 640×360 は 70% に縮小した 448×252 が 450×256 に、1920×1080 は 1344×756 が 1350×768 にパディングされる。幅 480 を超える一般的な解像度は、ほぼ該当する。
  - **添字の 1 つずれ:** 削除した要素より後ろの添字は 1 つ前にずれている。
  - 影響: 除去するピークの位置が本来の周波数からずれるため、パターン領域の推定精度が下がる。
- **移植:** 再現。
- **PR:** 要検討。修正すると検出結果が広く変わるため、効果の検証が必要。

### U-04 `findPeaks` が最後のピークを落とし、先頭に 0 を入れる

- **場所:** `src/PatternDetection.cpp:294`, `:347-350`, `:366-367`
- **内容:**
  - `truePeaks[0] = 0` のまま、ピークを `numpeaks++` の後に `truePeaks[numpeaks]` へ書き込み、最後に `resize(numpeaks)` している。
  - その結果、戻り値は `[0, p1, …, p(n-1)]` となり、最後のピークが欠けて添字 0 が混ざる。
  - `indx[numpeaks]` 側（正しい配列）は計算されているのに、`indx = truePeaks` で上書きされている。
  - ピーク数が `size/2` に達すると `truePeaks[numpeaks]` が範囲外への書き込みになる（未定義動作）。
- **移植:** 再現（範囲外書き込みは無視）。
- **PR:** 候補（`indx` を使う修正は小さい）。ただし検出結果が変わる。

### U-05 `findPeaks` の右側最小値がピーク直後の上り区間でしか更新されない

- **場所:** `src/PatternDetection.cpp:324-334`
- **内容:**
  - `rightMin` をピーク値で初期化し、`signal[ahead2-1] < signal[ahead2]`（上り）の間しか更新しない。
  - そのため、平坦な区間の中の孤立したピークや、信号の末尾近くのピークは prominence が 0 になり、検出されない。
  - 一般的な prominence の定義（次の高いピークまでの最小値）とは異なる。
- **移植:** 再現。
- **PR:** 要検討（U-04 とまとめて扱うのがよい）。

### U-16 画面全体を覆う縞模様が検出されない

- **場所:** `src/PatternDetection.cpp:700-702`（`getPatternComponents`）
- **内容:**
  - 0/1 のパターンマスクを `* 255` したあと、`cv::normalize(..., NORM_MINMAX, CV_16UC1)` で 16 ビットにしている。
  - マスクが全画素 1（縞が画面全体を覆う）だと最小値と最大値が等しく、正規化で全画素 0 になる。
  - その結果、`bitwise_and` 後のパターンが全部 0 になり、明部の輪郭が見つからず、縞の数は 0 になる。
  - 例: 300×300、幅 12 px の白黒縦縞（60 フレーム）は、縞 0 本・パターン失敗 0 フレームで Pass。右側 60 px を黒くしただけの動画は、19 本・57 フレームで Fail。
  - 再現動画は `make_test_videos.py` の `pat_fullframe_300.avi` と `pat_nearfull_300.avi`。
- **確認:** 上流の C++ でも再現（Pass・0 フレーム）。修正後は Fail・54 フレーム。修正しても既存の 36 本の出力は変わらない。
- **移植:** 修正済み。0/1 のマスクを直接 0/65535 にする（`pattern_detection.py` `_get_pattern_components`）。
- **PR:** [electronicarts/IRIS#18](https://github.com/electronicarts/IRIS/pull/18)。正規化をやめ、`patternMask.convertTo(patternMask, CV_16UC1, BIT16_MAX)` で 0/1 を直接 0/65535 にする。部分マスクでは値が変わらない。

## 境界条件・未定義動作

### U-06 読めない動画で無限ループ

- **場所:** `src/VideoAnalyser.cpp:176-180`
- **内容:** `while (frame.empty()) { video.read(frame); numFrames++; }` に終了条件がない。開けるが 1 フレームも読めない動画で止まらない。
- **移植:** 最初の読み込みに失敗したら例外を出す。
- **PR:** U-02 の [#17](https://github.com/electronicarts/IRIS/pull/17) で、ループに `endFrame` の上限を付けて解消。

### U-07 `fillGaps` で全輪郭の面積が 0 だと添字 −1 を参照する

- **場所:** `src/PatternDetection.cpp:1917-1934`
- **内容:** `maxContourIndex = -1` のまま `distanceMapContours[maxContourIndex]` を参照する（未定義動作）。
- **移植:** Python では添字 −1 になり、最後の輪郭が使われる。
- **PR:** 低優先。

### U-08 1×1 の画像で空配列の `max_element` を参照する

- **場所:** `src/PatternDetection.cpp:424-426`
- **内容:** 最大要素を削除した後の空配列に対して `*std::max_element` を評価する。
- **移植:** Python では `ValueError`。
- **PR:** 低優先。

### U-09 フレーム範囲の検証が不完全

- **場所:** `src/VideoAnalyser.cpp:352-373`, `:337`
- **内容:**
  - `endFrame >= frameCount` を拒否するため、最後のフレームまでを明示的に指定できない。
  - `endFrame <= startFrame` を検証しておらず、`frameCount` が負になり、`unsigned` の `TotalFrame` や `reserve` に渡る。
- **移植:** `end <= start` は拒否する（C++ との意図的な差）。
- **PR:** 候補（小さい修正）。

### U-17 解析がコンテナの報告するフレーム数で打ち切られ、読み切れなくても正常に終わる

- **場所:** `src/VideoAnalyser.cpp:203`（ループ条件）、`:329-337`（`frameCount` と `endFrame`）
- **内容:**
  - `endFrame` の既定値は `CAP_PROP_FRAME_COUNT` で、ループは `numFrames < endFrame` で止まる。
  - このフレーム数はコンテナによっては推定値（尺 × fps）で、実際より少ないと末尾が解析されない。
  - 逆に途中でデコードできなくなると、ループが黙って終わり、解析した部分だけの結果が正常な結果として出る。
  - 6b901de より前は、読めるかぎり最後まで解析していた。
  - フレーム数が 0 と報告されると `endFrame` が 0 になり、1 フレームも解析せずに Pass になるはず（コードからの推測で未確認）。
- **移植:** C++ との意図的な差。
  - 終了フレームを指定しなければ、動画の最後まで読む。報告されたフレーム数と違えば警告を出し、結果の `TotalFrames`・`FrameEnd` は実際に読んだ数にする。
  - 指定した範囲を最後まで読めなければ例外にする（CLI の終了コード 3）。
  - 通常の動画では C++ と出力は変わらない。
- **PR:** Issue 向き。打ち切るか、読み切るか、失敗にするかは上流の方針次第。フレーム数 0 の件は再現できれば PR 候補。

### U-18 開始フレームへのシークの失敗を確認していない

- **場所:** `src/VideoAnalyser.cpp:336`
- **内容:** `video.set(cv::CAP_PROP_POS_FRAMES, startFrame)` の戻り値を見ていない。シークできない動画では先頭から読むのに、フレーム番号は `startFrame` から振られる。
- **移植:** 再現。
- **PR:** Issue 向き（低優先）。

### U-10 `avg_frame_rate` が 0/0 の場合

- **場所:** `src/VideoAnalyser.cpp:422`
- **内容:** `round(num / (float)den)` が NaN になり、int への変換が未定義動作になる。−1 を返して OpenCV の値で再試行する経路に乗らない。
- **移植:** 有限でない FPS は 0 とし、解析前にエラーにする。
- **PR:** 低優先。

## 実害のない誤り・不整合

### U-11 `SetOptimalCvThreads` の式が整数除算で常に 6 になる

- **場所:** `src/VideoAnalyser.cpp:308-309`
- **内容:**
  - `(1 / 270) * (size.height - 1080) + 6` は `1 / 270 == 0` のため常に 6 になる。コメントにある「4K で 10 スレッド」は実現されていない。
  - `std::round(size.height <= 1080)` も bool を丸めており、意味をなしていない。
- **移植:** Python は意図どおりの式（最大 10）を使っている。スレッド数は結果に影響しない。
- **PR:** 候補（小さい修正）。

### U-19 `ExtendedFailSeconds` と `ExtendedFailWindow` の設定が使われない

- **場所:** `src/ConfigurationParams.h:35-36`, `src/TransitionTracker.cpp:15-25`（`EXTENDED_FAIL_SECONDS` と `EXTENDED_FAIL_WINDOW` の定数を使っている）
- **内容:** `appsettings.json` の `TransitionTracker.ExtendedFailSeconds` / `ExtendedFailWindow` は読み込まれるが、拡張不合格の判定は 4 秒・5 秒の固定値で行われる。設定を変えても結果が変わらない。
- **移植:** 再現（`transition_tracker.py` の定数）。USAGE に「使われない」と明記した。
- **PR:** 候補（低優先）。設定値を使うか、設定項目を削除するか。

### U-12 `getHarmonicPeaks` が計算結果を捨てている

- **場所:** `src/PatternDetection.cpp:1705-1756`
- **内容:** 倍音ピークを計算するが `return peaksIndex;` で入力をそのまま返しており、計算は無駄になっている。呼び出し側の `harmonicPeaks.size() > 1` の分岐も実質的に意味がない。
- **移植:** 計算を省略。
- **PR:** 低優先（意図の確認が必要）。

### U-13 `getPartitionsFirstElementsandMax` の「Max」が最大値でない場合がある

- **場所:** `src/MathUtils.h:56-58`, `:100-102`
- **内容:** 末尾の値は `partitionSize * p - 1` 番目の順序統計量で、要素数が `p` で割り切れないと最大値にならない。閾値計算（`highlightPatternArea`、`removeNoiseCD` など）に使われている。
- **移植:** 再現。
- **PR:** 要検討（修正すると結果が変わる）。

### U-14 設定のコメント "MinStripes 8 (W3C guideline: 8 or more)" が不正確

- **場所:** `config/appsettings.json:13`
- **内容:**
  - WCAG 2.x には縞パターンの基準がない。
  - 8 という値の出典は Harding ら / Wilkins ら（2005）で、意味は「静止パターンは明暗 8 ペアまで可」。
  - 一方 IRIS は明縞と暗縞を合計して数えており（`PatternDetection.cpp:813`）、単位も境界も出典と異なる。
- **移植:** 値はそのまま。README と USAGE の記述を修正した。
- **PR:** 候補（コメントのみの修正）。

### U-15 赤色フラッシュの定義が WCAG 2.0 時点のもの

- **場所:** `src/RedSaturation.cpp`, `config/appsettings.json`（RedSaturation）
- **内容:** `(R-G-B)×320 > 20` は WCAG 2.0 の定義。WCAG 2.1（2022 年更新）と 2.2 では、ISO 9241-391 由来の CIE 1976 UCS 上の Δu′v′ > 0.2 に変わっている。不具合ではなく仕様の古さ。
- **移植:** 再現。
- **PR:** なし（Issue での問題提起なら可）。
