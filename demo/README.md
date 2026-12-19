# 演示视频

`demo.mp4` 是 22 秒、1920×1080、H.264 的无声演示视频。画面中的推理结果来自 `src/predict.py` 的真实输出，模型指标来自 `results.json`。

视频内容：

1. 题目与模型概览；
2. 真实垃圾短信示例（p(spam)=0.9982）；
3. 真实正常短信示例（p(spam)=0.0053）；
4. 最终融合模型与测试集指标；
5. 代码、数据、报告与 GitHub Release 信息。

重新生成：

```powershell
python scripts/make_demo_video.py
```

如果只做静态展示，可以使用 `artifacts/figures/fig10_demo_poster.png`（展示最终指标的画面）。
