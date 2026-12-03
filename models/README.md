# Model Weights

Place the external identity-recognition weights in this directory, or set
`KEYAVATAR_MODEL_ROOT` to another directory with the same layout. Model
checkpoints are ignored by Git.

Required for the paper-mainline training/evaluation metric:

```text
facenet_pytorch/20180402-114759-vggface2.pt
```

[Download the FaceNet VGGFace2 checkpoint](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt).

Optional for multi-recognizer robustness evaluation:

```text
insightface/buffalo_l/w600k_r50.onnx
adaface/cvlface_adaface_ir50_ms1mv2/pretrained_model/model.pt
```

See [InsightFace](https://github.com/deepinsight/insightface) and [AdaFace](https://github.com/mk-minchul/AdaFace) for the optional recognizers.
