# Catalog de acoperire a operatorilor (generat de scripts/catalog.py)

NU edita manual: regenerează cu `.venv/bin/python scripts/catalog.py`. Reconciliază schemele `onnx.defs` cu template-urile din `templates/ops/`.

Opset `ai.onnx` = 28, `ai.onnx.ml` = 5. Stare: **ready** (template ready sau alias de formă), **stub**, **missing** (fără template), **out-of-scope** (plan v5 §5).

**Acoperit:** 21/201 operatori în scop = **10.4%** (26 în afara scopului, 227 total).

| Operator | Domeniu | Ultima ver. | Funcție? | Stare | Notă |
|---|---|---|---|---|---|
| Abs | ai.onnx | 13 |  | ready |  |
| Acos | ai.onnx | 22 |  | missing |  |
| Acosh | ai.onnx | 22 |  | missing |  |
| Add | ai.onnx | 14 |  | ready |  |
| AffineGrid | ai.onnx | 20 | da | missing |  |
| And | ai.onnx | 7 |  | missing |  |
| ArgMax | ai.onnx | 13 |  | missing |  |
| ArgMin | ai.onnx | 13 |  | missing |  |
| Asin | ai.onnx | 22 |  | missing |  |
| Asinh | ai.onnx | 22 |  | missing |  |
| Atan | ai.onnx | 22 |  | missing |  |
| Atanh | ai.onnx | 22 |  | missing |  |
| Attention | ai.onnx | 25 | da | missing |  |
| AveragePool | ai.onnx | 22 |  | missing |  |
| BatchNormalization | ai.onnx | 15 |  | missing |  |
| Bernoulli | ai.onnx | 22 | da | out-of-scope | nedeterminist |
| BitCast | ai.onnx | 26 |  | missing |  |
| BitShift | ai.onnx | 28 |  | missing |  |
| BitwiseAnd | ai.onnx | 18 |  | missing |  |
| BitwiseNot | ai.onnx | 18 |  | missing |  |
| BitwiseOr | ai.onnx | 18 |  | missing |  |
| BitwiseXor | ai.onnx | 18 |  | missing |  |
| BlackmanWindow | ai.onnx | 17 | da | missing |  |
| Cast | ai.onnx | 28 |  | ready |  |
| CastLike | ai.onnx | 25 | da | missing |  |
| CausalConvWithState | ai.onnx | 27 | da | missing |  |
| Ceil | ai.onnx | 13 |  | missing |  |
| Celu | ai.onnx | 28 | da | missing |  |
| CenterCropPad | ai.onnx | 18 | da | missing |  |
| Clip | ai.onnx | 13 | da | missing |  |
| Col2Im | ai.onnx | 18 |  | missing |  |
| Compress | ai.onnx | 28 |  | out-of-scope | formă de ieșire dependentă de date |
| Concat | ai.onnx | 13 |  | missing |  |
| ConcatFromSequence | ai.onnx | 11 |  | missing |  |
| Constant | ai.onnx | 25 |  | missing |  |
| ConstantOfShape | ai.onnx | 25 |  | missing |  |
| Conv | ai.onnx | 22 |  | missing |  |
| ConvInteger | ai.onnx | 10 |  | missing |  |
| ConvTranspose | ai.onnx | 22 |  | missing |  |
| Cos | ai.onnx | 22 |  | missing |  |
| Cosh | ai.onnx | 22 |  | missing |  |
| CumProd | ai.onnx | 26 |  | missing |  |
| CumSum | ai.onnx | 14 |  | missing |  |
| DFT | ai.onnx | 20 |  | missing |  |
| DeformConv | ai.onnx | 22 |  | out-of-scope | backlog (indexare dependentă de date) |
| DepthToSpace | ai.onnx | 28 | da | missing |  |
| DequantizeLinear | ai.onnx | 28 |  | ready |  |
| Det | ai.onnx | 22 |  | missing |  |
| Div | ai.onnx | 14 |  | missing |  |
| Dropout | ai.onnx | 22 |  | alias | operator de formă (fără hardware) |
| DynamicQuantizeLinear | ai.onnx | 11 | da | missing |  |
| Einsum | ai.onnx | 28 |  | missing |  |
| Elu | ai.onnx | 22 | da | missing |  |
| Equal | ai.onnx | 19 |  | missing |  |
| Erf | ai.onnx | 13 |  | missing |  |
| Exp | ai.onnx | 13 |  | missing |  |
| Expand | ai.onnx | 13 |  | missing |  |
| EyeLike | ai.onnx | 22 |  | missing |  |
| Flatten | ai.onnx | 25 |  | alias | operator de formă (fără hardware) |
| Floor | ai.onnx | 13 |  | missing |  |
| GRU | ai.onnx | 22 |  | missing |  |
| Gather | ai.onnx | 13 |  | missing |  |
| GatherElements | ai.onnx | 13 |  | missing |  |
| GatherND | ai.onnx | 13 |  | missing |  |
| Gelu | ai.onnx | 20 | da | missing |  |
| Gemm | ai.onnx | 13 |  | ready |  |
| GlobalAveragePool | ai.onnx | 22 |  | missing |  |
| GlobalLpPool | ai.onnx | 22 |  | missing |  |
| GlobalMaxPool | ai.onnx | 22 |  | missing |  |
| Greater | ai.onnx | 13 |  | missing |  |
| GreaterOrEqual | ai.onnx | 16 | da | missing |  |
| GridSample | ai.onnx | 22 |  | missing |  |
| GroupNormalization | ai.onnx | 21 | da | missing |  |
| HammingWindow | ai.onnx | 17 | da | missing |  |
| HannWindow | ai.onnx | 17 | da | missing |  |
| HardSigmoid | ai.onnx | 22 | da | missing |  |
| HardSwish | ai.onnx | 22 | da | missing |  |
| Hardmax | ai.onnx | 13 |  | missing |  |
| Identity | ai.onnx | 25 |  | alias | operator de formă (fără hardware) |
| If | ai.onnx | 25 |  | missing |  |
| ImageDecoder | ai.onnx | 20 |  | out-of-scope | decodare de imagine |
| InstanceNormalization | ai.onnx | 22 |  | missing |  |
| IsInf | ai.onnx | 20 |  | missing |  |
| IsNaN | ai.onnx | 20 |  | missing |  |
| LRN | ai.onnx | 13 |  | missing |  |
| LSTM | ai.onnx | 22 |  | missing |  |
| LayerNormalization | ai.onnx | 17 | da | missing |  |
| LeakyRelu | ai.onnx | 16 | da | missing |  |
| Less | ai.onnx | 13 |  | missing |  |
| LessOrEqual | ai.onnx | 16 | da | missing |  |
| LinearAttention | ai.onnx | 27 | da | missing |  |
| Log | ai.onnx | 13 |  | missing |  |
| LogSoftmax | ai.onnx | 13 | da | missing |  |
| Loop | ai.onnx | 25 |  | missing |  |
| LpNormalization | ai.onnx | 22 |  | missing |  |
| LpPool | ai.onnx | 22 |  | missing |  |
| MatMul | ai.onnx | 13 |  | ready |  |
| MatMulInteger | ai.onnx | 10 |  | ready |  |
| Max | ai.onnx | 13 |  | ready |  |
| MaxPool | ai.onnx | 22 |  | missing |  |
| MaxRoiPool | ai.onnx | 22 |  | missing |  |
| MaxUnpool | ai.onnx | 22 |  | missing |  |
| Mean | ai.onnx | 13 |  | missing |  |
| MeanVarianceNormalization | ai.onnx | 13 | da | missing |  |
| MelWeightMatrix | ai.onnx | 17 |  | missing |  |
| Min | ai.onnx | 13 |  | ready |  |
| Mish | ai.onnx | 22 | da | missing |  |
| Mod | ai.onnx | 28 |  | missing |  |
| Mul | ai.onnx | 14 |  | ready |  |
| Multinomial | ai.onnx | 22 |  | out-of-scope | nedeterminist |
| Neg | ai.onnx | 13 |  | ready |  |
| NegativeLogLikelihoodLoss | ai.onnx | 22 | da | missing |  |
| NonMaxSuppression | ai.onnx | 11 |  | out-of-scope | formă dependentă de date; NMS rămâne în afara RTL |
| NonZero | ai.onnx | 13 |  | out-of-scope | formă de ieșire dependentă de date |
| Not | ai.onnx | 1 |  | missing |  |
| OneHot | ai.onnx | 28 |  | missing |  |
| Optional | ai.onnx | 28 |  | missing |  |
| OptionalGetElement | ai.onnx | 28 |  | missing |  |
| OptionalHasElement | ai.onnx | 28 |  | missing |  |
| Or | ai.onnx | 7 |  | missing |  |
| PRelu | ai.onnx | 16 | da | missing |  |
| Pad | ai.onnx | 25 |  | missing |  |
| Pow | ai.onnx | 15 |  | missing |  |
| QLinearConv | ai.onnx | 10 |  | missing |  |
| QLinearMatMul | ai.onnx | 21 |  | ready |  |
| QuantizeLinear | ai.onnx | 28 |  | ready |  |
| RMSNormalization | ai.onnx | 23 | da | missing |  |
| RNN | ai.onnx | 22 |  | missing |  |
| RandomNormal | ai.onnx | 22 |  | out-of-scope | nedeterminist; oracol nereproductibil bit cu bit |
| RandomNormalLike | ai.onnx | 22 |  | out-of-scope | nedeterminist |
| RandomUniform | ai.onnx | 22 |  | out-of-scope | nedeterminist |
| RandomUniformLike | ai.onnx | 22 |  | out-of-scope | nedeterminist |
| Range | ai.onnx | 27 | da | missing |  |
| Reciprocal | ai.onnx | 13 |  | missing |  |
| ReduceL1 | ai.onnx | 18 | da | missing |  |
| ReduceL2 | ai.onnx | 18 | da | missing |  |
| ReduceLogSum | ai.onnx | 28 | da | missing |  |
| ReduceLogSumExp | ai.onnx | 28 | da | missing |  |
| ReduceMax | ai.onnx | 20 |  | missing |  |
| ReduceMean | ai.onnx | 18 |  | missing |  |
| ReduceMin | ai.onnx | 20 |  | missing |  |
| ReduceProd | ai.onnx | 18 |  | missing |  |
| ReduceSum | ai.onnx | 13 |  | missing |  |
| ReduceSumSquare | ai.onnx | 18 | da | missing |  |
| RegexFullMatch | ai.onnx | 20 |  | out-of-scope | string-uri |
| Relu | ai.onnx | 14 | da | ready |  |
| Reshape | ai.onnx | 25 |  | alias | operator de formă (fără hardware) |
| Resize | ai.onnx | 19 |  | missing |  |
| ReverseSequence | ai.onnx | 28 |  | missing |  |
| RoiAlign | ai.onnx | 22 |  | missing |  |
| RotaryEmbedding | ai.onnx | 23 | da | missing |  |
| Round | ai.onnx | 22 |  | missing |  |
| STFT | ai.onnx | 17 |  | missing |  |
| Scan | ai.onnx | 25 |  | missing |  |
| Scatter | ai.onnx | 11 |  | missing |  |
| ScatterElements | ai.onnx | 18 |  | missing |  |
| ScatterND | ai.onnx | 18 |  | missing |  |
| Selu | ai.onnx | 22 | da | missing |  |
| SequenceAt | ai.onnx | 11 |  | missing |  |
| SequenceConstruct | ai.onnx | 11 |  | missing |  |
| SequenceEmpty | ai.onnx | 11 |  | missing |  |
| SequenceErase | ai.onnx | 11 |  | missing |  |
| SequenceInsert | ai.onnx | 11 |  | missing |  |
| SequenceLength | ai.onnx | 11 |  | missing |  |
| SequenceMap | ai.onnx | 17 | da | missing |  |
| Shape | ai.onnx | 25 |  | missing |  |
| Shrink | ai.onnx | 9 | da | missing |  |
| Sigmoid | ai.onnx | 13 |  | missing |  |
| Sign | ai.onnx | 13 |  | missing |  |
| Sin | ai.onnx | 22 |  | missing |  |
| Sinh | ai.onnx | 22 |  | missing |  |
| Size | ai.onnx | 25 |  | missing |  |
| Slice | ai.onnx | 13 |  | missing |  |
| Softmax | ai.onnx | 13 | da | missing |  |
| SoftmaxCrossEntropyLoss | ai.onnx | 13 | da | missing |  |
| Softplus | ai.onnx | 22 | da | missing |  |
| Softsign | ai.onnx | 22 | da | missing |  |
| SpaceToDepth | ai.onnx | 28 | da | missing |  |
| Split | ai.onnx | 18 |  | missing |  |
| SplitToSequence | ai.onnx | 24 |  | missing |  |
| Sqrt | ai.onnx | 13 |  | missing |  |
| Squeeze | ai.onnx | 25 |  | alias | operator de formă (fără hardware) |
| StringConcat | ai.onnx | 20 |  | out-of-scope | string-uri |
| StringNormalizer | ai.onnx | 10 |  | out-of-scope | string-uri |
| StringSplit | ai.onnx | 20 |  | out-of-scope | string-uri |
| Sub | ai.onnx | 14 |  | ready |  |
| Sum | ai.onnx | 13 |  | missing |  |
| SwiGLU | ai.onnx | 28 | da | missing |  |
| Swish | ai.onnx | 24 | da | missing |  |
| Tan | ai.onnx | 22 |  | missing |  |
| Tanh | ai.onnx | 13 |  | missing |  |
| TensorScatter | ai.onnx | 24 |  | missing |  |
| TfIdfVectorizer | ai.onnx | 9 |  | out-of-scope | string-uri |
| ThresholdedRelu | ai.onnx | 22 | da | missing |  |
| Tile | ai.onnx | 13 |  | missing |  |
| TopK | ai.onnx | 24 |  | missing |  |
| Transpose | ai.onnx | 25 |  | missing |  |
| Trilu | ai.onnx | 14 |  | missing |  |
| Unique | ai.onnx | 28 |  | out-of-scope | formă de ieșire dependentă de date |
| Unsqueeze | ai.onnx | 25 |  | alias | operator de formă (fără hardware) |
| Upsample | ai.onnx | 10 |  | missing |  |
| Where | ai.onnx | 16 |  | missing |  |
| Xor | ai.onnx | 7 |  | missing |  |
| ArrayFeatureExtractor | ai.onnx.ml | 1 |  | missing |  |
| Binarizer | ai.onnx.ml | 1 |  | missing |  |
| CastMap | ai.onnx.ml | 1 |  | out-of-scope | tip non-tensor (hartă) |
| CategoryMapper | ai.onnx.ml | 1 |  | out-of-scope | ieșiri cu string-uri |
| DictVectorizer | ai.onnx.ml | 1 |  | out-of-scope | tip non-tensor (hartă) |
| FeatureVectorizer | ai.onnx.ml | 1 |  | missing |  |
| Imputer | ai.onnx.ml | 1 |  | missing |  |
| LabelEncoder | ai.onnx.ml | 4 |  | out-of-scope | variantele cu string-uri sunt excluse (int64<->float suportat în M14) |
| LinearClassifier | ai.onnx.ml | 1 |  | missing |  |
| LinearRegressor | ai.onnx.ml | 1 |  | missing |  |
| Normalizer | ai.onnx.ml | 1 |  | missing |  |
| OneHotEncoder | ai.onnx.ml | 1 |  | missing |  |
| SVMClassifier | ai.onnx.ml | 1 |  | missing |  |
| SVMRegressor | ai.onnx.ml | 1 |  | missing |  |
| Scaler | ai.onnx.ml | 1 |  | missing |  |
| TreeEnsemble | ai.onnx.ml | 5 |  | missing |  |
| TreeEnsembleClassifier | ai.onnx.ml | 5 |  | missing |  |
| TreeEnsembleRegressor | ai.onnx.ml | 5 |  | missing |  |
| ZipMap | ai.onnx.ml | 1 |  | out-of-scope | tip non-tensor (hartă) |
| FlexAttention | ai.onnx.preview | 1 | da | missing |  |
| Adagrad | ai.onnx.preview.training | 1 |  | out-of-scope | domeniu de training |
| Adam | ai.onnx.preview.training | 1 |  | out-of-scope | domeniu de training |
| Gradient | ai.onnx.preview.training | 1 |  | out-of-scope | domeniu de training |
| Momentum | ai.onnx.preview.training | 1 |  | out-of-scope | domeniu de training |
