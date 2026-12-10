# Plan v5: M5+ (CNN, transformere, RNN/audio, ai.onnx.ml)

Acest document **continuă planul v4** (M0–M4 sunt implementate). Numerotarea secțiunilor `§` se referă la v4. Nu repetă ce rămâne valabil, ci adaugă infrastructura și valurile de operatori necesare pentru modele reale.

> **Pentru agentul care implementează:** înainte de M5 citește și secțiunea
> „§8. Reconciliere cu starea curentă a repo-ului (M0–M4)" de la finalul acestui
> document. Ea listează exact ce infrastructură presupune planul și NU există
> încă — acelea sunt primele tale sarcini, nu sunt opționale.

---

## 0. Ce rămâne neschimbat din v4

- **Transcriere fidelă op-cu-op**, fără cuantizare și fără recuantizare. Tool-ul nu schimbă dtype-uri.
- **Verdictul:** RTL == `ref` (Rust) bit cu bit; `ref` vs. oracol: exact (clasa E) sau în toleranță (clasele R/T), conform `tolerances.toml` (§5 din v4).
- **Template-uri** cu contractul din §6–§7 (interfața `start`/`done`, manifest, rețeta „adaugă un operator"). Vezi `docs/TEMPLATE_CONTRACT.md`.
- **Regula celor 3 încercări**, `status = "stub"`, `docs/STATUS.md`, lanțul de oracole ORT → `ReferenceEvaluator` → `emu`.
- **Reguli Verilog** din §11 (vezi `AGENTS.md` și `docs/SPEC.md`).

## 1. Familii de modele țintă

| Familie | Arhitecturi | Capete (heads) |
|---|---|---|
| **CNN** | LeNet, ResNet (blocuri reziduale), MobileNet (depthwise + ReLU6/HardSwish), EfficientNet (blocuri SE), ConvNeXt, U-Net, DeepLab/SegFormer (conv dilatat, `Resize`) | clasificare (`GlobalAveragePool` + `Gemm`), segmentare (hartă de logits), detecție (ieșiri brute de tip YOLO/DETR, fără NMS) |
| **Transformere encoder** | BERT, RoBERTa, DistilBERT, MiniLM, ViT | clasificare de secvență (CLS/pooler), clasificare pe token, QA (început/sfârșit), masked LM, regresie, embedding (mean pooling + normalizare L2), alegere multiplă |
| **Transformere decoder** | GPT-2 (LayerNorm, GELU), LLaMA/Mistral (RMSNorm, RoPE, GQA, SwiGLU) | LM head (logit-uri), cu sau fără KV-cache static |
| **Encoder–decoder** | T5, BART, Whisper (partea de text) | LM head, cross-attention cu două intrări |
| **Secvențiale/audio** | RNN, LSTM, GRU (inclusiv bidirecționale), front-end STFT → Mel → Conv | clasificare, CTC (ieșire de logit-uri) |
| **Tabular (`ai.onnx.ml`)** | pipeline-uri scikit-learn: scalere, imputare, liniare, arbori, SVM | etichetă + scoruri |

---

## 2. Reguli noi pentru M5+

1. **Poarta unui milestone = fixturi, nu operatori izolați.** Fiecare milestone are un set de modele mici (fixturi) listate în `milestones.toml`, cu `max_cases` și `sim` (`iverilog` sau `verilator`). Operatorii individuali se testează în continuare cu `test_template.sh`.
2. **Fixturile nu cer rețea.** Se construiesc cu **`onnx.helper`**, din funcții în `scripts/zoo/` (`build_cnn.py`, `build_transformer.py`, `build_rnn.py`, `build_ml.py`), cu greutăți aleatoare (seed fix) și dimensiuni mici (de exemplu `hidden=16..32`, 2 capete, 2 straturi, `seq=8`, `vocab=32`). **Opțional**, dacă `torch`/`transformers`/`skl2onnx` sunt instalate (`requirements-extra.txt`), aceleași arhitecturi se exportă și de acolo și se adaugă la poartă. Absența lor nu blochează nimic.
3. **Fixtură blocată ≠ milestone blocat.** O fixtură care necesită un operator `stub` se marchează `blocked`, iar operatorii lipsă se scriu în `STATUS.md` ca primele sarcini ale milestone-ului următor. Milestone-ul se închide când **cel puțin 80% din fixturi trec** și fiecare fixtură blocată are lista de operatori lipsă. Asta elimină blocajele în lanț.
4. **Fiecare milestone își declară operatorii de care are nevoie** („Intră"), inclusiv cei „vecini" (de exemplu `Pad` în M9). Nu depinde de ordinea altor milestone-uri decât prin tag-ul `m5`.
5. **Simulare rapidă.** `iverilog` rămâne obligatoriu pentru fixturile mici. De la M9 încolo, poarta rulează cu **Verilator** (`--binary`, cu `--timing` dacă testbench-ul folosește întârzieri). Se introduce în M5.
6. **Toleranțe pe model.** Pe grafuri adânci (transformere), eroarea față de oracol se acumulează. Fiecare fixtură poate avea `model.tol.toml`, cu valori **măsurate** și justificate. Garanția principală rămâne RTL == `ref` exact.
7. **`ref` rapid.** Interpretorul Rust (`refs/`) devine, de facto, un interpretor ONNX. Se compilează în `--release` pentru poartă și trebuie să ruleze fixturile în secunde.
8. **`RANK_MAX`.** Rămâne 4 (acoperă NCHW și `[B, H, S, D]`). Dacă o fixtură cere rank 5 (`Conv3D`), se ridică într-un singur loc (`src/dtype.rs::RANK_MAX`).
9. **Fără fuziune „ca să iasă mai bine".** `BatchNormalization` nu se pliază în `Conv`, `Attention` nu se fuzionează cu nimic. Ce e în model se transcrie. Descompunerea unui operator-funcție în operatori primitivi (M5) este permisă pentru că definiția lui ONNX este exact acea descompunere.

---

## 3. Dependențe și paralelism

```
M4 ──► M5 (infrastructură) ──┬─► M6  Mișcare de date
                             ├─► M7  Elementwise + transcendentale
                             ├─► M8  Reduceri + normalizări + Softmax
                             ├─► M13 RNN + audio
                             └─► M14 ai.onnx.ml
                      M6+M7+M8 ──► M9  CNN
                      M6+M7+M8 ──► M10 Transformere encoder ──► M11 Transformere decoder / enc-dec ──► M12 Compoziții mari
                                    M15 Control flow static, cuantizări speciale (după M5, independent)
                                    M16 Eficiență hardware (opțional, după M9–M11)
```

M6, M7, M8, M13, M14 pot rula **în paralel** (agenți diferiți). M9 și M10 pornesc după ce M6–M8 sunt închise, conform regulii 3.

---

## 4. Milestone-uri

### M5: Infrastructură de acoperire (+ CI/README din v4)

Fără aceste piese, modelele „reale" nu pot fi transcrise deloc, indiferent câți operatori adaugi.

**Intră:** tag `m4`.

**Iese:**

- **M5a, catalog generat din scheme.** `scripts/catalog.py` citește `onnx.defs` (toate domeniile, ultima versiune a fiecărui operator, `has_function`, tipurile permise) și produce `docs/coverage.md`: operator, domeniu, versiuni, stare (`ready` / `stub` / `out-of-scope` + motiv). Comanda `templates list --coverage` afișează procentul acoperit. Opset-ul curent al `ai.onnx` este cel puțin 25 (verifică cu `onnx.defs.onnx_opset_version()`).
- **M5b, `prep_model.py` extins.** `--opset N` convertește modelul la opset-ul țintă prin `onnx.version_converter` (elimină nevoia de a acoperi semantica fiecărei versiuni, de exemplu `Softmax` 11 vs. 13, `Split`, `Squeeze`, `ReduceX`). Dacă conversia eșuează pentru un nod, eroarea numește nodul și versiunea.
- **M5c, expandarea operatorilor-funcție.** Operatorii cu corp definit în ONNX (`Gelu`, `LayerNormalization`, `HardSwish`, `Mish`, `MeanVarianceNormalization`, `Attention` etc., de verificat în `coverage.md`) se descompun în operatori primitivi, la nivel de IR, folosind corpul din schemă (`OpSchema.function_body` / `get_context_dependent_function`; metoda exactă se confirmă în M5c). Un operator care **are și template nativ** folosește template-ul. Numerica expandată urmează descompunerea și intră în clasa R/T față de ORT.
- **M5d, constant folding.** Subgrafurile fără dependență de date (`Shape → Gather → Unsqueeze → Concat → Reshape`, `ConstantOfShape`, `Range`, `Cast` și aritmetică pe constante) se evaluează la compilare cu `ref`-urile existente și se înlocuiesc cu inițializeri. Rezultatul este bit-identic cu cel hardware (același `ref`).
- **M5e, extinderi de contract.** (1) **Ieșiri multiple** și ieșiri opționale; (2) **intrări variadice** (`inputs = "variadic"` în manifest, pentru `Sum`, `Max`, `Min`, `Concat`); (3) **parametri din atribute scriși în ROM** (`attr_rom`: emitterul scrie listele din atribute în `.hex`, necesar pentru `ai.onnx.ml`); (4) variante de `Constant` (`value_float`, `value_ints` etc.); (5) intrări goale („nume gol") pentru intrări opționale.
- **M5f, simulare Verilator.** `--sim verilator` în `compile`/`run_case.sh`/`gate.sh`: testbench-ul existent rulat cu Verilator ≥ 5 (`--binary`). `doctor.sh` îl verifică; dacă lipsește, fixturile mari sunt marcate `skipped` cu avertisment, iar cele mici merg cu `iverilog`.
- **M5g, CI și documentație** (fosta M5 din v4): GitHub Actions (`fmt`, `clippy`, `test`, `gate.sh` pe fixturi mici), README, tabel de resurse din `yosys stat` când e disponibil.

**Fixturi M5:** `m5_shape_subgraph` (reshape cu forma calculată din `Shape`/`Gather`/`Concat`), `m5_gelu_ln` (`Gelu` și `LayerNormalization` expandate, cu operatorii primitivi disponibili din M1–M4; dacă lipsesc `Erf`/`Sqrt`, fixtura rămâne `blocked` conform regulii 3), `m5_multi_out` (un nod cu două ieșiri, scris cu template de test), `m5_opset_convert` (model opset 11 convertit).

**Gata când:** `scripts/gate.sh m5` (include M0–M4) trece, iar `docs/coverage.md` se generează fără erori. Tag `m5`.

**Rezervă:** dacă `version_converter` nu poate converti un operator, nodul se raportează și modelul se acceptă doar cu `--opset keep` (opset-ul original), iar template-urile declară intervalul lor în manifest.

---

### M6: Mișcare de date și operatori de formă

**Intră:** tag `m5`.

**Idee centrală:** operatorii fără aritmetică sunt aceeași operație, „copiază elementul de la adresa `f(i)`". Se scrie **un singur template** `o2v_indexmap_copy` (citește harta de indici dintr-un ROM sau o generează cu contoare) și, în Rust, câte un **furnizor de hartă** per operator. Zeci de operatori, o singură bucată de Verilog.

**Iese:** `Transpose`, `Concat`, `Split`, `Slice`, `Gather`, `GatherElements`, `GatherND`, `Expand`, `Tile`, `Pad` (constant, reflect, edge, wrap), `ReverseSequence`, `DepthToSpace`, `SpaceToDepth`, `ScatterElements`, `ScatterND` (cu ordinea de scriere definită în `ref`), `Where`, `Trilu`, `EyeLike`, `OneHot`, `CumSum`, `ArgMax`, `ArgMin`, `TopK` (cu `K` constant și ordine stabilă la egalitate, conform oracolului), `Cast`/`CastLike` pentru toate perechile de dtype-uri din §4 din v4.

**Fixturi:** `m6_shuffle` (Transpose/Reshape/Concat/Split în lanț), `m6_embedding` (`Gather` dintr-o tabelă de embedding, id-uri `i64`), `m6_pad_slice`, `m6_topk_argmax`, `m6_where_mask`.

**Gata când:** `scripts/gate.sh m6`. Toate sunt clasa E: exact față de oracol, pe toate dtype-urile.

---

### M7: Elementwise complet și nuclee transcendente

**Intră:** tag `m5`.

**Iese:**

- **Nuclee transcendente partajate** în `templates/lib/` (generice pe `EXP`/`MAN`, ca nucleele FP din M2–M3): `exp`, `log`, `sin`/`cos`, `tanh`, `erf`, `pow`. Fiecare nucleu are **un singur algoritm documentat** și un `ref` care îl reproduce bit-exact. Operatorii derivați își iau comportamentul de aici, nu își inventează propria aproximare.
- **Unari:** `Sqrt`, `Reciprocal`, `Exp`, `Log`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Tanh`, `Sigmoid`, `Erf`, `Softplus`, `Softsign`, `Elu`, `Selu`, `Celu`, `LeakyRelu`, `PRelu`, `ThresholdedRelu`, `HardSigmoid`, `HardSwish`, `Gelu` (ambele moduri, `none` și `tanh`), `Mish`, `Shrink`, `Clip`, `Sign`, `Floor`, `Ceil`, `Round`, `IsNaN`, `IsInf`, `Not`.
- **Binari:** `Div`, `Pow`, `Mod`, `Equal`, `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`, `And`, `Or`, `Xor`, `BitShift`, `BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `BitwiseNot`.
- **Variadici:** `Sum`, `Mean`, `Max`, `Min`.

**Fixturi:** `m7_activations_f32` (fiecare activare în câte un nod), `m7_activations_bf16`, `m7_logic_cmp`, `m7_pow_div`.

**Gata când:** `scripts/gate.sh m7`. Clasa E (`Div`, `Sqrt`, `Floor`, `Ceil`, comparații, logice): exact. Clasa T (`Exp`, `Log`, `Sin`, `Tanh`, `Erf`, `Sigmoid`, `Gelu`...): `ref` vs. oracol în toleranță măsurată. Toleranța se calibrează aici pentru fiecare operator și se scrie în `tolerances.toml`.

**Rezervă:** dacă oracolul tratează diferit cazurile speciale (`NaN`, `inf`, argumente mari la `sin`/`cos`), vectorii `special` se dezactivează pentru acel operator, documentat în `ORACLE_MATRIX.md`.

---

### M8: Reduceri, normalizări, Softmax

**Intră:** tag `m5`. (Folosește nucleele din M7 pentru `Exp`, `Log`, `Sqrt`; dacă încă nu sunt gata, fixturile aferente sunt `blocked`, regula 3.)

**Iese:**

- `ReduceSum`, `ReduceMean`, `ReduceMax`, `ReduceMin`, `ReduceProd`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceSumSquare` (cu `axes` ca atribut sau ca intrare, în funcție de opset, `keepdims`, `noop_with_empty_axes`); ordinea de reducere e cea canonică din §5 din v4.
- `Softmax`, `LogSoftmax`, `Hardmax` (algoritm numeric stabil, cu scăderea maximului; algoritmul fixat în `ref` și în template).
- `BatchNormalization` (mod inferență), `InstanceNormalization`, `GroupNormalization`, `LayerNormalization`, `RMSNormalization`, `LpNormalization`, `MeanVarianceNormalization`, `LRN`.
- `Einsum`: doar prin **lowering la compilare** în `Transpose`/`MatMul`/`Reduce*` pentru tiparele uzuale (`bij,bjk->bik`, `ij,jk->ik`, `bhqd,bhkd->bhqk` etc.); orice alt tipar dă eroare cu șirul de ecuație.
- `MatMul` cu dimensiuni de lot (rank 3–4, broadcast pe dimensiunile de lot) și `Gemm` complet, dacă nu erau deja în M2–M3.

**Fixturi:** `m8_softmax_cls`, `m8_layernorm_mlp`, `m8_rmsnorm`, `m8_batched_matmul`, `m8_einsum_attn_scores`, `m8_norm_zoo` (câte un nod pentru fiecare normalizare).

**Gata când:** `scripts/gate.sh m8`. Clasa R/T în toleranță față de oracol, exact față de `ref`.

---

### M9: CNN

**Intră:** tag `m5`, plus operatorii din M6 (`Pad`, `Transpose`, `Concat`), M7 (`Clip`, `Sigmoid`, `HardSwish`) și M8 (`BatchNormalization`) sau fixturile aferente marcate `blocked`.

**Iese:**

- `Conv` 2D (și 1D) cu `strides`, `pads`, `auto_pad` (`SAME_UPPER`, `SAME_LOWER`, `VALID`), `dilations`, `group` (inclusiv depthwise), bias opțional. Acumulare în ordinea canonică: canale de intrare, apoi `kh`, apoi `kw`, crescător.
- `ConvTranspose` (cu `output_padding`, `output_shape`), `ConvInteger`, `QLinearConv`.
- `MaxPool`, `AveragePool` (`count_include_pad`, `ceil_mode`), `LpPool`, `GlobalAveragePool`, `GlobalMaxPool`, `GlobalLpPool`.
- `Resize` (nearest, linear, cubic; toate modurile `coordinate_transformation_mode` și `nearest_mode`, aliniate la oracol), `Upsample` (dacă apare în modele vechi).
- `RoiAlign` și `MaxRoiPool` ca extra, cu `status` independent.
- Schelet `conv_seq` în `templates/lib/` (generator de adrese cu contoare, nucleu MAC separat de dtype), instanțiat pentru `f32`, `f64`, `bf16`, `f16`, `i8`/`u8` → `i32`.

**Fixturi (în `scripts/zoo/build_cnn.py`):**

| Fixtură | Conținut |
|---|---|
| `m9_lenet` | Conv → ReLU → MaxPool → Conv → ReLU → MaxPool → Flatten → Gemm |
| `m9_resnet_block` | Conv-BN-ReLU, conexiune reziduală (`Add`), `GlobalAveragePool`, `Gemm` |
| `m9_mobilenet_block` | depthwise + pointwise, `Clip` (ReLU6) și `HardSwish` |
| `m9_efficientnet_se` | bloc squeeze-and-excitation (`GlobalAveragePool`, `Conv`, `Sigmoid`, `Mul`) |
| `m9_convnext_block` | depthwise 7×7, LayerNorm pe canale, `Gelu` |
| `m9_unet_mini` | Conv, MaxPool, `ConvTranspose` sau `Resize`, `Concat` de tip skip |
| `m9_deeplab_aspp` | conv dilatat, `Resize` bilinear |
| `m9_yolo_head` | backbone mic, ieșiri brute (fără NMS) |
| `m9_int8_cnn` | `QLinearConv` + `QLinearMatMul` + `DequantizeLinear` |

**Gata când:** `scripts/gate.sh m9` (rulează cu Verilator). `max_cases = 3` pe fixturile mari.

**Rezervă:** `Conv3D` rămâne în backlog (cere `RANK_MAX = 5`).

---

### M10: Transformere encoder (BERT, ViT) și capete

**Intră:** tag `m5` plus operatorii din M6 (`Gather`, `Transpose`, `Split`, `Slice`, `Where`, `Concat`), M7 (`Gelu`, `Tanh`, `Erf`, `Div`, `Sqrt`) și M8 (`Softmax`, `LayerNormalization`, `ReduceMean`, `MatMul` cu lot).

**Iese:**

- **Blocuri:** embedding (`Gather` pe cuvânt, poziție, tip de segment, apoi `Add` și `LayerNormalization`), atenție multi-cap (proiecții `MatMul`/`Gemm`, `Reshape` + `Transpose` pentru capete, scoruri `MatMul`, scalare cu `Div`/`Mul`, mască aditivă prin `Add` sau `Where`, `Softmax`, `MatMul` cu V, `Transpose` + `Reshape` înapoi, proiecție de ieșire), FFN cu `Gelu`, conexiuni reziduale cu `LayerNormalization` (post-LN și pre-LN).
- **Operatorul standard `Attention`** (opset 23/24), dacă apare în modele: întâi prin expandare (M5c); template nativ doar dacă expandarea e prea lentă în simulare, cu `ref` echivalent.
- **ViT:** patch embedding prin `Conv` cu kernel = stride sau prin `Reshape` + `MatMul`, token CLS (`Concat`), embedding de poziție (`Add`).

**Arhitecturi și capete (fixturi din `scripts/zoo/build_transformer.py --arch ... --head ...`):**

| Fixtură | Arhitectură | Cap |
|---|---|---|
| `m10_bert_seqcls` | BERT | pooler (`Gather` poziția 0 + `Gemm` + `Tanh`) → `Gemm` → logit-uri |
| `m10_bert_tokcls` | BERT | `Gemm` pe fiecare token |
| `m10_bert_qa` | BERT | `Gemm` la 2 ieșiri → `Split` → logit-uri început/sfârșit |
| `m10_bert_mlm` | BERT | transformare (`Gemm` + `Gelu` + `LayerNormalization`) → `MatMul` cu embedding-ul legat (aceeași inițializare reutilizată) |
| `m10_bert_embed` | MiniLM/BERT | mean pooling cu mască (`Mul` + `ReduceSum` + `Div`) → normalizare L2 (`ReduceL2` + `Div` sau `LpNormalization`) |
| `m10_bert_mc` | BERT | alegere multiplă (intrare `[choices, seq]`, `Reshape`, `Gemm`) |
| `m10_distil_like` | fără type embeddings și fără pooler | clasificare |
| `m10_vit_cls` | ViT | `Gather` token CLS → `LayerNormalization` → `Gemm` |

**Gata când:** `scripts/gate.sh m10`, cu `model.tol.toml` per fixtură (măsurat), plus RTL == `ref` exact.

---

### M11: Transformere decoder, variante moderne, encoder–decoder

**Intră:** tag `m10`.

**Iese:**

- **Mască cauzală:** constantă sau generată (`Range`, `Trilu`, `Where`), evaluată prin constant folding când e posibil.
- **Normalizare și poziții moderne:** `RMSNormalization` (nativ sau descompus), `RotaryEmbedding` (opset 23, nativ prin expandare, sau descompus din `Slice`/`Concat`/`Mul`/`Neg`, forma pe care o produc majoritatea exportatoarelor), ALiBi (bias aditiv constant), fereastră glisantă (mască constantă).
- **FFN moderne:** SwiGLU (`Sigmoid`/`Mul` sau `SiLU` descompus), GEGLU, `Gelu` aproximat cu `tanh` (forma compusă din `Pow`, `Mul`, `Tanh`, folosită de GPT-2).
- **Atenție grupată:** GQA/MQA (`Expand` + `Reshape` sau `Tile` pentru capetele K/V).
- **KV-cache static:** modele cu `past_key_values` ca intrări și `present_*` ca ieșiri, cu lungimea trecutului **fixată la export** (`Concat` pe axa de secvență).
- **Encoder–decoder:** atenție încrucișată cu două intrări (`encoder_hidden_states`), bias de poziție relativă T5 (indici de bucket precalculați și constant-folded, apoi `Gather` dintr-o tabelă), RMS LayerNorm fără bias (T5), FFN cu ReLU/GEGLU.
- **Cap LM:** `MatMul` către vocabular (cu embedding legat), opțional `ArgMax` pe ultima poziție (selectată cu `Gather` cu index constant). Eșantionarea rămâne în afara hardware-ului.

| Fixtură | Arhitectură | Elemente de acoperit |
|---|---|---|
| `m11_gpt2_tiny` | GPT-2 | pre-LN, `Gelu` tanh, mască cauzală, cap LM cu embedding legat |
| `m11_llama_tiny` | LLaMA | RMSNorm, RoPE, GQA, SwiGLU |
| `m11_llama_tiny_kv` | LLaMA | `past_key_values` static |
| `m11_t5_tiny` | T5 | enc–dec, bias relativ, cross-attention |
| `m11_bart_like` | BART | enc–dec, LayerNorm, `Gelu` |
| `m11_decoder_bf16` | oricare dintre cele de mai sus | greutăți `bf16`, `Cast` la `f32` pentru atenție și normalizare (graf cu tipuri mixte) |
| `m11_seq_classifier_last` | decoder | clasificare din ultimul token (`Gather`) |

**Gata când:** `scripts/gate.sh m11`.

**Opțional, M11b (domeniul `com.microsoft`):** modelele trecute prin optimizatorul de transformere din ORT conțin operatori fuzionați (`Attention`, `MultiHeadAttention`, `GroupQueryAttention`, `SkipLayerNormalization`, `EmbedLayerNormalization`, `BiasGelu`, `FastGelu`). Ei nu fac parte din `ai.onnx`. Recomandarea este să exporți modelele **fără** optimizatorul ORT. Dacă vrei totuși suport, se face doar prin descompunere în operatori standard, cu `ref` și toleranță, ca milestone separat, fără impact asupra celorlalte.

---

### M12: Compoziții mari și arhitecturi hibride

Nu aduce operatori noi, ci verifică **compoziția** pe grafuri mai lungi și combinații.

**Intră:** tag `m11` și `m9`.

**Fixturi:** `m12_swin_like` (partiționare în ferestre prin `Reshape`/`Transpose`, ferestre deplasate prin `Slice` + `Concat`, bias relativ), `m12_clip_like` (două encodere, normalizare L2, `MatMul` de similaritate, ieșire dublă), `m12_detr_like` (backbone CNN + encoder–decoder + capete de clasă și cutie), `m12_segformer_like` (atenție cu reducere spațială + decoder `Resize`), `m12_convnext_vit_hybrid`.

**Gata când:** `scripts/gate.sh m12`; se raportează și tabelul de resurse și timpul de simulare pe fixtură.

---

### M13: Secvențiale și audio

**Intră:** tag `m5`.

**Iese:**

- `RNN`, `LSTM`, `GRU` cu `direction` (`forward`/`reverse`/`bidirectional`), `initial_h`/`initial_c`, `sequence_lens` opțional (tratat ca intrare normală), `layout`, `clip`, `linear_before_reset` (GRU), conexiuni peephole (LSTM). Ordinea acumulării și a porților e cea din specificația ONNX, fixată în `ref`.
- `DFT`, `STFT`, `MelWeightMatrix`, `HannWindow`, `HammingWindow`, `BlackmanWindow`, `CenterCropPad`, `AffineGrid`, `GridSample` (ultimele două cu `status` independent).

**Fixturi:** `m13_lstm_cls`, `m13_gru_bidir`, `m13_rnn_stack` (straturi suprapuse prin noduri succesive), `m13_kws` (STFT → Mel → Conv → Gemm), `m13_ctc_head`.

**Gata când:** `scripts/gate.sh m13`.

---

### M14: `ai.onnx.ml`

**Intră:** tag `m5` (are nevoie de `attr_rom` și de ieșiri multiple din M5e).

**Domeniu:** pentru acest domeniu, parametrii (coeficienți, arbori, vocabulare) sunt în **atribute**, nu în inițializeri.

**M14a, operatori numerici simpli:** `Scaler`, `Normalizer` (`MAX`, `L1`, `L2`), `Binarizer`, `Imputer` (valori `f32`/`i64`), `ArrayFeatureExtractor`, `FeatureVectorizer`, `OneHotEncoder` (categorii `i64`), `LabelEncoder` (doar variantele `int64` ↔ `float`/`int64`), `LinearRegressor`, `LinearClassifier` (inclusiv `post_transform`: `NONE`, `SOFTMAX`, `LOGISTIC`, `SOFTMAX_ZERO`, `PROBIT`, și ieșirea dublă etichetă + scoruri).

**M14b, arbori și SVM:** `TreeEnsemble` (versiunea nouă, cu arbori codificați în tensori) și vechile `TreeEnsembleClassifier`/`TreeEnsembleRegressor` (`BRANCH_LEQ`, `BRANCH_LT`, `BRANCH_GTE`, `BRANCH_GT`, `BRANCH_EQ`, `BRANCH_NEQ`, `LEAF`, `aggregate_function`, `post_transform`, valori lipsă urmate corect), `SVMRegressor`, `SVMClassifier` (nuclee `LINEAR`, `POLY`, `RBF`, `SIGMOID`). Arborii se parcurg secvențial pe arbore, în ordinea indicilor, iar agregarea se face în ordinea arborilor (ordine canonică în `ref`).

**Excluse (motivat):** `ZipMap`, `DictVectorizer`, `CastMap`, `CategoryMapper` și orice atribut sau ieșire cu string-uri. Pentru pipeline-uri scikit-learn se recomandă exportul fără `ZipMap` (`zipmap=False` în `skl2onnx`), iar `prep_model.py --strip-zipmap` taie nodul `ZipMap` final și raportează formatul ieșirii.

**Fixturi (din `scripts/zoo/build_ml.py`):** `m14_scaler_linear`, `m14_imputer_onehot_logreg`, `m14_tree_regressor`, `m14_tree_classifier_multi`, `m14_random_forest_like`, `m14_gbdt_like`, `m14_svm_rbf`, `m14_pipeline_mixed`. Cu `skl2onnx` instalat, se adaugă și pipeline-uri reale.

**Gata când:** `scripts/gate.sh m14`. Pentru arbori, comparațiile sunt clasa E (comparații și selecții exacte), iar suma frunzelor intră în clasa R.

---

### M15: Control flow static și cuantizări speciale

**Intră:** tag `m5`.

**Iese:**

- `If` cu condiție constantă (eliminat la compilare); `Loop`/`Scan` cu număr de iterații constant, **desfăcute** (limită de dimensiune configurabilă, cu eroare clară când e depășită).
- `DynamicQuantizeLinear` (min/max prin reducere, calcul de scală și zero-point în float, apoi cuantizare; are forme statice, deci intră).
- Tipuri de biți mici din opset 21+: `int4`/`uint4` (stocate câte două per octet în ONNX; emitterul definește împachetarea în ROM și o documentează), eventual float8 (`float8e4m3fn`, `float8e5m2`) ca extensie de dtype, cu nuclee `EXP`/`MAN` noi.
- `DequantizeLinear`/`QuantizeLinear` cu `block_size` și `axis` (per-axă, per-bloc).

**Fixturi:** `m15_if_const`, `m15_loop_unroll`, `m15_dynquant_mlp`, `m15_int4_weights`, `m15_blockwise_dq`.

**Gata când:** `scripts/gate.sh m15`.

---

### M16: Eficiență hardware (opțional, nu blochează nimic)

Fără el, tool-ul e corect, dar modelele reale nu încap pe un FPGA. Se face după ce corectitudinea e acoperită.

- **Reutilizarea memoriei** pe baza duratei de viață a tensorilor (alocare cu liniarizare de intervale).
- **`PAR > 1`** pentru `MatMul`/`Gemm`/`Conv`, cu ordinea de acumulare păstrată sau cu mod declarat `reassoc` (clasă R cu `ref` actualizat).
- **Execuție concurentă** a nodurilor independente și pipeline între noduri.
- **Interfață AXI-Stream**, **ROM `case`** pentru ASIC, generare de constrângeri pentru yosys / OpenLane.
- Raport de resurse și de cicluri pe fixtură, ca să existe o măsurătoare a câștigului.

Poarta: fixturile din M9–M12 rămân PASS bit-exact (RTL == `ref`) după fiecare optimizare, iar `report.json` arată reducerea de memorie sau de cicluri.

---

## 5. În afara scopului (listă explicită, cu motive)

| Ce | De ce |
|---|---|
| `NonZero`, `Unique`, `NonMaxSuppression`, `Compress` | formă de ieșire dependentă de date; hardware-ul are memorii statice. Detecția se oprește la ieșirile brute, iar NMS rămâne în afara RTL |
| `RandomNormal`, `RandomUniform`, `Bernoulli`, `Multinomial` | nedeterministe; oracolul nu poate fi reprodus bit cu bit |
| String-uri, `Sequence*`, `Optional*`, hărți (`ZipMap` etc.) | tipuri non-tensor |
| `StringNormalizer`, `TfIdfVectorizer`, `RegexFullMatch`, `StringConcat`, `StringSplit`, `ImageDecoder` | string-uri sau decodare de imagine |
| `If`/`Loop`/`Scan` cu control dependent de date | nu se pot desface la compilare |
| Domeniile de training/preview (`ai.onnx.preview.training`) | nu sunt operatori de inferență |
| Operatori `com.microsoft` | în afara `ai.onnx`/`ai.onnx.ml`; vezi M11b |
| `Conv3D`, `DeformConv` | backlog (rank 5, indexare dependentă de date) |

---

## 6. Riscuri

| Risc | Măsură |
|---|---|
| Timp de simulare (conv, transformere) | Verilator din M5f, dimensiuni mici de fixtură, `max_cases` mic |
| Acumularea erorii față de oracol pe grafuri adânci | toleranță măsurată per model; garanția exactă rămâne RTL == `ref` |
| Algoritmi transcendenți diferiți între operatori | nuclee partajate în M7, un singur algoritm per funcție |
| Expandarea funcțiilor diferă numeric de kernelul fuzionat din ORT | clasa R/T cu toleranță; `ref` urmează descompunerea |
| Exporturi PyTorch variate (dynamo vs. legacy, opset-uri diferite) | `prep_model.py --opset`, fixturi construite cu `onnx.helper`, exporturile reale sunt opționale |
| Sarcină mare pe `ref`-urile Rust | organizate pe familii în `refs/`, compilate `--release`, testate unitar pe cazuri mici |

---

## 7. Prompt de pornire pentru agent (M5)

> Citește planul v5 (M5+) și planul v4 pe care îl continuă. Execută **doar M5**, în ordinea M5a → M5g, oprindu-te la finalul fiecărui sub-pas ca să-mi arăți comanda de verificare și rezultatul ei. Nu adăuga operatori noi în afara celor strict necesari fixturilor M5. Dacă un test eșuează de 3 ori, notează în `docs/STATUS.md` și raportează, nu continua în buclă. Dacă `version_converter` sau expandarea funcțiilor nu merge pentru un nod, folosește rezervele din plan. La final: rezultatul `scripts/gate.sh m5`, `docs/coverage.md` (primele 40 de rânduri) și tag-ul `m5`.

---

## 8. Reconciliere cu starea curentă a repo-ului (M0–M4)

> Secțiune adăugată la integrarea planului. Enumeră exact ce presupune planul și
> NU există încă în repo, plus mici nepotriviri de denumire. Pentru agentul M5+:
> acestea sunt sarcini reale din milestone, nu detalii opționale. Nu schimbă
> planul; îl ancorează în cod.

### Ce există deja și se potrivește planului
- Nucleele FP generice `EXP`/`MAN` (`o2v_fp_add/mul/div/widen/narrow`, matmul/gemm native și `_acc`) — baza pentru M7 (transcendente) și M9 (conv). Verificate bit-exact prin `fp_verify/`.
- `refs/` pe familii (`int.rs`, `float.rs`, `quant.rs`) + dispatch în `refs/mod.rs` — scheletul interpretorului ONNX din regula 7. **Lipsește** `--release` în poartă (vezi mai jos).
- Lanțul de oracole ORT → `ReferenceEvaluator` în `scripts/make_golden.py` (fără `emu` încă — vezi mai jos).
- `verilator` și `yosys` sunt deja **opționale** în `scripts/doctor.sh` (pregătit pentru M5f/M16).
- `RANK_MAX = 4` în `src/dtype.rs` (regula 8).
- Interfața operatorului și emitterul suportă deja **mai multe intrări** per nod și intrări opționale legate la 0 (`HAS_INk`), folosit la Gemm/QLinearMatMul — baza pentru M5e.

### Infrastructură pe care planul o presupune dar NU există încă (sarcini M5)
- **`scripts/catalog.py`** și **`docs/coverage.md`** (M5a) — nu există. CLI-ul `templates` are doar subcomanda `list`; **nu** are `--coverage`. De adăugat atât scriptul, cât și flag-ul.
- **`prep_model.py --opset N`** (M5b) — `prep_model.py` are acum doar `--dim`. De adăugat `--opset` (și `--opset keep`), `--strip-zipmap` (M14).
- **Expandarea operatorilor-funcție** (M5c), **constant folding** (M5d) — nu există deloc; sunt pași noi de IR la compilare.
- **`scripts/zoo/`** (`build_cnn.py`, `build_transformer.py`, `build_rnn.py`, `build_ml.py`) — nu există. Fixturile M5+ depind de ele. Momentan modelele se construiesc în `scripts/make_models.py` (dict `MODELS`). Decizie de luat în M5: fie extinzi `make_models.py`, fie muți generarea în `scripts/zoo/` așa cum cere planul (recomandat de plan).
- **`milestones.toml` cu `max_cases` și `sim`** (regula 1, M5f) — formatul actual are doar `models`/`ops`/`dtypes`, iar `gate.sh` citește doar `models`. De extins ambele (schema TOML + parserul din `gate.sh`).
- **`--sim verilator`** în `compile`/`run_case.sh`/`gate.sh` (M5f) — nu există; acum totul merge pe `iverilog`+`vvp`.
- **`requirements-extra.txt`** (torch/transformers/skl2onnx, opțional) — nu există.
- **Oracolul `emu`** din lanțul ORT→ReferenceEvaluator→`emu` — `make_golden.py` are doar primele două. Al treilea (fallback propriu) nu e implementat; de adăugat când un nod nu rulează în niciunul.
- **CI (GitHub Actions)** (M5g) — nu există `.github/`.

### Contractul template-urilor — extinderi necesare (M5e)
- `src/registry.rs` parsează `inputs` ca **întreg** (`get_int("inputs")`). Pentru `inputs = "variadic"` (M5e, pentru `Sum`/`Concat`/`Max`/`Min`) trebuie schimbat parserul și tipul câmpului.
- Nu există suport pentru `attr_rom` (liste din atribute scrise în `.hex`) — necesar pentru `ai.onnx.ml` (M14) și pentru parametrii din atribute în general.
- Ieșiri multiple per nod: emitterul tratează acum doar `node.outputs[0]` în mai multe locuri (emit + refs). M5e cere ieșiri multiple/opționale reale.

### Datorie de documentație moștenită din M2 (de rezolvat devreme în M5)
- **`docs/ADD_AN_OP.md`** — referit de `docs/TEMPLATE_CONTRACT.md` (rețeta „adaugă un operator") dar **nu există**. De scris; devine ghidul principal pentru valurile mari de operatori M6–M14.
- **`docs/ORACLE_MATRIX.md`** — referit de TEMPLATE_CONTRACT.md și de planul M7 (dezactivarea vectorilor `special` per operator) dar **nu există**. De creat: tabel operator × oracol (ORT/ref/emu) × note despre cazuri speciale.
- **`scripts/test_template.sh`** — referit de TEMPLATE_CONTRACT.md (pasul 5 din rețetă) dar **nu există**. De scris: model cu un singur nod → tot lanțul (golden → compile → sim → check), folosit pentru operatori izolați în M6–M14.

### Mici nepotriviri de denumire a signaturilor (de confirmat, nu neapărat de schimbat)
- Signatura din manifest se construiește din dtype-urile intrărilor **ne-goale** + ieșire (`node_signature` în `registry.rs`), ex. `u8,u8,u8,u8->i32`. Numele directorului `<sig>` folosește `_` (ex. `u8_u8_u8_u8`). La operatori cu multe intrări opționale (M5e „nume gol"), signatura se scurtează — de avut grijă la cheia de registru.
- `docs/TEMPLATE_CONTRACT.md` dă exemplul `module = "o2v_matmul_f32"` cu `sig = "f32,f32->f32"`, dar convenția efectivă din M2+ este un **modul partajat** per schelet (ex. `o2v_fp_matmul`), nu un modul per signatură. Planul v5 (M6 `o2v_indexmap_copy`, M7 nuclee partajate, M9 `conv_seq`) merge pe convenția partajată; e cea corectă de urmat.
