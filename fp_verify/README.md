# fp_verify — verificare bit-exactă a nucleelor FP

Harness independent care fuzz-testează nucleele IEEE-754 din `templates/lib/`
față de aritmetica nativă f32 din numpy (= aceeași semantică ca `ref`-ul Rust).
Nu face parte din pipeline-ul principal; e o plasă de siguranță pentru
dezvoltarea nucleelor.

## Nuclee verificate

- `o2v_fp_add` / `o2v_fp_mul`: `bash fp_verify/run.sh add|mul [N]`
  Generează perechi f32 (random + speciale: ±0, subnormale, ±inf, NaN),
  calculează rezultatul cu numpy (NaN canonizat la 0x7fc00000), simulează
  nucleul și compară bit-exact.
- `o2v_cast_fp_int`: datapath combinațional verificat prin `tb_cast.v` +
  `gen_cast.py` (f2i / i2f, 32 și 64 de biți), cu semantica Rust `as`
  (trunchiere spre zero, saturare la domeniu, NaN→0).

Exemplu cast:
```
PY=../.venv/bin/python
$PY gen_cast.py f2i --bits 32 --signed 1 --n 60000 --out cast.txt
iverilog -g2001 -o /tmp/c -DDIR=0 -DINTW=32 -DSGN=1 -DWIN=32 -DWOUT=32 \
  -DVECFILE=\"cast.txt\" tb_cast.v ../templates/lib/o2v_cast_fp_int.v
vvp /tmp/c
```

Fișierele `*.txt` sunt generate și nu se versionează.
