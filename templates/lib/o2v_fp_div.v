// o2v_fp_div — împărțire IEEE-754 pur combinațională, bit-exact cu numpy/Rust
// f32 `a/b`. RNE (ties-to-even). Verilog-2001, fără $clog2.
// Generator onnx2verilog v0.1.
//
// Metodă: diviziune restoring a semnificanților pe MAN+1 biți. Producem câtul
// cu bit implicit + MAN biți fracție + guard, iar sticky = (rest final != 0).
// Exponent = ea - eb (+ corecții de normalizare și subnormale la intrare/ieșire).
// Overflow -> ±inf. Underflow -> subnormal / ±0. NaN canonic la NaN/0÷0/inf÷inf.
//
// Suport subnormale la intrare (renormalizare la MSB) și la ieșire (deplasare
// dreapta cu colectare sticky, apoi RNE). Testat la f32 (EXP=8, MAN=23).
`default_nettype none
module o2v_fp_div #(
    parameter EXP = 8,
    parameter MAN = 23
) (
    input  wire [EXP+MAN:0] a,
    input  wire [EXP+MAN:0] b,
    output wire [EXP+MAN:0] y
);
    localparam W    = EXP + MAN + 1;
    localparam SIG  = MAN + 1;                 // 24 la f32
    localparam BIAS = (1 << (EXP-1)) - 1;      // 127
    localparam EMAX = (1 << EXP) - 1;          // 255
    localparam EW   = EXP + 6;                 // exponent de lucru cu semn, margine amplă
    // Exponent real al unei subnormale de bază (1 - BIAS), pe EW biți cu semn.
    localparam signed [EW-1:0] SUBN_BASE = 1 - BIAS;

    // ---- Despachetare ----
    wire                 sa = a[W-1];
    wire                 sb = b[W-1];
    wire [EXP-1:0]       ea = a[W-2:MAN];
    wire [EXP-1:0]       eb = b[W-2:MAN];
    wire [MAN-1:0]       fa = a[MAN-1:0];
    wire [MAN-1:0]       fb = b[MAN-1:0];

    wire a_exp_zero = (ea == {EXP{1'b0}});
    wire b_exp_zero = (eb == {EXP{1'b0}});
    wire a_exp_max  = (ea == {EXP{1'b1}});
    wire b_exp_max  = (eb == {EXP{1'b1}});
    wire a_man_zero = (fa == {MAN{1'b0}});
    wire b_man_zero = (fb == {MAN{1'b0}});

    wire a_is_zero = a_exp_zero & a_man_zero;
    wire b_is_zero = b_exp_zero & b_man_zero;
    wire a_is_inf  = a_exp_max  & a_man_zero;
    wire b_is_inf  = b_exp_max  & b_man_zero;
    wire a_is_nan  = a_exp_max  & ~a_man_zero;
    wire b_is_nan  = b_exp_max  & ~b_man_zero;

    wire [W-1:0] CANON_NAN = {1'b0, {EXP{1'b1}}, 1'b1, {(MAN-1){1'b0}}};
    wire sign = sa ^ sb;
    wire [W-1:0] INF_R  = {sign, {EXP{1'b1}}, {MAN{1'b0}}};
    wire [W-1:0] ZERO_R = {sign, {EXP{1'b0}}, {MAN{1'b0}}};

    // ---- Renormalizare operanzi (subnormale -> MSB pe pozitia MAN) ----
    // Semnificant SIG biti cu bit implicit. Pentru subnormale normalizam la
    // stanga si corectam exponentul real.
    //   normal : sig = {1, f}, exp_real = e - BIAS
    //   subnorm: sig = {0, f} normalizat; exp_real = 1 - BIAS - lz, lz = zerouri
    //            de condus pana la aducerea MSB pe pozitia MAN.
    reg  [SIG-1:0] sig_a, sig_b;
    reg  signed [EW-1:0] era, erb;   // exponent real (nebiasat)
    integer ia, ib;
    reg [4:0] msb_a, msb_b;          // destul pentru MAN<=23 (<32)
    reg fnd_a, fnd_b;
    always @(*) begin
        // Inițializări necondiționate (evită latch-uri pe msb_*/fnd_*).
        msb_a = 0; fnd_a = 1'b0;
        msb_b = 0; fnd_b = 1'b0;
        // a
        if (!a_exp_zero) begin
            sig_a = {1'b1, fa};
            era   = $signed({{(EW-EXP){1'b0}}, ea}) - BIAS;
        end else begin
            // subnormal: gaseste MSB in fa, normalizeaza la pozitia MAN.
            for (ia = MAN-1; ia >= 0; ia = ia - 1)
                if (!fnd_a && fa[ia]) begin msb_a = ia[4:0]; fnd_a = 1'b1; end
            // valoare = fa * 2^(1-BIAS-MAN). MSB la pozitia msb_a => dupa shift
            // stanga cu (MAN-msb_a) bitul implicit ajunge pe pozitia MAN.
            sig_a = {1'b0, fa} << (MAN - msb_a);
            era   = SUBN_BASE - $signed({{(EW-5){1'b0}}, (MAN[4:0]-msb_a)});
        end
        // b
        if (!b_exp_zero) begin
            sig_b = {1'b1, fb};
            erb   = $signed({{(EW-EXP){1'b0}}, eb}) - BIAS;
        end else begin
            for (ib = MAN-1; ib >= 0; ib = ib - 1)
                if (!fnd_b && fb[ib]) begin msb_b = ib[4:0]; fnd_b = 1'b1; end
            sig_b = {1'b0, fb} << (MAN - msb_b);
            erb   = SUBN_BASE - $signed({{(EW-5){1'b0}}, (MAN[4:0]-msb_b)});
        end
    end

    // ---- Diviziune restoring a semnificanților ----
    // Vrem câtul q = sig_a / sig_b în virgulă fixă cu suficientă precizie.
    // sig_a, sig_b sunt în [1,2) pentru normale (bit implicit pe poz MAN), deci
    // q în (0.5, 2). Generăm QW biți de cât (QW = SIG + 3: implicit + MAN + guard).
    // Numărătorul se deplasează la stânga; la fiecare pas: shift rest, compară.
    localparam QW = SIG + 3;        // biți de cât produși (destul pt implicit+MAN+G)
    // Lățime registru rest: SIG+1 ca sa incapa deplasarea.
    reg [SIG:0]   rem;              // rest curent (SIG+1 biti)
    reg [QW-1:0]  q;                // biții de cât (MSB = primul produs)
    reg           rem_nz;          // rest final != 0 (pt sticky)
    integer       qi;
    // Primul bit (q[QW-1]) = (sig_a >= sig_b): partea întreagă a câtului în
    // [1,2). Apoi diviziune restoring clasică (shift apoi scădere) pentru biții
    // fracționari. Astfel q[QW-1] este bitul cu greutatea 2^0 al câtului, iar
    // valoarea câtului = q / 2^(QW-1), în [0.5, 2).
    always @(*) begin
        rem = {1'b0, sig_a};       // rest initial = numarator (SIG+1 biti)
        q   = {QW{1'b0}};
        for (qi = 0; qi < QW; qi = qi + 1) begin
            if (qi != 0) rem = rem << 1;  // nu deplasa inaintea primului bit
            if (rem >= {1'b0, sig_b}) begin
                rem = rem - {1'b0, sig_b};
                q[QW-1-qi] = 1'b1;
            end else begin
                q[QW-1-qi] = 1'b0;
            end
        end
        rem_nz = (rem != 0);
    end

    // ---- Normalizare cât ----
    // q are QW biți. Primul bit (q[QW-1]) poate fi 0 sau 1.
    //   dacă q[QW-1]=1 : cât în [1,2), bit implicit = q[QW-1], exponent = era-erb.
    //   dacă q[QW-1]=0 : cât în [0.5,1), MSB pe q[QW-2], exponent = era-erb-1,
    //                    deplasăm stânga cu 1 pentru aliniere.
    // Construim un semnificant aliniat cu bit implicit pe poziția cea mai de sus,
    // apoi extragem MAN biți + guard + sticky.
    reg signed [EW-1:0] e_res;      // exponent real al rezultatului
    reg [QW-1:0] qn;                // cât normalizat (MSB=bit implicit pe QW-1)
    reg          q_lsb_sticky;     // bit alungat la aliniere (contribuie sticky)
    always @(*) begin
        if (q[QW-1]) begin
            qn    = q;
            e_res = era - erb;
            q_lsb_sticky = 1'b0;
        end else begin
            qn    = q << 1;        // aduce MSB (q[QW-2]) pe QW-1
            e_res = era - erb - 1;
            q_lsb_sticky = 1'b0;   // bitul introdus e 0; nimic pierdut (restul via rem_nz)
        end
    end

    // Exponent stocat provizoriu (câmp) dacă rezultatul ar fi normal.
    reg signed [EW-1:0] exp_stored;
    always @(*) exp_stored = e_res + BIAS;

    // ---- Extragere mantisă + guard/sticky, cu tratare subnormală la ieșire ----
    // qn: bit implicit pe QW-1, fracția pe QW-2..., apoi guard, apoi (restul + rem_nz).
    // Dacă exp_stored < 1, rezultatul e subnormal: deplasăm qn la dreapta cu
    // (1 - exp_stored), colectând sticky.
    reg [MAN-1:0] frac;
    reg           guard;
    reg           sticky;
    reg [QW-1:0]  qsh;
    reg           subnormal;
    reg signed [EW-1:0] rsh;
    reg           lost;
    integer       t;
    always @(*) begin
        subnormal = (exp_stored < 1);
        if (!subnormal) begin
            rsh = 0; lost = 1'b0; qsh = qn;
        end else begin
            rsh = 1 - exp_stored;
            if (rsh >= QW) begin
                lost = (qn != 0);
                qsh  = {QW{1'b0}};
            end else begin
                lost = 1'b0;
                for (t = 0; t < QW; t = t + 1)
                    if (t < $signed({{(32-EW){rsh[EW-1]}}, rsh})) if (qn[t]) lost = 1'b1;
                qsh = qn >> rsh;
            end
        end
        // Acum qsh are bit implicit "logic" pe QW-1 (daca normal), fracția dedesubt.
        // frac = qsh[QW-2 : QW-1-MAN]
        frac  = qsh[QW-2 -: MAN];
        // guard = qsh[QW-2-MAN]
        guard = (QW-2-MAN >= 0) ? qsh[QW-2-MAN] : 1'b0;
        // sticky = OR a tot ce e sub guard + rem_nz + lost + q_lsb_sticky
        sticky = rem_nz | lost | q_lsb_sticky;
        for (t = 0; t < QW; t = t + 1)
            if (t < (QW-2-MAN)) if (qsh[t]) sticky = 1'b1;
    end

    // ---- RNE ----
    reg [SIG:0] kept_rnd;           // carry + implicit + MAN
    reg         round_up;
    reg [EXP-1:0] ef;
    reg [MAN-1:0] mf;
    reg           ovf;
    reg signed [EW-1:0] exp_final;  // exponent câmp local (evită feedback pe exp_stored)
    reg [W-1:0]   num_result;
    always @(*) begin
        round_up = guard & (sticky | frac[0]);
        kept_rnd = {1'b0, qsh[QW-1], frac} + {{SIG{1'b0}}, round_up};

        ovf = 1'b0;
        exp_final = exp_stored;
        if (subnormal) begin
            if (kept_rnd[MAN]) begin
                // rotunjirea a promovat la cel mai mic normal (exp câmp 1)
                ef = 1; mf = {MAN{1'b0}};
            end else begin
                ef = 0; mf = kept_rnd[MAN-1:0];
            end
        end else begin
            if (kept_rnd[SIG]) begin
                // carry de rotunjire: exponent +1 (pe o copie locală)
                exp_final = exp_stored + 1;
                mf = {MAN{1'b0}};
            end else begin
                mf = kept_rnd[MAN-1:0];
            end
            if (exp_final >= EMAX) begin
                ovf = 1'b1; ef = {EXP{1'b1}};
            end else begin
                ef = exp_final[EXP-1:0];
            end
        end

        if (ovf) num_result = {sign, {EXP{1'b1}}, {MAN{1'b0}}};
        else     num_result = {sign, ef, mf};
    end

    // ---- Multiplexor cazuri speciale (prioritate NaN) ----
    reg [W-1:0] y_r;
    always @(*) begin
        if (a_is_nan || b_is_nan)                 y_r = CANON_NAN;
        else if (a_is_inf && b_is_inf)            y_r = CANON_NAN;  // inf/inf
        else if (a_is_zero && b_is_zero)          y_r = CANON_NAN;  // 0/0
        else if (a_is_inf)                        y_r = INF_R;      // inf/finit
        else if (b_is_inf)                        y_r = ZERO_R;     // finit/inf
        else if (b_is_zero)                       y_r = INF_R;      // finit/0 -> inf
        else if (a_is_zero)                       y_r = ZERO_R;     // 0/finit -> 0
        else                                      y_r = num_result;
    end

    assign y = y_r;
endmodule
`default_nettype wire
