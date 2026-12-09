// Generator onnx2verilog v0.1
// Înmulțire IEEE-754 pur combinațională, bit-exact cu numpy/Rust f32 `a*b`.
// RNE (ties-to-even), suport complet subnormale la intrare și ieșire,
// overflow la ±inf, NaN canonic la orice NaN de intrare sau inf*0.
//
// Verilog-2001: fără $clog2, fără SystemVerilog; lățimile sunt aritmetică de
// parametri sau literali. Modulul este generic în EXP/MAN; testat la f32.
`default_nettype none
module o2v_fp_mul #(
    parameter EXP = 8,
    parameter MAN = 23
) (
    input  wire [EXP+MAN:0] a,
    input  wire [EXP+MAN:0] b,
    output wire [EXP+MAN:0] y
);
    // -----------------------------------------------------------------------
    // Constante derivate din parametri.
    // -----------------------------------------------------------------------
    localparam WIDTH = EXP + MAN + 1;          // lățimea totală (32 la f32)
    localparam BIAS  = (1 << (EXP - 1)) - 1;   // 127 la f32
    localparam EMAX  = (1 << EXP) - 1;         // exponent complet 1 (0xFF)

    // Produsul celor doi semnificanți (fiecare MAN+1 biți) are 2*(MAN+1) biți.
    localparam PW = 2 * (MAN + 1);             // lățime produs (48 la f32)

    // -----------------------------------------------------------------------
    // Despachetare câmpuri.
    // -----------------------------------------------------------------------
    wire                 sa = a[EXP+MAN];
    wire                 sb = b[EXP+MAN];
    wire [EXP-1:0]       ea = a[EXP+MAN-1:MAN];
    wire [EXP-1:0]       eb = b[EXP+MAN-1:MAN];
    wire [MAN-1:0]       ma = a[MAN-1:0];
    wire [MAN-1:0]       mb = b[MAN-1:0];

    wire sign = sa ^ sb;   // semnul rezultatului: XOR, valabil și pt zero/inf

    // Clasificare.
    wire a_exp_zero = (ea == {EXP{1'b0}});
    wire b_exp_zero = (eb == {EXP{1'b0}});
    wire a_exp_max  = (ea == EMAX[EXP-1:0]);
    wire b_exp_max  = (eb == EMAX[EXP-1:0]);
    wire a_man_zero = (ma == {MAN{1'b0}});
    wire b_man_zero = (mb == {MAN{1'b0}});

    wire a_is_zero   = a_exp_zero & a_man_zero;
    wire b_is_zero   = b_exp_zero & b_man_zero;
    wire a_is_inf    = a_exp_max  & a_man_zero;
    wire b_is_inf    = b_exp_max  & b_man_zero;
    wire a_is_nan    = a_exp_max  & ~a_man_zero;
    wire b_is_nan    = b_exp_max  & ~b_man_zero;

    // -----------------------------------------------------------------------
    // Pattern NaN canonic și inf.
    // -----------------------------------------------------------------------
    wire [WIDTH-1:0] CANON_NAN =
        {1'b0, {EXP{1'b1}}, 1'b1, {(MAN-1){1'b0}}};

    // -----------------------------------------------------------------------
    // Semnificanții cu bitul implicit. Subnormalele au bit implicit 0.
    // -----------------------------------------------------------------------
    wire [MAN:0] sig_a = {~a_exp_zero, ma};
    wire [MAN:0] sig_b = {~b_exp_zero, mb};

    // Exponent efectiv: subnormala folosește exponent stocat 1 cu bit implicit 0.
    localparam EW = EXP + 4;  // exponent lărgit cu semn, margine amplă
    wire signed [EW-1:0] e_a = a_exp_zero ? 1 : $signed({{(EW-EXP){1'b0}}, ea});
    wire signed [EW-1:0] e_b = b_exp_zero ? 1 : $signed({{(EW-EXP){1'b0}}, eb});

    // Produsul semnificanților.
    wire [PW-1:0] prod = sig_a * sig_b;
    wire prod_is_zero = (prod == {PW{1'b0}});

    // -----------------------------------------------------------------------
    // Totul în domeniul combinațional dintr-un singur always, cu întregi.
    // Aceasta evită shift-urile pe wire cu lățimi delicate (sursă de X).
    // -----------------------------------------------------------------------
    // Convenție: valoarea = prod * 2^(e_a + e_b - 2*BIAS - 2*MAN).
    // Dacă punem MSB-ul util al produsului ca bit implicit (1.frac), atunci
    // exponentul real nebiasat = msb_idx + e_a + e_b - 2*BIAS - 2*MAN,
    // iar exponentul stocat = acesta + BIAS.

    integer i;
    integer msb_idx;
    integer e_stored;          // exponent stocat provizoriu (întreg cu semn)
    integer rshift;            // deplasare subnormală la dreapta
    integer k;

    // Mantisa normalizată la MSB pe poziția PW-1 (bit implicit pe PW-1).
    reg [PW-1:0] norm;
    // Mantisa păstrată (bit implicit + MAN biți fracție) = MAN+1 biți.
    reg [MAN:0]  mant;
    reg          guard;
    reg          round_bit;    // primul bit sub guard
    reg          sticky;
    reg [MAN+1:0] mant_rounded;
    reg          round_up;
    reg          is_sub_out;
    reg          mant_carry;
    reg [MAN-1:0] frac_final;
    integer      e_final;
    reg          overflow;

    // Variabile de lucru pentru colectarea G/R/S.
    reg          sticky_acc;

    reg [WIDTH-1:0] numeric_result;

    always @(*) begin
        // ---- 1. găsește MSB-ul produsului ----
        msb_idx = 0;
        for (i = 0; i < PW; i = i + 1) begin
            if (prod[i]) msb_idx = i;
        end

        // ---- 2. normalizează: MSB pe poziția PW-1 ----
        norm = prod << ((PW - 1) - msb_idx);

        // ---- 3. exponent stocat dacă rezultatul ar fi normal ----
        // real nebiasat = msb_idx + e_a + e_b - 2*BIAS - 2*MAN
        // stocat        = real + BIAS
        e_stored = msb_idx + e_a + e_b - BIAS - 2*MAN;

        // ---- 4. decide dacă ieșirea e subnormală ----
        // Cel mai mic exponent normal are stored == 1. Dacă e_stored < 1,
        // denormalizăm: deplasăm mantisa la dreapta cu (1 - e_stored) și
        // fixăm exponentul stocat la 0.
        if (e_stored < 1) begin
            is_sub_out = 1'b1;
            rshift     = 1 - e_stored;   // >= 1
        end else begin
            is_sub_out = 1'b0;
            rshift     = 0;
        end

        // ---- 5. extrage mantisa + G/R/S ----
        // Mantisa normală: bit implicit = norm[PW-1], fracția = norm[PW-2:PW-1-MAN].
        // Guard = norm[PW-2-MAN], apoi restul -> sticky.
        // Pentru subnormal aplicăm o deplasare suplimentară la dreapta cu rshift,
        // colectând în sticky tot ce iese.
        //
        // Lucrăm pe o copie deplasată la dreapta cu rshift a lui `norm`,
        // dar colectăm sticky-ul biților alungați de această deplasare.
        sticky_acc = 1'b0;

        // Colectează sticky din biții alungați de deplasarea subnormală.
        // (biții norm[rshift-1:0], cu saturare dacă rshift >= PW)
        for (k = 0; k < PW; k = k + 1) begin
            if (k < rshift) begin
                if (norm[k]) sticky_acc = 1'b1;
            end
        end

        // Mantisa după deplasarea subnormală (0 dacă rshift >= PW).
        // mant = (norm >> rshift)[PW-1:PW-1-MAN] ... dar cu rshift mare rezultă 0.
        // Construim direct biții doriți prin indexare sigură.
        // Poziția bitului implicit în `norm` deplasat este PW-1; după >>rshift,
        // bitul implicit util este norm[PW-1+rshift] (inexistent => 0).
        //
        // Reformulăm folosind un registru deplasat efectiv:
        begin : extract_block
            reg [PW-1:0] sh;
            integer gpos;
            sh = (rshift >= PW) ? {PW{1'b0}} : (norm >> rshift);
            // mant = sh[PW-1 : PW-1-MAN]
            mant = sh[PW-1 -: (MAN+1)];
            // guard = sh[PW-2-MAN]
            gpos = PW - 2 - MAN;    // = MAN+1 la f32 (48-2-23=23)
            if (gpos >= 0)
                guard = sh[gpos];
            else
                guard = 1'b0;
            // round_bit = sh[gpos-1]
            if (gpos - 1 >= 0)
                round_bit = sh[gpos-1];
            else
                round_bit = 1'b0;
            // sticky = OR a tot ce e sub round_bit în sh, plus sticky_acc,
            // plus round_bit nu intră în sticky (RNE folosește doar guard și
            // OR-ul restului; standard: guard=prima jumătate, restul = sticky).
            // De fapt pentru rotunjire ne trebuie: G (guard) și S (sticky = OR
            // a tuturor biților de sub G). round_bit face parte din sticky.
            sticky = sticky_acc;
            for (k = 0; k < PW; k = k + 1) begin
                if (k < gpos) begin
                    if (sh[k]) sticky = 1'b1;
                end
            end
        end

        // ---- 6. rotunjire RNE ----
        // round_up = guard & (sticky | lsb)
        round_up     = guard & (sticky | mant[0]);
        mant_rounded = {1'b0, mant} + round_up;
        mant_carry   = mant_rounded[MAN+1];

        // ---- 7. exponent final și fracție ----
        if (mant_carry) begin
            // 1.111..1 -> 10.000..0 : fracție 0, exponent +1
            frac_final = {MAN{1'b0}};
            if (is_sub_out)
                // subnormal care prin carry a urcat: exponent 1
                e_final = 1;
            else
                e_final = e_stored + 1;
        end else begin
            frac_final = mant_rounded[MAN-1:0];
            if (is_sub_out) begin
                // bit implicit mant_rounded[MAN]==1 => cel mai mic normal (exp 1)
                e_final = mant_rounded[MAN] ? 1 : 0;
            end else begin
                e_final = e_stored;
            end
        end

        // ---- 8. overflow ----
        overflow = (e_final >= EMAX);

        // ---- 9. compune rezultatul numeric (fără cazuri speciale) ----
        if (overflow)
            numeric_result = {sign, {EXP{1'b1}}, {MAN{1'b0}}};        // inf
        else if (prod_is_zero)
            numeric_result = {sign, {EXP{1'b0}}, {MAN{1'b0}}};        // zero
        else
            numeric_result = {sign, e_final[EXP-1:0], frac_final};
    end

    // -----------------------------------------------------------------------
    // Multiplexor cazuri speciale (prioritate NaN).
    // -----------------------------------------------------------------------
    wire any_nan        = a_is_nan | b_is_nan;
    wire inf_times_zero = (a_is_inf & b_is_zero) | (b_is_inf & a_is_zero);
    wire any_inf        = a_is_inf | b_is_inf;
    wire any_zero       = a_is_zero | b_is_zero;

    wire [WIDTH-1:0] inf_result  = {sign, {EXP{1'b1}}, {MAN{1'b0}}};
    wire [WIDTH-1:0] zero_result = {sign, {EXP{1'b0}}, {MAN{1'b0}}};

    reg [WIDTH-1:0] result;
    always @(*) begin
        if (any_nan || inf_times_zero)
            result = CANON_NAN;
        else if (any_inf)
            result = inf_result;      // inf * finit-nenul -> inf cu semn xor
        else if (any_zero)
            result = zero_result;     // 0 * finit -> zero cu semn
        else
            result = numeric_result;
    end

    assign y = result;
endmodule
`default_nettype wire
