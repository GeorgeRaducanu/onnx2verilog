// Generator onnx2verilog v0.1
// o2v_fp_add: adunare IEEE-754 pur combinationala, bit-exact cu numpy/Rust f32.
// Verilog-2001. Fara clk/stare. Rotunjire la cel mai apropiat, egalitate la par (RNE).
// Suport complet pentru subnormale (intrare si iesire), guard/round/sticky prin
// aliniere, anulare/renormalizare la scadere efectiva, reguli de semn pentru zero.
// Scaderea se face de apelant inversand bitul de semn al lui b inainte de apel.
//
// Parametri: EXP = latime exponent, MAN = latime mantisa (fara bitul implicit).
// Pentru f32: EXP=8, MAN=23.
//
// NaN canonic emis intotdeauna: {0, {EXP{1}}, 1, {(MAN-1){0}}}  (0x7FC00000 la f32).

module o2v_fp_add #(
    parameter EXP = 8,
    parameter MAN = 23
) (
    input  wire [EXP+MAN:0] a,
    input  wire [EXP+MAN:0] b,
    output wire [EXP+MAN:0] y
);
    // ---- Latimi derivate (literali calculati din parametri, fara $clog2) ----
    localparam W     = EXP + MAN + 1;      // latime totala a cuvantului
    localparam SIG   = MAN + 1;            // mantisa cu bit implicit
    localparam BIAS  = (1 << (EXP-1)) - 1; // bias exponent
    localparam EMAX  = (1 << EXP) - 1;     // exponent "tot 1" (inf/nan)

    // Latimi de lucru generoase, ca sa nu pierdem biti.
    // EW: exponent cu semn/extindere. MW: mantisa aliniata + GRS.
    localparam EW = EXP + 3;               // exponent de lucru (cu overflow/underflow)
    // Mantisa de lucru: SIG biti + 3 biti GRS + 1 bit de carry in fata.
    // Pentru shift-uri mari pastram stickiness prin OR.
    localparam MW = SIG + 4;               // [carry | SIG | guard | round | sticky...]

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

    wire a_is_zero  = a_exp_zero & a_man_zero;
    wire b_is_zero  = b_exp_zero & b_man_zero;
    wire a_is_sub   = a_exp_zero & ~a_man_zero;
    wire b_is_sub   = b_exp_zero & ~b_man_zero;
    wire a_is_inf   = a_exp_max  & a_man_zero;
    wire b_is_inf   = b_exp_max  & b_man_zero;
    wire a_is_nan   = a_exp_max  & ~a_man_zero;
    wire b_is_nan   = b_exp_max  & ~b_man_zero;

    // NaN canonic
    wire [W-1:0] CANON_NAN = {1'b0, {EXP{1'b1}}, 1'b1, {(MAN-1){1'b0}}};
    wire [W-1:0] POS_INF   = {1'b0, {EXP{1'b1}}, {MAN{1'b0}}};
    wire [W-1:0] NEG_INF   = {1'b1, {EXP{1'b1}}, {MAN{1'b0}}};

    // ---- Mantise cu bit implicit si exponent efectiv ----
    // Pentru subnormale exponentul efectiv este 1 (nu 0), bit implicit 0.
    wire [SIG-1:0] mant_a = {~a_exp_zero, fa};
    wire [SIG-1:0] mant_b = {~b_exp_zero, fb};
    // Exponent de lucru (extins), subnormal -> 1.
    wire [EW-1:0] exp_a = a_exp_zero ? {{(EW-1){1'b0}}, 1'b1} : {{(EW-EXP){1'b0}}, ea};
    wire [EW-1:0] exp_b = b_exp_zero ? {{(EW-1){1'b0}}, 1'b1} : {{(EW-EXP){1'b0}}, eb};

    // ---- Ordonare: operandul mai mare in magnitudine devine "big" ----
    // Compara (exp, mant). Daca egale, oricare e big.
    wire a_ge_b = (exp_a > exp_b) ||
                  ((exp_a == exp_b) && (mant_a >= mant_b));

    wire           s_big   = a_ge_b ? sa     : sb;
    wire           s_small = a_ge_b ? sb     : sa;
    wire [EW-1:0]  e_big   = a_ge_b ? exp_a  : exp_b;
    wire [EW-1:0]  e_small = a_ge_b ? exp_b  : exp_a;
    wire [SIG-1:0] m_big   = a_ge_b ? mant_a : mant_b;
    wire [SIG-1:0] m_small = a_ge_b ? mant_b : mant_a;

    wire eff_sub = s_big ^ s_small; // scadere efectiva daca semnele difera

    // ---- Aliniere a mantisei mai mici ----
    // Diferenta de exponent.
    wire [EW-1:0] ediff = e_big - e_small;

    // Extindem mantisele la MW biti, aliniate la stanga cu 3 biti GRS la dreapta.
    // Layout: bit[MW-1]=carry(0 initial), [MW-2 : 3]=SIG, [2]=G,[1]=R,[0]=S.
    // Punem SIG pe pozitiile [MW-2 : 3].
    wire [MW-1:0] big_ext   = {1'b0, m_big,   3'b000};
    wire [MW-1:0] small_ext = {1'b0, m_small, 3'b000};

    // Shift la dreapta cu ediff, cu colectare sticky (OR a bitilor pierduti).
    // Daca ediff >= MW, mantisa mica devine 0 dar sticky=1 (daca era nenula).
    reg  [MW-1:0] small_sh;
    reg           lost_sticky;
    integer       sh;
    reg  [MW-1:0] tmp;
    integer       k;
    always @(*) begin
        if (ediff >= MW) begin
            small_sh    = {MW{1'b0}};
            lost_sticky = |small_ext; // orice bit nenul devine sticky
        end else begin
            sh = ediff;
            small_sh = small_ext >> sh;
            // sticky = OR a bitilor deplasati in afara
            lost_sticky = 1'b0;
            tmp = small_ext;
            for (k = 0; k < MW; k = k + 1) begin
                if (k < sh) begin
                    lost_sticky = lost_sticky | tmp[0];
                    tmp = tmp >> 1;
                end
            end
        end
    end

    // Mantisa mica aliniata, cu bitul sticky al pierderilor imprimat pe LSB.
    wire [MW-1:0] small_aligned = small_sh | {{(MW-1){1'b0}}, lost_sticky};

    // ---- Adunare / scadere a mantiselor aliniate ----
    reg  [MW-1:0] sum_m;
    always @(*) begin
        if (eff_sub)
            sum_m = big_ext - small_aligned;
        else
            sum_m = big_ext + small_aligned;
    end

    // ---- Normalizare ----
    // Exponent de lucru pleaca de la e_big. Pozitia bitului cel mai semnificativ
    // "normal" este bit[MW-2] (adica top-ul lui SIG, unde ar sta bitul implicit=1).
    // La adunare poate aparea carry in bit[MW-1]. La scadere trebuie sa gasim
    // primul 1 (leading zero count) si sa deplasam la stanga.

    // Gasim indexul celui mai semnificativ bit setat in sum_m.
    integer msb;
    reg     any;
    integer j;
    always @(*) begin
        msb = -1;
        any = 1'b0;
        for (j = MW-1; j >= 0; j = j - 1) begin
            if (!any && sum_m[j]) begin
                msb = j;
                any = 1'b1;
            end
        end
    end

    // Pozitia de referinta a bitului implicit in big_ext este MW-2.
    // normshift = msb - (MW-2): daca pozitiv => shift dreapta (carry), daca
    // negativ => shift stanga (cancellation).
    // Exponent rezultat = e_big + (msb - (MW-2)).

    reg  signed [EW:0] e_res; // exponent de lucru cu semn
    reg  [MW-1:0] m_norm;   // mantisa normalizata: bit implicit pe pozitia MW-2
    reg           result_zero;
    integer       shamt;
    integer       lshift;
    integer       max_lshift;
    always @(*) begin
        result_zero = 1'b0;
        e_res  = 0;
        m_norm = {MW{1'b0}};
        shamt  = 0;
        lshift = 0;
        max_lshift = 0;
        if (!any) begin
            // suma exact zero
            result_zero = 1'b1;
        end else begin
            // dorim MSB la pozitia MW-2
            shamt = msb - (MW-2);
            if (shamt >= 0) begin
                // shift dreapta cu shamt, cu sticky colectat
                m_norm = sum_m >> shamt;
                // reimprimam sticky pierdut la shift dreapta
                begin : rshift_sticky
                    reg sk;
                    reg [MW-1:0] t2;
                    integer q;
                    sk = 1'b0;
                    t2 = sum_m;
                    for (q = 0; q < MW; q = q + 1) begin
                        if (q < shamt) begin
                            sk = sk | t2[0];
                            t2 = t2 >> 1;
                        end
                    end
                    m_norm = m_norm | {{(MW-1){1'b0}}, sk};
                end
                e_res = $signed({1'b0, e_big}) + shamt;
            end else begin
                // shift stanga pentru normalizare (cancellation), dar nu sub exp=1.
                // lshift dorit = -shamt; limitat astfel incat e_big - lshift >= 1.
                lshift = -shamt;
                max_lshift = $signed({1'b0, e_big}) - 1; // cat putem cobori pana la exp 1
                if (max_lshift < 0) max_lshift = 0;
                if (lshift > max_lshift) lshift = max_lshift;
                m_norm = sum_m << lshift;
                e_res  = $signed({1'b0, e_big}) - lshift;
            end
        end
    end

    // ---- Tratarea underflow in domeniul subnormal ----
    // Daca e_res < 1, deplasam mantisa la dreapta ca sa producem subnormal,
    // colectand sticky. Exponentul stocat devine 0.

    reg  [MW-1:0] m_final;
    reg  [EW-1:0] e_final;
    integer sub_sh;
    always @(*) begin
        m_final = m_norm;
        e_final = result_zero ? {EW{1'b0}} : e_res[EW-1:0];
        if (!result_zero && e_res < 1) begin
            // de deplasat la dreapta cu (1 - e_res) pentru a ajunge la exp=1 stocat ca 0
            sub_sh = 1 - e_res;
            begin : subshift
                reg sk2;
                reg [MW-1:0] t3;
                integer q2;
                if (sub_sh >= MW) begin
                    sk2 = |m_norm;
                    m_final = {{(MW-1){1'b0}}, sk2};
                end else begin
                    sk2 = 1'b0;
                    t3 = m_norm;
                    for (q2 = 0; q2 < MW; q2 = q2 + 1) begin
                        if (q2 < sub_sh) begin
                            sk2 = sk2 | t3[0];
                            t3 = t3 >> 1;
                        end
                    end
                    m_final = (m_norm >> sub_sh) | {{(MW-1){1'b0}}, sk2};
                end
            end
            e_final = {EW{1'b0}}; // stocat ca subnormal (exp field 0 -> adaugam 0 dupa rotunjire)
        end else if (!result_zero && e_res == 1 && !m_norm[MW-2]) begin
            // Caz subnormal: exponent de lucru 1 dar bitul implicit e 0.
            // Numarul este subnormal; exponentul stocat este 0, mantisa neschimbata.
            e_final = {EW{1'b0}};
        end
    end

    // ---- Rotunjire RNE ----
    // m_final layout: bit[MW-2] = bit implicit (sau 0 pentru subnormal),
    // bitii mantisei stocate = [MW-3 : MW-2-MAN], apoi G=[MW-3-MAN], R, S.
    // Mai simplu: dupa normalizare, cei MAN biti stocati sunt sub bitul implicit,
    // iar G/R/S sunt cei 3 biti de jos combinati.
    // Pozitia bitului implicit = MW-2. Biti pastrati: implicit + MAN = pozitiile
    // [MW-2 : MW-2-MAN]. LSB pastrat = pozitia (MW-2-MAN).
    // Guard = bit imediat sub LSB pastrat; round + sticky = restul.

    localparam LSB_POS = MW - 2 - MAN; // pozitia LSB pastrat (bitul cel mai de jos al mantisei stocate)

    wire [SIG-1:0] kept     = m_final[MW-2 : LSB_POS];           // implicit + MAN biti = SIG biti
    wire           guard    = (LSB_POS >= 1) ? m_final[LSB_POS-1] : 1'b0;
    wire           round_lo = (LSB_POS >= 2) ? m_final[LSB_POS-2] : 1'b0;
    // sticky = OR a tuturor bitilor sub round
    reg  sticky_rest;
    integer p;
    always @(*) begin
        sticky_rest = 1'b0;
        for (p = 0; p < MW; p = p + 1) begin
            if (p < (LSB_POS-2))
                sticky_rest = sticky_rest | m_final[p];
        end
    end
    wire sticky = round_lo | sticky_rest;

    // RNE: incrementam daca guard=1 si (sticky sau LSB pastrat = 1)
    wire lsb_kept = kept[0];
    wire round_up = guard & (sticky | lsb_kept);

    wire [SIG:0] kept_rnd = {1'b0, kept} + {{SIG{1'b0}}, round_up}; // +1 bit pentru carry la rotunjire

    // Daca rotunjirea produce carry (ex: 1.111..1 -> 10.000..0), creste exponentul.
    reg  [EW-1:0] e_post;
    reg  [SIG-1:0] m_post; // mantisa SIG biti (implicit + MAN)
    always @(*) begin
        if (kept_rnd[SIG]) begin
            // carry out din rotunjire: mantisa devine 1.000..0, exp+1
            m_post = kept_rnd[SIG:1]; // deplasam dreapta cu 1 (ia bitii de sus)
            e_post = e_final + 1'b1;
        end else begin
            m_post = kept_rnd[SIG-1:0];
            // Tranzitie subnormal->normal: daca eram subnormal (e_final=0) iar
            // bitul implicit a devenit 1 prin rotunjire, exponentul stocat devine 1.
            if (e_final == {EW{1'b0}} && m_post[SIG-1])
                e_post = {{(EW-1){1'b0}}, 1'b1};
            else
                e_post = e_final;
        end
    end

    // Nota privind subnormal->normal: daca eram in cazul subnormal (e_final=0)
    // si rotunjirea a dat carry ce face bitul implicit = 1 cu m_post[SIG-1]=1,
    // atunci e_post=1 stocat corect (field exponent devine 1). e_final era 0 deci
    // e_post poate deveni 1 natural. Mantisa stocata = m_post[MAN-1:0].

    // ---- Overflow la infinit ----
    // Daca exponentul rezultat (stocat) >= EMAX, emitem inf.
    wire [EW-1:0] e_post_stored = e_post; // deja in domeniul "stocat" (subnormal are 0)
    wire overflow = (e_post_stored >= EMAX);

    // ---- Semnul rezultatului finit normal ----
    wire sign_norm = s_big; // la scadere efectiva, big domina semnul

    // ---- Regula de semn pentru zero exact ----
    // Daca rezultatul e zero (anulare completa in scadere, sau 0+0):
    //  - x + (-x) => +0 (RNE)
    //  - -0 + -0  => -0
    //  - +0 + -0  => +0
    // In general, zero rezultat din scadere efectiva => +0; din adunare de doua
    // zerouri cu acelasi semn negativ => -0.
    wire both_neg_zero = a_is_zero & b_is_zero & sa & sb; // -0 + -0
    wire zero_sign = both_neg_zero ? 1'b1 : 1'b0;

    // ---- Asamblare rezultat finit ----
    wire [W-1:0] result_finite =
        result_zero ? {zero_sign, {(W-1){1'b0}}} :
        {sign_norm, e_post_stored[EXP-1:0], m_post[MAN-1:0]};

    wire [W-1:0] result_inf = sign_norm ? NEG_INF : POS_INF;

    // ---- Prioritate specialuri ----
    // NaN orice intrare => NaN canonic.
    // inf + (-inf) => NaN; inf + inf (acelasi semn) => inf; inf + finit => inf.
    wire any_nan = a_is_nan | b_is_nan;
    wire inf_inf_opp = a_is_inf & b_is_inf & (sa ^ sb);
    wire inf_inf_same = a_is_inf & b_is_inf & ~(sa ^ sb);
    wire some_inf = a_is_inf | b_is_inf;

    reg [W-1:0] y_r;
    always @(*) begin
        if (any_nan || inf_inf_opp)
            y_r = CANON_NAN;
        else if (inf_inf_same)
            y_r = sa ? NEG_INF : POS_INF; // acelasi semn
        else if (a_is_inf)
            y_r = sa ? NEG_INF : POS_INF;
        else if (b_is_inf)
            y_r = sb ? NEG_INF : POS_INF;
        else if (overflow)
            y_r = result_inf;
        else
            y_r = result_finite;
    end

    assign y = y_r;

endmodule
