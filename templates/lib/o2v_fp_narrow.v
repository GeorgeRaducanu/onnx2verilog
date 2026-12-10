// o2v_fp_narrow — îngustare f32 (8,23) -> float (EXP,MAN) cu O SINGURĂ rotunjire.
// Verilog-2001, pur combinațional. Generator onnx2verilog v0.1.
//
// RNE (round to nearest, ties to even). Overflow -> ±inf. Underflow -> subnormal
// sau ±0. NaN -> NaN canonic al tipului țintă. ±inf -> ±inf. ±0 -> ±0.
// Aceasta este singura rotunjire finală din nucleele _acc (f16/bf16).
//
// Țintă: f16=(5,10), bf16=(8,7). Presupune EXP<=8, MAN<=23.

module o2v_fp_narrow #(
    parameter EXP = 5,
    parameter MAN = 10
) (
    input  wire [31:0]      x,
    output wire [EXP+MAN:0] y
);
    localparam W        = EXP + MAN + 1;
    localparam BIAS_OUT = (1 << (EXP-1)) - 1;
    localparam EALL     = (1 << EXP) - 1;

    wire        s = x[31];
    wire [7:0]  e = x[30:23];
    wire [22:0] m = x[22:0];

    wire e_zero = (e == 8'h00);
    wire e_max  = (e == 8'hFF);
    wire m_zero = (m == 23'd0);

    wire is_zero = e_zero & m_zero;
    wire is_inf  = e_max  & m_zero;
    wire is_nan  = e_max  & ~m_zero;

    wire [W-1:0] CANON_NAN = {1'b0, {EXP{1'b1}}, 1'b1, {(MAN-1){1'b0}}};
    wire [W-1:0] POS_INF   = {1'b0, {EXP{1'b1}}, {MAN{1'b0}}};

    // Semnificantul f32 cu bit implicit: 1.m (normal) sau 0.m (subnormal).
    wire [23:0] sig_f32 = {~e_zero, m};
    // Exponent real nebiasat f32: normal => e-127; subnormal => 1-127 = -126.
    wire signed [10:0] exp_real = e_zero ? -126 : ($signed({3'b0, e}) - 127);

    // Vrem sa exprimam valoarea ca (1.frac_out) * 2^E_out in tipul tinta, apoi RNE.
    // Campul exponent tinta normal = exp_real + BIAS_OUT, cu 1 bit implicit si MAN
    // biti fractie. f32 are 23 biti fractie, deci pastram MAN din 23; restul -> G/R/S.
    //
    // Cazul normal tinta: exp_t = exp_real + BIAS_OUT, 1 <= exp_t <= EALL-1.
    // Cazul subnormal tinta: exp_real + BIAS_OUT < 1 => deplasam sig la dreapta.
    // Cazul overflow: exp_real + BIAS_OUT >= EALL => inf (dupa rotunjire).

    reg signed [11:0] exp_t;     // exponent tinta provizoriu (camp)
    reg [23:0] sig;              // semnificant aliniat (bit implicit pe poz 23)
    reg [11:0] rsh;              // deplasare subnormala
    reg        subnormal;
    integer i;

    // round-extract: pastram MAN biti din fractie, restul -> guard/sticky.
    reg [MAN-1:0] frac_keep;
    reg           guard;
    reg           sticky;
    reg [MAN+1:0] kept_rnd;      // carry(1) + bit implicit(1) + MAN biti fractie
    reg           round_up;
    reg [EXP-1:0] ef;
    reg [MAN-1:0] mf;
    reg           ovf;
    reg [W-1:0]   y_num;

    reg [23:0] sigsh;            // semnificant dupa eventuala deplasare subnormala
    reg        lost;             // sticky din deplasarea subnormala

    // Renormalizare pentru intrare f32 subnormala: aducem MSB pe pozitia 23.
    integer bi;
    reg [4:0] smsb;              // pozitia MSB in mantisa f32 subnormala (0..22)
    reg       sfound;
    reg signed [11:0] er_eff;    // exponent real efectiv dupa renormalizare
    reg [23:0] sig_eff;          // semnificant normalizat (bit implicit pe 23)

    always @(*) begin
        if (e_zero) begin
            // subnormal f32: valoare = m * 2^-149. MSB la poz smsb => exponent
            // real = smsb - 149 + 23 = smsb - 126. Normalizam sig la bit 23.
            smsb = 0; sfound = 1'b0;
            for (bi = 22; bi >= 0; bi = bi - 1)
                if (!sfound && m[bi]) begin smsb = bi[4:0]; sfound = 1'b1; end
            er_eff  = $signed({7'b0, smsb}) - 149;
            sig_eff = ({1'b0, m}) << (23 - smsb);   // aduce MSB pe pozitia 23
        end else begin
            er_eff  = exp_real;
            sig_eff = sig_f32;
        end
    end

    always @(*) begin
        exp_t = er_eff + BIAS_OUT;
        sig   = sig_eff;                 // bit implicit pe bit 23 (renormalizat)
        subnormal = 1'b0;
        rsh = 0;
        lost = 1'b0;
        sigsh = sig;

        if (exp_t < 1) begin
            // subnormal tinta: deplasam dreapta cu (1 - exp_t), colectam sticky.
            subnormal = 1'b1;
            rsh = 1 - exp_t;
            if (rsh >= 24) begin
                lost  = |sig;
                sigsh = 24'd0;
            end else begin
                lost  = 1'b0;
                for (i = 0; i < 24; i = i + 1)
                    if (i < rsh) if (sig[i]) lost = 1'b1;
                sigsh = sig >> rsh;
            end
        end

        // Acum sigsh are bit implicit "logic" pe pozitia 23 (daca normal) sau
        // reprezinta deja valoarea deplasata (subnormal). Pastram MAN biti de sus
        // ai fractiei: frac = sigsh[22 : 23-MAN]; guard = sigsh[22-MAN]; restul S.
        frac_keep = sigsh[22 -: MAN];
        guard  = (23-MAN-1 >= 0) ? sigsh[22-MAN] : 1'b0;
        sticky = lost;
        for (i = 0; i < 24; i = i + 1)
            if (i < (22-MAN)) if (sigsh[i]) sticky = 1'b1;

        // kept = bit implicit (sigsh[23]) + frac_keep
        round_up = guard & (sticky | frac_keep[0]);
        kept_rnd = {sigsh[23], frac_keep} + round_up;

        ovf = 1'b0;
        if (subnormal) begin
            if (kept_rnd[MAN]) begin
                // rotunjirea a promovat subnormalul la cel mai mic normal (exp=1)
                ef = 1;
                mf = {MAN{1'b0}};
            end else begin
                ef = 0;
                mf = kept_rnd[MAN-1:0];
            end
        end else begin
            if (kept_rnd[MAN+1]) begin
                // carry de rotunjire: exponent +1
                exp_t = exp_t + 1;
                mf = {MAN{1'b0}};
            end else begin
                mf = kept_rnd[MAN-1:0];
            end
            if (exp_t >= EALL) begin
                ovf = 1'b1;
                ef  = {EXP{1'b1}};
            end else begin
                ef = exp_t[EXP-1:0];
            end
        end

        if (ovf) y_num = {s, {EXP{1'b1}}, {MAN{1'b0}}};   // inf
        else     y_num = {s, ef, mf};
    end

    reg [W-1:0] y_r;
    always @(*) begin
        if (is_nan)       y_r = CANON_NAN;
        else if (is_inf)  y_r = s ? {1'b1, POS_INF[W-2:0]} : POS_INF;
        else if (is_zero) y_r = {s, {(W-1){1'b0}}};
        else              y_r = y_num;
    end
    assign y = y_r;
endmodule
