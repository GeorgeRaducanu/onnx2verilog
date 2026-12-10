// o2v_fp_widen — lărgire exactă a unui float (EXP,MAN) la f32 (8,23).
// Verilog-2001, pur combinațional. Generator onnx2verilog v0.1.
//
// Orice valoare f16/bf16 (EXP<=8, MAN<=23) este reprezentabilă EXACT în f32.
// Reguli:
//   zero          -> ±0 f32 (același semn)
//   subnormal     -> normal f32 (renormalizare: shift stânga + exponent ajustat)
//   normal        -> normal f32 (rebias exponent, extindere mantisă cu zerouri)
//   inf           -> ±inf f32
//   NaN           -> NaN canonic f32 (0x7FC00000)
//
// Presupune EXP<=8 și MAN<=23 (f16=(5,10), bf16=(8,7), f32=(8,23)). Pentru f32
// de intrare lărgirea este identitatea.

module o2v_fp_widen #(
    parameter EXP = 5,
    parameter MAN = 10
) (
    input  wire [EXP+MAN:0] x,
    output wire [31:0]      y
);
    localparam BIAS_IN  = (1 << (EXP-1)) - 1;   // bias tip sursă
    localparam BIAS_OUT = 127;                  // bias f32
    localparam EALL     = (1 << EXP) - 1;       // exponent "tot 1" sursă

    wire           s  = x[EXP+MAN];
    wire [EXP-1:0] e  = x[EXP+MAN-1:MAN];
    wire [MAN-1:0] m  = x[MAN-1:0];

    wire e_zero = (e == {EXP{1'b0}});
    wire e_max  = (e == EALL[EXP-1:0]);
    wire m_zero = (m == {MAN{1'b0}});

    wire is_zero = e_zero & m_zero;
    wire is_sub  = e_zero & ~m_zero;
    wire is_inf  = e_max  & m_zero;
    wire is_nan  = e_max  & ~m_zero;

    localparam [31:0] CANON_NAN_F32 = 32'h7FC00000;

    // ---- Normal: rebias exponent, extinde mantisa la 23 biti (zero-pad jos) ----
    // exp_f32 = e - BIAS_IN + 127.  man_f32 = m << (23 - MAN).
    wire [8:0]  e_norm = e - BIAS_IN[EXP-1:0] + BIAS_OUT;   // se incadreaza in 9 biti
    wire [22:0] m_norm = {m, {(23-MAN){1'b0}}};

    // ---- Subnormal sursă: valoare = m * 2^(1-BIAS_IN-MAN). Renormalizam.
    // Gasim MSB al lui m. exp real nebiasat = (1-BIAS_IN) - (MAN-1-msb).
    // Daca exp real >= -126 (f32 min normal), rezultatul e f32 NORMAL
    //   (cazul f16: subnormalele devin normale in f32).
    // Daca exp real < -126, rezultatul e f32 SUBNORMAL (cazul bf16).
    integer bi;
    reg [4:0] msb;           // pozitia MSB in m (0..MAN-1), MAN<=23 => 5 biti
    reg       found;
    reg signed [11:0] exp_sub;   // exponent real nebiasat (cu semn, margine)
    reg [22:0] man_sub;
    reg [7:0]  ef_sub;           // campul exponent f32 rezultat
    reg [MAN-1:0] mshift;
    reg [23:0] sig_sub;          // 1.frac pe 24 biti (bit implicit + 23)
    integer rsh;
    always @(*) begin
        msb = 0; found = 1'b0;
        for (bi = MAN-1; bi >= 0; bi = bi - 1) begin
            if (!found && m[bi]) begin msb = bi[4:0]; found = 1'b1; end
        end
        exp_sub = $signed({7'b0, msb}) + (1 - BIAS_IN - MAN);
        // mantisa normalizata cu bit implicit pe pozitia 23: 1.frac in 24 biti.
        // aducem MSB-ul lui m pe pozitia 23 (bit implicit al f32).
        mshift  = m << (MAN-1 - msb);                 // MSB pe bit MAN-1
        // sig = {1 (implicit), frac extins la 23}
        sig_sub = {1'b1, mshift[MAN-2:0], {(23-(MAN-1)){1'b0}}};
        if (exp_sub >= -126) begin
            // f32 normal
            ef_sub  = exp_sub + 127;
            man_sub = sig_sub[22:0];
        end else begin
            // f32 subnormal: deplasam sig la dreapta cu (-126 - exp_sub), exp field 0.
            rsh = (-126) - exp_sub;                    // >= 1
            ef_sub  = 8'd0;
            if (rsh >= 24) man_sub = 23'd0;
            else           man_sub = (sig_sub >> rsh);  // exact, fara pierderi
        end
    end

    wire [31:0] y_zero = {s, 31'b0};
    wire [31:0] y_inf  = {s, 8'hFF, 23'b0};
    wire [31:0] y_norm = {s, e_norm[7:0], m_norm};
    wire [31:0] y_sub  = {s, ef_sub, man_sub};

    reg [31:0] y_r;
    always @(*) begin
        if (is_nan)       y_r = CANON_NAN_F32;
        else if (is_inf)  y_r = y_inf;
        else if (is_zero) y_r = y_zero;
        else if (is_sub)  y_r = y_sub;
        else              y_r = y_norm;
    end
    assign y = y_r;
endmodule
