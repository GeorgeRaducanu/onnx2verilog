// o2v_fp_to_int_rne — rotunjește o valoare float (EXP,MAN) la cel mai apropiat
// întreg, ties-to-even (RNE), și o emite ca întreg cu semn pe OW biți (OW<=33).
// Pur combinațional. Verilog-2001. Generator onnx2verilog v0.1.
//
// Echivalent numpy np.rint(x) (round-half-to-even) urmat de conversie la întreg.
// `ovf` indică faptul că valoarea întreagă rotunjită depășește intervalul cu
// semn pe OW biți sau că intrarea e inf/NaN; `neg` dă semnul (pentru saturare
// corectă în apelant). Pentru QuantizeLinear valorile uzuale încap în OW=33.

module o2v_fp_to_int_rne #(
    parameter EXP = 8,
    parameter MAN = 23,
    parameter OW  = 33          // lățimea întregului cu semn produs (<=33)
) (
    input  wire [EXP+MAN:0]   x,
    output wire signed [OW-1:0] q,   // întreg rotunjit (saturat în apelant)
    output wire               ovf,   // depășire interval / inf / NaN
    output wire               is_nan
);
    localparam FW   = EXP + MAN + 1;
    localparam SIG  = MAN + 1;
    localparam BIAS = (1 << (EXP-1)) - 1;
    localparam EALL = (1 << EXP) - 1;
    localparam EEW  = EXP + 4;

    wire          s   = x[FW-1];
    wire [EXP-1:0] e  = x[FW-2:MAN];
    wire [MAN-1:0] m  = x[MAN-1:0];
    wire e_zero = (e == {EXP{1'b0}});
    wire e_max  = (e == EALL[EXP-1:0]);
    wire m_zero = (m == {MAN{1'b0}});
    wire f_is_nan = e_max && !m_zero;
    wire f_is_inf = e_max && m_zero;

    // Semnificant cu bit implicit (normal). Subnormal => |x|<1.
    wire [SIG-1:0] sig = {~e_zero, m};
    // exponent nebiasat; subnormal foloseste 1-BIAS dar |x|<1 oricum.
    wire signed [EEW-1:0] f_exp =
        e_zero ? ($signed(1) - $signed(BIAS[EEW-1:0]))
               : ($signed({{(EEW-EXP){1'b0}}, e}) - $signed(BIAS[EEW-1:0]));

    // Valoarea = sig * 2^(f_exp - MAN). Rotunjim la intreg cu RNE.
    // Lucram pe o magnitudine larga (64 biti) + guard/round/sticky pentru partea
    // fractionara aruncata.
    reg [63:0] mag;             // partea intreaga a |x| (trunchiata)
    reg        gbit;            // bitul guard (prima zecimala binara)
    reg        sticky;          // OR a bitilor sub guard
    reg        ov;             // magnitudine prea mare pt OW
    integer    sh, t;
    reg [63:0] ext;            // sig extins la 64
    always @(*) begin
        mag = 64'd0; gbit = 1'b0; sticky = 1'b0; ov = 1'b0;
        ext = {{(64-SIG){1'b0}}, sig};
        if (e_zero && m_zero) begin
            mag = 0; gbit = 0; sticky = 0;        // +-0
        end else if (f_exp >= $signed(63)) begin
            // |x| >= 2^63: cu siguranta depaseste OW<=33
            mag = 64'hFFFFFFFFFFFFFFFF; ov = 1'b1;
        end else if (f_exp >= $signed(MAN)) begin
            // deplasare stanga: nicio parte fractionara
            sh = f_exp - MAN;
            mag = ext << sh;
            gbit = 1'b0; sticky = 1'b0;
        end else if (f_exp >= $signed(0)) begin
            // deplasare dreapta cu (MAN - f_exp); partea fractionara -> G/S
            sh = MAN - f_exp;           // 1..MAN
            mag = ext >> sh;
            // guard = bit (sh-1) al lui ext; sticky = OR bitii sub guard
            gbit = ext[sh-1];
            sticky = 1'b0;
            for (t = 0; t < 64; t = t + 1)
                if (t < (sh-1)) if (ext[t]) sticky = 1'b1;
        end else begin
            // |x| < 1: partea intreaga 0; guard/sticky din |x|.
            // valoarea = ext * 2^(f_exp-MAN). f_exp<0.
            // guard = bit ce reprezinta 0.5 => necesita deplasare dreapta cu
            // (MAN - f_exp) pozitii; guard la pozitia (MAN - f_exp - 1).
            mag = 0;
            sh = MAN - f_exp;           // > MAN
            if (sh-1 < 64) gbit = ext[sh-1];
            else gbit = 1'b0;
            sticky = 1'b0;
            for (t = 0; t < 64; t = t + 1)
                if (t < (sh-1)) if (ext[t]) sticky = 1'b1;
        end
    end

    // RNE pe magnitudine: incrementeaza daca gbit & (sticky | mag[0]).
    wire round_up = gbit & (sticky | mag[0]);
    reg [64:0] mag_rnd;
    always @(*) mag_rnd = {1'b0, mag} + round_up;

    // Verifica depasirea intervalului cu semn pe OW biti.
    // Pozitiv: mag_rnd <= 2^(OW-1)-1 ; Negativ: mag_rnd <= 2^(OW-1).
    wire [64:0] pos_max = ((65'd1 << (OW-1)) - 1);
    wire [64:0] neg_max = (65'd1 << (OW-1));
    wire range_ovf = ov || f_is_inf ||
                     (!s && (mag_rnd > pos_max)) ||
                     ( s && (mag_rnd > neg_max));

    // Int cu semn pe OW biti (complement fata de 2).
    reg signed [OW-1:0] qv;
    always @(*) begin
        if (s) qv = -$signed(mag_rnd[OW-1:0]);
        else   qv =  $signed(mag_rnd[OW-1:0]);
    end

    assign q      = qv;
    assign ovf    = range_ovf | f_is_nan;
    assign is_nan = f_is_nan;
endmodule
