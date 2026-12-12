// o2v_log — log(x) natural pentru f32, bit-exact cu refs::transcendental::log_f32.
// Verilog-2001, combinațional (compune nucleele IEEE o2v_fp_add/mul + conversie).
//
// x = m·2^e, m ∈ [1,2) (din biți). Dacă m > √2, m/=2, e+=1. t=m-1.
// log(1+t) ≈ Horner grad 8; log(x) = e·ln2 + log(1+t).
// Constante f32: LN2=0x3F317218, SQRT2=0x3FB504F3,
//   C1=1, C2=-1/2=0xBF000000, C3=1/3=0x3EAAAAAB, C4=-1/4=0xBE800000,
//   C5=1/5=0x3E4CCCCD, C6=-1/6=0xBE2AAAAB, C7=1/7=0x3E124925, C8=-1/8=0xBE000000.
// Cazuri: NaN->NaN; x<0 -> NaN; x==0 -> -inf; +inf -> +inf.

module o2v_log #(
    parameter EXP = 8,
    parameter MAN = 23
) (
    input  wire [EXP+MAN:0] x,
    output wire [EXP+MAN:0] y
);
    localparam W = EXP + MAN + 1;
    localparam [31:0] LN2   = 32'h3F317218;
    localparam [31:0] SQRT2 = 32'h3FB504F3;
    localparam [31:0] C1 = 32'h3F800000;
    localparam [31:0] C2 = 32'hBF000000;
    localparam [31:0] C3 = 32'h3EAAAAAB;
    localparam [31:0] C4 = 32'hBE800000;
    localparam [31:0] C5 = 32'h3E4CCCCD;
    localparam [31:0] C6 = 32'hBE2AAAAB;
    localparam [31:0] C7 = 32'h3E124925;
    localparam [31:0] C8 = 32'hBE000000;

    wire        xs = x[31];
    wire [7:0]  xe = x[30:23];
    wire [22:0] xf = x[22:0];
    wire x_nan = (xe == 8'hFF) && (xf != 0);
    wire x_inf = (xe == 8'hFF) && (xf == 0);
    wire x_zero = (xe == 0) && (xf == 0);

    // e = xe - 127 (ca întreg cu semn), m = (xf | 0x3F800000) (în [1,2)).
    wire signed [9:0] e0 = $signed({2'b0, xe}) - 10'sd127;
    wire [31:0] m0 = {1'b0, 8'd127, xf};

    // Reducere la ~[√½,√2): dacă m0 > √2, m/=2 (exp-1), e+=1.
    wire m_gt_sqrt2 = (m0 > SQRT2);
    wire [31:0] m = m_gt_sqrt2 ? {m0[31], (m0[30:23] - 8'd1), m0[22:0]} : m0;
    wire signed [9:0] e = m_gt_sqrt2 ? (e0 + 10'sd1) : e0;

    // t = m - 1.0.
    wire [31:0] one_neg = 32'hBF800000;
    wire [31:0] t;
    o2v_fp_add #(.EXP(8), .MAN(23)) u_t (.a(m), .b(one_neg), .y(t));

    // Horner grad 8: p = ((((((((C8*t+C7)*t+C6)*t+C5)*t+C4)*t+C3)*t+C2)*t+C1)*t) + 0
    // (C0 = 0, deci ultimul add e cu 0 — îl omitem, p e deja ·t).
    wire [31:0] h8,h7,h7a,h6,h6a,h5,h5a,h4,h4a,h3,h3a,h2,h2a,h1,h1a,p;
    o2v_fp_mul #(.EXP(8),.MAN(23)) m8 (.a(C8),.b(t),.y(h8));
    o2v_fp_add #(.EXP(8),.MAN(23)) a8 (.a(h8),.b(C7),.y(h7));
    o2v_fp_mul #(.EXP(8),.MAN(23)) mm7(.a(h7),.b(t),.y(h7a));
    o2v_fp_add #(.EXP(8),.MAN(23)) a7 (.a(h7a),.b(C6),.y(h6));
    o2v_fp_mul #(.EXP(8),.MAN(23)) mm6(.a(h6),.b(t),.y(h6a));
    o2v_fp_add #(.EXP(8),.MAN(23)) a6 (.a(h6a),.b(C5),.y(h5));
    o2v_fp_mul #(.EXP(8),.MAN(23)) mm5(.a(h5),.b(t),.y(h5a));
    o2v_fp_add #(.EXP(8),.MAN(23)) a5 (.a(h5a),.b(C4),.y(h4));
    o2v_fp_mul #(.EXP(8),.MAN(23)) mm4(.a(h4),.b(t),.y(h4a));
    o2v_fp_add #(.EXP(8),.MAN(23)) a4 (.a(h4a),.b(C3),.y(h3));
    o2v_fp_mul #(.EXP(8),.MAN(23)) mm3(.a(h3),.b(t),.y(h3a));
    o2v_fp_add #(.EXP(8),.MAN(23)) a3 (.a(h3a),.b(C2),.y(h2));
    o2v_fp_mul #(.EXP(8),.MAN(23)) mm2(.a(h2),.b(t),.y(h2a));
    o2v_fp_add #(.EXP(8),.MAN(23)) a2 (.a(h2a),.b(C1),.y(h1));
    o2v_fp_mul #(.EXP(8),.MAN(23)) mm1(.a(h1),.b(t),.y(p));  // *t, C0=0

    // e_f32 = i2f(e); term = e_f32 * LN2; y = term + p.
    wire [31:0] e_f32;
    o2v_int_to_fp #(.EXP(8),.MAN(23),.IN_W(32),.IN_SGN(1)) u_i2f (.x({{22{e[9]}}, e}), .y(e_f32));
    wire [31:0] eln2;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_eln2 (.a(e_f32),.b(LN2),.y(eln2));
    wire [31:0] y_raw;
    o2v_fp_add #(.EXP(8),.MAN(23)) u_sum (.a(eln2),.b(p),.y(y_raw));

    assign y = x_nan   ? 32'h7FC00000 :
               x_zero  ? 32'hFF800000 :   // ±0 -> -inf
               xs      ? 32'h7FC00000 :   // x<0 -> NaN
               (x_inf && !xs) ? 32'h7F800000 :
               y_raw;
endmodule
