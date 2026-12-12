// o2v_erf — erf(x) f32, bit-exact cu refs::transcendental::erf_f32.
// Verilog-2001, combinațional. Abramowitz-Stegun 7.1.26: cu ax=|x|,
//   t = 1/(1 + P·ax);  poly = ((((A5·t+A4)·t+A3)·t+A2)·t+A1)·t ... Horner;
//   y = 1 - (poly·t)·exp(-ax²);  erf = sign(x)·y.
// Constante f32 (biți): P=0.3275911=0x3EA7BA05, A1=0.254829592=0x3E827906,
//   A2=-0.284496736=0xBE91A98E, A3=1.421413741=0x3FB5F0E3,
//   A4=-1.453152027=0xBFBA00E3, A5=1.061405429=0x3F87DC22, ONE=0x3F800000.

module o2v_erf #(
    parameter EXP = 8,
    parameter MAN = 23
) (
    input  wire [EXP+MAN:0] x,
    output wire [EXP+MAN:0] y
);
    localparam [31:0] P   = 32'h3EA7BA05;
    localparam [31:0] A1  = 32'h3E827906;
    localparam [31:0] A2  = 32'hBE91A98E;
    localparam [31:0] A3  = 32'h3FB5F0E3;
    localparam [31:0] A4  = 32'hBFBA00E3;
    localparam [31:0] A5  = 32'h3F87DC22;
    localparam [31:0] ONE = 32'h3F800000;

    wire [7:0]  xe = x[30:23];
    wire [22:0] xf = x[22:0];
    wire x_nan = (xe == 8'hFF) && (xf != 0);
    wire xs = x[31];
    wire [31:0] ax = {1'b0, x[30:0]};   // |x|

    // t = 1/(1 + P·ax).
    wire [31:0] pax, den, t;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_pax (.a(P),.b(ax),.y(pax));
    o2v_fp_add #(.EXP(8),.MAN(23)) u_den (.a(ONE),.b(pax),.y(den));
    o2v_fp_div #(.EXP(8),.MAN(23)) u_t   (.a(ONE),.b(den),.y(t));

    // poly = ((((A5·t+A4)·t+A3)·t+A2)·t+A1) (Horner), apoi poly·t.
    wire [31:0] p5,p4,p4a,p3,p3a,p2,p2a,p1,poly;
    o2v_fp_mul #(.EXP(8),.MAN(23)) e5 (.a(A5),.b(t),.y(p5));
    o2v_fp_add #(.EXP(8),.MAN(23)) d5 (.a(p5),.b(A4),.y(p4));
    o2v_fp_mul #(.EXP(8),.MAN(23)) e4 (.a(p4),.b(t),.y(p4a));
    o2v_fp_add #(.EXP(8),.MAN(23)) d4 (.a(p4a),.b(A3),.y(p3));
    o2v_fp_mul #(.EXP(8),.MAN(23)) e3 (.a(p3),.b(t),.y(p3a));
    o2v_fp_add #(.EXP(8),.MAN(23)) d3 (.a(p3a),.b(A2),.y(p2));
    o2v_fp_mul #(.EXP(8),.MAN(23)) e2 (.a(p2),.b(t),.y(p2a));
    o2v_fp_add #(.EXP(8),.MAN(23)) d2 (.a(p2a),.b(A1),.y(p1));
    o2v_fp_mul #(.EXP(8),.MAN(23)) e1 (.a(p1),.b(t),.y(poly)); // poly·t

    // exp(-ax²).
    wire [31:0] ax2;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_ax2 (.a(ax),.b(ax),.y(ax2));
    wire [31:0] neg_ax2 = {~ax2[31], ax2[30:0]};
    wire [31:0] e_term;
    o2v_exp #(.EXP(8),.MAN(23)) u_exp (.x(neg_ax2),.y(e_term));

    // y = 1 - poly·e_term.
    wire [31:0] prod;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_prod (.a(poly),.b(e_term),.y(prod));
    wire [31:0] y1;
    o2v_fp_add #(.EXP(8),.MAN(23)) u_y (.a(ONE),.b({~prod[31],prod[30:0]}),.y(y1));

    // erf = sign(x)·y1. Semnul vine din x, dar -0.0 NU e negativ (ref: sign=+1
    // pentru -0.0, fiindcă -0.0 < 0.0 e fals). Deci folosim semnul doar dacă x≠0.
    wire x_is_zero = (x[30:0] == 31'd0);
    wire sgn = xs && !x_is_zero;
    wire [31:0] y_signed = {sgn, y1[30:0]};
    assign y = x_nan ? 32'h7FC00000 : y_signed;
endmodule
