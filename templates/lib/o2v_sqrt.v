// o2v_sqrt — sqrt(x) f32, bit-exact cu refs::transcendental::sqrt_f32.
// Verilog-2001, combinațional. Fast-inverse-sqrt seed + 4 iterații Newton pe
// rsqrt, apoi x·rsqrt. Constante: 0x5F3759DF (seed), 1.5=0x3FC00000, 0.5=0x3F000000.
// Cazuri: NaN->NaN; x<0 -> NaN; ±0 -> x (păstrat); +inf -> +inf.

module o2v_sqrt #(
    parameter EXP = 8,
    parameter MAN = 23
) (
    input  wire [EXP+MAN:0] x,
    output wire [EXP+MAN:0] y
);
    localparam [31:0] MAGIC = 32'h5F3759DF;
    localparam [31:0] ONE_HALF = 32'h3FC00000; // 1.5
    localparam [31:0] HALF     = 32'h3F000000; // 0.5

    wire        xs = x[31];
    wire [7:0]  xe = x[30:23];
    wire [22:0] xf = x[22:0];
    wire x_nan  = (xe == 8'hFF) && (xf != 0);
    wire x_inf  = (xe == 8'hFF) && (xf == 0);
    wire x_zero = (xe == 0) && (xf == 0);

    // seed = MAGIC - (x >> 1).
    wire [31:0] seed = MAGIC - (x >> 1);
    // half = 0.5 * x.
    wire [31:0] half;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_half (.a(HALF),.b(x),.y(half));

    // 4 iterații Newton: y = y*(1.5 - half*y*y).
    wire [31:0] y0 = seed;
    // iter 1
    wire [31:0] yy1, hyy1, s1, y1;
    o2v_fp_mul #(.EXP(8),.MAN(23)) i1m0 (.a(y0),.b(y0),.y(yy1));
    o2v_fp_mul #(.EXP(8),.MAN(23)) i1m1 (.a(half),.b(yy1),.y(hyy1));
    o2v_fp_add #(.EXP(8),.MAN(23)) i1a0 (.a(ONE_HALF),.b({~hyy1[31],hyy1[30:0]}),.y(s1));
    o2v_fp_mul #(.EXP(8),.MAN(23)) i1m2 (.a(y0),.b(s1),.y(y1));
    // iter 2
    wire [31:0] yy2, hyy2, s2, y2;
    o2v_fp_mul #(.EXP(8),.MAN(23)) i2m0 (.a(y1),.b(y1),.y(yy2));
    o2v_fp_mul #(.EXP(8),.MAN(23)) i2m1 (.a(half),.b(yy2),.y(hyy2));
    o2v_fp_add #(.EXP(8),.MAN(23)) i2a0 (.a(ONE_HALF),.b({~hyy2[31],hyy2[30:0]}),.y(s2));
    o2v_fp_mul #(.EXP(8),.MAN(23)) i2m2 (.a(y1),.b(s2),.y(y2));
    // iter 3
    wire [31:0] yy3, hyy3, s3, y3;
    o2v_fp_mul #(.EXP(8),.MAN(23)) i3m0 (.a(y2),.b(y2),.y(yy3));
    o2v_fp_mul #(.EXP(8),.MAN(23)) i3m1 (.a(half),.b(yy3),.y(hyy3));
    o2v_fp_add #(.EXP(8),.MAN(23)) i3a0 (.a(ONE_HALF),.b({~hyy3[31],hyy3[30:0]}),.y(s3));
    o2v_fp_mul #(.EXP(8),.MAN(23)) i3m2 (.a(y2),.b(s3),.y(y3));
    // iter 4
    wire [31:0] yy4, hyy4, s4, y4;
    o2v_fp_mul #(.EXP(8),.MAN(23)) i4m0 (.a(y3),.b(y3),.y(yy4));
    o2v_fp_mul #(.EXP(8),.MAN(23)) i4m1 (.a(half),.b(yy4),.y(hyy4));
    o2v_fp_add #(.EXP(8),.MAN(23)) i4a0 (.a(ONE_HALF),.b({~hyy4[31],hyy4[30:0]}),.y(s4));
    o2v_fp_mul #(.EXP(8),.MAN(23)) i4m2 (.a(y3),.b(s4),.y(y4));

    // sqrt = x * rsqrt.
    wire [31:0] sq;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_sq (.a(x),.b(y4),.y(sq));

    assign y = x_nan   ? 32'h7FC00000 :
               xs      ? 32'h7FC00000 :   // x<0 -> NaN
               x_zero  ? x :              // ±0 -> x
               (x_inf) ? 32'h7F800000 :
               sq;
endmodule
