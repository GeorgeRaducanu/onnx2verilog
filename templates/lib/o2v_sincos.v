// o2v_sincos — sin(x)/cos(x) f32, bit-exact cu refs::transcendental::sin_f32/cos_f32.
// Verilog-2001, combinațional. Reducere x = k·(π/2) + r, r ∈ [-π/4,π/4];
// poly sin/cos pe r; selecție după (k&3) și IS_COS.
// HALF_PI = π/2 = 0x3FC90FDB.
// sin_poly = r·(1 - r²·(1/6 - r²·(1/120 - r²·(1/5040))))
// cos_poly = 1 - r²·(1/2 - r²·(1/24 - r²·(1/720 - r²·(1/40320))))
// Coeficienți f32: 1/6=0x3E2AAAAB,1/120=0x3C088889,1/5040=0x39500D01,
//   1/2=0x3F000000,1/24=0x3D2AAAAB,1/720=0x3A2E8BA3,1/40320=0x3638EF1D.
// Nefinit (inf/NaN) -> NaN.

module o2v_sincos #(
    parameter EXP = 8,
    parameter MAN = 23,
    parameter IS_COS = 0
) (
    input  wire [EXP+MAN:0] x,
    output wire [EXP+MAN:0] y
);
    localparam [31:0] HALF_PI = 32'h3FC90FDB;
    localparam [31:0] S3 = 32'h3E2AAAAB; // 1/6
    localparam [31:0] S5 = 32'h3C088889; // 1/120
    localparam [31:0] S7 = 32'h39500D01; // 1/5040
    localparam [31:0] K2 = 32'h3F000000; // 1/2
    localparam [31:0] K4 = 32'h3D2AAAAB; // 1/24
    localparam [31:0] K6 = 32'h3AB60B61; // 1/720
    localparam [31:0] K8 = 32'h37D00D01; // 1/40320
    localparam [31:0] ONE = 32'h3F800000;

    wire [7:0] xe = x[30:23];
    wire x_bad = (xe == 8'hFF);   // inf sau NaN -> NaN

    // k = round(x / (π/2)) RNE.
    wire [31:0] x_div;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_dm (.a(x),.b(32'h3F22F983),.y(x_div)); // ·(2/π)=0.63661975
    wire signed [31:0] k_int;
    wire k_ovf, k_nan;
    o2v_fp_to_int_rne #(.EXP(8),.MAN(23),.OW(32)) u_f2i (.x(x_div),.q(k_int),.ovf(k_ovf),.is_nan(k_nan));
    wire [31:0] k_f32;
    o2v_int_to_fp #(.EXP(8),.MAN(23),.IN_W(32),.IN_SGN(1)) u_i2f (.x(k_int),.y(k_f32));

    // r = x - k·(π/2).
    wire [31:0] khp;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_khp (.a(k_f32),.b(HALF_PI),.y(khp));
    wire [31:0] r;
    o2v_fp_add #(.EXP(8),.MAN(23)) u_r (.a(x),.b({~khp[31],khp[30:0]}),.y(r));

    // r2 = r·r.
    wire [31:0] r2;
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_r2 (.a(r),.b(r),.y(r2));

    // sin_poly: inner = 1/5040; inner = 1/120 - r2·inner; inner = 1/6 - r2·inner;
    //           inner = 1 - r2·inner; sp = r·inner.
    wire [31:0] sa, sb, sc, sd, se, sf, sg, sp;
    o2v_fp_mul #(.EXP(8),.MAN(23)) sm1 (.a(r2),.b(S7),.y(sa));
    o2v_fp_add #(.EXP(8),.MAN(23)) sd1 (.a(S5),.b({~sa[31],sa[30:0]}),.y(sb));
    o2v_fp_mul #(.EXP(8),.MAN(23)) sm2 (.a(r2),.b(sb),.y(sc));
    o2v_fp_add #(.EXP(8),.MAN(23)) sd2 (.a(S3),.b({~sc[31],sc[30:0]}),.y(sd));
    o2v_fp_mul #(.EXP(8),.MAN(23)) sm3 (.a(r2),.b(sd),.y(se));
    o2v_fp_add #(.EXP(8),.MAN(23)) sd3 (.a(ONE),.b({~se[31],se[30:0]}),.y(sf));
    o2v_fp_mul #(.EXP(8),.MAN(23)) sm4 (.a(r),.b(sf),.y(sp));
    wire [31:0] sin_p = sp;

    // cos_poly: inner = 1/40320; inner = 1/720 - r2·inner; inner = 1/24 - r2·inner;
    //           inner = 1/2 - r2·inner; cp = 1 - r2·inner.
    wire [31:0] ca, cb, cc, cd, ce, cf, cg, ch, cp;
    o2v_fp_mul #(.EXP(8),.MAN(23)) cm1 (.a(r2),.b(K8),.y(ca));
    o2v_fp_add #(.EXP(8),.MAN(23)) cd1 (.a(K6),.b({~ca[31],ca[30:0]}),.y(cb));
    o2v_fp_mul #(.EXP(8),.MAN(23)) cm2 (.a(r2),.b(cb),.y(cc));
    o2v_fp_add #(.EXP(8),.MAN(23)) cd2 (.a(K4),.b({~cc[31],cc[30:0]}),.y(cd));
    o2v_fp_mul #(.EXP(8),.MAN(23)) cm3 (.a(r2),.b(cd),.y(ce));
    o2v_fp_add #(.EXP(8),.MAN(23)) cd3 (.a(K2),.b({~ce[31],ce[30:0]}),.y(cf));
    o2v_fp_mul #(.EXP(8),.MAN(23)) cm4 (.a(r2),.b(cf),.y(cg));
    o2v_fp_add #(.EXP(8),.MAN(23)) cd4 (.a(ONE),.b({~cg[31],cg[30:0]}),.y(cp));
    wire [31:0] cos_p = cp;

    wire [1:0] q = k_int[1:0];
    wire [31:0] sin_n = {~sin_p[31], sin_p[30:0]};
    wire [31:0] cos_n = {~cos_p[31], cos_p[30:0]};

    reg [31:0] res;
    always @(*) begin
        if (IS_COS) begin
            case (q)
                2'd0: res = cos_p;
                2'd1: res = sin_n;
                2'd2: res = cos_n;
                default: res = sin_p;
            endcase
        end else begin
            case (q)
                2'd0: res = sin_p;
                2'd1: res = cos_p;
                2'd2: res = sin_n;
                default: res = cos_n;
            endcase
        end
    end

    assign y = x_bad ? 32'h7FC00000 : res;
endmodule
