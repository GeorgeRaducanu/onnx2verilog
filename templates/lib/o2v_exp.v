// o2v_exp — exp(x) pentru f32, bit-exact cu refs::transcendental::exp_f32.
// Verilog-2001. Combinațional (compune nucleele IEEE o2v_fp_mul/add + conversii).
//
// Algoritm (identic cu ref-ul Rust, ordine fixată):
//   k  = round_to_int( x * INV_LN2 )          // RNE
//   r  = x - (k_as_f32 * LN2)
//   p  = ((((((C6*r+C5)*r+C4)*r+C3)*r+C2)*r+C1)*r+C0)   // Horner grad 6
//   y  = p * 2^k
// Cazuri speciale: NaN->NaN canonic; +inf->+inf; -inf->0; overflow->+inf.
//
// Constante f32 (biți): LN2=0.6931472 (0x3F317218), INV_LN2=1.4426950 (0x3FB8AA3B).
// C0=1 (0x3F800000) C1=1 C2=0.5 (0x3F000000) C3=1/6 (0x3E2AAAAB)
// C4=1/24 (0x3D2AAAAB) C5=1/120 (0x3C088889) C6=1/720 (0x3A83126F).

module o2v_exp #(
    parameter EXP = 8,
    parameter MAN = 23
) (
    input  wire [EXP+MAN:0] x,
    output wire [EXP+MAN:0] y
);
    localparam W = EXP + MAN + 1;
    // Constante f32.
    localparam [31:0] LN2     = 32'h3F317218;
    localparam [31:0] INV_LN2 = 32'h3FB8AA3B;
    localparam [31:0] C0 = 32'h3F800000;
    localparam [31:0] C1 = 32'h3F800000;
    localparam [31:0] C2 = 32'h3F000000;
    localparam [31:0] C3 = 32'h3E2AAAAB;
    localparam [31:0] C4 = 32'h3D2AAAAB;
    localparam [31:0] C5 = 32'h3C088889;
    localparam [31:0] C6 = 32'h3AB60B61;  // 1/720

    // --- Detecție cazuri speciale ---
    wire        xs = x[W-1];
    wire [EXP-1:0] xe = x[W-2:MAN];
    wire [MAN-1:0] xf = x[MAN-1:0];
    localparam EMAX = (1 << EXP) - 1;
    wire x_nan = (xe == EMAX) && (xf != 0);
    wire x_inf = (xe == EMAX) && (xf == 0);
    wire [W-1:0] nan_canon = 32'h7FC00000;

    // --- k = round(x * INV_LN2) ca întreg cu semn (i32) ---
    wire [31:0] x_invln2;
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_m0 (.a(x), .b(INV_LN2), .y(x_invln2));
    // f32 -> i32 RNE (round to nearest even). ovf/is_nan tratate de special-case.
    wire signed [31:0] k_int;
    wire k_ovf, k_nan;
    o2v_fp_to_int_rne #(.EXP(8), .MAN(23), .OW(32)) u_f2i (
        .x(x_invln2), .q(k_int), .ovf(k_ovf), .is_nan(k_nan)
    );
    // k_int -> f32 (int to float, exact pentru |k|<2^24).
    wire [31:0] k_f32;
    o2v_int_to_fp #(.EXP(8), .MAN(23), .IN_W(32), .IN_SGN(1)) u_i2f (.x(k_int), .y(k_f32));

    // r = x - k_f32*LN2.
    wire [31:0] k_ln2;
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_m1 (.a(k_f32), .b(LN2), .y(k_ln2));
    wire [31:0] k_ln2_neg = {~k_ln2[31], k_ln2[30:0]};
    wire [31:0] r;
    o2v_fp_add #(.EXP(8), .MAN(23)) u_a0 (.a(x), .b(k_ln2_neg), .y(r));

    // Horner: p = ((((((C6*r+C5)*r+C4)*r+C3)*r+C2)*r+C1)*r+C0).
    wire [31:0] t6, t5, t5a, t4, t4a, t3, t3a, t2, t2a, t1, t1a, p;
    o2v_fp_mul #(.EXP(8), .MAN(23)) m6 (.a(C6), .b(r), .y(t6));
    o2v_fp_add #(.EXP(8), .MAN(23)) a6 (.a(t6), .b(C5), .y(t5));
    o2v_fp_mul #(.EXP(8), .MAN(23)) m5 (.a(t5), .b(r), .y(t5a));
    o2v_fp_add #(.EXP(8), .MAN(23)) a5 (.a(t5a), .b(C4), .y(t4));
    o2v_fp_mul #(.EXP(8), .MAN(23)) m4 (.a(t4), .b(r), .y(t4a));
    o2v_fp_add #(.EXP(8), .MAN(23)) a4 (.a(t4a), .b(C3), .y(t3));
    o2v_fp_mul #(.EXP(8), .MAN(23)) m3 (.a(t3), .b(r), .y(t3a));
    o2v_fp_add #(.EXP(8), .MAN(23)) a3 (.a(t3a), .b(C2), .y(t2));
    o2v_fp_mul #(.EXP(8), .MAN(23)) m2 (.a(t2), .b(r), .y(t2a));
    o2v_fp_add #(.EXP(8), .MAN(23)) a2 (.a(t2a), .b(C1), .y(t1));
    o2v_fp_mul #(.EXP(8), .MAN(23)) m1 (.a(t1), .b(r), .y(t1a));
    o2v_fp_add #(.EXP(8), .MAN(23)) a1 (.a(t1a), .b(C0), .y(p));

    // scale = 2^k. k in [-149,127]; construim exponentul f32.
    // normal: exp_biased = k+127 (k>=-126); subnormal pentru k<-126; clamp.
    wire signed [31:0] kb = k_int + 127;
    reg [31:0] scale;
    always @(*) begin
        if (k_int > 127)        scale = 32'h7F800000;         // +inf
        else if (k_int < -149)  scale = 32'h00000000;         // 0
        else if (k_int >= -126) scale = {1'b0, kb[7:0], 23'd0};
        else begin
            // subnormal: 2^k = mantisă 1 deplasată. 2^(-149) = 0x00000001, etc.
            // 2^k pentru k in [-149,-127]: bit (k+149) în mantisă.
            scale = (32'h00000001 << (k_int + 149));
        end
    end

    wire [31:0] y_raw;
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_mf (.a(p), .b(scale), .y(y_raw));

    // Selecție cazuri speciale.
    assign y = x_nan      ? nan_canon :
               (x_inf && !xs) ? 32'h7F800000 :      // +inf
               (x_inf &&  xs) ? 32'h00000000 :      // -inf -> 0
               y_raw;
endmodule
