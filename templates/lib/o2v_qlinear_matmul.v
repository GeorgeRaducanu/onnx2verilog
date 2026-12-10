// o2v_qlinear_matmul — ONNX QLinearMatMul. Verilog-2001. Generator onnx2verilog v0.1.
//
//   i32    = (int32(a) - a_zp) @ (int32(b) - b_zp)   (secvențial, k crescător)
//   real   = ((f32(i32) * a_scale) * b_scale) / y_scale   (f32 left-assoc, fiecare pas rotunjit, fără FMA)
//   y      = saturate( round_half_to_even(real) + y_zp )   în domeniul int al lui y
//
// Inputuri (ordinea ONNX): in0=a, in1=a_scale, in2=a_zp, in3=b, in4=b_scale,
// in5=b_zp, in6=y_scale, in7=y_zp. a,b int8/uint8; zp de același tip; scalele f32.
// a_scale/a_zp/b_scale/b_zp/y_scale/y_zp sunt scalari (1-element) citiți în faza
// de init. RAM sincronă: adresa prezentată într-un ciclu, rdata valid în următorul.
//
// Reutilizează: o2v_int_to_fp (i32->f32 RNE), o2v_fp_mul (×scale), o2v_fp_div
// (/y_scale, bit-exact), o2v_fp_to_int_rne (RNE la întreg + saturare în apelant).

module o2v_qlinear_matmul #(
    parameter M      = 1,
    parameter N      = 1,
    parameter K      = 1,
    parameter A_SGN  = 0,
    parameter B_SGN  = 0,
    parameter Y_SGN  = 0,
    parameter Y_W    = 8,
    parameter AW_IN0 = 1,
    parameter AW_IN1 = 1,
    parameter AW_IN2 = 1,
    parameter AW_IN3 = 1,
    parameter AW_IN4 = 1,
    parameter AW_IN5 = 1,
    parameter AW_IN6 = 1,
    parameter AW_IN7 = 1,
    parameter AW_OUT = 1,
    parameter NUMEL  = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,   // a
    input  wire [7:0]         in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,   // a_scale (f32)
    input  wire [31:0]        in1_rdata,
    output wire [AW_IN2-1:0]  in2_addr,   // a_zp
    input  wire [7:0]         in2_rdata,
    output wire [AW_IN3-1:0]  in3_addr,   // b
    input  wire [7:0]         in3_rdata,
    output wire [AW_IN4-1:0]  in4_addr,   // b_scale (f32)
    input  wire [31:0]        in4_rdata,
    output wire [AW_IN5-1:0]  in5_addr,   // b_zp
    input  wire [7:0]         in5_rdata,
    output wire [AW_IN6-1:0]  in6_addr,   // y_scale (f32)
    input  wire [31:0]        in6_rdata,
    output wire [AW_IN7-1:0]  in7_addr,   // y_zp
    input  wire [Y_W-1:0]     in7_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [Y_W-1:0]     out_wdata,
    output wire               out_we
);
    localparam S_IDLE  = 4'd0, S_LOAD = 4'd1, S_LATCH = 4'd2,
               S_ADDR  = 4'd3, S_MAC  = 4'd4, S_WR    = 4'd5, S_DONE = 4'd6;
    reg [3:0] state;

    reg [31:0] i, j, k;
    reg signed [31:0] acc;

    // ---- scalari latch-uiti ----
    reg signed [31:0] a_zp, b_zp;
    reg [31:0]        a_scale, b_scale, y_scale;
    reg [Y_W-1:0]     y_zp;

    // Adresele scalarilor = 0.
    assign in1_addr = {AW_IN1{1'b0}};
    assign in2_addr = {AW_IN2{1'b0}};
    assign in4_addr = {AW_IN4{1'b0}};
    assign in5_addr = {AW_IN5{1'b0}};
    assign in6_addr = {AW_IN6{1'b0}};
    assign in7_addr = {AW_IN7{1'b0}};

    // a[i,k]=i*K+k ; b[k,j]=k*N+j ; y[i,j]=i*N+j
    wire [31:0] a_addr = i*K + k;
    wire [31:0] b_addr = k*N + j;
    assign in0_addr = a_addr[AW_IN0-1:0];
    assign in3_addr = b_addr[AW_IN3-1:0];
    wire [31:0] y_addr = i*N + j;
    assign out_addr = y_addr[AW_OUT-1:0];

    // extindere cu semn a a/b la 32 biți.
    wire signed [31:0] a_ext = A_SGN ? {{24{in0_rdata[7]}}, in0_rdata}
                                     : {24'b0,              in0_rdata};
    wire signed [31:0] b_ext = B_SGN ? {{24{in3_rdata[7]}}, in3_rdata}
                                     : {24'b0,              in3_rdata};
    // zp extins cu semn la latch.
    wire signed [31:0] a_zp_in = A_SGN ? {{24{in2_rdata[7]}}, in2_rdata}
                                       : {24'b0,              in2_rdata};
    wire signed [31:0] b_zp_in = B_SGN ? {{24{in5_rdata[7]}}, in5_rdata}
                                       : {24'b0,              in5_rdata};

    wire signed [31:0] prod = (a_ext - a_zp) * (b_ext - b_zp);

    // ---- cadeni de post-procesare f32 (combinational din acc) ----
    // f32(i32)
    wire [31:0] f_acc;
    o2v_int_to_fp #(.EXP(8), .MAN(23), .IN_W(32), .IN_SGN(1))
        u_i2f (.x(acc), .y(f_acc));
    // * a_scale
    wire [31:0] p1;
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_m1 (.a(f_acc), .b(a_scale), .y(p1));
    // * b_scale
    wire [31:0] p2;
    o2v_fp_mul #(.EXP(8), .MAN(23)) u_m2 (.a(p1), .b(b_scale), .y(p2));
    // / y_scale
    wire [31:0] rreal;
    o2v_fp_div #(.EXP(8), .MAN(23)) u_dv (.a(p2), .b(y_scale), .y(rreal));
    // RNE -> int
    localparam QW = 33;
    wire signed [QW-1:0] rint;
    wire rint_ovf, rint_nan;
    o2v_fp_to_int_rne #(.EXP(8), .MAN(23), .OW(QW)) u_rne (
        .x(rreal), .q(rint), .ovf(rint_ovf), .is_nan(rint_nan));

    // + y_zp si saturare in domeniul lui y.
    wire signed [QW-1:0] zp_ext = Y_SGN ? {{(QW-Y_W){y_zp[Y_W-1]}}, y_zp}
                                        : {{(QW-Y_W){1'b0}},        y_zp};
    wire signed [QW-1:0] ysum = rint + zp_ext;
    wire signed [QW-1:0] y_max = Y_SGN ? ((33'sd1 << (Y_W-1)) - 1)
                                       : ((33'sd1 << Y_W) - 1);
    wire signed [QW-1:0] y_min = Y_SGN ? (-(33'sd1 << (Y_W-1))) : (33'sd0);

    reg [Y_W-1:0] y_sat;
    always @(*) begin
        if (rint_nan)          y_sat = y_min[Y_W-1:0];
        else if (rint_ovf)     y_sat = rreal[31] ? y_min[Y_W-1:0] : y_max[Y_W-1:0];
        else if (ysum > y_max) y_sat = y_max[Y_W-1:0];
        else if (ysum < y_min) y_sat = y_min[Y_W-1:0];
        else                   y_sat = ysum[Y_W-1:0];
    end

    assign out_wdata = y_sat;
    assign out_we = (state == S_WR);

    wire last_k = (k == K-1);
    wire last_j = (j == N-1);
    wire last_i = (i == M-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            i <= 0; j <= 0; k <= 0; acc <= 0;
            a_zp <= 0; b_zp <= 0;
            a_scale <= 0; b_scale <= 0; y_scale <= 0; y_zp <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    i <= 0; j <= 0; k <= 0; acc <= 0;
                    a_zp <= 0; b_zp <= 0;
                    state <= S_LOAD;
                end
                S_LOAD: state <= S_LATCH;   // scalari valizi in ciclul urmator
                S_LATCH: begin
                    a_zp    <= a_zp_in;
                    b_zp    <= b_zp_in;
                    a_scale <= in1_rdata;
                    b_scale <= in4_rdata;
                    y_scale <= in6_rdata;
                    y_zp    <= in7_rdata;
                    state   <= S_ADDR;
                end
                S_ADDR: state <= S_MAC;
                S_MAC: begin
                    acc <= acc + prod;
                    if (last_k) state <= S_WR;
                    else begin k <= k + 1; state <= S_ADDR; end
                end
                S_WR: begin
                    acc <= 0;
                    k <= 0;
                    if (last_j) begin
                        j <= 0;
                        if (last_i) state <= S_DONE;
                        else begin i <= i + 1; state <= S_ADDR; end
                    end else begin
                        j <= j + 1;
                        state <= S_ADDR;
                    end
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
