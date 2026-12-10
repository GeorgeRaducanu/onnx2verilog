// Verifică o2v_qlinear_matmul (secvențial) față de numpy (clasă R: ±1 LSB vs ORT,
// dar bit-exact vs referința numpy care replică exact nucleul).
// VECFILE antet: "NCASES M N K A_SGN B_SGN Y_SGN Y_W A_SC B_SC Y_SC A_ZP B_ZP Y_ZP",
// apoi pentru fiecare caz M*K octeți a, K*N octeți b, M*N cuvinte y.
// Dimensiuni/flaguri fixate la build. RAM sincronă: rdata valid ciclul următor.
`timescale 1ns/1ps
`ifndef MDIM
`define MDIM 3
`endif
`ifndef NDIM
`define NDIM 3
`endif
`ifndef KDIM
`define KDIM 8
`endif
`ifndef ASGN
`define ASGN 0
`endif
`ifndef BSGN
`define BSGN 0
`endif
`ifndef YSGN
`define YSGN 0
`endif
`ifndef YW
`define YW 8
`endif
`ifndef VECFILE
`define VECFILE "qlmm.txt"
`endif
module tb_qlmm;
    localparam M = `MDIM, N = `NDIM, K = `KDIM, YW = `YW;
    localparam NA = M*K, NB = K*N, NY = M*N;
    localparam AW = 16;

    reg clk, rst_n, start;
    wire done;
    wire [AW-1:0] a_addr, as_addr, azp_addr, b_addr, bs_addr, bzp_addr,
                  ys_addr, yzp_addr, o_addr;
    wire [YW-1:0] o_wdata;
    wire o_we;
    reg  [7:0]  a_rd, b_rd, azp_rd, bzp_rd;
    reg  [31:0] as_rd, bs_rd, ys_rd;
    reg  [YW-1:0] yzp_rd;

    reg [7:0]  ramA [0:NA-1];
    reg [7:0]  ramB [0:NB-1];
    reg [YW-1:0] refY [0:NY-1];
    reg [YW-1:0] gotY [0:NY-1];
    reg [31:0] a_sc_v, b_sc_v, y_sc_v;
    reg [7:0]  a_zp_v, b_zp_v;
    reg [YW-1:0] y_zp_v;

    always @(posedge clk) begin
        a_rd   <= ramA[a_addr];
        b_rd   <= ramB[b_addr];
        as_rd  <= a_sc_v;
        bs_rd  <= b_sc_v;
        ys_rd  <= y_sc_v;
        azp_rd <= a_zp_v;
        bzp_rd <= b_zp_v;
        yzp_rd <= y_zp_v;
    end

    o2v_qlinear_matmul #(.M(M), .N(N), .K(K), .A_SGN(`ASGN), .B_SGN(`BSGN),
        .Y_SGN(`YSGN), .Y_W(YW),
        .AW_IN0(AW), .AW_IN1(AW), .AW_IN2(AW), .AW_IN3(AW), .AW_IN4(AW),
        .AW_IN5(AW), .AW_IN6(AW), .AW_IN7(AW), .AW_OUT(AW), .NUMEL(NY)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .done(done),
        .in0_addr(a_addr),  .in0_rdata(a_rd),
        .in1_addr(as_addr), .in1_rdata(as_rd),
        .in2_addr(azp_addr),.in2_rdata(azp_rd),
        .in3_addr(b_addr),  .in3_rdata(b_rd),
        .in4_addr(bs_addr), .in4_rdata(bs_rd),
        .in5_addr(bzp_addr),.in5_rdata(bzp_rd),
        .in6_addr(ys_addr), .in6_rdata(ys_rd),
        .in7_addr(yzp_addr),.in7_rdata(yzp_rd),
        .out_addr(o_addr), .out_wdata(o_wdata), .out_we(o_we));

    always @(posedge clk) if (o_we) gotY[o_addr] <= o_wdata;
    always #5 clk = ~clk;

    integer fd, r, c, idx, i;
    integer nc, mm, nn, kk, asf, bsf, ysf, ywf;
    integer errors, total, first_bad;
    reg [63:0] w, sa, sb, sy, za, zb, zy;

    initial begin
        clk = 0; rst_n = 0; start = 0;
        errors = 0; total = 0; first_bad = -1;
        fd = $fopen(`VECFILE, "r");
        if (fd == 0) begin $display("nu pot deschide %s", `VECFILE); $finish; end
        r = $fscanf(fd, "%d %d %d %d %d %d %d %d %h %h %h %h %h %h\n",
                    nc, mm, nn, kk, asf, bsf, ysf, ywf, sa, sb, sy, za, zb, zy);
        if (mm != M || nn != N || kk != K) begin
            $display("DIM mismatch"); $finish;
        end
        a_sc_v = sa[31:0]; b_sc_v = sb[31:0]; y_sc_v = sy[31:0];
        a_zp_v = za[7:0];  b_zp_v = zb[7:0];  y_zp_v = zy[YW-1:0];

        @(negedge clk); rst_n <= 1'b1; @(negedge clk);

        for (c = 0; c < nc; c = c + 1) begin
            for (idx = 0; idx < NA; idx = idx + 1) begin
                r = $fscanf(fd, "%h\n", w); ramA[idx] = w[7:0];
            end
            for (idx = 0; idx < NB; idx = idx + 1) begin
                r = $fscanf(fd, "%h\n", w); ramB[idx] = w[7:0];
            end
            for (idx = 0; idx < NY; idx = idx + 1) begin
                r = $fscanf(fd, "%h\n", w); refY[idx] = w[YW-1:0];
                gotY[idx] = {YW{1'bx}};
            end

            @(negedge clk); start <= 1'b1;
            @(negedge clk); start <= 1'b0;
            i = 0;
            while (!done && i < 200000) begin @(negedge clk); i = i + 1; end
            @(negedge clk);

            for (idx = 0; idx < NY; idx = idx + 1) begin
                total = total + 1;
                if (gotY[idx] !== refY[idx]) begin
                    errors = errors + 1;
                    if (first_bad == -1) begin
                        first_bad = total;
                        $display("MISMATCH caz %0d out %0d got=%h exp=%h",
                                 c, idx, gotY[idx], refY[idx]);
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("QLMM PASS %0d/%0d (cazuri %0d)", total, total, nc);
        else $display("QLMM FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
