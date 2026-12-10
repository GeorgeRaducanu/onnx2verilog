// Verifică o2v_fp_gemm_acc (acc f32, alpha/beta/C f32, rotunjire finală unică)
// pentru f16/bf16. TRANSA=TRANSB=0, HAS_C=1, C broadcast pe M (CS_M=0, CS_N=1).
// VECFILE: "NCASES M N K ALPHA BETA", apoi per caz M*K (A), K*N (B), N (C), M*N (Y).
`timescale 1ns/1ps
`ifndef EXP
`define EXP 5
`endif
`ifndef MAN
`define MAN 10
`endif
`ifndef MDIM
`define MDIM 3
`endif
`ifndef NDIM
`define NDIM 3
`endif
`ifndef KDIM
`define KDIM 8
`endif
`ifndef ALPHA
`define ALPHA 32'h3fc00000
`endif
`ifndef BETA
`define BETA 32'h40000000
`endif
`ifndef VECFILE
`define VECFILE "accgemm.txt"
`endif
module tb_accgemm;
    localparam W = `EXP + `MAN + 1;
    localparam M = `MDIM, N = `NDIM, K = `KDIM;
    localparam NA = M*K, NB = K*N, NC = N, NY = M*N;
    localparam AW = 16;

    reg clk, rst_n, start;
    wire done;
    wire [AW-1:0] a_addr, b_addr, c_addr, o_addr;
    wire [W-1:0]  o_wdata;
    wire o_we;
    reg  [W-1:0]  a_rdata, b_rdata, c_rdata;

    reg [W-1:0] ramA [0:NA-1];
    reg [W-1:0] ramB [0:NB-1];
    reg [W-1:0] ramC [0:NC-1];
    reg [W-1:0] refY [0:NY-1];
    reg [W-1:0] gotY [0:NY-1];

    always @(posedge clk) begin
        a_rdata <= ramA[a_addr];
        b_rdata <= ramB[b_addr];
        c_rdata <= ramC[c_addr];
    end

    o2v_fp_gemm_acc #(.EXP(`EXP), .MAN(`MAN), .M(M), .N(N), .K(K),
        .TRANSA(0), .TRANSB(0), .ALPHA(`ALPHA), .BETA(`BETA),
        .HAS_C(1), .CS_M(0), .CS_N(1),
        .AW_IN0(AW), .AW_IN1(AW), .AW_IN2(AW), .AW_OUT(AW)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .done(done),
        .in0_addr(a_addr), .in0_rdata(a_rdata),
        .in1_addr(b_addr), .in1_rdata(b_rdata),
        .in2_addr(c_addr), .in2_rdata(c_rdata),
        .out_addr(o_addr), .out_wdata(o_wdata), .out_we(o_we));

    always @(posedge clk) if (o_we) gotY[o_addr] <= o_wdata;
    always #5 clk = ~clk;

    integer fd, r, c, idx, ncases, mm, nn, kk, errors, total, first_bad, i;
    reg [63:0] word, al, be;

    initial begin
        clk = 0; rst_n = 0; start = 0; errors = 0; total = 0; first_bad = -1;
        fd = $fopen(`VECFILE, "r");
        if (fd == 0) begin $display("nu pot deschide %s", `VECFILE); $finish; end
        r = $fscanf(fd, "%d %d %d %d %h %h\n", ncases, mm, nn, kk, al, be);
        if (mm != M || nn != N || kk != K) begin
            $display("DIM mismatch"); $finish;
        end
        @(negedge clk); rst_n <= 1'b1; @(negedge clk);
        for (c = 0; c < ncases; c = c + 1) begin
            for (idx = 0; idx < NA; idx = idx + 1) begin r = $fscanf(fd, "%h\n", word); ramA[idx] = word[W-1:0]; end
            for (idx = 0; idx < NB; idx = idx + 1) begin r = $fscanf(fd, "%h\n", word); ramB[idx] = word[W-1:0]; end
            for (idx = 0; idx < NC; idx = idx + 1) begin r = $fscanf(fd, "%h\n", word); ramC[idx] = word[W-1:0]; end
            for (idx = 0; idx < NY; idx = idx + 1) begin r = $fscanf(fd, "%h\n", word); refY[idx] = word[W-1:0]; end
            for (idx = 0; idx < NY; idx = idx + 1) gotY[idx] = {W{1'bx}};
            @(negedge clk); start <= 1'b1; @(negedge clk); start <= 1'b0;
            i = 0; while (!done && i < 100000) begin @(negedge clk); i = i + 1; end
            @(negedge clk);
            for (idx = 0; idx < NY; idx = idx + 1) begin
                total = total + 1;
                if (gotY[idx] !== refY[idx]) begin
                    errors = errors + 1;
                    if (first_bad == -1) begin
                        first_bad = total;
                        $display("MISMATCH caz %0d out %0d got=%h exp=%h", c, idx, gotY[idx], refY[idx]);
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("ACCGEMM PASS %0d/%0d (cazuri %0d)", total, total, ncases);
        else $display("ACCGEMM FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
