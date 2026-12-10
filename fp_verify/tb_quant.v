// Verifică o2v_quantize_linear (secvențial) față de numpy, într-o singură rulare
// peste NUMEL elemente. VECFILE antet: "NUMEL OUT_W OUT_SGN HAS_ZP SCALE ZP",
// apoi NUMEL linii "x_hex y_hex". NUMEL fixat la build prin -DNUMEL (= din fișier).
// RAM sincronă: rdata valid în ciclul următor adresei.
`timescale 1ns/1ps
`ifndef OUTW
`define OUTW 8
`endif
`ifndef OUTSGN
`define OUTSGN 0
`endif
`ifndef HASZP
`define HASZP 1
`endif
`ifndef NUMEL
`define NUMEL 100000
`endif
`ifndef VECFILE
`define VECFILE "quant.txt"
`endif
module tb_quant;
    localparam FW = 32;
    localparam OW = `OUTW;
    localparam NUMEL = `NUMEL;
    localparam AW = 21;

    reg clk, rst_n, start;
    wire done;
    wire [AW-1:0] x_addr, s_addr, zp_addr, o_addr;
    wire [OW-1:0] o_wdata;
    wire o_we;
    reg  [FW-1:0] x_rdata, s_rdata;
    reg  [OW-1:0] zp_rdata;

    reg [FW-1:0] ramX [0:NUMEL-1];
    reg [OW-1:0] refY [0:NUMEL-1];
    reg [OW-1:0] gotY [0:NUMEL-1];
    reg [FW-1:0] scale_v;
    reg [OW-1:0] zp_v;

    always @(posedge clk) begin
        x_rdata  <= ramX[x_addr];
        s_rdata  <= scale_v;
        zp_rdata <= zp_v;
    end

    o2v_quantize_linear #(.EXP(8), .MAN(23), .OUT_W(OW), .OUT_SGN(`OUTSGN),
        .HAS_ZP(`HASZP), .NUMEL(NUMEL), .AW_IN0(AW), .AW_IN1(AW), .AW_IN2(AW),
        .AW_OUT(AW)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .done(done),
        .in0_addr(x_addr), .in0_rdata(x_rdata),
        .in1_addr(s_addr), .in1_rdata(s_rdata),
        .in2_addr(zp_addr), .in2_rdata(zp_rdata),
        .out_addr(o_addr), .out_wdata(o_wdata), .out_we(o_we));

    always @(posedge clk) if (o_we) gotY[o_addr] <= o_wdata;
    always #5 clk = ~clk;

    integer fd, r, idx, numel, ow_f, sgn_f, zp_f, i;
    integer errors, total, first_bad;
    reg [63:0] w1, w2, w3;

    initial begin
        clk = 0; rst_n = 0; start = 0;
        errors = 0; total = 0; first_bad = -1;
        fd = $fopen(`VECFILE, "r");
        if (fd == 0) begin $display("nu pot deschide %s", `VECFILE); $finish; end
        r = $fscanf(fd, "%d %d %d %d %h %h\n", numel, ow_f, sgn_f, zp_f, w2, w3);
        if (numel != NUMEL) begin
            $display("NUMEL mismatch: fisier %0d vs build %0d", numel, NUMEL);
            $finish;
        end
        scale_v = w2[FW-1:0];
        zp_v    = w3[OW-1:0];
        for (idx = 0; idx < numel; idx = idx + 1) begin
            r = $fscanf(fd, "%h %h\n", w1, w2);
            ramX[idx] = w1[FW-1:0];
            refY[idx] = w2[OW-1:0];
            gotY[idx] = {OW{1'bx}};
        end

        @(negedge clk); rst_n <= 1'b1; @(negedge clk);
        @(negedge clk); start <= 1'b1;
        @(negedge clk); start <= 1'b0;
        i = 0;
        while (!done && i < (NUMEL*8 + 1000)) begin @(negedge clk); i = i + 1; end
        @(negedge clk);

        for (idx = 0; idx < numel; idx = idx + 1) begin
            total = total + 1;
            if (gotY[idx] !== refY[idx]) begin
                errors = errors + 1;
                if (first_bad == -1) begin
                    first_bad = total;
                    $display("MISMATCH #%0d x=%h got=%h exp=%h",
                             idx, ramX[idx], gotY[idx], refY[idx]);
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("QUANT PASS %0d/%0d", total, total);
        else $display("QUANT FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
